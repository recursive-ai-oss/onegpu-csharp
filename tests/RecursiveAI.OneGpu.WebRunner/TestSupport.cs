using System.Reflection;
using System.Text;
using System.Text.Json;
using System.Runtime.InteropServices.JavaScript;

namespace RecursiveAI.OneGpu.Vulkan.Tests;

/// <summary>The browser's counterpart of the native fixture: one shared WebGPU device, and a check that the tests left no validation messages.</summary>
internal sealed class GpuFixture : IDisposable
{
    public static GpuDevice? Shared { get; set; }

    public GpuDevice Device { get; } = Shared ?? throw new InvalidOperationException("No WebGPU device.");

    public void Dispose()
    {
        var messages = Device.TakeValidationMessages();
        Assert.True(messages.Length == 0, "WebGPU reported:\n" + string.Join("\n", messages));
    }
}

/// <summary>Compares captured pixels with the committed reference images, which are embedded in the runner.</summary>
internal static class Golden
{
    public const int Tolerance = 2;
    public const double EdgeBudget = 0.02;

    public static Dictionary<string, (int W, int H, byte[] Rgba)> Captures { get; } = [];

    public static (int MaxDiff, double OutsideShare) Compare(string name, int w, int h, byte[] actual)
    {
        Captures[name] = (w, h, actual.ToArray());
        using var stream = typeof(Golden).Assembly.GetManifestResourceStream("golden/" + name + ".png") ?? throw new InvalidOperationException("No reference image " + name);
        using var ms = new MemoryStream();
        stream.CopyTo(ms);
        var (gw, gh, expected) = Png.Decode(ms.ToArray());
        Assert.Equal((gw, gh), (w, h));
        var max = 0;
        var outside = 0;
        for (var p = 0; p < w * h; p++)
        {
            var worst = 0;
            for (var c = 0; c < 4; c++)
            {
                worst = Math.Max(worst, Math.Abs(actual[p * 4 + c] - expected[p * 4 + c]));
            }

            max = Math.Max(max, worst);
            if (worst > Tolerance)
            {
                outside++;
            }
        }

        return (max, outside / (double)(w * h));
    }

    public static void Assert_(string name, int w, int h, byte[] actual)
    {
        var (max, share) = Compare(name, w, h, actual);
        Results.Notes.Add($"{name}: max diff {max}, {share:P2} of pixels beyond {Tolerance}");
        Assert.True(share <= EdgeBudget, $"{name}: {share:P2} of pixels differ by more than {Tolerance} (max diff {max})");
    }
}

internal static class Results
{
    public static List<string> Notes { get; } = [];
}

public static partial class Runner
{
    // Assert.Skip throws an exception whose message starts with this marker.
    private const string DynamicSkipPrefix = "$XunitDynamicSkip$";

    // Tests the browser backend cannot run, with the reason.
    private static readonly Dictionary<string, string> Skipped = new(StringComparer.Ordinal)
    {
        ["ComputePassTimingIsOrderedAndMatchesTheWallClock"] = "timestamp queries cannot be read without blocking",
        ["PassTimingWritesStartAndEndTimes"] = "timestamp queries cannot be read without blocking",
        ["SteadyStateFramesAllocateNothing"] = "allocation counts of the native backends",
        ["PooledEncodersThatRecordedLessEarlierDoNotAllocateOnABusyFrame"] = "allocation counts of the native backends",
        ["ReportNamesGpuTimeForPasses"] = "timestamp queries cannot be read without blocking",
    };

    /// <summary>
    /// The runs of a type's tests: one per <c>[Fact]</c>, and one per row of a <c>[Theory]</c> whose rows come from <c>[MemberData]</c>
    /// (a static property, field or method of the same type).
    /// </summary>
    private static IEnumerable<(MethodInfo Method, string Name, object?[]? Args)> Cases(Type type, string filter)
    {
        const BindingFlags All = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly;
        foreach (var m in type.GetMethods(All))
        {
            var baseName = type.Name + "." + m.Name;
            if (m.GetCustomAttribute<FactAttribute>() is null)
            {
                continue;
            }

            if (m.GetCustomAttribute<TheoryAttribute>() is null)
            {
                if (baseName.Contains(filter, StringComparison.Ordinal))
                {
                    yield return (m, baseName, null);
                }
            }
            else
            {

                var rows = new List<object?[]>();
                foreach (var member in m.GetCustomAttributes<MemberDataAttribute>())
                {
                    object? data = null;
                    var name = member.MemberName;
                    if (type.GetProperty(name, All) is { } prop)
                    {
                        data = prop.GetValue(null);
                    }
                    else if (type.GetField(name, All) is { } field)
                    {
                        data = field.GetValue(null);
                    }
                    else if (type.GetMethod(name, All) is { } method)
                    {
                        data = method.Invoke(null, member.Arguments);
                    }

                    foreach (var row in (System.Collections.IEnumerable)data!)
                    {
                        rows.Add(row switch
                        {
                            ITheoryDataRow r => r.GetData(),
                            object?[] a => a,
                            _ => throw new InvalidOperationException("unsupported theory row type " + row?.GetType()),
                        });
                    }
                }

                foreach (var row in rows)
                {
                    var rowName = baseName + "(" + string.Join(", ", row) + ")";
                    if (rowName.Contains(filter, StringComparison.Ordinal))
                    {
                        yield return (m, rowName, row);
                    }
                }
            }
        }
    }

    /// <summary>Runs the shared tests whose names contain <paramref name="filter"/> and returns a JSON report.</summary>
    [JSExport]
    public static async Task<string> Run(string filter)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var device = await WebGpu.WebGpu.CreateDeviceAsync();
        GpuFixture.Shared = device;
        var buffer = new MemoryStream();
        using (var w = new Utf8JsonWriter(buffer))
        {
            w.WriteStartObject();
            w.WriteString("adapter", device.Adapter.Name);
            w.WriteString("capabilities", device.Capabilities.Compute.Describe());
            w.WriteStartArray("tests");
            int passed = 0, failed = 0, skipped = 0;
            foreach (var type in typeof(Runner).Assembly.GetTypes().OrderBy(t => t.FullName, StringComparer.Ordinal))
            {
                foreach (var (m, testName, args) in Cases(type, filter))
                {
                    w.WriteStartObject();
                    w.WriteString("name", testName);
                    if (Skipped.TryGetValue(m.Name, out var why))
                    {
                        skipped++;
                        w.WriteString("status", "skipped");
                        w.WriteString("reason", why);
                        w.WriteEndObject();
                        continue;
                    }

                    var t0 = sw.ElapsedMilliseconds;
                    string? error = null;
                    string? skipReason = null;
                    try
                    {
                        var instance = m.IsStatic ? null : Activator.CreateInstance(type, nonPublic: true);
                        if (m.Invoke(instance, args) is Task task)
                        {
                            await task.ConfigureAwait(true);
                        }


                        // A test that crashes the browser's GPU process loses this shared device too; there is nothing left to settle.
                        if (!device.IsLost)
                        {
                            await WebGpu.WebGpu.SettleAsync(device).ConfigureAwait(true);
                        }

                        var late = device.IsLost ? [] : device.TakeValidationMessages();
                        if (late.Length > 0)
                        {
                            error = "WebGPU reported:\n" + string.Join("\n", late);
                        }
                    }
                    catch (TargetInvocationException ex) when (ex.InnerException?.Message.StartsWith(DynamicSkipPrefix, StringComparison.Ordinal) == true)
                    {
                        // A test that calls Assert.Skip stops there; it is a skip, not a failure.
                        skipReason = ex.InnerException.Message[DynamicSkipPrefix.Length..];
                    }
                    catch (TargetInvocationException ex)
                    {
                        error = ex.InnerException?.ToString() ?? ex.Message;
                    }
                    catch (Exception ex) when (ex.Message.StartsWith(DynamicSkipPrefix, StringComparison.Ordinal))
                    {
                        // An async test that skips throws the same marker from its awaited task.
                        skipReason = ex.Message[DynamicSkipPrefix.Length..];
                    }
                    catch (Exception ex)
                    {
                        error = ex.ToString();
                    }

                    if (skipReason is not null)
                    {
                        skipped++;
                        w.WriteString("status", "skipped");
                        w.WriteString("reason", skipReason);
                        w.WriteEndObject();
                        continue;
                    }

                    if (error is null)
                    {
                        passed++;
                    }
                    else
                    {
                        failed++;
                    }

                    w.WriteString("status", error is null ? "passed" : "failed");
                    w.WriteNumber("ms", sw.ElapsedMilliseconds - t0);
                    if (error is not null)
                    {
                        w.WriteString("error", error);
                    }

                    w.WriteEndObject();
                }
            }

            w.WriteEndArray();
            w.WriteNumber("passed", passed);
            w.WriteNumber("failed", failed);
            w.WriteNumber("skipped", skipped);
            w.WriteStartArray("notes");
            foreach (var n in Results.Notes)
            {
                w.WriteStringValue(n);
            }

            w.WriteEndArray();
            w.WriteStartObject("captures");
            foreach (var (name, c) in Golden.Captures)
            {
                w.WriteStartObject(name);
                w.WriteNumber("w", c.W);
                w.WriteNumber("h", c.H);
                w.WriteString("rgba", Convert.ToBase64String(c.Rgba));
                w.WriteEndObject();
            }

            w.WriteEndObject();
            w.WriteEndObject();
        }

        return Encoding.UTF8.GetString(buffer.ToArray());
    }
}
