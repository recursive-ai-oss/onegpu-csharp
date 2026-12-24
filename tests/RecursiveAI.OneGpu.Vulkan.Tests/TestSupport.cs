using System.Runtime.CompilerServices;

namespace RecursiveAI.OneGpu.Vulkan.Tests;

internal static class TestDevices
{
    /// <summary>Makes something that needs a device, and skips the test where there is none.</summary>
    public static T OrSkip<T>(Func<T> make)
    {
        try
        {
            return make();
        }
        catch (GpuUnsupportedException e) when (e.Capability is null && Environment.GetEnvironmentVariable("ONEGPU_REQUIRE_DEVICE") != "1")
        {
            // No graphics API or adapter here: the test cannot run, which is not a failure of the code under test. A machine that is
            // supposed to have a GPU sets ONEGPU_REQUIRE_DEVICE=1 so a missing one fails instead.
            Assert.Skip("no GPU device available: " + e.Message);
            throw;
        }
    }
}

/// <summary>Creates a device with the validation layer required, and fails the test if the layer reported anything.</summary>
internal sealed class GpuFixture : IDisposable
{
    public GpuDevice Device { get; }

    public GpuFixture(TimeSpan? lostTimeout = null)
    {
        Device = TestDevices.OrSkip(() => GpuBackends.CreateDevice(new GpuDeviceOptions { Validation = true, RequireValidation = true, LostTimeout = lostTimeout }));
    }

    public void Dispose()
    {
        if (!Device.IsLost)
        {
            Device.WaitIdle();
        }
        else if (Device is VulkanDevice lost)
        {
            // A lost device is destroyed without waiting. These tests lose a healthy device, so let its last submissions finish first and the
            // layer has nothing to say about destroying objects in use.
            lost.ReleaseHang();
        }

        var messages = Device.TakeValidationMessages();
        Device.Dispose();

        // Destroying the device is where the layer reports objects the test never disposed.
        messages = [.. messages, .. Device.TakeValidationMessages()];
        Assert.True(messages.Length == 0, "validation layer reported:\n" + string.Join("\n", messages));
    }
}

internal static class TestFiles
{
    static string SourceDir([CallerFilePath] string path = "") => Path.GetDirectoryName(path)!;

    public static string RepoRoot => Path.GetFullPath(Path.Combine(SourceDir(), "..", ".."));

    public static string GoldenPath(string name) => Path.Combine(RepoRoot, "testdata", "gpu", name + ".png");
}

/// <summary>Compares captured pixels with a committed reference image.</summary>
internal static class Golden
{
    /// <summary>Per-channel tolerance for pixels away from primitive edges.</summary>
    public const int Tolerance = 2;

    /// <summary>Share of pixels that may exceed the tolerance: rasterizers disagree on edge coverage.</summary>
    public const double EdgeBudget = 0.02;

    public static (int MaxDiff, double OutsideShare) Compare(string name, int w, int h, byte[] actual)
    {
        var captureDir = Environment.GetEnvironmentVariable("ONEGPU_CAPTURE_DIR");
        if (!string.IsNullOrEmpty(captureDir))
        {
            Directory.CreateDirectory(captureDir);
            Png.Write(Path.Combine(captureDir, name + ".png"), w, h, actual);
        }

        var path = TestFiles.GoldenPath(name);
        if (Environment.GetEnvironmentVariable("ONEGPU_UPDATE_GOLDENS") == "1")
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            Png.Write(path, w, h, actual);
        }

        var (gw, gh, expected) = Png.Read(path);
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

        var share = outside / (double)(w * h);
        if (Environment.GetEnvironmentVariable("ONEGPU_GOLDEN_REPORT") is { Length: > 0 } report)
        {
            File.AppendAllText(report, $"{name} maxDiff={max} outsideTolerance={share:P2}\n");
        }

        return (max, share);
    }

    public static void Assert_(string name, int w, int h, byte[] actual)
    {
        var (max, share) = Compare(name, w, h, actual);
        Assert.True(share <= EdgeBudget, $"{name}: {share:P2} of pixels differ by more than {Tolerance} (max diff {max})");
    }
}
