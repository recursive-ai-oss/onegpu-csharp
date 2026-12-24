using RecursiveAI.OneGpu.Metal;
using RecursiveAI.OneGpu.Vulkan;
using WebGpuApi = RecursiveAI.OneGpu.WebGpu.WebGpu;

namespace RecursiveAI.OneGpu;

/// <summary>
/// Chooses and creates a graphics device. A browser uses WebGPU. Elsewhere the platform's own backend is chosen, Metal on macOS and
/// iOS and Vulkan otherwise; on a Mac where Metal is not available and Vulkan is, Vulkan is chosen. The <c>ONEGPU_BACKEND</c>
/// environment variable (<c>vulkan</c> or <c>metal</c>) names a backend that is then used whether it works or not, for example to run
/// the Vulkan backend through a loader on a Mac.
/// </summary>
/// <example>
/// <code>
/// if (!GpuBackends.IsAvailable)
/// {
///     Console.WriteLine(GpuBackends.UnavailableReason);   // for example no Vulkan driver
///     return;
/// }
///
/// using var device = GpuBackends.CreateDevice(new GpuDeviceOptions { ApplicationName = "my tool" });
/// Console.WriteLine($"{device.Backend} on {device.Adapter.Name}");
/// </code>
/// </example>
public static class GpuBackends
{
    /// <summary>
    /// The backend this process uses: the one <c>ONEGPU_BACKEND</c> names, otherwise the platform's own, or on a Mac Vulkan when only
    /// Vulkan is available. The other members of this class all act on it.
    /// </summary>
    public static GpuBackend Selected => Choose(
        Environment.GetEnvironmentVariable("ONEGPU_BACKEND"),
        OperatingSystem.IsBrowser(),
        OperatingSystem.IsMacOS() || OperatingSystem.IsIOS(),
        () => MetalGpu.IsAvailable,
        () => VulkanGpu.IsAvailable);

    // Availability is passed in as questions, asked only when the answer matters, so the rule can be tested on any machine.
    internal static GpuBackend Choose(string? setting, bool browser, bool apple, Func<bool> metal, Func<bool> vulkan)
    {
        if (browser)
        {
            return GpuBackend.WebGpu;
        }

        if (string.Equals(setting, "metal", StringComparison.OrdinalIgnoreCase))
        {
            return GpuBackend.Metal;
        }

        if (string.Equals(setting, "vulkan", StringComparison.OrdinalIgnoreCase))
        {
            return GpuBackend.Vulkan;
        }

        // Nothing but Apple's platforms has Metal. There, when neither works, stay with Metal so that its error is the one reported.
        // Vulkan is asked first: most Macs have no loader, and then Metal is not touched before a device is wanted.
        return apple && (!vulkan() || metal()) ? GpuBackend.Metal : GpuBackend.Vulkan;
    }

    /// <summary>
    /// Whether <see cref="CreateDevice"/> with default options would find an adapter on the selected backend. In a browser it says
    /// only that <c>navigator.gpu</c> exists: whether there is an adapter is known once <see cref="CreateDeviceAsync"/> has run.
    /// Never throws, and may be called from any thread. See <see cref="VulkanGpu.IsAvailable"/> for what the first call costs.
    /// </summary>
    public static bool IsAvailable => Selected switch
    {
        GpuBackend.WebGpu => OperatingSystem.IsBrowser() && WebGpuApi.IsAvailable,
        GpuBackend.Metal => MetalGpu.IsAvailable,
        _ => VulkanGpu.IsAvailable,
    };

    /// <summary>Why the selected backend is unavailable, for an error message. Empty when <see cref="IsAvailable"/> is true.</summary>
    public static string UnavailableReason => Selected switch
    {
        GpuBackend.WebGpu => OperatingSystem.IsBrowser() && WebGpuApi.IsAvailable ? "" : "This browser has no WebGPU (navigator.gpu is missing).",
        GpuBackend.Metal => Sentence(MetalGpu.Unavailable()),
        _ => Sentence(VulkanGpu.Unavailable()),
    };

    static string Sentence(string? reason) =>
        reason is null or "" ? "" : char.ToUpperInvariant(reason[0]) + reason[1..] + (reason.EndsWith('.') ? "" : ".");

    /// <summary>Lists the adapters of the selected backend.</summary>
    public static IReadOnlyList<GpuAdapterInfo> EnumerateAdapters() =>
        Selected == GpuBackend.WebGpu ? [] : Selected == GpuBackend.Metal ? MetalGpu.EnumerateAdapters() : VulkanGpu.EnumerateAdapters();

    /// <summary>Creates a device on the selected backend.</summary>
    /// <param name="options">Device options; <see cref="GpuDeviceOptions.Adapter"/> and <c>ONEGPU_ADAPTER</c> choose the adapter.</param>
    /// <exception cref="GpuUnsupportedException">The backend is not available on this machine, or it is WebGPU, which can only be created asynchronously: use <see cref="CreateDeviceAsync"/>.</exception>
    public static GpuDevice CreateDevice(GpuDeviceOptions? options = null)
    {
        // Choosing a backend can touch Metal, and Metal reads its validation setting only before that.
        MetalGpu.PrepareValidation(options);
        return Selected switch
        {
            GpuBackend.WebGpu => throw new GpuUnsupportedException("A browser creates its WebGPU device asynchronously: use GpuBackends.CreateDeviceAsync."),
            GpuBackend.Metal => MetalGpu.CreateDevice(options),
            _ => VulkanGpu.CreateDevice(options),
        };
    }

    /// <summary>Creates a device on the selected backend. Works on every backend and is the only way to get one in a browser.</summary>
    /// <param name="options">Device options.</param>
    /// <exception cref="GpuUnsupportedException">The backend is not available on this machine.</exception>
    public static async Task<GpuDevice> CreateDeviceAsync(GpuDeviceOptions? options = null) =>
        OperatingSystem.IsBrowser() ? await WebGpuApi.CreateDeviceAsync(options).ConfigureAwait(false) : CreateDevice(options);
}
