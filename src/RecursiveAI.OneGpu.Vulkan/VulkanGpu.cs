using System.Runtime.InteropServices;
using RecursiveAI.OneGpu.Vulkan.Interop;

namespace RecursiveAI.OneGpu.Vulkan;

/// <summary>Entry point of the Vulkan backend.</summary>
public static class VulkanGpu
{
    /// <summary>
    /// Whether <see cref="CreateDevice"/> with default options would find an adapter: a Vulkan 1.3 loader is present, a driver lets it
    /// make an instance, and the adapter that would be chosen (<c>ONEGPU_ADAPTER</c> included) meets the backend's requirements.
    /// Never throws, and may be called from any thread.
    /// </summary>
    /// <remarks>
    /// The first call makes a Vulkan instance, which takes as long as the drivers take to load, and keeps it for the life of the
    /// process; the first device made afterwards finds them loaded. A device made earlier answers for itself. The answer is kept
    /// for the loader, driver and adapter choice in the environment (<c>ONEGPU_VULKAN_LIBRARY</c>, <c>ONEGPU_ADAPTER</c>,
    /// <c>VK_ICD_FILENAMES</c>, <c>VK_DRIVER_FILES</c>, <c>VK_ADD_DRIVER_FILES</c>, <c>VK_LOADER_DRIVERS_SELECT</c> and
    /// <c>VK_LOADER_DRIVERS_DISABLE</c>), and asked again when one of them changes. Asking does not settle which drivers a later
    /// <see cref="CreateDevice"/> uses. A driver installed while the process runs may only be seen after a restart.
    /// </remarks>
    public static bool IsAvailable => Unavailable() is null;

    static readonly Dictionary<string, string?> Answers = new(StringComparer.Ordinal);

    static readonly string[] DriverVariables =
        ["VK_ICD_FILENAMES", "VK_DRIVER_FILES", "VK_ADD_DRIVER_FILES", "VK_LOADER_DRIVERS_SELECT", "VK_LOADER_DRIVERS_DISABLE"];

    /// <summary>Why <see cref="IsAvailable"/> is false, or null when it is true.</summary>
    // Called by published RecursiveAI.OneGpu.Backends packages, which may run with a newer version of this one: keep the signature.
    internal static string? Unavailable()
    {
        try
        {
            // Held while probing, so that the probe never runs beside the creation of a shared instance.
            lock (VulkanInstance.SharedLock)
            {
                // Once a device has been made, the next one comes from the same instance: its adapters are the answer.
                if (VulkanInstance.Shared(VulkanInstance.EnvFlag("ONEGPU_VALIDATION")) is { } shared)
                {
                    shared.Pick(null);
                    return null;
                }

                var key = string.Join('\n', [
                    Environment.GetEnvironmentVariable("ONEGPU_VULKAN_LIBRARY"),
                    Environment.GetEnvironmentVariable("ONEGPU_ADAPTER"),
                    .. DriverVariables.Select(VulkanLoader.NativeVariable)]);
                if (Answers.TryGetValue(key, out var known))
                {
                    return known;
                }

                try
                {
                    Probe();
                    return Answers[key] = null;
                }
                catch (GpuUnsupportedException e) when (!e.Data.Contains(VulkanInstance.Passing))
                {
                    return Answers[key] = e.Message;
                }
            }
        }
        catch (Exception e)
        {
            return e.Message;
        }
    }

    // An instance of the probe's own, without validation or the loader binding that devices use: handing either to a device would fix its
    // drivers to the ones named now, and a program may choose them between the two calls. It is never destroyed, nor its loader freed:
    // some drivers allow only a few dozen instances to be destroyed in a process, and the ones left loaded make the first device quick.
    static unsafe void Probe()
    {
        if (!VulkanLoader.TryLoadLoader(out var loader))
        {
            throw new GpuUnsupportedException(VulkanInstance.NoLoader);
        }

        VulkanInstance instance;
        try
        {
            var get = (delegate* unmanaged<nint, byte*, nint>)NativeLibrary.GetExport(loader, VulkanLoader.EntryPoint);
            instance = VulkanInstance.Create(new GpuDeviceOptions(), get, validation: false);
        }
        catch
        {
            NativeLibrary.Free(loader);
            throw;
        }

        instance.Pick(null);
    }

    /// <summary>Lists the adapters that can run the backend (Vulkan 1.3 with a graphics and compute queue). May be empty.</summary>
    /// <exception cref="GpuUnsupportedException">No Vulkan loader, a loader older than 1.3, or no driver that an instance can be made with.</exception>
    public static IReadOnlyList<GpuAdapterInfo> EnumerateAdapters()
    {
        var inst = VulkanInstance.Acquire(new GpuDeviceOptions());
        try
        {
            return inst.Adapters.Select(a => a.Info).ToArray();
        }
        finally
        {
            inst.Release();
        }
    }

    /// <summary>
    /// Creates a device on the best adapter, or the one chosen by <see cref="GpuDeviceOptions.Adapter"/> or the
    /// ONEGPU_ADAPTER environment variable.
    /// </summary>
    /// <exception cref="GpuUnsupportedException">No Vulkan loader, no suitable adapter, or the validation layer was required but is missing.</exception>
    public static GpuDevice CreateDevice(GpuDeviceOptions? options = null)
    {
        options ??= new GpuDeviceOptions();
        var inst = VulkanInstance.Acquire(options);
        try
        {
            return VulkanDevice.Create(options, inst, inst.Pick(options.Adapter));
        }
        catch
        {
            inst.Release();
            throw;
        }
    }
}
