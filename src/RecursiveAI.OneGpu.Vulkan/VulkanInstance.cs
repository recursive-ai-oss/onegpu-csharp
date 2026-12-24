using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using RecursiveAI.OneGpu.Vulkan.Interop;

namespace RecursiveAI.OneGpu.Vulkan;

/// <summary>A Vulkan instance with the adapters it exposes; shared by the devices created from it.</summary>
internal sealed unsafe class VulkanInstance
{
    internal sealed record AdapterEntry(VkPhysicalDevice Physical, GpuAdapterInfo Info, uint QueueFamily, bool HasSwapchain, HashSet<string> Extensions, string Uuid = "");

    const string ValidationLayer = "VK_LAYER_KHRONOS_validation";

    /// <summary>Key in <see cref="Exception.Data"/> of a failure that another attempt may not meet.</summary>
    internal const string Passing = "onegpu.passing";

    public VkInstance Handle;
    public readonly VkGlobalFns Global = new();
    public readonly VkInstanceFns Fns = new();
    // The messenger's callback sends each message to the device it concerns (see ValidationRouter).
    public bool HasMessenger;
    public VkDebugUtilsMessengerEXT Messenger;
    public bool SurfaceKhr, XlibKhr, WaylandKhr, Win32Khr, AndroidKhr;
    public readonly List<AdapterEntry> Adapters = [];
    int _refs = 1;
    bool _layerLoaded;

    // Some drivers (NVIDIA 595 is one) refuse new instances after a few dozen create/destroy pairs in one process, so a device does not get an
    // instance of its own: processes share one per validation setting, kept for the life of the process. Each device still gets its own
    // message sink.
    internal static readonly object SharedLock = new();
    static VulkanInstance? _sharedPlain;
    static VulkanInstance? _sharedValidated;

    private static int _optionalNoticeShown;

    public static bool EnvFlag(string name) => Environment.GetEnvironmentVariable(name) is "1" or "true";

    /// <summary>Returns the process-wide instance for these options, creating it on first use. The caller owns one reference and releases it.</summary>
    public static VulkanInstance Acquire(GpuDeviceOptions options)
    {
        var validated = options.Validation || EnvFlag("ONEGPU_VALIDATION");
        lock (SharedLock)
        {
            var existing = validated ? _sharedValidated : _sharedPlain;
            if (existing is null)
            {
                existing = Create(options);
                existing._refs++; // the cache's own reference, never released
                if (validated)
                {
                    _sharedValidated = existing;
                }
                else
                {
                    _sharedPlain = existing;
                }

                return existing;
            }

            if (validated && options.RequireValidation && !existing._layerLoaded && !EnvFlag("ONEGPU_VALIDATION_OPTIONAL"))
            {
                throw new GpuUnsupportedException("the Vulkan validation layer (VK_LAYER_KHRONOS_validation) is not installed; set VK_ADD_LAYER_PATH to its location");
            }

            existing.AddRef();
            return existing;
        }
    }

    /// <summary>The shared instance for one validation setting, when a device has been made from it. No reference is taken.</summary>
    internal static VulkanInstance? Shared(bool validated) => validated ? _sharedValidated : _sharedPlain;

    static VulkanInstance Create(GpuDeviceOptions options)
    {
        if (!VulkanLoader.TryLoadLoader(out var loader))
        {
            throw new GpuUnsupportedException(NoLoader);
        }

        NativeLibrary.Free(loader);
        return Create(options, &GetProcThunk, options.Validation || EnvFlag("ONEGPU_VALIDATION"));
    }

    internal const string NoLoader = "the Vulkan loader library was not found on this machine";

    /// <summary>Makes an instance that is nobody's shared one, through the given <c>vkGetInstanceProcAddr</c>.</summary>
    internal static VulkanInstance Create(GpuDeviceOptions options, delegate* unmanaged<nint, byte*, nint> get, bool validation)
    {
        var inst = new VulkanInstance();
        try
        {
            inst.Init(options, get, validation);
            return inst;
        }
        catch
        {
            inst.Release();
            throw;
        }
    }

    static string Name(ReadOnlySpan<byte> utf8)
    {
        var n = utf8.IndexOf((byte)0);
        return Encoding.UTF8.GetString(n < 0 ? utf8 : utf8[..n]);
    }

    [UnmanagedCallersOnly]
    static nint GetProcThunk(nint instance, byte* name) => VulkanLoader.GetInstanceProcAddr(instance, name);

    void Init(GpuDeviceOptions options, delegate* unmanaged<nint, byte*, nint> get, bool wantValidation)
    {
        Global.Load(0, get);
        if (Global.vkCreateInstance == null || Global.vkEnumerateInstanceExtensionProperties == null)
        {
            throw new GpuUnsupportedException("the Vulkan loader library has no vkCreateInstance");
        }

        uint apiVersion = 1u << 22;
        if (Global.vkEnumerateInstanceVersion != null)
        {
            uint v;
            Global.vkEnumerateInstanceVersion(&v);
            apiVersion = v;
        }

        if (apiVersion < (1u << 22 | 3u << 12))
        {
            throw new GpuUnsupportedException("the Vulkan loader is older than 1.3");
        }

        var available = new HashSet<string>();
        uint count = 0;
        Global.vkEnumerateInstanceExtensionProperties(null, &count, null);
        var extProps = new VkExtensionProperties[count];
        fixed (VkExtensionProperties* ep = extProps)
        {
            Global.vkEnumerateInstanceExtensionProperties(null, &count, ep);
        }

        foreach (var e in extProps)
        {
            available.Add(Name(e.extensionName));
        }

        var layerPresent = false;
        if (wantValidation)
        {
            uint lc = 0;
            Global.vkEnumerateInstanceLayerProperties(&lc, null);
            var layers = new VkLayerProperties[lc];
            fixed (VkLayerProperties* lp = layers)
            {
                Global.vkEnumerateInstanceLayerProperties(&lc, lp);
            }

            foreach (var l in layers)
            {
                layerPresent |= Name(l.layerName) == ValidationLayer;
            }

            if (layerPresent)
            {
                // The layer adds its own instance extensions (validation features among them).
                uint lec = 0;
                var lname = Encoding.UTF8.GetBytes(ValidationLayer + "\0");
                fixed (byte* ln = lname)
                {
                    Global.vkEnumerateInstanceExtensionProperties(ln, &lec, null);
                    var lext = new VkExtensionProperties[lec];
                    fixed (VkExtensionProperties* lp = lext)
                    {
                        Global.vkEnumerateInstanceExtensionProperties(ln, &lec, lp);
                    }

                    foreach (var e in lext)
                    {
                        available.Add(Name(e.extensionName));
                    }
                }
            }

            // A machine that cannot have the layer (a hosted Windows runner) sets ONEGPU_VALIDATION_OPTIONAL=1 and runs without it.
            if (!layerPresent && options.RequireValidation && EnvFlag("ONEGPU_VALIDATION_OPTIONAL"))
            {
                if (Interlocked.Exchange(ref _optionalNoticeShown, 1) == 0)
                {
                    Console.Error.WriteLine("vulkan: the validation layer is not installed; running without it (ONEGPU_VALIDATION_OPTIONAL=1)");
                }
            }
            else if (!layerPresent && options.RequireValidation)
            {
                throw new GpuUnsupportedException("the Vulkan validation layer (VK_LAYER_KHRONOS_validation) is not installed; set VK_ADD_LAYER_PATH to its location");
            }
        }

        var useValidation = wantValidation && layerPresent;
        _layerLoaded = useValidation;
        var exts = new List<string>();
        void Want(string name, bool required = false)
        {
            if (available.Contains(name))
            {
                exts.Add(name);
            }
            else if (required)
            {
                throw new GpuUnsupportedException($"instance extension {name} is missing");
            }
        }

        if (available.Contains("VK_KHR_surface"))
        {
            Want("VK_KHR_surface");
            SurfaceKhr = true;
            if (available.Contains("VK_KHR_xlib_surface"))
            {
                Want("VK_KHR_xlib_surface");
                XlibKhr = true;
            }

            if (available.Contains("VK_KHR_wayland_surface"))
            {
                Want("VK_KHR_wayland_surface");
                WaylandKhr = true;
            }

            if (available.Contains("VK_KHR_win32_surface"))
            {
                Want("VK_KHR_win32_surface");
                Win32Khr = true;
            }

            if (available.Contains("VK_KHR_android_surface"))
            {
                Want("VK_KHR_android_surface");
                AndroidKhr = true;
            }
        }

        var debugUtils = useValidation && available.Contains("VK_EXT_debug_utils");
        if (debugUtils)
        {
            exts.Add("VK_EXT_debug_utils");
        }

        var validationFeatures = useValidation && available.Contains("VK_EXT_validation_features");
        if (validationFeatures)
        {
            exts.Add("VK_EXT_validation_features");
        }

        using var arena = new Arena();
        var extPtrs = arena.Alloc<nint>(exts.Count);
        for (var i = 0; i < exts.Count; i++)
        {
            extPtrs[i] = (nint)arena.Utf8(exts[i]);
        }

        var layerName = arena.Utf8(ValidationLayer);
        var app = new VkApplicationInfo
        {
            pApplicationName = arena.Utf8(options.ApplicationName),
            applicationVersion = 1,
            pEngineName = arena.Utf8("onegpu"),
            engineVersion = 1,
            apiVersion = 1u << 22 | 3u << 12,
        };

        // Synchronization validation catches missing barriers that plain validation cannot see.
        var syncFeature = VkValidationFeatureEnableEXT.SynchronizationValidation;
        var vf = new VkValidationFeaturesEXT { enabledValidationFeatureCount = 1, pEnabledValidationFeatures = &syncFeature };
        var ici = new VkInstanceCreateInfo
        {
            pNext = validationFeatures ? &vf : null,
            pApplicationInfo = &app,
            enabledLayerCount = useValidation ? 1u : 0,
            ppEnabledLayerNames = useValidation ? &layerName : null,
            enabledExtensionCount = (uint)exts.Count,
            ppEnabledExtensionNames = (byte**)extPtrs,
        };
        VkInstance instance;
        var r = Global.vkCreateInstance(&ici, null, &instance);
        if (r == VkResult.ErrorIncompatibleDriver)
        {
            throw new GpuUnsupportedException($"no Vulkan driver was found (vkCreateInstance failed: {r})");
        }

        if (r < 0)
        {
            // Out of memory and the like may pass, so the availability check asks again next time.
            var error = new GpuUnsupportedException($"vkCreateInstance failed: {r}");
            error.Data[Passing] = true;
            throw error;
        }

        Handle = instance;
        Fns.Load(instance.Value, get);

        if (debugUtils)
        {
            var mci = new VkDebugUtilsMessengerCreateInfoEXT
            {
                messageSeverity = VkDebugUtilsMessageSeverityFlagBitsEXT.Warning | VkDebugUtilsMessageSeverityFlagBitsEXT.Error,
                messageType = VkDebugUtilsMessageTypeFlagBitsEXT.General | VkDebugUtilsMessageTypeFlagBitsEXT.Validation | VkDebugUtilsMessageTypeFlagBitsEXT.Performance,
                pfnUserCallback = (nint)(delegate* unmanaged<VkDebugUtilsMessageSeverityFlagBitsEXT, VkDebugUtilsMessageTypeFlagBitsEXT, VkDebugUtilsMessengerCallbackDataEXT*, void*, uint>)&DebugCallback,
            };
            VkDebugUtilsMessengerEXT m;
            if (Fns.vkCreateDebugUtilsMessengerEXT(Handle, &mci, null, &m) == VkResult.Success)
            {
                Messenger = m;
                HasMessenger = true;
            }
        }

        EnumerateAdapters();
    }

    [UnmanagedCallersOnly]
    static uint DebugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagBitsEXT types, VkDebugUtilsMessengerCallbackDataEXT* data, void* user)
    {
        if (data != null && data->pMessage != null)
        {
            var text = Marshal.PtrToStringUTF8((nint)data->pMessage) ?? "";
            ValidationRouter.Route(data, $"[{severity}] {text}");
        }

        return 0;
    }

    void EnumerateAdapters()
    {
        uint n = 0;
        Fns.vkEnumeratePhysicalDevices(Handle, &n, null);
        var devices = new VkPhysicalDevice[n];
        fixed (VkPhysicalDevice* p = devices)
        {
            Fns.vkEnumeratePhysicalDevices(Handle, &n, p);
        }

        foreach (var pd in devices)
        {
            VkPhysicalDeviceProperties props;
            Fns.vkGetPhysicalDeviceProperties(pd, &props);
            if (props.apiVersion < (1u << 22 | 3u << 12))
            {
                continue;
            }

            uint qn = 0;
            Fns.vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, null);
            var qprops = new VkQueueFamilyProperties[qn];
            fixed (VkQueueFamilyProperties* qp = qprops)
            {
                Fns.vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, qp);
            }

            var family = -1;
            var want = VkQueueFlagBits.Graphics | VkQueueFlagBits.Compute;
            for (var i = 0; i < qprops.Length; i++)
            {
                if ((qprops[i].queueFlags & want) == want)
                {
                    family = i;
                    break;
                }
            }

            if (family < 0 || !HasRequiredFeatures(pd))
            {
                continue;
            }

            uint en = 0;
            Fns.vkEnumerateDeviceExtensionProperties(pd, null, &en, null);
            var eprops = new VkExtensionProperties[en];
            var swapchain = false;
            var extensions = new HashSet<string>(StringComparer.Ordinal);
            fixed (VkExtensionProperties* ep = eprops)
            {
                Fns.vkEnumerateDeviceExtensionProperties(pd, null, &en, ep);
            }

            foreach (var e in eprops)
            {
                var extName = Name(e.extensionName);
                extensions.Add(extName);
                swapchain |= extName == "VK_KHR_swapchain";
            }

            var kind = props.deviceType switch
            {
                VkPhysicalDeviceType.DiscreteGpu => AdapterKind.Discrete,
                VkPhysicalDeviceType.IntegratedGpu => AdapterKind.Integrated,
                VkPhysicalDeviceType.VirtualGpu => AdapterKind.Virtual,
                VkPhysicalDeviceType.Cpu => AdapterKind.Software,
                _ => AdapterKind.Other,
            };
            var v = props.apiVersion;
            var info = new GpuAdapterInfo(Name(props.deviceName), kind, props.vendorID, props.deviceID, $"{v >> 22}.{(v >> 12) & 0x3ff}.{v & 0xfff}");
            var uuid = Convert.ToHexString(MemoryMarshal.CreateReadOnlySpan(ref props.pipelineCacheUUID.Element0, 16));
            Adapters.Add(new AdapterEntry(pd, info, (uint)family, swapchain, extensions, uuid));
        }

        // The loader lists devices in driver discovery order, which differs between runs and machines.
        // Sorting here makes every index, every list and every first match below the same each time.
        Adapters.Sort(Compare);
    }

    // Dynamic rendering and synchronization2 (Vulkan 1.3) and timeline semaphores (1.2), which the backend cannot do without.
    bool HasRequiredFeatures(VkPhysicalDevice pd)
    {
        var f13 = new VkPhysicalDeviceVulkan13Features();
        var f12 = new VkPhysicalDeviceVulkan12Features { pNext = &f13 };
        var f2 = new VkPhysicalDeviceFeatures2 { pNext = &f12 };
        Fns.vkGetPhysicalDeviceFeatures2(pd, &f2);
        return f13.dynamicRendering != 0 && f13.synchronization2 != 0 && f12.timelineSemaphore != 0;
    }

    static int KindRank(AdapterKind k) => k switch
    {
        AdapterKind.Discrete => 0,
        AdapterKind.Integrated => 1,
        AdapterKind.Virtual => 2,
        AdapterKind.Software => 3,
        _ => 4,
    };

    /// <summary>
    /// The total order adapters are kept in: kind (discrete, integrated, virtual, software, other), then vendor id,
    /// device id, name, API version (newest first) and the driver's pipeline-cache UUID, so two identical cards
    /// still order the same way.
    /// </summary>
    internal static int Compare(AdapterEntry a, AdapterEntry b)
    {
        var c = KindRank(a.Info.Kind).CompareTo(KindRank(b.Info.Kind));
        if (c == 0)
        {
            c = a.Info.VendorId.CompareTo(b.Info.VendorId);
        }

        if (c == 0)
        {
            c = a.Info.DeviceId.CompareTo(b.Info.DeviceId);
        }

        if (c == 0)
        {
            c = string.CompareOrdinal(a.Info.Name, b.Info.Name);
        }

        if (c == 0)
        {
            c = string.CompareOrdinal(b.Info.ApiVersion, a.Info.ApiVersion);
        }

        return c != 0 ? c : string.CompareOrdinal(a.Uuid, b.Uuid);
    }

    /// <summary>Chooses an adapter: by name or kind text when given (first match in the sorted order), otherwise the first in the sorted order.</summary>
    public int Pick(string? spec)
    {
        spec = Environment.GetEnvironmentVariable("ONEGPU_ADAPTER") is { Length: > 0 } env ? env : spec;
        return PickFrom(Adapters, spec);
    }

    /// <summary>The pick over a list already in <see cref="Compare"/> order.</summary>
    internal static int PickFrom(IReadOnlyList<AdapterEntry> adapters, string? spec)
    {
        if (adapters.Count == 0)
        {
            throw new GpuUnsupportedException("no Vulkan 1.3 adapter with graphics and compute queues, dynamic rendering, synchronization2 and timeline semaphores was found");
        }

        if (!string.IsNullOrEmpty(spec))
        {
            for (var i = 0; i < adapters.Count; i++)
            {
                var a = adapters[i].Info;
                if (a.Name.Contains(spec, StringComparison.OrdinalIgnoreCase) || string.Equals(a.Kind.ToString(), spec, StringComparison.OrdinalIgnoreCase))
                {
                    return i;
                }
            }

            throw new GpuUnsupportedException($"no adapter matches '{spec}'");
        }

        return 0;
    }

    public void AddRef() => Interlocked.Increment(ref _refs);

    public void Release()
    {
        if (Interlocked.Decrement(ref _refs) > 0)
        {
            return;
        }

        if (Handle.Value != 0)
        {
            if (Messenger.Value != 0)
            {
                Fns.vkDestroyDebugUtilsMessengerEXT(Handle, Messenger, null);
            }

            Fns.vkDestroyInstance(Handle, null);
            Handle = default;
        }

    }
}
