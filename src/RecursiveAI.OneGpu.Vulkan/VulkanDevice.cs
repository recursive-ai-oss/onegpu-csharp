using System.Diagnostics;
using System.Runtime.InteropServices;
using RecursiveAI.OneGpu.Vulkan.Interop;

namespace RecursiveAI.OneGpu.Vulkan;

/// <summary>An object destroyed only after the GPU has finished with the submissions that might use it.</summary>
internal interface IRetirable
{
    void DestroyNow();
}

/// <summary>Collects validation-layer messages reported through the debug messenger.</summary>
internal sealed class ValidationSink
{
    readonly List<string> _messages = [];

    public void Add(string text)
    {
        lock (_messages)
        {
            _messages.Add(text);
        }
    }

    public string[] Take()
    {
        lock (_messages)
        {
            var r = _messages.ToArray();
            _messages.Clear();
            return r;
        }
    }
}

/// <summary>Vulkan 1.3 device: owns the instance, queue, memory, deferred destruction and submission.</summary>
internal sealed unsafe partial class VulkanDevice : GpuDevice
{
    public const uint QueueFamilyIgnored = ~0u;
    public const ulong WholeSize = ~0UL;

    TimeSpan _lostTimeout = DefaultLostTimeout;
    VkGlobalFns _global = null!;
    VkInstanceFns _instanceFns = null!;
    readonly VkDeviceFns _deviceFns = new();
    readonly GpuAdapterInfo _adapter;
    readonly ValidationSink? _sink;
    VkInstance _instance;
    VkPhysicalDevice _physical;
    VkDevice _device;
    VkQueue _queue;
    VkSemaphore _timeline;
    MemoryAllocator _memory = null!;
    uint _minUniformAlignment = 1;
    bool _anisotropy;
    float _maxAnisotropy;
    internal bool HasSwapchainExtension;

    /// <summary>True when VK_KHR_incremental_present is enabled, so a present can carry damage rectangles.</summary>
    internal bool IncrementalPresent;
    internal uint QueueFamily;
    internal bool SurfaceKhr, XlibKhr, WaylandKhr, Win32Khr, AndroidKhr;

    ulong _serial;
    readonly List<(ulong Serial, IRetirable Item)> _retired = new(64);
    readonly List<(ulong Serial, VulkanEncoder Encoder)> _inflight = new(2 * EncoderPoolSize);
    readonly Stack<VulkanEncoder> _freeEncoders = new(EncoderPoolSize);

    // Every encoder ever made, so one that was begun and never submitted still has its command pool destroyed with the device.
    readonly List<VulkanEncoder> _allEncoders = new(EncoderPoolSize);
    readonly List<(ulong Serial, Staging Item)> _stagingBusy = new(64);
    readonly List<Staging> _stagingPending = new(64);
    readonly Stack<Staging>[] _stagingFree = new Stack<Staging>[2 * 48];
    ulong _submitCount;
    readonly List<VulkanSwapchain> _acquired = [];

    // Swapchains whose acquired image has had a submission but is not presented yet. A later submission that touches the image again (a
    // readback or a copy before the frame is drawn) waits for the render-done semaphore the earlier one signalled and signals it again, so
    // the present waits for the last of them.
    readonly List<VulkanSwapchain> _chained = [];
    readonly List<VulkanSwapchain> _swapchains = [];
    VulkanEncoder? _upload;
    nint _submitScratch;
    int _submitScratchBytes;

    internal VkDeviceFns Fns => _deviceFns;
    internal VkInstanceFns InstanceFns => _instanceFns;
    internal VkGlobalFns GlobalFns => _global;
    internal VkDevice Handle => _device;
    internal VkInstance Instance => _instance;
    internal VkPhysicalDevice Physical => _physical;
    internal VkQueue Queue => _queue;
    internal MemoryAllocator Memory => _memory;

    public override GpuMemoryStats MemoryStats => new(_memory.ReservedBytes, _memory.UsedBytes, _memory.Allocations, _stagingBytes);
    internal ulong CompletedSerial { get; private set; }

    public override GpuAdapterInfo Adapter => _adapter;

    VulkanDevice(GpuAdapterInfo adapter, ValidationSink? sink)
    {
        _adapter = adapter;
        _sink = sink;
    }

    internal static VulkanDevice Create(GpuDeviceOptions options, VulkanInstance inst, int adapterIndex)
    {
        var info = inst.Adapters[adapterIndex];
        var lostTimeout = ResolveLostTimeout(options.LostTimeout, info.Info.Kind);
        var dev = new VulkanDevice(info.Info, inst.HasMessenger ? new ValidationSink() : null)
        {
            _robustRequested = options.RobustAccess,
            _lostTimeout = lostTimeout,
            _instance = inst.Handle,
            _physical = info.Physical,
        };
        dev.AdoptInstance(inst);
        try
        {
            dev.CreateLogicalDevice(info);
            dev.PrewarmEncoders();
        }
        catch
        {
            dev.Dispose();
            throw;
        }

        return dev;
    }

    VulkanInstance? _owner;

    // Decides which SPIR-V modules may reach vkCreateShaderModule (set once the logical device and its capabilities are known).
    ShaderAdmission _admission = null!;

    // A frame records into an upload encoder and a main one, and MaxFramesInFlight frames may still be running, so a steady program needs
    // at most 2 * MaxFramesInFlight + 2 encoders. Creating them now keeps the pool from growing (and allocating) on whichever frame the
    // GPU first falls that far behind, which on a fast GPU is a random frame well into a run.
    const int EncoderPoolSize = (2 * MaxFramesInFlight) + 4;

    void PrewarmEncoders()
    {
        for (var i = 0; i < EncoderPoolSize; i++)
        {
            _freeEncoders.Push(NewEncoder());
        }
    }

    void AdoptInstance(VulkanInstance inst)
    {
        _owner = inst;
        if (_sink is not null)
        {
            ValidationRouter.Register(_sink);
        }

        _global = inst.Global;
        _instanceFns = inst.Fns;
        SurfaceKhr = inst.SurfaceKhr;
        XlibKhr = inst.XlibKhr;
        WaylandKhr = inst.WaylandKhr;
        Win32Khr = inst.Win32Khr;
        AndroidKhr = inst.AndroidKhr;
    }

    void CreateLogicalDevice(VulkanInstance.AdapterEntry info)
    {
        using var arena = new Arena();

        // Adapter enumeration has checked the features the backend relies on.
        // The chain also asks about the compute extensions the adapter lists, so one query covers what shaders may use.
        var hasCoopMatrix = info.Extensions.Contains("VK_KHR_cooperative_matrix");
        var hasBFloat16 = info.Extensions.Contains("VK_KHR_shader_bfloat16");
        var fcm = new VkPhysicalDeviceCooperativeMatrixFeaturesKHR();
        var fbf = new VkPhysicalDeviceShaderBfloat16FeaturesKHR();
        void* extTail = null;
        if (hasBFloat16)
        {
            fbf.pNext = extTail;
            extTail = &fbf;
        }

        if (hasCoopMatrix)
        {
            fcm.pNext = extTail;
            extTail = &fcm;
        }

        var robust2 = !_robustRequested ? null
            : info.Extensions.Contains("VK_EXT_robustness2") ? "VK_EXT_robustness2"
            : info.Extensions.Contains("VK_KHR_robustness2") ? "VK_KHR_robustness2" : null;
        var fr2 = new VkPhysicalDeviceRobustness2FeaturesKHR();
        if (robust2 is not null)
        {
            fr2.pNext = extTail;
            extTail = &fr2;
        }

        var f13 = new VkPhysicalDeviceVulkan13Features { pNext = extTail };
        var f12 = new VkPhysicalDeviceVulkan12Features { pNext = &f13 };
        var f11 = new VkPhysicalDeviceVulkan11Features { pNext = &f12 };
        var f2 = new VkPhysicalDeviceFeatures2 { pNext = &f11 };
        _instanceFns.vkGetPhysicalDeviceFeatures2(_physical, &f2);
        _anisotropy = f2.features.samplerAnisotropy != 0;
        QueueFamily = info.QueueFamily;

        // Optional features are switched on when the adapter has them and reported through Capabilities, so code asks first.
        var have = f2.features;
        var useCoopMatrix = hasCoopMatrix && fcm.cooperativeMatrix != 0;
        var useBFloat16 = hasBFloat16 && fbf.shaderBFloat16Type != 0;
        var ecm = new VkPhysicalDeviceCooperativeMatrixFeaturesKHR { cooperativeMatrix = 1 };
        var ebf = new VkPhysicalDeviceShaderBfloat16FeaturesKHR { shaderBFloat16Type = 1, shaderBFloat16CooperativeMatrix = fbf.shaderBFloat16CooperativeMatrix };
        void* eTail = null;
        if (useBFloat16)
        {
            ebf.pNext = eTail;
            eTail = &ebf;
        }

        if (useCoopMatrix)
        {
            ecm.pNext = eTail;
            eTail = &ecm;
        }

        // Bounds checks on every shader access, for callers that run shaders they did not write. The robustness2 guarantees build on
        // the core feature, so they are asked for only with it.
        var robust = _robustRequested && have.robustBufferAccess != 0;
        var er2 = new VkPhysicalDeviceRobustness2FeaturesKHR { robustBufferAccess2 = fr2.robustBufferAccess2, robustImageAccess2 = fr2.robustImageAccess2 };
        if (robust && robust2 is not null)
        {
            er2.pNext = eTail;
            eTail = &er2;
        }

        var e13 = new VkPhysicalDeviceVulkan13Features
        {
            pNext = eTail,
            dynamicRendering = 1,
            robustImageAccess = robust ? f13.robustImageAccess : 0,
            synchronization2 = 1,
            subgroupSizeControl = f13.subgroupSizeControl,
            computeFullSubgroups = f13.computeFullSubgroups,
            shaderIntegerDotProduct = f13.shaderIntegerDotProduct,
        };
        var e12 = new VkPhysicalDeviceVulkan12Features
        {
            pNext = &e13,
            shaderFloat16 = f12.shaderFloat16,
            shaderInt8 = f12.shaderInt8,
            shaderBufferInt64Atomics = f12.shaderBufferInt64Atomics,
            shaderSharedInt64Atomics = f12.shaderSharedInt64Atomics,
            storageBuffer8BitAccess = f12.storageBuffer8BitAccess,
            uniformAndStorageBuffer8BitAccess = f12.uniformAndStorageBuffer8BitAccess,
            timelineSemaphore = 1,
            // Cooperative-matrix shaders must declare the Vulkan memory model.
            vulkanMemoryModel = f12.vulkanMemoryModel,
            vulkanMemoryModelDeviceScope = f12.vulkanMemoryModelDeviceScope,
            hostQueryReset = f12.hostQueryReset,
            shaderSampledImageArrayNonUniformIndexing = f12.shaderSampledImageArrayNonUniformIndexing,
            shaderStorageBufferArrayNonUniformIndexing = f12.shaderStorageBufferArrayNonUniformIndexing,
            shaderStorageImageArrayNonUniformIndexing = f12.shaderStorageImageArrayNonUniformIndexing,
            shaderUniformBufferArrayNonUniformIndexing = f12.shaderUniformBufferArrayNonUniformIndexing,
        };
        var e11 = new VkPhysicalDeviceVulkan11Features
        {
            pNext = &e12,
            storageBuffer16BitAccess = f11.storageBuffer16BitAccess,
            uniformAndStorageBuffer16BitAccess = f11.uniformAndStorageBuffer16BitAccess,
            storagePushConstant16 = f11.storagePushConstant16,
        };
        var e2 = new VkPhysicalDeviceFeatures2 { pNext = &e11 };
        e2.features.robustBufferAccess = robust ? 1u : 0u;
        e2.features.shaderInt16 = have.shaderInt16;
        e2.features.shaderInt64 = have.shaderInt64;
        e2.features.shaderFloat64 = have.shaderFloat64;
        e2.features.samplerAnisotropy = have.samplerAnisotropy;
        e2.features.independentBlend = have.independentBlend;
        e2.features.imageCubeArray = have.imageCubeArray;
        e2.features.multiDrawIndirect = have.multiDrawIndirect;
        e2.features.drawIndirectFirstInstance = have.drawIndirectFirstInstance;
        e2.features.depthClamp = have.depthClamp;
        e2.features.depthBiasClamp = have.depthBiasClamp;
        e2.features.fragmentStoresAndAtomics = have.fragmentStoresAndAtomics;
        e2.features.vertexPipelineStoresAndAtomics = have.vertexPipelineStoresAndAtomics;
        e2.features.shaderStorageImageReadWithoutFormat = have.shaderStorageImageReadWithoutFormat;
        e2.features.shaderStorageImageWriteWithoutFormat = have.shaderStorageImageWriteWithoutFormat;
        e2.features.shaderStorageImageExtendedFormats = have.shaderStorageImageExtendedFormats;
        e2.features.shaderUniformBufferArrayDynamicIndexing = have.shaderUniformBufferArrayDynamicIndexing;
        e2.features.shaderSampledImageArrayDynamicIndexing = have.shaderSampledImageArrayDynamicIndexing;
        e2.features.shaderStorageBufferArrayDynamicIndexing = have.shaderStorageBufferArrayDynamicIndexing;
        e2.features.shaderStorageImageArrayDynamicIndexing = have.shaderStorageImageArrayDynamicIndexing;
        _multiDraw = have.multiDrawIndirect != 0;
        _cubeArrays = have.imageCubeArray != 0;
        var nonUniform = f12.shaderSampledImageArrayNonUniformIndexing != 0 && f12.shaderStorageBufferArrayNonUniformIndexing != 0
            && have.shaderSampledImageArrayDynamicIndexing != 0 && have.shaderStorageBufferArrayDynamicIndexing != 0;

        float priority = 1f;
        var qci = new VkDeviceQueueCreateInfo { queueFamilyIndex = QueueFamily, queueCount = 1, pQueuePriorities = &priority };

        var exts = new List<string>();
        HasSwapchainExtension = info.HasSwapchain;
        if (HasSwapchainExtension)
        {
            exts.Add("VK_KHR_swapchain");
            if (info.Extensions.Contains("VK_KHR_incremental_present"))
            {
                exts.Add("VK_KHR_incremental_present");
                IncrementalPresent = true;
            }
        }

        if (robust && robust2 is not null)
        {
            exts.Add(robust2);
        }

        if (useCoopMatrix)
        {
            exts.Add("VK_KHR_cooperative_matrix");
        }

        if (useBFloat16)
        {
            exts.Add("VK_KHR_shader_bfloat16");
        }

        var extPtrs = arena.Alloc<nint>(exts.Count);
        for (var i = 0; i < exts.Count; i++)
        {
            extPtrs[i] = (nint)arena.Utf8(exts[i]);
        }

        var dci = new VkDeviceCreateInfo
        {
            pNext = &e2,
            queueCreateInfoCount = 1,
            pQueueCreateInfos = &qci,
            enabledExtensionCount = (uint)exts.Count,
            ppEnabledExtensionNames = (byte**)extPtrs,
        };
        VkDevice dev;
        using (EnterRouting())
        {
            Check(_instanceFns.vkCreateDevice(_physical, &dci, null, &dev), "vkCreateDevice");
        }

        Own(VkObjectType.Device, (ulong)dev.Value);
        _device = dev;

        var getDeviceProc = (delegate* unmanaged<nint, byte*, nint>)VulkanLoader.GetInstanceProcAddr(_instance.Value, "vkGetDeviceProcAddr\0"u8.GetPointer());
        _deviceFns.Load(_device.Value, getDeviceProc);

        VkQueue q;
        _deviceFns.vkGetDeviceQueue(_device, QueueFamily, 0, &q);
        Own(VkObjectType.Queue, (ulong)q.Value);
        _queue = q;

        var tci = new VkSemaphoreTypeCreateInfo { semaphoreType = VkSemaphoreType.Timeline, initialValue = 0 };
        var sci = new VkSemaphoreCreateInfo { pNext = &tci };
        VkSemaphore sem;
        Check(_deviceFns.vkCreateSemaphore(_device, &sci, null, &sem), "vkCreateSemaphore");
        Own(VkObjectType.Semaphore, (ulong)sem.Value);
        _timeline = sem;

        VkPhysicalDeviceProperties props;
        _instanceFns.vkGetPhysicalDeviceProperties(_physical, &props);
        _maxAnisotropy = props.limits.maxSamplerAnisotropy;
        _timestampPeriod = props.limits.timestampPeriod;
        var qCount = 0u;
        _instanceFns.vkGetPhysicalDeviceQueueFamilyProperties(_physical, &qCount, null);
        var qProps = new VkQueueFamilyProperties[qCount];
        fixed (VkQueueFamilyProperties* qp = qProps)
        {
            _instanceFns.vkGetPhysicalDeviceQueueFamilyProperties(_physical, &qCount, qp);
        }

        // Queries are reset from the host so that creating or reading a set never submits work (a submission in the middle of a frame
        // would consume the swapchain image acquired for it).
        var timestamps = f12.hostQueryReset != 0 && props.limits.timestampComputeAndGraphics != 0 && QueueFamily < qCount && qProps[QueueFamily].timestampValidBits >= 36
            && props.limits.timestampPeriod > 0;
        _timestampMask = timestamps && qProps[QueueFamily].timestampValidBits < 64 ? (1UL << (int)qProps[QueueFamily].timestampValidBits) - 1 : ulong.MaxValue;
        var counts = props.limits.framebufferColorSampleCounts & props.limits.framebufferDepthSampleCounts;
        _colorTargetCounts = props.limits.framebufferColorSampleCounts;
        _depthTargetCounts = props.limits.framebufferDepthSampleCounts;
        _sampledColorCounts = props.limits.sampledImageColorSampleCounts;
        _sampledDepthCounts = props.limits.sampledImageDepthSampleCounts;
        _storageCounts = props.limits.storageImageSampleCounts;
        var maxSamples = (counts & VkSampleCountFlagBits._8) != 0 ? 8u : (counts & VkSampleCountFlagBits._4) != 0 ? 4u : (counts & VkSampleCountFlagBits._2) != 0 ? 2u : 1u;
        _caps = new GpuCapabilities(
            timestamps,
            _multiDraw,
            have.drawIndirectFirstInstance != 0,
            have.depthClamp != 0,
            have.depthBiasClamp != 0,
            nonUniform,
            maxSamples,
            Math.Min(props.limits.maxImageDimension2D, props.limits.maxImageDimensionCube),
            props.limits.maxImageDimension3D,
            props.limits.maxImageArrayLayers,
            Math.Min(512u, Math.Min(props.limits.maxPerStageDescriptorSampledImages, props.limits.maxPerStageDescriptorStorageBuffers)));
        // Devices that implement Vulkan on top of another API may lack fans, view swizzles and constant-alpha blending.
        var complete = !info.Extensions.Contains("VK_KHR_portability_subset");
        _caps = _caps with
        {
            RobustBufferAccess = robust,
            Stencil = true,
            BlendConstantAlpha = complete,
            TextureSwizzle = complete,
            TriangleFans = complete,
            ZeroInitialization = true,
            TextureRegionCopies = true,
            OcclusionQueries = f12.hostQueryReset != 0,
        };
        _caps = _caps with { Compute = QueryCompute(info, props.limits, f2.features, f11, f12, f13, nonUniform, useCoopMatrix, useBFloat16, useBFloat16 && fbf.shaderBFloat16CooperativeMatrix != 0) };
        _admission = new ShaderAdmission(_adapter.Name, new ShaderAdmission.Facts
        {
            Float16 = e12.shaderFloat16 != 0,
            Int8 = e12.shaderInt8 != 0,
            Int16 = e2.features.shaderInt16 != 0,
            Int64 = e2.features.shaderInt64 != 0,
            Int64Atomics = e12.shaderBufferInt64Atomics != 0 || e12.shaderSharedInt64Atomics != 0,
            Float64 = e2.features.shaderFloat64 != 0,
            StorageBuffer16 = e11.storageBuffer16BitAccess != 0,
            UniformAndStorageBuffer16 = e11.uniformAndStorageBuffer16BitAccess != 0,
            StoragePushConstant16 = e11.storagePushConstant16 != 0,
            StorageBuffer8 = e12.storageBuffer8BitAccess != 0,
            UniformAndStorageBuffer8 = e12.uniformAndStorageBuffer8BitAccess != 0,
            VulkanMemoryModel = e12.vulkanMemoryModel != 0,
            VulkanMemoryModelDeviceScope = e12.vulkanMemoryModelDeviceScope != 0,
            CooperativeMatrix = useCoopMatrix,
            BFloat16 = useBFloat16,
            BFloat16CooperativeMatrix = ebf.shaderBFloat16CooperativeMatrix != 0,
            IntegerDotProduct = e13.shaderIntegerDotProduct != 0,
            UniformBufferArrayDynamicIndexing = e2.features.shaderUniformBufferArrayDynamicIndexing != 0,
            SampledImageArrayDynamicIndexing = e2.features.shaderSampledImageArrayDynamicIndexing != 0,
            StorageBufferArrayDynamicIndexing = e2.features.shaderStorageBufferArrayDynamicIndexing != 0,
            StorageImageArrayDynamicIndexing = e2.features.shaderStorageImageArrayDynamicIndexing != 0,
            UniformBufferArrayNonUniformIndexing = e12.shaderUniformBufferArrayNonUniformIndexing != 0,
            SampledImageArrayNonUniformIndexing = e12.shaderSampledImageArrayNonUniformIndexing != 0,
            StorageBufferArrayNonUniformIndexing = e12.shaderStorageBufferArrayNonUniformIndexing != 0,
            StorageImageArrayNonUniformIndexing = e12.shaderStorageImageArrayNonUniformIndexing != 0,
            ImageCubeArray = e2.features.imageCubeArray != 0,
            SubgroupOperations = _caps.Compute.SubgroupOperations,
            CooperativeMatrices = _caps.Compute.CooperativeMatrices,
        });
        _maxPushConstants = Math.Min(props.limits.maxPushConstantsSize, MaxPushConstantBytes);
        VkPhysicalDeviceMemoryProperties mem;
        _instanceFns.vkGetPhysicalDeviceMemoryProperties(_physical, &mem);
        _minUniformAlignment = (uint)Math.Min(props.limits.minUniformBufferOffsetAlignment, 256UL);
        _memory = new MemoryAllocator(this, mem, props.limits.bufferImageGranularity, _caps.Compute.MaxBufferBytes);
        _caps = _caps with { Compute = _caps.Compute with { MaxBufferBytes = _memory.LargestAllocation } };
    }

    internal void Check(VkResult r, string call)
    {
        r = Inject(r, call);
        if (r >= 0)
        {
            return;
        }

        throw r switch
        {
            VkResult.ErrorOutOfDeviceMemory or VkResult.ErrorOutOfHostMemory => new GpuOutOfMemoryException($"{call} ran out of memory"),

            // Vulkan 1.3, "Lost Device": any command may report it; the device stays lost and every later call fails the same way.
            VkResult.ErrorDeviceLost => MarkLost(new GpuDeviceLostException($"{call}: the driver reported the device lost on {_adapter.Name}", call, GpuDeviceLostReason.Reported)),

            // Vulkan 1.3, Window System Integration: any call that touches the surface (capabilities, formats, acquire, present) may report that
            // the window is gone.
            VkResult.ErrorSurfaceLost => new GpuSurfaceLostException(),
            _ => new GpuException($"{call} failed on {_adapter.Name}: {r}"),
        };
    }

    /// <summary>Test hook: the next call with this name reports <c>VK_ERROR_DEVICE_LOST</c> instead of its real result.</summary>
    internal volatile string? InjectLostAt;

    // Test hook: the next submission also waits on a timeline semaphore nobody signals, which holds the queue (and so the main timeline)
    // until ReleaseHang signals it. This is a hang that Vulkan allows, with no driver fault involved.
    VkSemaphore _hangSemaphore;
    bool _hangNext;
    bool _hangReleased;

    internal void HangNextSubmission()
    {
        if (_hangSemaphore.Value == 0)
        {
            var tci = new VkSemaphoreTypeCreateInfo { semaphoreType = VkSemaphoreType.Timeline, initialValue = 0 };
            var sci = new VkSemaphoreCreateInfo { pNext = &tci };
            VkSemaphore sem;
            Check(_deviceFns.vkCreateSemaphore(_device, &sci, null, &sem), "vkCreateSemaphore");
            Own(VkObjectType.Semaphore, (ulong)sem.Value);
            _hangSemaphore = sem;
        }

        _hangNext = true;
    }

    /// <summary>Test hook: lets the held submission run, then waits (bypassing the lost state) until the GPU has finished it.</summary>
    internal void ReleaseHang()
    {
        if (_device.Value == 0)
        {
            return;
        }

        if (_hangSemaphore.Value != 0 && !_hangReleased)
        {
            _hangReleased = true;
            var info = new VkSemaphoreSignalInfo { semaphore = _hangSemaphore, value = 1 };
            var r = _deviceFns.vkSignalSemaphore(_device, &info);
            if (r < 0)
            {
                throw new GpuException($"vkSignalSemaphore failed: {r}");
            }
        }

        var sem = _timeline;
        var serial = _serial;
        var wi = new VkSemaphoreWaitInfo { semaphoreCount = 1, pSemaphores = &sem, pValues = &serial };
        _deviceFns.vkWaitSemaphores(_device, &wi, 30_000_000_000);

        // The layer treats an idle queue as the proof that its semaphores are free again.
        _deviceFns.vkQueueWaitIdle(_queue);
    }

    internal VkResult Inject(VkResult r, string call)
    {
        if (InjectLostAt is { } at && at == call)
        {
            InjectLostAt = null;
            return VkResult.ErrorDeviceLost;
        }

        return r;
    }

    public override string[] TakeValidationMessages() => _sink?.Take() ?? [];

    /// <summary>Records that a Vulkan object belongs to this device, so validation messages that name it reach this device's sink. Free when validation is off.</summary>
    internal void Own(VkObjectType type, ulong handle)
    {
        if (_sink is not null)
        {
            ValidationRouter.Own(type, handle, _sink);
        }
    }

    ValidationRouter.Scope EnterRouting() => ValidationRouter.Enter(_sink);

    // ---- deferred destruction and submission ----

    /// <summary>
    /// Queues an object for destruction once the GPU has finished every submission that might use it. A command encoder that is open
    /// (begun, not yet submitted) may have recorded a use of the object, and it can be submitted after another encoder, so the object waits
    /// for the submission of every encoder that is open now; with none open, the next submission is the latest that can use it.
    /// </summary>
    internal void Retire(IRetirable item)
    {
        if (IsDeviceDisposed)
        {
            // Device teardown destroys every object that is still alive; a later Dispose of one has nothing left to do.
            return;
        }

        if (_openEncoders.Count == 0)
        {
            _retired.Add((_serial + 1, item));
            return;
        }

        _awaitingEncoders.Add(new AwaitingEncoders(item, [.. _openEncoders], _serial + 1));
    }

    sealed class AwaitingEncoders(IRetirable item, List<VulkanEncoder> waiting, ulong serial)
    {
        public readonly IRetirable Item = item;
        public readonly List<VulkanEncoder> Waiting = waiting;
        public ulong Serial = serial;
    }

    // Encoders handed out by BeginCommands and not yet submitted, except the internal upload encoder (its commands go with the next submission).
    readonly List<VulkanEncoder> _openEncoders = new(8);
    readonly List<AwaitingEncoders> _awaitingEncoders = new(8);

    /// <summary>Called when <paramref name="enc"/> was submitted as <paramref name="serial"/>: objects that waited for it move on to the retire queue once no open encoder is left to wait for.</summary>
    void EncoderSubmitted(VulkanEncoder enc, ulong serial)
    {
        _openEncoders.Remove(enc);
        for (var i = 0; i < _awaitingEncoders.Count;)
        {
            var a = _awaitingEncoders[i];
            if (a.Waiting.Remove(enc))
            {
                a.Serial = Math.Max(a.Serial, serial);
            }

            if (a.Waiting.Count == 0)
            {
                _retired.Add((a.Serial, a.Item));
                _awaitingEncoders.RemoveAt(i);
            }
            else
            {
                i++;
            }
        }
    }

    readonly object _childrenLock = new();
    readonly HashSet<IRetirable> _children = [];

    /// <summary>Registers an object that must be destroyed before the device is (by its owner, or by device teardown).</summary>
    internal T Track<T>(T item) where T : IRetirable
    {
        lock (_childrenLock)
        {
            _children.Add(item);
        }

        return item;
    }

    /// <summary>Destroys <paramref name="item"/> unless teardown already did.</summary>
    void Destroyed(IRetirable item)
    {
        lock (_childrenLock)
        {
            if (_children.Remove(item))
            {
                item.DestroyNow();
            }
        }
    }

    static string DescribeKind(GpuObject o) => o switch
    {
        GpuBuffer => "buffer",
        GpuTexture => "texture",
        GpuSampler => "sampler",
        GpuShader => "shader",
        GpuPipelineLayout => "pipeline layout",
        GpuBindGroup => "bind group",
        GpuGraphicsPipeline => "graphics pipeline",
        GpuComputePipeline => "compute pipeline",
        GpuTimestampSet => "timestamp set",
        GpuOcclusionQuerySet => "occlusion query set",
        _ => "object",
    };

    /// <summary>Destroys every object the caller never disposed. Runs only once the GPU is idle, before the device goes.</summary>
    void DestroyRemainingChildren()
    {
        lock (_childrenLock)
        {
            foreach (var item in _children)
            {
                // An object whose Dispose was called is only waiting for the GPU; one still undisposed is a leak, which the layer would have
                // reported at vkDestroyDevice if we had left it there. Say so on this device's own message list. A lost device is torn down
                // silently: its owner is already handling the loss, and objects it could not dispose are expected.
                if (_sink is not null && !IsLost && item is GpuObject { IsDisposed: false } leaked)
                {
                    _sink.Add($"leak: {DescribeKind(leaked)}{(leaked.Label is { Length: > 0 } l ? $" \"{l}\"" : "")} was never disposed; it was destroyed when the device was disposed");
                }

                item.DestroyNow();
            }

            _children.Clear();
        }
    }

    /// <summary>Reads the timeline, then releases what the GPU has finished with.</summary>
    internal void Poll()
    {
        CollectReadbacks();
        if (IsLost)
        {
            return;
        }

        ulong v;
        Check(_deviceFns.vkGetSemaphoreCounterValue(_device, _timeline, &v), "vkGetSemaphoreCounterValue");
        CompletedSerial = v;

        var n = 0;
        while (n < _retired.Count && _retired[n].Serial <= v)
        {
            Destroyed(_retired[n].Item);
            n++;
        }

        _retired.RemoveRange(0, n);

        n = 0;
        while (n < _inflight.Count && _inflight[n].Serial <= v)
        {
            _inflight[n].Encoder.Reset();
            _freeEncoders.Push(_inflight[n].Encoder);
            n++;
        }

        _inflight.RemoveRange(0, n);

        n = 0;
        while (n < _stagingBusy.Count && _stagingBusy[n].Serial <= v)
        {
            ReleaseStaging(_stagingBusy[n].Item);
            n++;
        }

        _stagingBusy.RemoveRange(0, n);

        n = 0;
        while (n < _chunksBusy.Count && _chunksBusy[n].Serial <= v)
        {
            _chunksBusy[n].Chunk.IdleSince = _submitCount;
            _chunksFree.Add(_chunksBusy[n].Chunk);
            n++;
        }

        _chunksBusy.RemoveRange(0, n);
    }

    internal void WaitSerial(ulong serial)
    {
        if (CompletedSerial >= serial)
        {
            return;
        }

        WaitTimeline(serial, "waiting for the GPU");
        Poll();
    }

    const long WaitSliceMs = 100;

    /// <summary>
    /// Waits until the timeline semaphore reaches <paramref name="value"/>, in slices of at most 100 ms (Vulkan 1.3, timeline semaphores:
    /// <c>vkWaitSemaphores</c> with a finite timeout, then <c>vkGetSemaphoreCounterValue</c>). The device is lost when a slice reports
    /// <c>VK_ERROR_DEVICE_LOST</c>, when another thread has already found it lost, or when the counter has not advanced for the lost timeout.
    /// Touches no state that only the device's own thread may use, so the readback thread calls it too.
    /// </summary>
    internal void WaitTimeline(ulong value, string what)
    {
        Interlocked.Increment(ref GpuWaitCalls);
        var sem = _timeline;
        var limit = _lostTimeout;
        var bounded = limit != Timeout.InfiniteTimeSpan;
        var limitTicks = bounded ? (long)(limit.TotalSeconds * Stopwatch.Frequency) : long.MaxValue;
        var mark = Stopwatch.GetTimestamp();
        var last = 0UL;
        var first = true;
        while (true)
        {
            ThrowIfLost();
            ulong now;
            Check(_deviceFns.vkGetSemaphoreCounterValue(_device, sem, &now), "vkGetSemaphoreCounterValue");
            if (now >= value)
            {
                return;
            }

            if (first || now != last)
            {
                // A completed submission is progress, so the clock restarts: the limit is time without any completion, not total wait time.
                last = now;
                mark = Stopwatch.GetTimestamp();
                first = false;
            }
            else if (bounded && Stopwatch.GetTimestamp() - mark >= limitTicks)
            {
                throw MarkLost(new GpuDeviceLostException(
                    $"{what}: no submission finished for {limit.TotalSeconds:0.###} s on {_adapter.Name} (last completed {now}, waiting for {value}); treating the device as lost",
                    "vkWaitSemaphores",
                    GpuDeviceLostReason.NoProgress));
            }

            var wi = new VkSemaphoreWaitInfo { semaphoreCount = 1, pSemaphores = &sem, pValues = &value };
            var r = Inject(_deviceFns.vkWaitSemaphores(_device, &wi, (ulong)(WaitSliceMs * 1_000_000)), "vkWaitSemaphores");
            if (r == VkResult.Success)
            {
                return;
            }

            if (r != VkResult.Timeout)
            {
                Check(r, "vkWaitSemaphores");
            }
        }
    }

    public override void WaitIdle()
    {
        ThrowIfLost();
        if (_upload is not null)
        {
            Submit(BeginCommands());
        }

        WaitSerial(_serial);
        WaitPresentsAndLayers();
    }

    /// <summary>
    /// Once the timeline has caught up, only presentation work can still hold semaphores; the queue is idle when it is done (the layer also
    /// treats a queue-idle wait as proof that staging memory is free). This call has no timeout of its own, so it runs only when presentation
    /// or the layer needs it, and only after the bounded timeline wait has shown the GPU alive. A driver that hangs inside a present is not
    /// something onegpu can interrupt.
    /// </summary>
    void WaitPresentsAndLayers()
    {
        if (_swapchains.Count > 0 || _sink is not null)
        {
            Interlocked.Increment(ref GpuWaitCalls);
            Check(_deviceFns.vkQueueWaitIdle(_queue), "vkQueueWaitIdle");
        }
    }

    public override GpuCommandEncoder BeginCommands()
    {
        ThrowIfLost();
        Poll();
        var enc = _freeEncoders.Count > 0 ? _freeEncoders.Pop() : NewEncoder();
        _openEncoders.Add(enc);
        return enc;
    }

    VulkanEncoder NewEncoder()
    {
        var encoder = new VulkanEncoder(this);
        _allEncoders.Add(encoder);
        return encoder;
    }

    internal VulkanEncoder UploadEncoder
    {
        get
        {
            if (_upload is null)
            {
                _upload = (VulkanEncoder)BeginCommands();
                _openEncoders.Remove(_upload);
            }

            return _upload;
        }
    }

    internal void RegisterAcquire(VulkanSwapchain sc) => _acquired.Add(sc);

    internal void ForgetSubmitted(VulkanSwapchain sc) => _chained.Remove(sc);

    public override void Submit(GpuCommandEncoder commands)
    {
        ThrowIfLost();
        ArgumentNullException.ThrowIfNull(commands);
        var enc = (VulkanEncoder)commands;
        if (!ReferenceEquals(enc.Device, this))
        {
            throw new ArgumentException("encoder belongs to another device", nameof(commands));
        }

        enc.Finish();
        var upload = _upload;
        _upload = null;
        // The upload commands run first but were recorded before the main ones, so the layout the main commands start from is the one the
        // uploads leave; a presentation barrier recorded now would run before them and name a layout the image is not in.
        upload?.Finish(enc);

        // Throttle: at most MaxFramesInFlight submissions run ahead of the CPU.
        Poll();
        if (_serial - CompletedSerial >= MaxFramesInFlight)
        {
            WaitSerial(_serial - MaxFramesInFlight + 1);
        }

        var cbCount = enc.Done.Count + (upload?.Done.Count ?? 0);
        var needBytes = Math.Max(cbCount, 1) * sizeof(VkCommandBufferSubmitInfo);
        if (needBytes > _submitScratchBytes)
        {
            if (_submitScratch != 0)
            {
                NativeMemory.Free((void*)_submitScratch);
            }

            _submitScratchBytes = Math.Max(needBytes, 4096);
            _submitScratch = (nint)NativeMemory.Alloc((nuint)_submitScratchBytes);
        }

        var cbInfos = (VkCommandBufferSubmitInfo*)_submitScratch;
        var k = 0;
        if (upload is not null)
        {
            foreach (var cb in upload.Done)
            {
                cbInfos[k++] = new VkCommandBufferSubmitInfo { commandBuffer = cb };
            }
        }

        foreach (var cb in enc.Done)
        {
            cbInfos[k++] = new VkCommandBufferSubmitInfo { commandBuffer = cb };
        }

        var serial = ++_serial;
        upload?.StampQueries(serial);
        enc.StampQueries(serial);
        EncoderSubmitted(enc, serial);
        const int MaxSwap = 8;
        var waits = stackalloc VkSemaphoreSubmitInfo[MaxSwap];
        var signals = stackalloc VkSemaphoreSubmitInfo[MaxSwap + 1];
        var nw = 0;
        var ns = 0;
        if (_hangNext)
        {
            _hangNext = false;
            waits[nw++] = new VkSemaphoreSubmitInfo { semaphore = _hangSemaphore, value = 1, stageMask = VkPipelineStageFlagBits2.AllCommands };
        }

        signals[ns++] = new VkSemaphoreSubmitInfo { semaphore = _timeline, value = serial, stageMask = VkPipelineStageFlagBits2.AllCommands };
        var chainedBefore = _chained.Count;
        for (var i = 0; i < _acquired.Count;)
        {
            var sc = _acquired[i];

            // Startup uploads can submit after an acquire but before drawing. Only the submission that uses the image may consume its semaphores.
            if (!enc.Touches(sc.AcquiredImage) && !(upload?.Touches(sc.AcquiredImage) ?? false))
            {
                i++;
                continue;
            }

            if (nw == MaxSwap)
            {
                break;
            }

            waits[nw++] = new VkSemaphoreSubmitInfo { semaphore = sc.AcquireSemaphore, stageMask = VkPipelineStageFlagBits2.AllCommands };
            signals[ns++] = new VkSemaphoreSubmitInfo { semaphore = sc.RenderDoneSemaphore, stageMask = VkPipelineStageFlagBits2.AllCommands };
            sc.MarkSubmitted();
            _acquired.RemoveAt(i);
            _chained.Add(sc);
        }

        for (var c = 0; c < chainedBefore; c++)
        {
            var sc = _chained[c];
            if (nw == MaxSwap || ns == MaxSwap + 1)
            {
                break;
            }

            if (enc.Touches(sc.AcquiredImage) || (upload?.Touches(sc.AcquiredImage) ?? false))
            {
                waits[nw++] = new VkSemaphoreSubmitInfo { semaphore = sc.RenderDoneSemaphore, stageMask = VkPipelineStageFlagBits2.AllCommands };
                signals[ns++] = new VkSemaphoreSubmitInfo { semaphore = sc.RenderDoneSemaphore, stageMask = VkPipelineStageFlagBits2.AllCommands };
            }
        }

        var submit = new VkSubmitInfo2
        {
            waitSemaphoreInfoCount = (uint)nw,
            pWaitSemaphoreInfos = waits,
            commandBufferInfoCount = (uint)k,
            pCommandBufferInfos = cbInfos,
            signalSemaphoreInfoCount = (uint)ns,
            pSignalSemaphoreInfos = signals,
        };
        Check(_deviceFns.vkQueueSubmit2(_queue, 1, &submit, default), "vkQueueSubmit2");

        if (upload is not null)
        {
            _inflight.Add((serial, upload));
        }

        _inflight.Add((serial, enc));
        foreach (var s in _stagingPending)
        {
            _stagingBusy.Add((serial, s));
        }

        _stagingPending.Clear();

        // Chunks the GPU may still read from wait for this submission; the chunk being filled stays current for the next one.
        foreach (var c in _chunksActive)
        {
            if (!ReferenceEquals(c, _chunkCur))
            {
                _chunksBusy.Add((serial, c));
            }
        }

        _chunksActive.Clear();
        if (_chunkCur is not null)
        {
            _chunksActive.Add(_chunkCur);
        }

        _chunkCurHasPendingCopies = false;
        if (++_submitCount % StagingTrimInterval == 0)
        {
            TrimStaging();
        }
    }

    // ---- staging memory for uploads and readback ----

    internal sealed class Staging
    {
        public VkBuffer Buffer;
        public MemoryAllocation Alloc;
        public ulong Size;
        public int Bucket;
        public ulong Offset;
        public ulong IdleSince;
    }

    // Uploads (WriteBuffer, WriteTexture) are sub-allocated from a few fixed-size chunks, so the memory staging holds is bounded by
    // StagingBudgetBytes however much a burst writes: when every chunk is held by copies the GPU has not finished, the writing call waits
    // for the oldest of them (after handing the pending copies to the GPU, if they are all still unsubmitted) instead of growing. Chunks
    // that sit idle are given back (TrimStaging). A single write larger than a chunk, and every readback, gets a buffer of its own from a
    // size-bucketed pool.
    const ulong StagingChunkBytes = 4UL << 20;
    const int StagingKeepFree = MaxFramesInFlight + 1;
    const int StagingChunkLimit = (int)(StagingBudgetBytes / StagingChunkBytes);
    const ulong StagingAlignment = 256;
    const ulong StagingTrimInterval = 32;
    const ulong StagingIdleSubmits = 64;

    Staging? _chunkCur;
    bool _chunkCurHasPendingCopies;
    readonly List<Staging> _chunksActive = new(StagingChunkLimit);
    readonly List<(ulong Serial, Staging Chunk)> _chunksBusy = new(StagingChunkLimit);
    readonly List<Staging> _chunksFree = new(StagingChunkLimit);
    int _chunkCount;
    ulong _stagingBytes;
    readonly List<Staging> _trimScratch = new(16);

    /// <summary>Finds room for <paramref name="size"/> bytes of upload data and returns the buffer it lives in and where.</summary>
    void AcquireUpload(ulong size, out VkBuffer buffer, out ulong offset, out byte* mapped)
    {
        if (size > StagingChunkBytes)
        {
            var bits = 64 - (int)ulong.LeadingZeroCount(Math.Max(size, 65536) - 1);
            if ((_stagingFree[bits]?.Count ?? 0) == 0)
            {
                MakeStagingRoom(1UL << bits);
            }

            var big = AcquireStaging(size, false);
            _stagingPending.Add(big);
            buffer = big.Buffer;
            offset = 0;
            mapped = big.Alloc.Mapped;
            return;
        }

        var cur = _chunkCur;
        if (cur is null || cur.Offset + size > cur.Size)
        {
            cur = NextChunk();
        }

        offset = cur.Offset;
        _chunkCurHasPendingCopies = true;
        cur.Offset = (offset + size + StagingAlignment - 1) / StagingAlignment * StagingAlignment;
        buffer = cur.Buffer;
        mapped = cur.Alloc.Mapped + offset;
    }

    Staging NextChunk()
    {
        // The full chunk stays in the active list and goes to the busy list with the next submission.
        _chunkCur = null;
        if (_chunksFree.Count == 0)
        {
            Poll();
        }

        while (_chunksFree.Count == 0)
        {
            if (_chunkCount < StagingChunkLimit)
            {
                MakeStagingRoom(StagingChunkBytes);

                // One chunk at a time: an app that stages a few kilobytes a frame holds one 4 MB chunk, not a whole rotation up front. A
                // busier program grows to the rotation it needs in its first frames and keeps it (TrimStaging keeps StagingKeepFree free).
                _chunkCount++;
                var made = CreateStaging(StagingChunkBytes, -1, false);
                made.IdleSince = _submitCount;
                _chunksFree.Add(made);
                break;
            }

            // At the budget. Chunks used by copies nobody has submitted yet cannot drain: submit them now.
            if (_chunksBusy.Count == 0)
            {
                Submit(BeginCommands());
            }

            WaitSerial(_chunksBusy[0].Serial);
        }

        var chunk = _chunksFree[^1];
        _chunksFree.RemoveAt(_chunksFree.Count - 1);
        chunk.Offset = 0;
        _chunkCur = chunk;
        _chunksActive.Add(chunk);
        return chunk;
    }

    // Keeps StagingBytes within the budget: gives back idle pooled staging memory and, when that is not enough, waits for the GPU to finish the
    // oldest upload staging it is still reading, rather than growing. Returns when `need` more bytes fit, or when nothing is left to give back or
    // wait for (one upload larger than the budget, or memory held by the copies being recorded right now).
    void MakeStagingRoom(ulong need)
    {
        while (_stagingBytes + need > StagingBudgetBytes)
        {
            Poll();
            if (_stagingBytes + need <= StagingBudgetBytes || ReleaseIdleStaging())
            {
                continue;
            }

            var serial = 0UL;
            if (_stagingBusy.Count > 0)
            {
                serial = _stagingBusy[0].Serial;
            }

            if (_chunksBusy.Count > 0 && (serial == 0 || _chunksBusy[0].Serial < serial))
            {
                serial = _chunksBusy[0].Serial;
            }

            if (serial != 0)
            {
                WaitSerial(serial);
            }
            else if (_stagingPending.Count > 0 || _chunksActive.Count > (_chunkCur is null ? 0 : 1))
            {
                Submit(BeginCommands());
            }
            else
            {
                return;
            }
        }
    }

    bool ReleaseIdleStaging()
    {
        var any = false;
        foreach (var stack in _stagingFree)
        {
            while (stack is { Count: > 0 })
            {
                DestroyStaging(stack.Pop());
                any = true;
            }
        }

        foreach (var c in _chunksFree)
        {
            DestroyStaging(c);
            _chunkCount--;
            any = true;
        }

        _chunksFree.Clear();
        return any;
    }

    // Gives back chunks and pooled buffers that nothing has used for a while, keeping enough free chunks for one per submission the GPU may still be running: a steady program rotates through the chunk being filled and those the GPU is still reading, and must not create one now and then.
    void TrimStaging()
    {
        for (var i = 0; i < _chunksFree.Count && _chunksFree.Count > StagingKeepFree;)
        {
            if (_submitCount - _chunksFree[i].IdleSince > StagingIdleSubmits)
            {
                DestroyStaging(_chunksFree[i]);
                _chunksFree.RemoveAt(i);
                _chunkCount--;
            }
            else
            {
                i++;
            }
        }

        foreach (var stack in _stagingFree)
        {
            if (stack is null || stack.Count == 0)
            {
                continue;
            }

            _trimScratch.Clear();
            while (stack.Count > 0)
            {
                var st = stack.Pop();
                if (_submitCount - st.IdleSince > StagingIdleSubmits)
                {
                    DestroyStaging(st);
                }
                else
                {
                    _trimScratch.Add(st);
                }
            }

            for (var i = _trimScratch.Count - 1; i >= 0; i--)
            {
                stack.Push(_trimScratch[i]);
            }
        }

        _memory.TrimEmptyBlocks();
    }

    /// <inheritdoc />
    public override void TrimMemory()
    {
        ThrowIfLost();

        // Poll first so staging the GPU has finished with is back in the free pools. Chunks being filled, and anything a submission still
        // reads, are not in them and stay.
        // The chunk uploads are filling is kept between submissions; once everything written to it has been submitted it can wait for the
        // GPU like a full one and go back too.
        if (_chunkCur is { } cur && !_chunkCurHasPendingCopies)
        {
            _chunksActive.Remove(cur);
            _chunksBusy.Add((_serial, cur));
            _chunkCur = null;
        }

        Poll();
        ReleaseIdleStaging();
        _memory.TrimAllEmpty();
    }

    Staging AcquireStaging(ulong size, bool readback)
    {
        var bits = 64 - (int)ulong.LeadingZeroCount(Math.Max(size, 65536) - 1);
        var bucket = bits + (readback ? 48 : 0);
        var stack = _stagingFree[bucket] ??= new Stack<Staging>(4);
        return stack.Count > 0 ? stack.Pop() : CreateStaging(1UL << bits, bucket, readback);
    }

    Staging CreateStaging(ulong cap, int bucket, bool readback)
    {
        var bci = new VkBufferCreateInfo
        {
            size = cap,
            usage = readback ? VkBufferUsageFlagBits.TransferDst : VkBufferUsageFlagBits.TransferSrc,
            sharingMode = VkSharingMode.Exclusive,
        };
        VkBuffer buf;
        Check(_deviceFns.vkCreateBuffer(_device, &bci, null, &buf), "vkCreateBuffer");
        Own(VkObjectType.Buffer, (ulong)buf.Value);
        VkMemoryRequirements req;
        _deviceFns.vkGetBufferMemoryRequirements(_device, buf, &req);
        var alloc = _memory.Allocate(req, readback ? MemoryKind.Readback : MemoryKind.Upload);
        Check(_deviceFns.vkBindBufferMemory(_device, buf, alloc.Memory, alloc.Offset), "vkBindBufferMemory");
        _stagingBytes += cap;
        return new Staging { Buffer = buf, Alloc = alloc, Size = cap, Bucket = bucket };
    }

    void ReleaseStaging(Staging s)
    {
        s.IdleSince = _submitCount;
        (_stagingFree[s.Bucket] ??= new Stack<Staging>(4)).Push(s);
    }

    public override void WriteBuffer(GpuBuffer buffer, ulong offset, ReadOnlySpan<byte> data)
    {
        ThrowIfLost();
        var b = (VulkanBuffer)GpuChecks.Use(this, buffer, nameof(buffer));
        if ((b.Usage & BufferUsage.CopyDestination) == 0)
        {
            throw new ArgumentException("buffer was not created with BufferUsage.CopyDestination", nameof(buffer));
        }

        GpuChecks.Range(b.Size, offset, (ulong)data.Length, nameof(data), "write extends past the end of the buffer");

        if (data.IsEmpty)
        {
            return;
        }

        AcquireUpload((ulong)data.Length, out var staging, out var at, out var mapped);
        data.CopyTo(new Span<byte>(mapped, data.Length));
        UploadEncoder.CopyRawToBuffer(staging, at, b, offset, (ulong)data.Length);
    }

    public override void WriteTexture(GpuTexture texture, uint mipLevel, uint layer, ReadOnlySpan<byte> data)
    {
        ThrowIfLost();
        var t = (VulkanTexture)GpuChecks.Use(this, texture, nameof(texture));
        ValidateSubresource(t, mipLevel, layer);
        var region = new TextureRegion(mipLevel, layer, 0, 0, 0, Math.Max(t.Width >> (int)mipLevel, 1), Math.Max(t.Height >> (int)mipLevel, 1), Math.Max(t.Depth >> (int)mipLevel, 1));
        WriteTexture(texture, region, data);
    }

    public override void WriteTexture(GpuTexture texture, in TextureRegion region, ReadOnlySpan<byte> data)
    {
        ThrowIfLost();
        var t = (VulkanTexture)GpuChecks.Use(this, texture, nameof(texture));
        if ((t.Usage & TextureUsage.CopyDestination) == 0)
        {
            throw new ArgumentException("texture was not created with TextureUsage.CopyDestination", nameof(texture));
        }

        ValidateSubresource(t, region.MipLevel, region.Layer);
        var lw = Math.Max(t.Width >> (int)region.MipLevel, 1);
        var lh = Math.Max(t.Height >> (int)region.MipLevel, 1);
        var ld = Math.Max(t.Depth >> (int)region.MipLevel, 1);
        if (region.Width == 0 || region.Height == 0 || region.Depth == 0
            || (ulong)region.X + region.Width > lw || (ulong)region.Y + region.Height > lh || (ulong)region.Z + region.Depth > ld)
        {
            throw new ArgumentOutOfRangeException(nameof(region), $"region lies outside mip {region.MipLevel} ({lw}x{lh}x{ld})");
        }

        if (t.Dimension != TextureDimension.D3 && (region.Z != 0 || region.Depth != 1))
        {
            throw new ArgumentOutOfRangeException(nameof(region), "only 3D textures have slices; use Layer for arrays and cube faces");
        }

        var expected = (ulong)region.Width * region.Height * region.Depth * BytesPerTexel(t.Format);
        if ((ulong)data.Length != expected)
        {
            throw new ArgumentException($"expected {expected} bytes of tightly packed texel rows for a {region.Width}x{region.Height}x{region.Depth} region, got {data.Length}", nameof(data));
        }

        if (FormatTraits.HasDepthAndStencil(t.Format))
        {
            // Depth and stencil are separate copies: planar staging, 4 bytes of depth and 1 of stencil per texel.
            var planar = expected / BytesPerTexel(t.Format) * 5;
            AcquireUpload(planar, out var dsStaging, out var dsAt, out var dsMapped);
            SplitDepthStencil(t.Format, data, new Span<byte>(dsMapped, (int)planar));
            UploadEncoder.CopyRawToTexture(dsStaging, dsAt, t, region);
            return;
        }

        AcquireUpload(expected, out var staging, out var at, out var mapped);
        data.CopyTo(new Span<byte>(mapped, data.Length));
        UploadEncoder.CopyRawToTexture(staging, at, t, region);
    }

    static void ValidateSubresource(VulkanTexture t, uint mip, uint layer)
    {
        if (mip >= t.MipLevels || layer >= t.ArrayLayers)
        {
            throw new ArgumentOutOfRangeException(nameof(mip), "mip level or layer out of range");
        }
    }

    public override void ReadBuffer(GpuBuffer buffer, ulong offset, Span<byte> destination)
    {
        ThrowIfLost();
        var b = (VulkanBuffer)GpuChecks.Use(this, buffer, nameof(buffer));
        if ((b.Usage & BufferUsage.CopySource) == 0)
        {
            throw new ArgumentException("buffer was not created with BufferUsage.CopySource", nameof(buffer));
        }

        GpuChecks.Range(b.Size, offset, (ulong)destination.Length, nameof(destination), "read extends past the end of the buffer");

        if (destination.IsEmpty)
        {
            return;
        }

        var st = AcquireStaging((ulong)destination.Length, true);
        var enc = (VulkanEncoder)BeginCommands();
        enc.CopyBufferToRaw(b, offset, st.Buffer, (ulong)destination.Length);
        FinishReadback(enc, st, destination);
    }

    public override void ReadTexture(GpuTexture texture, uint mipLevel, uint layer, Span<byte> destination)
    {
        ThrowIfLost();
        var t = (VulkanTexture)GpuChecks.Use(this, texture, nameof(texture));
        if ((t.Usage & TextureUsage.CopySource) == 0)
        {
            throw new ArgumentException("texture was not created with TextureUsage.CopySource", nameof(texture));
        }

        ValidateSubresource(t, mipLevel, layer);
        var expected = LevelByteSize(t.Format, t.Width, t.Height, t.Depth, mipLevel);
        if ((ulong)destination.Length != expected)
        {
            throw new ArgumentException($"expected a destination of {expected} bytes for mip {mipLevel}, got {destination.Length}", nameof(destination));
        }

        var st = AcquireStaging(ReadStagingBytes(t.Format, expected), true);
        var enc = (VulkanEncoder)BeginCommands();
        enc.CopyTextureToRaw(t, mipLevel, layer, st.Buffer);
        FinishReadback(enc, st, destination, t.Format);
    }

    void FinishReadback(VulkanEncoder enc, Staging st, Span<byte> destination, GpuFormat format = GpuFormat.Undefined)
    {
        try
        {
            Submit(enc);
            WaitSerial(_serial);

            WaitPresentsAndLayers();
            if (FormatTraits.HasDepthAndStencil(format))
            {
                JoinDepthStencil(format, new ReadOnlySpan<byte>(st.Alloc.Mapped, (int)ReadStagingBytes(format, (ulong)destination.Length)), destination);
            }
            else
            {
                new ReadOnlySpan<byte>(st.Alloc.Mapped, destination.Length).CopyTo(destination);
            }
        }
        finally
        {
            // Also when the submission or the wait fails (a lost device): the staging memory goes back to the pool, which teardown frees.
            ReleaseStaging(st);
        }
    }

    // ---- teardown ----

    bool _disposeStarted;

    /// <summary>Test hook: counts calls that can block on the GPU (timeline waits and queue-idle waits).</summary>
    internal int GpuWaitCalls;

    public override void Dispose()
    {
        if (_disposeStarted)
        {
            return;
        }

        _disposeStarted = true;

        // A lost device is destroyed without waiting for the GPU at all. Otherwise the wait is the bounded timeline wait, so a hang during
        // teardown also ends in a loss; the objects are destroyed either way.
        if (_device.Value != 0 && _timeline.Value != 0 && !IsLost)
        {
            try
            {
                if (_upload is not null)
                {
                    Submit(BeginCommands());
                }

                WaitTimeline(_serial, "waiting for the GPU to finish before the device is destroyed");
                WaitPresentsAndLayers();
            }
            catch (GpuException)
            {
                // The device was lost during the wait: destroy what we can.
            }
        }

        StopReadbackWaiter();

        // Objects the GPU is still using are never destroyed. After a loss the queue may still be running the last submission (a simulated
        // loss, or a hang the no-progress limit gave up on): wait for it for at most the no-progress limit, and when it has not finished by
        // then leave the teardown to a background thread that waits for it, so Dispose itself never blocks for longer than that bound.
        // A real VK_ERROR_DEVICE_LOST makes the wait return at once, because the driver has already dropped the work.
        if (IsLost && !GpuHasFinished())
        {
            var bound = LostError!.Reason == GpuDeviceLostReason.NoProgress ? TimeSpan.Zero
                : _lostTimeout == Timeout.InfiniteTimeSpan ? DefaultLostTimeout : _lostTimeout;
            if (!WaitForQueue(bound))
            {
                MarkDisposed();
                new Thread(() =>
                {
                    WaitForQueue(Timeout.InfiniteTimeSpan);
                    Teardown();
                }) { IsBackground = true, Name = "onegpu teardown" }.Start();
                return;
            }
        }

        // Swapchains go while the device still answers; they wait for presentation themselves.
        foreach (var sc in _swapchains.ToArray())
        {
            sc.Dispose();
        }

        DisposeRegionScratch();
        MarkDisposed();
        Teardown();
    }

    /// <summary>
    /// Waits, after a loss, until the last submission has finished or the driver reports the device gone (nothing is running then). Does not
    /// declare anything lost and does not look at the loss flag. Returns false when <paramref name="bound"/> passed first.
    /// </summary>
    bool WaitForQueue(TimeSpan bound)
    {
        if (_device.Value == 0 || _timeline.Value == 0)
        {
            return true;
        }

        var sem = _timeline;
        var value = _serial;
        var start = Stopwatch.GetTimestamp();
        while (true)
        {
            var wi = new VkSemaphoreWaitInfo { semaphoreCount = 1, pSemaphores = &sem, pValues = &value };
            var r = _deviceFns.vkWaitSemaphores(_device, &wi, (ulong)(WaitSliceMs * 1_000_000));
            if (r != VkResult.Timeout)
            {
                // Success: finished. Anything else (device lost, out of memory): the driver will not run it.
                return true;
            }

            if (bound != Timeout.InfiniteTimeSpan && Stopwatch.GetElapsedTime(start) >= bound)
            {
                return false;
            }
        }
    }

    bool GpuHasFinished()
    {
        if (_device.Value == 0 || _timeline.Value == 0)
        {
            return true;
        }

        ulong v;
        return _deviceFns.vkGetSemaphoreCounterValue(_device, _timeline, &v) >= 0 && v >= _serial;
    }

    void Teardown()
    {
        foreach (var sc in _swapchains.ToArray())
        {
            sc.Dispose();
        }

        foreach (var (_, item) in _retired)
        {
            Destroyed(item);
        }

        _retired.Clear();
        foreach (var (_, e) in _inflight)
        {
            e.Destroy();
        }

        _inflight.Clear();
        while (_freeEncoders.Count > 0)
        {
            _freeEncoders.Pop().Destroy();
        }

        _upload?.Destroy();
        foreach (var encoder in _allEncoders)
        {
            encoder.Destroy();
        }

        _allEncoders.Clear();
        foreach (var stack in _stagingFree)
        {
            if (stack is null)
            {
                continue;
            }

            foreach (var s in stack)
            {
                DestroyStaging(s);
            }
        }

        foreach (var (_, s) in _stagingBusy)
        {
            DestroyStaging(s);
        }

        foreach (var c in _chunksFree)
        {
            DestroyStaging(c);
        }

        foreach (var (_, c) in _chunksBusy)
        {
            DestroyStaging(c);
        }

        foreach (var c in _chunksActive)
        {
            DestroyStaging(c);
        }

        foreach (var s in _stagingPending)
        {
            DestroyStaging(s);
        }

        if (_submitScratch != 0)
        {
            NativeMemory.Free((void*)_submitScratch);
            _submitScratch = 0;
        }

        // Objects the caller never disposed go now, while the device is still there and the GPU is idle, so that every destroy happens in
        // spec order and the memory comes back. A later Dispose of one of them does nothing.
        DestroyRemainingChildren();
        DestroyDevice();
    }

    void DestroyDevice()
    {
        DestroyDescriptorPools();
        if (_device.Value != 0)
        {
            if (_timeline.Value != 0)
            {
                _deviceFns.vkDestroySemaphore(_device, _timeline, null);
            }

            if (_hangSemaphore.Value != 0)
            {
                _deviceFns.vkDestroySemaphore(_device, _hangSemaphore, null);
            }

            _memory?.Destroy();

            // The layer reports objects still alive when the device goes (leaks) from inside this call, on this thread; the scope sends them
            // to this device's sink so its owner can read them with TakeValidationMessages after Dispose.
            using (EnterRouting())
            {
                _deviceFns.vkDestroyDevice(_device, null);
            }

            _device = default;
        }

        if (_sink is not null)
        {
            ValidationRouter.Forget(_sink);
        }

        _owner?.Release();
        _owner = null;
    }

    void DestroyStaging(Staging s)
    {
        _stagingBytes -= s.Size;
        _deviceFns.vkDestroyBuffer(_device, s.Buffer, null);
        _memory.Free(s.Alloc);
    }

    internal void TrackSwapchain(VulkanSwapchain sc) => _swapchains.Add(sc);

    VulkanTexture? _regionScratch;

    /// <summary>
    /// A texture the copy-within-a-texture path goes through, since Vulkan forbids a copy whose source and destination overlap in one image.
    /// Kept and grown in 256-pixel steps, so a scroll that repeats the same copy allocates nothing.
    /// </summary>
    internal VulkanTexture RegionScratch(GpuFormat format, uint width, uint height)
    {
        var s = _regionScratch;
        if (s is not null && !s.IsDisposed && s.Format == format && s.Width >= width && s.Height >= height)
        {
            return s;
        }

        if (s is not null && !s.IsDisposed)
        {
            width = Math.Max(width, s.Width);
            height = Math.Max(height, s.Height);
            s.Dispose();
        }

        var round = (uint x) => (x + 255) & ~255u;
        var desc = new TextureDesc(round(width), round(height), format, TextureUsage.CopySource | TextureUsage.CopyDestination) { Label = "region copy scratch" };
        return _regionScratch = (VulkanTexture)CreateTexture(desc);
    }

    void DisposeRegionScratch()
    {
        var s = _regionScratch;
        _regionScratch = null;
        if (s is not null && !s.IsDisposed)
        {
            s.Dispose();
        }
    }

    internal void ForgetSwapchain(VulkanSwapchain sc)
    {
        _swapchains.Remove(sc);
        _acquired.Remove(sc);
        _chained.Remove(sc);
    }

    internal float MaxAnisotropy => _anisotropy ? _maxAnisotropy : 1f;

    GpuCapabilities _caps;
    bool _multiDraw;
    bool _cubeArrays;

    // Sample counts the device lists in its limits per use. Counts need not be contiguous (lavapipe lists 1 and 4 but not 2), so the
    // largest supported count says nothing about the smaller ones.
    VkSampleCountFlagBits _colorTargetCounts, _depthTargetCounts, _sampledColorCounts, _sampledDepthCounts, _storageCounts;
    float _timestampPeriod;
    ulong _timestampMask;
    uint _maxPushConstants;

    /// <inheritdoc />
    public override GpuCapabilities Capabilities => _caps;

    /// <inheritdoc />
    public override GpuBackend Backend => GpuBackend.Vulkan;

    internal bool MultiDraw => _multiDraw;
    internal float TimestampPeriod => _timestampPeriod;
    internal ulong TimestampMask => _timestampMask;
    internal uint MaxPushConstants => _maxPushConstants;
}
