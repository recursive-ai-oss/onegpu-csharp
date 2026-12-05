using RecursiveAI.OneGpu.Spirv;

namespace RecursiveAI.OneGpu.Vulkan;

/// <summary>
/// Decides whether a SPIR-V module may reach <c>vkCreateShaderModule</c> on this device. The module is checked for well-formedness first
/// (<see cref="SpirvValidator"/>); then every capability and extension it declares must be one the device enabled, as the Vulkan
/// specification's "SPIR-V Environment" appendix requires (VUID-VkShaderModuleCreateInfo-pCode-08740 and -08741). A module the driver
/// is not allowed to see is refused here with a typed error, because drivers are free to crash on it.
/// </summary>
internal sealed class ShaderAdmission
{
    /// <summary>The device features and extensions that decide which SPIR-V capabilities a module may declare.</summary>
    internal readonly record struct Facts
    {
        public bool Float16 { get; init; }

        public bool Int8 { get; init; }

        public bool Int16 { get; init; }

        public bool Int64 { get; init; }

        public bool Int64Atomics { get; init; }

        public bool Float64 { get; init; }

        public bool StorageBuffer16 { get; init; }

        public bool UniformAndStorageBuffer16 { get; init; }

        public bool StoragePushConstant16 { get; init; }

        public bool StorageBuffer8 { get; init; }

        public bool UniformAndStorageBuffer8 { get; init; }

        public bool VulkanMemoryModel { get; init; }

        public bool VulkanMemoryModelDeviceScope { get; init; }

        public bool CooperativeMatrix { get; init; }

        public bool BFloat16 { get; init; }

        public bool BFloat16CooperativeMatrix { get; init; }

        public bool IntegerDotProduct { get; init; }

        public bool UniformBufferArrayDynamicIndexing { get; init; }

        public bool SampledImageArrayDynamicIndexing { get; init; }

        public bool StorageBufferArrayDynamicIndexing { get; init; }

        public bool StorageImageArrayDynamicIndexing { get; init; }

        public bool UniformBufferArrayNonUniformIndexing { get; init; }

        public bool SampledImageArrayNonUniformIndexing { get; init; }

        public bool StorageBufferArrayNonUniformIndexing { get; init; }

        public bool StorageImageArrayNonUniformIndexing { get; init; }

        public bool ImageCubeArray { get; init; }

        public GpuSubgroupOperations SubgroupOperations { get; init; }

        /// <summary>The subgroup-scope matrix shapes the device lists; a module's cooperative matrix types must be among them.</summary>
        public IReadOnlyList<GpuCooperativeMatrixShape> CooperativeMatrices { get; init; }
    }

    // Capabilities every Vulkan 1.3 device accepts without a feature (the appendix lists them against the core version only).
    static readonly string[] CoreCapabilities =
    [
        "Matrix", "Shader", "InputAttachment", "Sampled1D", "Image1D", "SampledBuffer", "ImageBuffer", "ImageQuery", "DerivativeControl",
        "DeviceGroup", "StorageImageExtendedFormats", "ShaderNonUniform", "StorageImageReadWithoutFormat", "StorageImageWriteWithoutFormat",
    ];

    // Extensions Vulkan 1.3 folds into the core (or that only name decorations a driver ignores); no device extension is needed.
    static readonly string[] CoreExtensions =
    [
        "SPV_KHR_variable_pointers", "SPV_KHR_shader_draw_parameters", "SPV_KHR_8bit_storage", "SPV_KHR_16bit_storage", "SPV_KHR_float_controls",
        "SPV_KHR_storage_buffer_storage_class", "SPV_EXT_descriptor_indexing", "SPV_KHR_vulkan_memory_model", "SPV_KHR_physical_storage_buffer",
        "SPV_EXT_demote_to_helper_invocation", "SPV_KHR_non_semantic_info", "SPV_KHR_terminate_invocation", "SPV_KHR_multiview",
        "SPV_KHR_integer_dot_product", "SPV_KHR_device_group", "SPV_EXT_shader_viewport_index_layer",
        "SPV_GOOGLE_hlsl_functionality1", "SPV_GOOGLE_user_type", "SPV_GOOGLE_decorate_string",
    ];

    static Dictionary<string, uint>? s_capabilityValues;

    readonly ulong[] _capabilities = new ulong[128];
    readonly HashSet<string> _extensions = new(StringComparer.Ordinal);
    readonly string _adapter;
    readonly IReadOnlyList<GpuCooperativeMatrixShape> _matrices;

    /// <summary>Builds the admission rules for a device from the features it enabled.</summary>
    /// <param name="adapter">The adapter's name, for messages.</param>
    /// <param name="facts">What the logical device enabled.</param>
    public ShaderAdmission(string adapter, in Facts facts)
    {
        _adapter = adapter;
        _matrices = facts.CooperativeMatrices ?? [];
        foreach (var name in CoreCapabilities)
        {
            Allow(name);
        }

        AllowIf(facts.Float16, "Float16");
        AllowIf(facts.Int8, "Int8");
        AllowIf(facts.Int16, "Int16");
        AllowIf(facts.Int64, "Int64");
        AllowIf(facts.Int64 && facts.Int64Atomics, "Int64Atomics");
        AllowIf(facts.Float64, "Float64");
        AllowIf(facts.StorageBuffer16, "StorageBuffer16BitAccess");
        AllowIf(facts.UniformAndStorageBuffer16, "UniformAndStorageBuffer16BitAccess");
        AllowIf(facts.StoragePushConstant16, "StoragePushConstant16");
        AllowIf(facts.StorageBuffer8, "StorageBuffer8BitAccess");
        AllowIf(facts.UniformAndStorageBuffer8, "UniformAndStorageBuffer8BitAccess");
        AllowIf(facts.VulkanMemoryModel, "VulkanMemoryModel");
        AllowIf(facts.VulkanMemoryModelDeviceScope, "VulkanMemoryModelDeviceScope");
        AllowIf(facts.CooperativeMatrix, "CooperativeMatrixKHR");
        AllowIf(facts.BFloat16, "BFloat16TypeKHR");
        AllowIf(facts.BFloat16 && facts.CooperativeMatrix && facts.BFloat16CooperativeMatrix, "BFloat16CooperativeMatrixKHR");
        if (facts.IntegerDotProduct)
        {
            foreach (var name in new[] { "DotProduct", "DotProductInputAll", "DotProductInput4x8Bit", "DotProductInput4x8BitPacked" })
            {
                Allow(name);
            }
        }

        AllowIf(facts.UniformBufferArrayDynamicIndexing, "UniformBufferArrayDynamicIndexing");
        AllowIf(facts.SampledImageArrayDynamicIndexing, "SampledImageArrayDynamicIndexing");
        AllowIf(facts.StorageBufferArrayDynamicIndexing, "StorageBufferArrayDynamicIndexing");
        AllowIf(facts.StorageImageArrayDynamicIndexing, "StorageImageArrayDynamicIndexing");
        AllowIf(facts.UniformBufferArrayNonUniformIndexing, "UniformBufferArrayNonUniformIndexing");
        AllowIf(facts.SampledImageArrayNonUniformIndexing, "SampledImageArrayNonUniformIndexing");
        AllowIf(facts.StorageBufferArrayNonUniformIndexing, "StorageBufferArrayNonUniformIndexing");
        AllowIf(facts.StorageImageArrayNonUniformIndexing, "StorageImageArrayNonUniformIndexing");
        AllowIf(facts.ImageCubeArray, "ImageCubeArray");
        AllowIf(facts.ImageCubeArray, "SampledCubeArray");

        var ops = facts.SubgroupOperations;
        AllowIf((ops & GpuSubgroupOperations.Basic) != 0, "GroupNonUniform");
        AllowIf((ops & GpuSubgroupOperations.Vote) != 0, "GroupNonUniformVote");
        AllowIf((ops & GpuSubgroupOperations.Arithmetic) != 0, "GroupNonUniformArithmetic");
        AllowIf((ops & GpuSubgroupOperations.Ballot) != 0, "GroupNonUniformBallot");
        AllowIf((ops & GpuSubgroupOperations.Shuffle) != 0, "GroupNonUniformShuffle");
        AllowIf((ops & GpuSubgroupOperations.ShuffleRelative) != 0, "GroupNonUniformShuffleRelative");
        AllowIf((ops & GpuSubgroupOperations.Clustered) != 0, "GroupNonUniformClustered");
        AllowIf((ops & GpuSubgroupOperations.Quad) != 0, "GroupNonUniformQuad");

        foreach (var e in CoreExtensions)
        {
            _extensions.Add(e);
        }

        if (facts.CooperativeMatrix)
        {
            _extensions.Add("SPV_KHR_cooperative_matrix");
        }

        if (facts.BFloat16)
        {
            _extensions.Add("SPV_KHR_bfloat16");
        }
    }

    void AllowIf(bool condition, string name)
    {
        if (condition)
        {
            Allow(name);
        }
    }

    void Allow(string name)
    {
        var values = CapabilityValues();
        if (!values.TryGetValue(name, out var v))
        {
            throw new InvalidOperationException($"SPIR-V capability {name} is not in the grammar tables");
        }

        _capabilities[v >> 6] |= 1UL << (int)(v & 63);
    }

    static Dictionary<string, uint> CapabilityValues()
    {
        var map = s_capabilityValues;
        if (map is not null)
        {
            return map;
        }

        map = new Dictionary<string, uint>(StringComparer.Ordinal);
        var names = SpirvGrammar.CapabilityNameList.Split(',');
        var values = SpirvGrammar.CapabilityValues;
        for (var i = 0; i < names.Length; i++)
        {
            map[names[i]] = values[i];
        }

        s_capabilityValues = map;
        return map;
    }

    // A cooperative matrix type must be one the device lists (VUID-RuntimeSpirv-OpTypeCooperativeMatrixKHR-08974 and kin): the component
    // type, scope and size in the role (A, B or accumulator) of some listed shape. Drivers do not check: a type that is not listed
    // crashes some of them when the pipeline is compiled.
    void CheckMatrix(in SpirvCooperativeMatrixType m)
    {
        if (m.Rows == 0 || m.Columns == 0)
        {
            return;
        }

        var component = ScalarOf(m);
        var listed = false;
        if (m.Scope == 3 && component is { } t)
        {
            foreach (var s in _matrices)
            {
                listed = m.Use switch
                {
                    0 => s.M == m.Rows && s.K == m.Columns && s.AType == t,
                    1 => s.K == m.Rows && s.N == m.Columns && s.BType == t,
                    2 => s.M == m.Rows && s.N == m.Columns && (s.CType == t || s.ResultType == t),
                    _ => false,
                };
                if (listed)
                {
                    break;
                }
            }
        }

        if (!listed)
        {
            var use = m.Use switch { 0 => "A", 1 => "B", 2 => "accumulator", _ => "unknown-use" };
            var wanted = $"{m.Rows}x{m.Columns} {(component is { } c ? c.ToString() : "unsupported component type")} matrix of use {use}, subgroup scope";
            var offered = _matrices.Count == 0 ? "no shapes" : string.Join(", ", _matrices.Take(8)) + (_matrices.Count > 8 ? ", ..." : "");
            throw new GpuUnsupportedException($"the shader declares a cooperative matrix ({wanted}) that {_adapter} does not list (Vulkan: VK_KHR_cooperative_matrix)",
                "CooperativeMatrixShape", wanted, offered);
        }
    }

    static GpuScalarType? ScalarOf(in SpirvCooperativeMatrixType m)
    {
        if (m.IsFloat)
        {
            return (m.Width, m.FpEncoding) switch
            {
                (16, -1) => GpuScalarType.F16,
                (16, 0) => GpuScalarType.BF16,
                (8, 4214) => GpuScalarType.F8E4M3,
                (8, 4215) => GpuScalarType.F8E5M2,
                (32, -1) => GpuScalarType.F32,
                (64, -1) => GpuScalarType.F64,
                _ => null,
            };
        }

        return (m.Width, m.Signed) switch
        {
            (8, true) => GpuScalarType.I8,
            (8, false) => GpuScalarType.U8,
            (16, true) => GpuScalarType.I16,
            (16, false) => GpuScalarType.U16,
            (32, true) => GpuScalarType.I32,
            (32, false) => GpuScalarType.U32,
            (64, true) => GpuScalarType.I64,
            (64, false) => GpuScalarType.U64,
            _ => null,
        };
    }

    /// <summary>
    /// Checks <paramref name="spirv"/> and returns the entry point to run. Cost is one linear pass over the module plus a dictionary of its
    /// ids; it runs once per shader creation, never per dispatch.
    /// </summary>
    /// <param name="spirv">The module bytes.</param>
    /// <param name="stage">The stage the caller will run.</param>
    /// <param name="entryPoint">The entry point name.</param>
    /// <exception cref="ArgumentException">The module is malformed, or has no entry point of that name for the stage.</exception>
    /// <exception cref="GpuUnsupportedException">The module declares a capability or extension the device did not enable.</exception>
    public SpirvEntryPoint Admit(ReadOnlySpan<byte> spirv, ShaderStage stage, string entryPoint)
    {
        var info = SpirvValidator.Validate(spirv);
        foreach (var capability in info.Capabilities)
        {
            if (capability >= (uint)_capabilities.Length * 64 || (_capabilities[capability >> 6] >> (int)(capability & 63) & 1) == 0)
            {
                var name = SpirvCapabilityNames.Name(capability);
                throw new GpuUnsupportedException($"the shader declares SPIR-V capability {name}, which {_adapter} did not enable (Vulkan: SPIR-V Environment, Capabilities)",
                    name, $"capability {name} enabled on the device", "not enabled");
            }
        }

        foreach (var extension in info.Extensions)
        {
            if (!_extensions.Contains(extension))
            {
                throw new GpuUnsupportedException($"the shader declares SPIR-V extension {extension}, which {_adapter} did not enable (Vulkan: SPIR-V Environment, Extensions)",
                    extension, $"extension {extension} enabled on the device", "not enabled");
            }
        }

        foreach (var m in info.CooperativeMatrices)
        {
            CheckMatrix(m);
        }

        var model = stage switch
        {
            ShaderStage.Vertex => 0u,
            ShaderStage.Pixel => 4u,
            _ => 5u,
        };
        foreach (var e in info.EntryPoints)
        {
            if (e.ExecutionModel == model && string.Equals(e.Name, entryPoint, StringComparison.Ordinal))
            {
                return e;
            }
        }

        throw new ArgumentException($"the module has no {stage} entry point named '{(entryPoint.Length > 64 ? string.Concat(entryPoint.AsSpan(0, 64), "...") : entryPoint)}'", nameof(entryPoint));
    }
}
