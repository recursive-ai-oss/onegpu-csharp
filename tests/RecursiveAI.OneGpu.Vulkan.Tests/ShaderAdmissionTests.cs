using RecursiveAI.OneGpu.Tests;

namespace RecursiveAI.OneGpu.Vulkan.Tests;

/// <summary>
/// What may reach the driver's shader compiler: a module the specification calls invalid, one that uses a capability the device did not
/// enable, or a full-subgroup pipeline whose workgroup is not whole subgroups is refused with a typed error, and the validation layer
/// (which the fixture requires to stay silent) never sees it.
/// </summary>
public sealed class ShaderAdmissionTests
{
    // SPIR-V is the Vulkan backend's input; Metal and WebGPU take MSL and WGSL, so these tests have nothing to say there.
    static GpuFixture Open()
    {
        var gpu = new GpuFixture();
        if (gpu.Device.Backend != GpuBackend.Vulkan)
        {
            gpu.Dispose();
            Assert.Skip("SPIR-V is the Vulkan backend's input");
        }

        return gpu;
    }

    [Fact]
    public void AModuleThatIsOnlyAHeaderIsRefusedBeforeTheDriver()
    {
        using var gpu = Open();
        var header = new SpirvModules().ToBytes(1);
        Assert.Throws<ArgumentException>(() => gpu.Device.CreateShader(ShaderStage.Compute, header, "main"));
    }

    [Fact]
    public void AModuleCutInTheMiddleOfAnInstructionIsRefusedBeforeTheDriver()
    {
        using var gpu = Open();
        var good = SpirvModules.Compute();
        Assert.Throws<ArgumentException>(() => gpu.Device.CreateShader(ShaderStage.Compute, good.AsSpan(0, good.Length - 12), "main"));
        Assert.Throws<ArgumentException>(() => gpu.Device.CreateShader(ShaderStage.Compute, good.AsSpan(0, 28), "main"));
    }

    [Fact]
    public void AWellFormedModuleBecomesAShaderAndANameItDoesNotHaveIsRefused()
    {
        using var gpu = Open();
        var module = SpirvModules.Compute("run");
        using (var shader = gpu.Device.CreateShader(ShaderStage.Compute, module, "run"))
        {
            Assert.Equal("run", shader.EntryPoint);
        }

        Assert.Throws<ArgumentException>(() => gpu.Device.CreateShader(ShaderStage.Compute, module, "main"));
        Assert.Throws<ArgumentException>(() => gpu.Device.CreateShader(ShaderStage.Vertex, module, "run"));
    }

    [Fact]
    public void ACapabilityNoDeviceEnablesIsRefusedByName()
    {
        using var gpu = Open();

        // Tessellation (capability 3) needs a feature this library never switches on.
        var e = Assert.Throws<GpuUnsupportedException>(() => gpu.Device.CreateShader(ShaderStage.Compute, SpirvModules.Compute(capabilities: [3]), "main"));
        Assert.Equal("Tessellation", e.Capability);
        Assert.Contains("did not enable", e.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void AnExtensionTheDeviceDoesNotOfferIsRefusedByName()
    {
        using var gpu = Open();
        var e = Assert.Throws<GpuUnsupportedException>(() => gpu.Device.CreateShader(ShaderStage.Compute, SpirvModules.Compute(extensions: ["SPV_NV_mesh_shader"]), "main"));
        Assert.Equal("SPV_NV_mesh_shader", e.Capability);
    }

    [Fact]
    public void CooperativeMatrixIsAcceptedOnlyWhereTheDeviceEnabledIt()
    {
        using var gpu = Open();
        var features = gpu.Device.Capabilities.Compute.ShaderFeatures;
        if ((features & OneShader.Reflection.DeviceFeatures.CooperativeMatrix) != 0 && (features & OneShader.Reflection.DeviceFeatures.VulkanMemoryModel) != 0)
        {
            // Cooperative matrices need the Vulkan memory model (CooperativeMatrixKHR, VulkanMemoryModel, extension SPV_KHR_cooperative_matrix).
            var accepted = SpirvModules.Compute(capabilities: [6022, 5345], extensions: ["SPV_KHR_cooperative_matrix", "SPV_KHR_vulkan_memory_model"], memoryModel: 3);
            using var shader = gpu.Device.CreateShader(ShaderStage.Compute, accepted, "main");
            return;
        }

        var module = SpirvModules.Compute(capabilities: [6022], extensions: ["SPV_KHR_cooperative_matrix"]);
        var e = Assert.Throws<GpuUnsupportedException>(() => gpu.Device.CreateShader(ShaderStage.Compute, module, "main"));
        Assert.Equal("CooperativeMatrixKHR", e.Capability);
    }

    [Fact]
    public void ACooperativeMatrixShapeTheDeviceDoesNotListIsRefusedBeforeTheDriver()
    {
        // A 3x7 matrix is a shape no device lists. Some drivers crash compiling a pipeline with a matrix type they do not list.
        using var gpu = Open();
        var e = Assert.Throws<GpuUnsupportedException>(() => gpu.Device.CreateShader(ShaderStage.Compute, SpirvModules.CooperativeMatrix(3, 7, 0), "main"));
        Assert.True(e.Capability is "CooperativeMatrixKHR" or "CooperativeMatrixShape" or "VulkanMemoryModel", e.Capability);
    }

    [Fact]
    public void FullSubgroupsNeedAWorkgroupOfWholeSubgroups()
    {
        using var gpu = Open();
        var d = gpu.Device;
        if (!d.Capabilities.Compute.FullSubgroups)
        {
            Assert.Skip("the device cannot run full subgroups");
        }

        var size = d.Capabilities.Compute.SubgroupSize;
        using var layout = d.CreatePipelineLayout([]);

        // One lane per workgroup is never a whole subgroup (the size is at least 4 on every Vulkan device).
        using (var narrow = d.CreateShader(ShaderStage.Compute, SpirvModules.Compute(localSizeX: 1), "main"))
        {
            var e = Assert.Throws<GpuUnsupportedException>(() => d.CreateComputePipeline(new ComputePipelineDesc { Layout = layout, Compute = narrow, RequireFullSubgroups = true }));
            Assert.Equal("FullSubgroups", e.Capability);

            // Without the request the same shader is fine.
            using var plain = d.CreateComputePipeline(new ComputePipelineDesc { Layout = layout, Compute = narrow });
        }

        using var whole = d.CreateShader(ShaderStage.Compute, SpirvModules.Compute(localSizeX: size * 2), "main");
        using var full = d.CreateComputePipeline(new ComputePipelineDesc { Layout = layout, Compute = whole, RequireFullSubgroups = true });
    }
}
