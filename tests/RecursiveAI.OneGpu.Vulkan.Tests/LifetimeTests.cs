using RecursiveAI.OneGpu.Vulkan.Tests.Shaders;

namespace RecursiveAI.OneGpu.Vulkan.Tests;

/// <summary>Buffer creation rules, upload staging limits, object labels and when disposed objects are really destroyed.</summary>
public sealed class LifetimeTests
{
    [Fact]
    public void UploadStagingStaysWithinItsBudgetHoweverMuchABurstWrites()
    {
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        var budget = GpuDevice.StagingBudgetBytes;
        using var target = d.CreateBuffer(new BufferDesc(budget * 2, BufferUsage.Storage | BufferUsage.CopySource | BufferUsage.CopyDestination));

        // Each write is a quarter of the budget, larger than one staging chunk; a burst of them used to be given a buffer each.
        var data = new byte[budget / 4];
        for (var i = 0; i < data.Length; i++)
        {
            data[i] = (byte)(i * 31);
        }

        for (var round = 0; round < 3; round++)
        {
            for (var i = 0; i < 8; i++)
            {
                d.WriteBuffer(target, (ulong)i * (ulong)data.Length, data);
                Assert.True(d.MemoryStats.StagingBytes <= budget, $"staging held {d.MemoryStats.StagingBytes} bytes after write {i}");
            }
        }

        var back = new byte[data.Length];
        d.ReadBuffer(target, (ulong)data.Length * 7, back);
        Assert.Equal(data, back);
    }

    [Fact]
    public void ABufferCreatedFromDataWithoutCopyDestinationIsRefusedAndLeavesNothingBehind()
    {
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        var before = d.MemoryStats.Allocations;
        Assert.Throws<ArgumentException>(() => d.CreateBuffer<uint>([1u, 2u, 3u], BufferUsage.Storage));
        d.WaitIdle();
        Assert.Equal(before, d.MemoryStats.Allocations);
    }

    [Fact]
    public void ABufferWithNoUsageIsRefused()
    {
        using var gpu = new GpuFixture();
        Assert.Throws<ArgumentException>(() => gpu.Device.CreateBuffer(new BufferDesc(256, BufferUsage.None)));
        Assert.Throws<ArgumentException>(() => gpu.Device.CreateBuffer<uint>(16, BufferUsage.None));
    }

    [Fact]
    public void PipelinesReadBackTheLabelTheyWereCreatedWith()
    {
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        using var cs = d.CreateShader(new ShaderSource(ShaderStage.Compute, StorageImage.CSMain.EntryPoint) { SpirV = StorageImage.CSMain.SpirV, Wgsl = StorageImage.CSMain.Wgsl, WgslEntryPoint = StorageImage.CSMain.WgslEntryPoint, Msl = StorageImage.CSMain.Msl, MslFunctionName = StorageImage.CSMain.MslFunctionName, Layout = StorageImage.CSMain.Layout });
        using var vs = d.CreateShader(new ShaderSource(ShaderStage.Vertex, StorageImage.VSMain.EntryPoint) { SpirV = StorageImage.VSMain.SpirV, Wgsl = StorageImage.VSMain.Wgsl, WgslEntryPoint = StorageImage.VSMain.WgslEntryPoint, Msl = StorageImage.VSMain.Msl, MslFunctionName = StorageImage.VSMain.MslFunctionName, Layout = StorageImage.VSMain.Layout });
        using var ps = d.CreateShader(new ShaderSource(ShaderStage.Pixel, StorageImage.PSMain.EntryPoint) { SpirV = StorageImage.PSMain.SpirV, Wgsl = StorageImage.PSMain.Wgsl, WgslEntryPoint = StorageImage.PSMain.WgslEntryPoint, Msl = StorageImage.PSMain.Msl, MslFunctionName = StorageImage.PSMain.MslFunctionName, Layout = StorageImage.PSMain.Layout });
        using var computeLayout = d.CreatePipelineLayout([new ResourceBinding(0, 0, 1, ResourceKind.StorageTexture, ShaderStage.Compute)]);
        using var drawLayout = d.CreatePipelineLayout([new ResourceBinding(1, 0, 1, ResourceKind.SampledTexture, ShaderStage.Pixel)]);
        using var compute = d.CreateComputePipeline(new ComputePipelineDesc { Layout = computeLayout, Compute = cs, Label = "fill" });
        using var graphics = d.CreateGraphicsPipeline(new GraphicsPipelineDesc { Layout = drawLayout, Vertex = vs, Pixel = ps, ColorTargets = [new ColorTargetState(GpuFormat.Rgba8Unorm)], Label = "draw" });
        Assert.Equal("fill", compute.Label);
        Assert.Equal("draw", graphics.Label);
    }

    [Fact]
    public void AnObjectNeverDisposedIsNamedInTheMessagesOfItsDeviceAfterDispose()
    {
        var d = TestDevices.OrSkip(() => GpuBackends.CreateDevice(new GpuDeviceOptions { Validation = true, RequireValidation = true }));
        var other = TestDevices.OrSkip(() => GpuBackends.CreateDevice(new GpuDeviceOptions { Validation = true, RequireValidation = true }));
        var kept = d.CreateBuffer(new BufferDesc(256, BufferUsage.Storage) { Label = "forgotten" });
        using var fine = d.CreateBuffer<uint>(16);
        fine.Dispose();
        d.WaitIdle();
        d.Dispose();
        var messages = d.TakeValidationMessages();
        var one = Assert.Single(messages);
        Assert.Contains("buffer", one, StringComparison.Ordinal);
        Assert.Contains("forgotten", one, StringComparison.Ordinal);
        Assert.Empty(d.TakeValidationMessages());
        Assert.Empty(other.TakeValidationMessages());
        kept.Dispose();
        other.Dispose();
    }

    [Fact]
    public void ALostDeviceDisposedWithUndisposedObjectsListsNoLeaks()
    {
        var d = TestDevices.OrSkip(() => GpuBackends.CreateDevice(new GpuDeviceOptions { Validation = true, RequireValidation = true }));
        var kept = d.CreateBuffer(new BufferDesc(256, BufferUsage.Storage) { Label = "forgotten" });
        d.WaitIdle();
        d.SimulateLoss();
        d.Dispose();
        Assert.Empty(d.TakeValidationMessages());
        kept.Dispose();
    }

    [Fact]
    public void AGoneWindowIsRecognisedFromTheSurfaceQueryResult()
    {
        Assert.True(VulkanSwapchain.IsSurfaceGone(Interop.VkResult.ErrorSurfaceLost, false));
        Assert.True(VulkanSwapchain.IsSurfaceGone(Interop.VkResult.ErrorInitializationFailed, true));
        Assert.False(VulkanSwapchain.IsSurfaceGone(Interop.VkResult.ErrorInitializationFailed, false));
        Assert.False(VulkanSwapchain.IsSurfaceGone(Interop.VkResult.Success, true));
    }

    [Fact]
    public void AnObjectDisposedWhileAnEncoderIsOpenSurvivesUntilThatEncoderIsSubmitted()
    {
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        var source = d.CreateBuffer(new BufferDesc(256, BufferUsage.CopySource));
        using var destination = d.CreateBuffer(new BufferDesc(256, BufferUsage.CopyDestination));

        // A records a copy from the buffer, the buffer is disposed, then B is submitted and finishes first. The buffer may not be destroyed
        // before A, which still uses it, has been submitted and has run.
        var a = d.BeginCommands();
        a.CopyBuffer(source, 0, destination, 0, 256);
        source.Dispose();
        var b = d.BeginCommands();
        d.Submit(b);
        d.WaitIdle();
        d.Submit(a);
        d.WaitIdle();
    }
}
