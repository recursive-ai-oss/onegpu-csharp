using System.Runtime.InteropServices.JavaScript;
using RecursiveAI.OneGpu.Vulkan.Tests.Shaders;

namespace RecursiveAI.OneGpu.Vulkan.Tests;

/// <summary>
/// What only the browser backend can get wrong: the browser reports an invalid size, range or layout asynchronously (or as a script
/// error), so the library has to refuse them itself, before they are recorded.
/// </summary>
public sealed partial class WebBackendTests
{
    [JSImport("globalThis.__addCanvas")]
    private static partial void AddCanvas(string id, int width, int height);

    [JSImport("globalThis.__preferredFormat")]
    private static partial string PreferredFormat();

    const BufferUsage Copy = BufferUsage.Storage | BufferUsage.CopySource | BufferUsage.CopyDestination;

    static GpuComputeKernel AddUintKernel(GpuDevice d) =>
        d.CreateComputeKernel(new ShaderSource(ShaderStage.Compute, VectorAdd.AddUint.EntryPoint) { SpirV = VectorAdd.AddUint.SpirV, Wgsl = VectorAdd.AddUint.Wgsl, WgslEntryPoint = VectorAdd.AddUint.WgslEntryPoint, Msl = VectorAdd.AddUint.Msl, MslFunctionName = VectorAdd.AddUint.MslFunctionName, Layout = VectorAdd.AddUint.Layout });

    [Fact]
    public void TheBrowserThatRunsTheseTestsOffersWebGpu() => Assert.True(WebGpu.WebGpu.IsAvailable);

    [Fact]
    public void ABufferLargerThanTheAdapterAllowsIsRefusedBeforeTheBrowserSeesIt()
    {
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        var max = d.Capabilities.Compute.MaxBufferBytes;
        Assert.True(max > 0);
        var e = Assert.Throws<GpuUnsupportedException>(() => d.CreateBuffer(new BufferDesc(max + 1, Copy)));
        Assert.Equal(nameof(GpuComputeCapabilities.MaxBufferBytes), e.Capability);
    }

    [Fact]
    public void BufferBindingsAreCheckedAgainstTheAlignmentAndTheSizeOfTheBuffer()
    {
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        var alignment = d.Capabilities.Compute.StorageBufferOffsetAlignment;
        Assert.True(alignment > 1);
        using var buffer = d.CreateBuffer(new BufferDesc(1024, Copy));
        using var kernel = AddUintKernel(d);
        using var other = d.CreateBuffer(new BufferDesc(1024, Copy));
        BindGroupEntry[] Entries(ulong offset, ulong size) =>
            [BindGroupEntry.ForBuffer(0, buffer, offset, size), BindGroupEntry.ForBuffer(1, other), BindGroupEntry.ForBuffer(2, other)];

        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => kernel.CreateBindGroup(d, 0, Entries(4, 64))));
        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => kernel.CreateBindGroup(d, 0, Entries(0, 1028))));
        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => kernel.CreateBindGroup(d, 0, Entries(alignment, 1024))));
        using var ok = kernel.CreateBindGroup(d, 0, Entries(alignment, 1024 - alignment));
    }

    [Fact]
    public void DynamicOffsetsThatMoveARangePastItsBufferAreRefusedBeforeThePassRuns()
    {
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        const uint Step = GpuDevice.DynamicOffsetAlignment;
        using var buffer = d.CreateBuffer(new BufferDesc(4 * Step, Copy));
        using var layout = d.CreatePipelineLayout([new ResourceBinding(0, 0, 1, ResourceKind.StorageBuffer, ShaderStage.Compute) { Dynamic = true }]);
        using var group = d.CreateBindGroup(layout, 0, [BindGroupEntry.ForBuffer(0, buffer, Step, Step)]);

        var enc = d.BeginCommands();
        var pass = enc.BeginComputePass();
        pass.SetBindGroup(0, group, [2 * Step]);
        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => pass.SetBindGroup(0, group, [3 * Step])));
        pass.EndPass();
        d.Submit(enc);
        d.WaitIdle();
    }

    [Fact]
    public void ConflictingEntriesForOneBindingAreRefusedAndIdenticalOnesMerge()
    {
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        var storage = new ResourceBinding(0, 2, 1, ResourceKind.StorageBuffer, ShaderStage.Compute);
        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => d.CreatePipelineLayout([storage, storage with { Kind = ResourceKind.ConstantBuffer }])));
        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => d.CreatePipelineLayout([storage, storage with { Dynamic = true }])));
        var count = Record.Exception(() => d.CreatePipelineLayout([storage, storage with { Count = 4 }]));
        Assert.True(count is ArgumentException or GpuUnsupportedException, count?.ToString());

        // The refused layouts left nothing half-recorded: a layout made afterwards works and a repeated entry is one binding.
        using var merged = d.CreatePipelineLayout([storage, storage]);
        using var buffer = d.CreateBuffer(new BufferDesc(256, Copy));
        using var group = d.CreateBindGroup(merged, 0, [BindGroupEntry.ForBuffer(2, buffer)]);
    }

    [Fact]
    public void TimestampSetsAreRefusedBecauseTheBackendReportsNoTimestamps()
    {
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        Assert.False(d.Capabilities.Timestamps);
        var e = Assert.Throws<GpuUnsupportedException>(() => d.CreateTimestampSet(4));
        Assert.Equal(nameof(GpuCapabilities.Timestamps), e.Capability);
    }

    [Fact]
    public void ASwapchainOnACanvasThatDoesNotExistIsRefusedWithATypedError()
    {
        using var gpu = new GpuFixture();
        Assert.Throws<GpuUnsupportedException>(() => gpu.Device.CreateSwapchain(SurfaceSource.Canvas("no-such-canvas"), new SwapchainDesc(64, 64)));
    }

    [Fact]
    public void ASwapchainReportsTheFormatTheBrowserPrefersForCanvases()
    {
        using var gpu = new GpuFixture();
        AddCanvas("format-canvas", 32, 32);
        using var swapchain = gpu.Device.CreateSwapchain(SurfaceSource.Canvas("format-canvas"), new SwapchainDesc(32, 32));
        var expected = PreferredFormat() == "bgra8unorm" ? GpuFormat.Bgra8Unorm : GpuFormat.Rgba8Unorm;
        Assert.Equal(expected, swapchain.Format);

        // A canvas keeps nothing between frames and has no damage presents: age 0, a whole-image present, no copy within a texture.
        Assert.Equal(0, swapchain.BufferAge);
        Assert.False(swapchain.SupportsDamage);
        using var plain = gpu.Device.CreateTexture(new TextureDesc(8, 8, GpuFormat.Rgba8Unorm, TextureUsage.CopySource | TextureUsage.CopyDestination));
        var enc = gpu.Device.BeginCommands();
        Assert.Throws<GpuUnsupportedException>(() => enc.CopyTextureRegion(plain, new GpuRect(0, 0, 2, 2), 4, 4));
        gpu.Device.Submit(enc);

        // The image is not acquired: on Chrome's software adapter, presenting makes every later read of the page fail (see docs/compute.md).
    }

    [Fact]
    public async Task ABindGroupSetBeforeAPipelineWithAnEquivalentLayoutStillApplies()
    {
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        using var first = AddUintKernel(d);
        using var second = AddUintKernel(d);
        using var ba = d.CreateBuffer<uint>([1u, 2, 3, 4]);
        using var bb = d.CreateBuffer<uint>([10u, 20, 30, 40]);
        using var bs = d.CreateBuffer<uint>(4);
        using var group = first.CreateBindGroup(d, 0, [BindGroupEntry.ForBuffer(0, ba.Buffer), BindGroupEntry.ForBuffer(1, bb.Buffer), BindGroupEntry.ForBuffer(2, bs.Buffer)]);

        // The group was made for the first kernel's pipeline layout and is used with the second one's, which declares the same entries
        // for that set (Vulkan's set compatibility); it is set before the pipeline, so it must be carried over when the pipeline is set.
        var enc = d.BeginCommands();
        var pass = enc.BeginComputePass();
        pass.SetBindGroup(0, group);
        pass.SetPipeline(second.Pipeline);
        pass.SetPushConstants(0, BitConverter.GetBytes(4u));
        pass.Dispatch(1);
        pass.EndPass();
        d.Submit(enc);
        var sum = new uint[4];
        await bs.ReadAsync(sum);
        Assert.Equal(new uint[] { 11, 22, 33, 44 }, sum);
    }

    [Fact]
    public async Task AnObjectDisposedWhileTwoEncodersAreOpenSurvivesUntilBothAreSubmitted()
    {
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        var kernel = AddUintKernel(d);
        using var ba = d.CreateBuffer<uint>([1u, 2, 3, 4]);
        using var bb = d.CreateBuffer<uint>([10u, 20, 30, 40]);
        using var bs = d.CreateBuffer<uint>(4);
        var group = kernel.CreateBindGroup(d, 0, [BindGroupEntry.ForBuffer(0, ba.Buffer), BindGroupEntry.ForBuffer(1, bb.Buffer), BindGroupEntry.ForBuffer(2, bs.Buffer)]);

        // Encoder A records a dispatch with the kernel and its group, both are disposed, and encoder B is submitted before A. The
        // browser fails A's submission if the pipeline was destroyed when B went in.
        var a = d.BeginCommands();
        var pass = a.BeginComputePass();
        pass.SetPipeline(kernel.Pipeline);
        pass.SetBindGroup(0, group);
        pass.SetPushConstants(0, BitConverter.GetBytes(4u));
        pass.Dispatch(1);
        pass.EndPass();
        group.Dispose();
        kernel.Dispose();
        var b = d.BeginCommands();
        d.Submit(b);
        d.Submit(a);
        var sum = new uint[4];
        await bs.ReadAsync(sum);
        Assert.Equal(new uint[] { 11, 22, 33, 44 }, sum);
    }
}
