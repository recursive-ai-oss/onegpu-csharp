using System.Diagnostics;
using RecursiveAI.OneGpu.Vulkan.Tests.Shaders;

namespace RecursiveAI.OneGpu.Vulkan.Tests;

/// <summary>
/// Hostile sizes, offsets, lifetimes and objects from another device are refused with a typed exception before any driver call, so the
/// validation layer (which these tests run under) has nothing to report and the process survives.
/// </summary>
public sealed class HostileArgumentTests
{
    const BufferUsage Copy = BufferUsage.Storage | BufferUsage.CopySource | BufferUsage.CopyDestination;

    [Fact]
    public void OffsetsAndLengthsThatWrapAreRefused()
    {
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        using var buffer = d.CreateBuffer(new BufferDesc(256, Copy));
        using var other = d.CreateBuffer(new BufferDesc(256, Copy));
        var data = new byte[64];

        foreach (var offset in new[] { 257UL, ulong.MaxValue, ulong.MaxValue - 31, 1UL << 63 })
        {
            Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => d.WriteBuffer(buffer, offset, data)));
            Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => d.ReadBuffer(buffer, offset, data)));
            Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => d.WriteBuffer(buffer, offset, [])));
            var enc = d.BeginCommands();
            Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => enc.CopyBuffer(buffer, offset, other, 0, 16)));
            Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => enc.CopyBuffer(buffer, 0, other, offset, 16)));
            d.Submit(enc);
        }

        var wrapping = d.BeginCommands();
        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => wrapping.CopyBuffer(buffer, 16, other, 0, ulong.MaxValue - 8)));
        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => wrapping.CopyBuffer(buffer, 0, other, 0, 257)));
        d.Submit(wrapping);

        // A range that fits still works, including the whole buffer.
        d.WriteBuffer(buffer, 192, data);
        d.ReadBuffer(buffer, 192, data);
        d.WaitIdle();
    }

    [Fact]
    public void ABufferLargerThanTheDeviceCanHoldIsRefusedBeforeTheDriverSeesIt()
    {
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        foreach (var size in new[] { 1UL << 40, 1UL << 62, ulong.MaxValue })
        {
            var e = Record.Exception(() => d.CreateBuffer(new BufferDesc(size, Copy)));
            Assert.True(e is GpuUnsupportedException or GpuOutOfMemoryException, $"size {size}: {e}");
        }

        // The limit is reported, and it is not above what the device's memory could ever hold.
        var limit = d.Capabilities.Compute.MaxBufferBytes;
        Assert.InRange(limit, 1UL, 1UL << 50);
        Assert.IsType<GpuUnsupportedException>(Record.Exception(() => d.CreateBuffer(new BufferDesc(limit + 1, Copy))));

        // A texture whose level 0 alone is far above any heap is refused the same way.
        var texture = Record.Exception(() => d.CreateTexture(new TextureDesc(d.Capabilities.MaxTextureSize, d.Capabilities.MaxTextureSize, GpuFormat.Rgba32Float, TextureUsage.Sampled | TextureUsage.CopyDestination)));
        Assert.True(texture is null || texture is GpuUnsupportedException or GpuOutOfMemoryException, texture?.ToString());
    }

    [Fact]
    public void ADisposedBufferIsRefusedEverywhere()
    {
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        var buffer = d.CreateBuffer(new BufferDesc(256, Copy));
        using var live = d.CreateBuffer(new BufferDesc(256, Copy));
        buffer.Dispose();
        var data = new byte[16];

        Assert.Throws<ObjectDisposedException>(() => d.WriteBuffer(buffer, 0, data));
        Assert.Throws<ObjectDisposedException>(() => d.ReadBuffer(buffer, 0, data));
        var enc = d.BeginCommands();
        Assert.Throws<ObjectDisposedException>(() => enc.CopyBuffer(buffer, 0, live, 0, 16));
        Assert.Throws<ObjectDisposedException>(() => enc.CopyBuffer(live, 0, buffer, 0, 16));
        d.Submit(enc);

        using var kernel = FillKernel(d);
        Assert.Throws<ObjectDisposedException>(() => kernel.CreateBindGroup(d, 0, [BindGroupEntry.ForBuffer(0, buffer)]));
        buffer.Dispose();
    }

    [Fact]
    public void ADisposedTypedBufferIsRefused()
    {
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        var typed = d.CreateBuffer<uint>(16);
        typed.Dispose();
        Assert.Throws<ObjectDisposedException>(() => typed.Write(new uint[4]));
        Assert.Throws<ObjectDisposedException>(() => typed.Read(new uint[4]));
    }

    [Fact]
    public void ADisposedDeviceRefusesEveryCallWithoutEndingTheProcess()
    {
        var d = TestDevices.OrSkip(() => GpuBackends.CreateDevice(new GpuDeviceOptions { Validation = true, RequireValidation = true }));
        var buffer = d.CreateBuffer(new BufferDesc(256, Copy));
        var enc = d.BeginCommands();
        buffer.Dispose();
        d.Dispose();

        Assert.Throws<ObjectDisposedException>(() => d.CreateBuffer(new BufferDesc(256, Copy)));
        Assert.Throws<ObjectDisposedException>(() => d.CreateSampler(new SamplerDesc()));
        Assert.Throws<ObjectDisposedException>(d.BeginCommands);
        Assert.Throws<ObjectDisposedException>(() => d.Submit(enc));
        Assert.Throws<ObjectDisposedException>(d.WaitIdle);
        Assert.Throws<ObjectDisposedException>(() => d.WriteBuffer(buffer, 0, new byte[4]));
        Assert.Throws<ObjectDisposedException>(() => d.ReadBuffer(buffer, 0, new byte[4]));
        d.Dispose();
    }

    [Fact]
    public void ObjectsOfAnotherDeviceAreRefused()
    {
        using var first = new GpuFixture();
        using var second = new GpuFixture();
        var a = first.Device;
        var b = second.Device;
        using var fromA = a.CreateBuffer(new BufferDesc(256, Copy));
        using var fromB = b.CreateBuffer(new BufferDesc(256, Copy));
        var data = new byte[16];

        Assert.Throws<ArgumentException>(() => b.WriteBuffer(fromA, 0, data));
        Assert.Throws<ArgumentException>(() => b.ReadBuffer(fromA, 0, data));
        var enc = b.BeginCommands();
        Assert.Throws<ArgumentException>(() => enc.CopyBuffer(fromA, 0, fromB, 0, 16));
        Assert.Throws<ArgumentException>(() => enc.CopyBuffer(fromB, 0, fromA, 0, 16));
        b.Submit(enc);

        // Commands recorded by one device are not submitted to another.
        var recorded = a.BeginCommands();
        Assert.Throws<ArgumentException>(() => b.Submit(recorded));
        a.Submit(recorded);

        using var kernel = FillKernel(b);
        Assert.Throws<ArgumentException>(() => kernel.CreateBindGroup(b, 0, [BindGroupEntry.ForBuffer(0, fromA)]));
        using var foreignKernel = FillKernel(a);
        using var foreignGroup = foreignKernel.CreateBindGroup(a, 0, [BindGroupEntry.ForBuffer(0, fromA)]);
        var pass = b.BeginCommands().BeginComputePass();
        Assert.Throws<ArgumentException>(() => pass.SetBindGroup(0, foreignGroup));
        Assert.Throws<ArgumentException>(() => pass.SetPipeline(foreignKernel.Pipeline));
        pass.EndPass();
    }

    [Fact]
    public void DispatchCountsAboveTheDeviceLimitAreRefusedOnTheHost()
    {
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        var limit = d.Capabilities.Compute.MaxWorkgroupCount;
        Assert.True(limit > 0);
        var enc = d.BeginCommands();
        var pass = enc.BeginComputePass();
        if (limit < uint.MaxValue)
        {
            Assert.IsType<GpuUnsupportedException>(Record.Exception(() => pass.Dispatch(limit + 1)));
            Assert.IsType<GpuUnsupportedException>(Record.Exception(() => pass.Dispatch(1, limit + 1)));
            Assert.IsType<GpuUnsupportedException>(Record.Exception(() => pass.Dispatch(1, 1, limit + 1)));
        }

        Assert.IsType<GpuUnsupportedException>(Record.Exception(() => pass.Dispatch(uint.MaxValue, uint.MaxValue, uint.MaxValue)));

        // A refused dispatch is not counted as recorded.
        Assert.Equal(0u, enc.DispatchCount);
        pass.EndPass();
        d.Submit(enc);
    }

    [Fact]
    public void BindRangesAreCheckedWhenTheGroupIsMade()
    {
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        using var buffer = d.CreateBuffer(new BufferDesc(1024, Copy));
        using var kernel = FillKernel(d);
        var alignment = d.Capabilities.Compute.StorageBufferOffsetAlignment;
        Assert.True(alignment > 1);

        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => kernel.CreateBindGroup(d, 0, [BindGroupEntry.ForBuffer(0, buffer, 1, 64)])));
        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => kernel.CreateBindGroup(d, 0, [BindGroupEntry.ForBuffer(0, buffer, alignment / 2 + 1, 4)])));
        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => kernel.CreateBindGroup(d, 0, [BindGroupEntry.ForBuffer(0, buffer, 0, 1028)])));
        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => kernel.CreateBindGroup(d, 0, [BindGroupEntry.ForBuffer(0, buffer, 512, ulong.MaxValue - 256)])));
        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => kernel.CreateBindGroup(d, 0, [BindGroupEntry.ForBuffer(0, buffer, ulong.MaxValue - alignment + 1, 4)])));
        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => kernel.CreateBindGroup(d, 0, [BindGroupEntry.ForBuffer(0, buffer, 1024, 0)])));

        // Aligned ranges inside the buffer, and the whole buffer, still bind.
        using var whole = kernel.CreateBindGroup(d, 0, [BindGroupEntry.ForBuffer(0, buffer)]);
        using var tail = kernel.CreateBindGroup(d, 0, [BindGroupEntry.ForBuffer(0, buffer, alignment, 1024 - alignment)]);
        using var rest = kernel.CreateBindGroup(d, 0, [BindGroupEntry.ForBuffer(0, buffer, alignment, 0)]);
    }

    [Fact]
    public void DynamicOffsetsThatMoveARangePastItsBufferAreRefused()
    {
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        const uint Step = GpuDevice.DynamicOffsetAlignment;
        using var buffer = d.CreateBuffer(new BufferDesc(4 * Step, Copy));
        using var layout = d.CreatePipelineLayout([new ResourceBinding(0, 0, 1, ResourceKind.StorageBuffer, ShaderStage.Compute) { Dynamic = true }]);
        using var group = d.CreateBindGroup(layout, 0, [BindGroupEntry.ForBuffer(0, buffer, Step, Step)]);

        var enc = d.BeginCommands();
        var pass = enc.BeginComputePass();
        pass.SetBindGroup(0, group, [0]);
        pass.SetBindGroup(0, group, [2 * Step]);
        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => pass.SetBindGroup(0, group, [3 * Step])));
        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => pass.SetBindGroup(0, group, [uint.MaxValue - Step + 1])));
        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => pass.SetBindGroup(0, group, [])));
        pass.EndPass();
        d.Submit(enc);
        d.WaitIdle();
    }

    [Fact]
    public void ManyEncodersBegunAndNeverSubmittedDoNotHangTheCaller()
    {
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        using var scratch = d.CreateBuffer(new BufferDesc(256, Copy));
        using var other = d.CreateBuffer(new BufferDesc(256, Copy));
        var sw = Stopwatch.StartNew();

        // Begun and abandoned without recording: no backend may run out of anything.
        for (var i = 0; i < 2000; i++)
        {
            _ = d.BeginCommands();
        }

        // Recording keeps a command buffer, so a backend may refuse with a typed error once its limit is reached, but never blocks.
        var refused = 0;
        for (var i = 0; i < 200; i++)
        {
            var e = Record.Exception(() => d.BeginCommands().CopyBuffer(scratch, 0, other, 0, 64));
            if (e is not null)
            {
                Assert.IsType<GpuUnsupportedException>(e);
                refused++;
            }
        }

        // A blocked caller would wait indefinitely; the bound only has to be longer than 2200 calls take on a busy software adapter.
        Assert.True(sw.Elapsed < TimeSpan.FromMinutes(5), $"{sw.Elapsed}, {refused} refused");
    }

    [Fact]
    public void MetalSourceThatIsNotUtf8IsRefused()
    {
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        if (d.Backend != GpuBackend.Metal)
        {
            return;
        }

        var bad = new byte[] { 0xff, 0xfe, 0xc0, 0x80, 0xed, 0xa0, 0x80 };
        var e = Record.Exception(() => d.CreateShader(new ShaderSource(ShaderStage.Compute, "main") { Msl = bad, MslFunctionName = "main" }));
        Assert.IsAssignableFrom<ArgumentException>(e);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void DisposingAfterASimulatedLossNeverDestroysWhatTheGpuStillUses(bool letItFinishFirst)
    {
        // The loss is only flagged: the GPU keeps running the kernel. Dispose has to wait for it (or, when it finished long ago, still look
        // at the queue so the layer and the driver know) before the buffer, pipeline and descriptors go.
        var d = TestDevices.OrSkip(() => GpuBackends.CreateDevice(new GpuDeviceOptions { Validation = true, RequireValidation = true }));
        var kernel = SpinKernel(d);
        var result = d.CreateBuffer<float>(64);
        var group = kernel.CreateBindGroup(d, 0, [BindGroupEntry.ForBuffer(0, result.Buffer)]);

        // How long 2^22 iterations take here, to size a submission of about 600 ms.
        Submit(d, kernel, group, 1 << 22);
        d.WaitIdle();
        var sw = Stopwatch.StartNew();
        Submit(d, kernel, group, 1 << 22);
        d.WaitIdle();
        var unit = Math.Max(sw.Elapsed.TotalMilliseconds, 0.05);
        var iterations = (uint)Math.Min(4_000_000_000.0, (1 << 22) * 600.0 / unit);

        Submit(d, kernel, group, iterations);
        sw.Restart();
        d.SimulateLoss();
        Assert.True(d.IsLost);
        if (letItFinishFirst)
        {
            // Nothing in the library looks at the queue meanwhile: the submission finishes unseen.
            Thread.Sleep(1500);
        }

        group.Dispose();
        result.Dispose();
        kernel.Dispose();
        var messages = d.TakeValidationMessages();
        d.Dispose();
        messages = [.. messages, .. d.TakeValidationMessages()];
        Assert.True(messages.Length == 0, "validation layer reported:\n" + string.Join("\n", messages));
        // Metal's command buffers retain the resources they use, so Dispose has nothing to wait for there.
        if (!letItFinishFirst && d.Backend == GpuBackend.Vulkan)
        {
            Assert.True(sw.Elapsed > TimeSpan.FromMilliseconds(300), $"Dispose returned after {sw.Elapsed}, before the submission could have finished");
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ObjectsDisposedAfterTheDeviceKeepItAliveUntilTheLastIsGone(bool letItFinishFirst)
    {
        // The device is disposed first (after a simulated loss, with a kernel still running), the buffer, bind group and kernel after it.
        // The driver device must outlive all of them: destroying it earlier is a validation error (objects still alive at vkDestroyDevice).
        var d = TestDevices.OrSkip(() => GpuBackends.CreateDevice(new GpuDeviceOptions { Validation = true, RequireValidation = true }));
        var kernel = SpinKernel(d);
        var result = d.CreateBuffer<float>(64);
        var group = kernel.CreateBindGroup(d, 0, [BindGroupEntry.ForBuffer(0, result.Buffer)]);
        Submit(d, kernel, group, 1 << 22);
        d.WaitIdle();
        var sw = Stopwatch.StartNew();
        Submit(d, kernel, group, 1 << 22);
        d.WaitIdle();
        var iterations = (uint)Math.Min(4_000_000_000.0, (1 << 22) * 600.0 / Math.Max(sw.Elapsed.TotalMilliseconds, 0.05));
        Submit(d, kernel, group, iterations);
        d.SimulateLoss();
        if (letItFinishFirst)
        {
            Thread.Sleep(1500);
        }

        d.Dispose();
        var early = d.TakeValidationMessages();
        group.Dispose();
        result.Dispose();
        kernel.Dispose();
        if (!letItFinishFirst)
        {
            // The teardown thread waits for the kernel, then frees what was released meanwhile and the device last.
            Thread.Sleep(3000);
        }

        // The device was lost, so teardown is silent: no leak lines, and the validation layer has nothing to say either.
        var messages = early.Concat(d.TakeValidationMessages()).ToArray();
        Assert.True(messages.Length == 0, "unexpected messages:\n" + string.Join("\n", messages));
    }

    static void Submit(GpuDevice d, GpuComputeKernel kernel, GpuBindGroup group, uint iterations)
    {
        var enc = d.BeginCommands();
        var pass = enc.BeginComputePass();
        pass.SetPipeline(kernel.Pipeline);
        pass.SetBindGroup(0, group);
        pass.SetPushConstants(0, BitConverter.GetBytes(iterations));
        pass.Dispatch(1);
        pass.EndPass();
        d.Submit(enc);
    }

    static GpuComputeKernel SpinKernel(GpuDevice d) =>
        d.CreateComputeKernel(new ShaderSource(ShaderStage.Compute, Spin.Burn.EntryPoint) { SpirV = Spin.Burn.SpirV, Wgsl = Spin.Burn.Wgsl, WgslEntryPoint = Spin.Burn.WgslEntryPoint, Msl = Spin.Burn.Msl, MslFunctionName = Spin.Burn.MslFunctionName, Layout = Spin.Burn.Layout });

    static GpuComputeKernel FillKernel(GpuDevice d) =>
        d.CreateComputeKernel(new ShaderSource(ShaderStage.Compute, BufferFill.CSMain.EntryPoint) { SpirV = BufferFill.CSMain.SpirV, Wgsl = BufferFill.CSMain.Wgsl, WgslEntryPoint = BufferFill.CSMain.WgslEntryPoint, Msl = BufferFill.CSMain.Msl, MslFunctionName = BufferFill.CSMain.MslFunctionName, Layout = BufferFill.CSMain.Layout });
}
