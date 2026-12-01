using RecursiveAI.OneGpu.Metal;
using RecursiveAI.OneGpu.Metal.Interop;

namespace RecursiveAI.OneGpu.Vulkan.Tests;

/// <summary>Checks that only exist on the Metal backend: presenting to a layer, and that API validation really is on.</summary>
public sealed class MetalTests
{
    /// <summary>
    /// MTLCommandBufferError values (Apple's Metal documentation): deviceRemoved (11) and accessRevoked (4) mean the device is unusable; the rest
    /// fail one command buffer. A device cannot be made to produce these on demand, so the mapping is checked on its own.
    /// </summary>
    [Theory]
    [InlineData(1, false)]
    [InlineData(2, false)]
    [InlineData(3, false)]
    [InlineData(4, true)]
    [InlineData(7, false)]
    [InlineData(8, false)]
    [InlineData(9, false)]
    [InlineData(11, true)]
    [InlineData(12, false)]
    public void OnlyDeviceRemovedAndAccessRevokedLoseTheDevice(int code, bool lost)
    {
        var failure = new GpuCommandFailedException("a command buffer failed", GpuCommandFailure.Unknown, code);
        Assert.Equal(lost, MetalDevice.IsDeviceLoss(failure));
        if (lost)
        {
            var error = MetalDevice.ToLost(failure);
            Assert.Equal(GpuDeviceLostReason.Reported, error.Reason);
            Assert.Contains("a command buffer failed", error.Message);
        }
    }

    [Fact]
    public void PresentsToALayerWithoutAWindow()
    {
        Assert.SkipUnless(GpuBackends.Selected == GpuBackend.Metal && GpuBackends.IsAvailable, "needs the Metal backend");
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        var layer = MetalGpu.CreateDetachedLayer();
        try
        {
            using var swapchain = d.CreateSwapchain(SurfaceSource.MetalLayer(layer), new SwapchainDesc(32, 16));
            Assert.Equal(GpuFormat.Bgra8Unorm, swapchain.Format);
            for (var frame = 0; frame < 4; frame++)
            {
                Assert.Equal(AcquireStatus.Ready, swapchain.TryAcquire(out var back));
                var enc = d.BeginCommands();
                enc.BeginRenderPass(ColorAttachment.Clear(back, 1, 0, 0, 1)).EndPass();
                d.Submit(enc);
                var pixels = new byte[32 * 16 * 4];
                d.ReadTexture(back, 0, 0, pixels);

                // Bgra8: blue, green, red, alpha.
                Assert.Equal(new byte[] { 0, 0, 255, 255 }, pixels[..4]);
                swapchain.Present();
            }

            swapchain.Resize(16, 8);
            Assert.Equal(AcquireStatus.Ready, swapchain.TryAcquire(out var small));
            Assert.Equal((16u, 8u), (small.Width, small.Height));
            swapchain.Present();
            swapchain.Resize(0, 0);
            Assert.Equal(AcquireStatus.Skipped, swapchain.TryAcquire(out _));
        }
        finally
        {
            Objc.objc_release(layer);
        }
    }

    [Fact]
    public void ValidationIsActive()
    {
        Assert.SkipUnless(GpuBackends.Selected == GpuBackend.Metal && GpuBackends.IsAvailable, "needs the Metal backend");
        using var gpu = new GpuFixture();
        Assert.True(MetalGpu.IsValidationActive(gpu.Device));
    }

    /// <summary>The GPU clock ticks at a rate the device reports; a tick is the finest step a timestamp can show.</summary>
    [Fact]
    public void TimestampClockTicksAtAPlausibleRate()
    {
        Assert.SkipUnless(GpuBackends.Selected == GpuBackend.Metal && GpuBackends.IsAvailable, "needs the Metal backend");
        using var gpu = new GpuFixture();
        var d = (MetalDevice)gpu.Device;
        Assert.True(d.Capabilities.Timestamps);
        using var set = d.CreateTimestampSet(2);
        var tick = d.NanosecondsPerTick;
        Console.WriteLine($"timestamp resolution on {d.Adapter.Name}: one GPU tick = {tick:F4} ns");
        Assert.InRange(tick, 0.5, 100.0);
    }
}
