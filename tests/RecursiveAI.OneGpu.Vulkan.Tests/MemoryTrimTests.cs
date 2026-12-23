namespace RecursiveAI.OneGpu.Vulkan.Tests;

public sealed class MemoryTrimTests
{
    const ulong Mb = 1UL << 20;

    [Fact]
    public void MemoryGrowsWithUseInsteadOfStartingAtTheLargestBlock()
    {
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        var start = d.MemoryStats.ReservedBytes;
        using var buffer = d.CreateBuffer(new BufferDesc(64 * 1024, BufferUsage.Storage | BufferUsage.CopyDestination));
        d.WriteBuffer(buffer, 0, new byte[64 * 1024]);
        d.Submit(d.BeginCommands());
        d.WaitIdle();

        // One small upload takes one small staging chunk and one small block, not a 64 MB block per memory type.
        var used = d.MemoryStats.ReservedBytes;
        // Metal counts what every device of the process holds, so the total can also fall here when an earlier test's memory is freed.
        Assert.True(used <= start + 16 * Mb, $"a 64 KB upload grew the device's memory by {((double)used - start) / Mb} MB");
    }

    [Fact]
    public void TrimMemoryGivesBackIdleStagingAndEmptyBlocks()
    {
        // Metal makes a staging buffer per transfer and frees it when the transfer ends, and the system owns every other allocation, so
        // an idle Metal device holds nothing a trim could give back (TrimMemory documents that it does nothing there).
        Assert.SkipUnless(GpuBackends.Selected == GpuBackend.Vulkan, "only Vulkan keeps idle staging and empty blocks");
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        using var buffer = d.CreateBuffer(new BufferDesc(6 * Mb, BufferUsage.Storage | BufferUsage.CopyDestination | BufferUsage.CopySource));
        var data = new byte[6 * Mb];
        data.AsSpan().Fill(7);
        d.WriteBuffer(buffer, 0, data);
        d.Submit(d.BeginCommands());
        var back = new byte[6 * Mb];
        d.ReadBuffer(buffer, 0, back);
        Assert.Equal(data, back);
        d.WaitIdle();

        var before = d.MemoryStats;
        Assert.True(before.StagingBytes > 0);
        d.TrimMemory();
        var after = d.MemoryStats;
        Assert.Equal(0UL, after.StagingBytes);
        Assert.True(after.ReservedBytes + 6 * Mb <= before.ReservedBytes, $"reserved {before.ReservedBytes} -> {after.ReservedBytes}");
        Assert.Equal(1, after.Allocations);

        // The buffer still works, and the pools grow again on demand.
        Array.Clear(back);
        d.ReadBuffer(buffer, 0, back);
        Assert.Equal(data, back);
        d.WriteBuffer(buffer, 0, data);
        d.Submit(d.BeginCommands());
        d.ReadBuffer(buffer, 0, back);
        Assert.Equal(data, back);
    }

    [Fact]
    public void TrimMemoryIsSafeWithWorkInFlight()
    {
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        using var buffer = d.CreateBuffer(new BufferDesc(1 * Mb, BufferUsage.Storage | BufferUsage.CopyDestination | BufferUsage.CopySource));
        var data = new byte[1 * Mb];
        for (var i = 0; i < 40; i++)
        {
            data.AsSpan().Fill((byte)i);
            d.WriteBuffer(buffer, 0, data);
            d.TrimMemory();
            d.Submit(d.BeginCommands());
            d.TrimMemory();
        }

        var back = new byte[1 * Mb];
        d.ReadBuffer(buffer, 0, back);
        Assert.Equal((byte)39, back[1234]);
        d.TrimMemory();
    }

    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    [InlineData(-2)]
    public void SwapchainImageCountOtherThanDefaultTwoOrThreeIsRefused(int count)
    {
        using var gpu = new GpuFixture();
        Assert.Throws<ArgumentOutOfRangeException>(() => gpu.Device.CreateSwapchain(SurfaceSource.X11(0, 0), new SwapchainDesc(10, 10) { ImageCount = count }));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(2)]
    [InlineData(3)]
    public void SwapchainHonoursTheRequestedImageCount(int requested)
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("DISPLAY") is { Length: > 0 }, "needs an X server (run under Xvfb)");
        var display = Xlib.XOpenDisplay(0);
        Assert.NotEqual(0, display);
        var window = Xlib.XCreateSimpleWindow(display, Xlib.XRootWindow(display, Xlib.XDefaultScreen(display)), 0, 0, 160, 100, 0, 0, 0);
        Xlib.XMapWindow(display, window);
        Xlib.XSync(display, 0);
        try
        {
            using var gpu = new GpuFixture();
            var d = gpu.Device;
            GpuSwapchain swapchain;
            try
            {
                swapchain = d.CreateSwapchain(SurfaceSource.X11(display, window), new SwapchainDesc(160, 100) { ImageCount = requested });
            }
            catch (GpuUnsupportedException e)
            {
                Assert.Skip(e.Message);
                return;
            }

            using var owned = swapchain;

            // The surface's own minimum and maximum win over the request, so the count is reported rather than assumed: never less than
            // asked, never more than the default makes (one above the surface's minimum, at least 3, so at most 4 on today's drivers).
            Assert.InRange(swapchain.ImageCount, requested == 0 ? 3 : requested, 4);

            Assert.Equal(AcquireStatus.Ready, swapchain.TryAcquire(out var back));
            var enc = d.BeginCommands();
            enc.BeginRenderPass(ColorAttachment.Clear(back, 0, 0, 1, 1)).EndPass();
            d.Submit(enc);
            swapchain.Present();
        }
        finally
        {
            Xlib.XDestroyWindow(display, window);
            Xlib.XCloseDisplay(display);
        }
    }
}
