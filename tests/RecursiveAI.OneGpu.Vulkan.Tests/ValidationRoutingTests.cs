namespace RecursiveAI.OneGpu.Vulkan.Tests;

/// <summary>
/// Devices in one process share a Vulkan instance and its one message callback, so each message has to be sent to the device it concerns,
/// including what the layer says while a device is destroyed.
/// </summary>
public sealed class ValidationRoutingTests
{
    static GpuDevice Create()
    {
        try
        {
            return GpuBackends.CreateDevice(new GpuDeviceOptions { Validation = true, RequireValidation = true });
        }
        catch (GpuUnsupportedException e) when (e.Capability is null && Environment.GetEnvironmentVariable("ONEGPU_REQUIRE_DEVICE") != "1")
        {
            Assert.Skip("no GPU device available: " + e.Message);
            throw;
        }
    }

    [Fact]
    public void ABufferNeverDisposedIsDestroyedWithItsDeviceAndItsLaterDisposeDoesNothing()
    {
        var a = Create();
        var b = Create();
        var held = a.CreateBuffer<uint>(64);
        using var fine = b.CreateBuffer<uint>(64);
        a.WaitIdle();

        // Device teardown destroys what the caller left behind, in order, so the layer has nothing to report; the device itself lists the leak.
        a.Dispose();
        Assert.Contains("buffer", Assert.Single(a.TakeValidationMessages()), StringComparison.Ordinal);
        Assert.Empty(b.TakeValidationMessages());
        held.Dispose();
        held.Dispose();
        Assert.Empty(a.TakeValidationMessages());
        Assert.Empty(b.TakeValidationMessages());
        fine.Dispose();
        b.Dispose();
        Assert.Empty(b.TakeValidationMessages());
    }

    [Fact]
    public void DevicesDisposedWithLiveBuffersGiveTheirMemoryBack()
    {
        // Each cycle leaves a large buffer undisposed; if teardown kept the device alive, device memory would run out within the loop.
        var probe = Create();
        var size = Math.Min(1UL << 30, probe.Capabilities.Compute.MaxBufferBytes / 2);
        probe.Dispose();
        for (var i = 0; i < 50; i++)
        {
            var d = Create();
            var big = d.CreateBuffer(new BufferDesc(size, BufferUsage.Storage | BufferUsage.CopyDestination));
            using var small = d.CreateBuffer<uint>(256);
            d.WaitIdle();
            d.Dispose();
            Assert.Equal(2, d.TakeValidationMessages().Length);
            big.Dispose();
        }
    }

    [Fact]
    public void TwoDevicesDisposedBeforeTheirBuffersEndCleanInAnyOrder()
    {
        var a = Create();
        var b = Create();
        var bufferA = a.CreateBuffer<uint>(64);
        var bufferB = b.CreateBuffer<uint>(128);
        b.Dispose();
        a.Dispose();
        bufferA.Dispose();
        bufferB.Dispose();
        Assert.Single(a.TakeValidationMessages());
        Assert.Single(b.TakeValidationMessages());
    }
}
