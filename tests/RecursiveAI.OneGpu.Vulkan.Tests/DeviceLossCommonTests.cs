namespace RecursiveAI.OneGpu.Vulkan.Tests;

/// <summary>Creates devices that a test may lose, and checks they leave nothing behind. Shared with the browser runner, where each test gets its own device.</summary>
internal static class LossDevices
{
    public static async Task<GpuDevice> CreateAsync()
    {
#if WEB_BACKEND
        return await WebGpu.WebGpu.CreateDeviceAsync();
#else
        await Task.CompletedTask;
        try
        {
            return GpuBackends.CreateDevice(new GpuDeviceOptions { Validation = true, RequireValidation = true });
        }
        catch (GpuUnsupportedException e) when (e.Capability is null && Environment.GetEnvironmentVariable("ONEGPU_REQUIRE_DEVICE") != "1")
        {
            Assert.Skip("no GPU device available: " + e.Message);
            throw;
        }
#endif
    }

    /// <summary>Disposes the device and fails if the validation layer had anything to say. The browser reports the loss itself as a message; that is expected.</summary>
    public static void Finish(GpuDevice d)
    {
        var messages = d.TakeValidationMessages().ToList();
        d.Dispose();
        messages.AddRange(d.TakeValidationMessages());
        messages.RemoveAll(m => m.StartsWith("device lost", StringComparison.Ordinal));
        Assert.True(messages.Count == 0, "validation reported:\n" + string.Join("\n", messages));
    }
}

/// <summary>Device loss as every backend shows it: the simulated loss, plain properties after a loss, and reads that a loss aborts.</summary>
public sealed class DeviceLossCommonTests
{
    [Fact]
    public async Task ValidationMessagesCanBeTakenAfterDisposeWithoutThrowing()
    {
        var d = await LossDevices.CreateAsync();
        var buffer = d.CreateBuffer<uint>([1u, 2, 3, 4]);
        d.WaitIdle();
        Assert.Empty(d.TakeValidationMessages());
        buffer.Dispose();
        d.Dispose();

        // The device is gone, so nothing is flushed, but reading what was buffered is still allowed, twice.
        Assert.Empty(d.TakeValidationMessages());
        Assert.Empty(d.TakeValidationMessages());
        Assert.False(d.IsLost);
        Assert.Null(d.LostError);
        _ = d.Capabilities;
        _ = d.Adapter;
        _ = d.MemoryStats;
        Assert.Throws<ObjectDisposedException>(() => d.BeginCommands());
    }

    [Fact]
    public async Task ASimulatedLossRaisesOnceAndStopsEveryGpuCall()
    {
        var d = await LossDevices.CreateAsync();
        using var buffer = d.CreateBuffer<uint>([1u, 2, 3, 4]);
        var raised = new List<GpuDeviceLostException>();
        var threads = new List<int>();
        d.Lost += (_, e) =>
        {
            raised.Add(e.Error);
            threads.Add(Environment.CurrentManagedThreadId);
        };
        Assert.False(d.IsLost);
        Assert.Null(d.LostError);

        d.SimulateLoss();
        Assert.True(d.IsLost);
        var error = Assert.Single(raised);
        Assert.Equal(GpuDeviceLostReason.Simulated, error.Reason);
        Assert.Equal(Environment.CurrentManagedThreadId, threads[0]);
        Assert.Same(error, d.LostError);

        Assert.Same(error, Assert.Throws<GpuDeviceLostException>(() => d.BeginCommands()));
        Assert.Same(error, Assert.Throws<GpuDeviceLostException>(() => d.CreateBuffer(new BufferDesc(64, BufferUsage.Storage | BufferUsage.CopySource | BufferUsage.CopyDestination))));
        Assert.Same(error, Assert.Throws<GpuDeviceLostException>(d.WaitIdle));
        Assert.Same(error, await Assert.ThrowsAsync<GpuDeviceLostException>(async () => await buffer.ReadAsync(new uint[4])));

        // The browser's own device.lost resolves a moment after destroy(): it must neither raise a second time nor change the reason.
        await Task.Delay(300, TestContext.Current.CancellationToken);
        Assert.Single(raised);
        Assert.Equal(GpuDeviceLostReason.Simulated, d.LostError!.Reason);

        // Subscribers that arrive late are called at once.
        GpuDeviceLostEventArgs? late = null;
        d.Lost += (_, e) => late = e;
        Assert.Same(error, late?.Error);

        buffer.Dispose();
        LossDevices.Finish(d);
    }

    [Fact]
    public async Task PlainPropertiesStayReadableAfterALoss()
    {
        var d = await LossDevices.CreateAsync();
        var backend = d.Backend;
        var adapter = d.Adapter;
        var caps = d.Capabilities;
        d.SimulateLoss();

        Assert.Equal(backend, d.Backend);
        Assert.Equal(adapter, d.Adapter);
        Assert.Equal(caps, d.Capabilities);
        Assert.True(d.IsLost);
        Assert.NotNull(d.LostError);
        _ = d.MemoryStats;
        Assert.NotEmpty(d.Adapter.Name);
        await Task.Delay(100, TestContext.Current.CancellationToken);
        LossDevices.Finish(d);
        Assert.Equal(backend, d.Backend);
        Assert.NotEmpty(d.Adapter.Name);
        Assert.NotNull(d.LostError);
    }

    [Fact]
    public async Task AReadThatTheLossAbortsEndsInTheDeviceLostException()
    {
        var d = await LossDevices.CreateAsync();
        using var buffer = d.CreateBuffer<uint>([1u, 2, 3, 4]);
        using var texture = d.CreateTexture(new TextureDesc(8, 8, GpuFormat.Rgba8Unorm, TextureUsage.CopySource | TextureUsage.CopyDestination | TextureUsage.RenderTarget));
        d.WaitIdle();

        // Started, not awaited: the loss arrives while both reads are pending. A native backend may have finished the read already,
        // so there the read may succeed; whatever it does, it must not fail with anything but the device-lost exception.
        var readBuffer = buffer.ReadAsync(new uint[4]);
        var readTexture = d.ReadTextureAsync(texture, 0, 0, new byte[8 * 8 * 4]);
        d.SimulateLoss();
        foreach (var read in new[] { readBuffer.AsTask(), readTexture.AsTask() })
        {
            try
            {
                await read;
#if WEB_BACKEND
                Assert.Fail("a read pending in the browser when the device was destroyed completed");
#endif
            }
            catch (GpuDeviceLostException e)
            {
                Assert.Same(d.LostError, e);
            }
        }

        buffer.Dispose();
        texture.Dispose();
        LossDevices.Finish(d);
    }
}
