using System.Runtime.InteropServices.JavaScript;
using RecursiveAI.OneGpu.WebGpu;

namespace RecursiveAI.OneGpu.Vulkan.Tests;

/// <summary>The browser's own ways to lose a device: <c>GPUDevice.destroy()</c> and a crashed GPU process.</summary>
public sealed partial class DeviceLossWebTests
{
    [JSImport("globalThis.__crashEnabled")]
    private static partial bool CrashEnabled();

    [JSImport("globalThis.__lossTestReady")]
    private static partial void Ready();

    [Fact]
    public async Task ADeviceDestroyedByThePageIsReportedAsDestroyedAndAbortsPendingReads()
    {
        var d = await LossDevices.CreateAsync();
        using var buffer = d.CreateBuffer<uint>([1u, 2, 3, 4]);
        var raised = new TaskCompletionSource<GpuDeviceLostException>(TaskCreationOptions.RunContinuationsAsynchronously);
        var count = 0;
        d.Lost += (_, e) =>
        {
            count++;
            raised.TrySetResult(e.Error);
        };
        d.WaitIdle();

        // GPUDevice.destroy() itself, not SimulateLoss: the loss arrives only through device.lost, with reason "destroyed".
        var read = buffer.ReadAsync(new uint[4]).AsTask();
        var texture = d.CreateTexture(new TextureDesc(4, 4, GpuFormat.Rgba8Unorm, TextureUsage.CopySource | TextureUsage.RenderTarget));
        var readTexture = d.ReadTextureAsync(texture, 0, 0, new byte[4 * 4 * 4]).AsTask();
        Js.DestroyDevice(((WebGpuDevice)d).Context);

        var error = await raised.Task.WaitAsync(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken);
        Assert.Equal(GpuDeviceLostReason.Destroyed, error.Reason);
        Assert.Contains("destroyed", error.Message);
        Assert.Equal("GPUDevice.lost", error.Operation);
        Assert.True(d.IsLost);
        Assert.Same(error, d.LostError);

        // Neither a JavaScript AbortError nor a generic exception: the pending reads end with the device-lost exception.
        Assert.Same(error, await Assert.ThrowsAsync<GpuDeviceLostException>(() => read.WaitAsync(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken)));
        Assert.Same(error, await Assert.ThrowsAsync<GpuDeviceLostException>(() => readTexture.WaitAsync(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken)));
        Assert.Same(error, await Assert.ThrowsAsync<GpuDeviceLostException>(async () => await buffer.ReadAsync(new uint[4])));
        Assert.Same(error, Assert.Throws<GpuDeviceLostException>(() => d.BeginCommands()));
        Assert.Equal(1, count);

        buffer.Dispose();
        texture.Dispose();
        LossDevices.Finish(d);
    }

    [Fact]
    public async Task GpuProcessCrashIsReportedAsALoss()
    {
        Assert.SkipUnless(CrashEnabled(), "needs tools/web/gpu-crash.mjs to crash the browser's GPU process");
        var d = await LossDevices.CreateAsync();
        using var buffer = d.CreateBuffer<uint>([1u, 2, 3, 4]);
        var raised = new TaskCompletionSource<GpuDeviceLostException>(TaskCreationOptions.RunContinuationsAsynchronously);
        var count = 0;
        d.Lost += (_, e) =>
        {
            count++;
            raised.TrySetResult(e.Error);
        };

        Ready();
        var error = await raised.Task.WaitAsync(TimeSpan.FromSeconds(60), TestContext.Current.CancellationToken);
        Results.Notes.Add($"GPU process crash: reason {error.Reason}, message: {error.Message}");
        Assert.Equal(GpuDeviceLostReason.Reported, error.Reason);
        Assert.True(d.IsLost);
        Assert.Same(error, Assert.Throws<GpuDeviceLostException>(() => d.BeginCommands()));
        Assert.Same(error, await Assert.ThrowsAsync<GpuDeviceLostException>(async () => await buffer.ReadAsync(new uint[4])));
        Assert.Equal(1, count);

        buffer.Dispose();
        LossDevices.Finish(d);
    }
}
