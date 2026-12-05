using System.Diagnostics;

namespace RecursiveAI.OneGpu.Vulkan.Tests;

/// <summary>
/// A lost device is reported, never waited on forever. The Vulkan cases force a loss two legal ways: a submission that waits on a semaphore
/// nobody signals (no progress), and an injected <c>VK_ERROR_DEVICE_LOST</c> from a chosen call (reported). Both leave the real driver healthy,
/// so the validation layer stays clean.
/// </summary>
public sealed class DeviceLossTests
{
    static readonly TimeSpan Short = TimeSpan.FromMilliseconds(400);

    static VulkanDevice Native(GpuFixture gpu)
    {
        if (gpu.Device is not VulkanDevice v)
        {
            Assert.Skip("needs the Vulkan backend");
            throw new InvalidOperationException();
        }

        return v;
    }

    /// <summary>
    /// These bounds say "the call did not wait on the GPU or on a timer". A software adapter shares its CPU cores with the rest of the host, so
    /// a loaded runner can stretch a call that does no waiting at all; there the bound is five times wider, still far below any real wait.
    /// </summary>
    static TimeSpan Bound(GpuDevice d, TimeSpan limit) => d.Adapter.Kind == AdapterKind.Software ? limit * 5 : limit;

    static void SubmitEmpty(GpuDevice d) => d.Submit(d.BeginCommands());

    /// <summary>Every call that needs the GPU fails at once with the stored error.</summary>
    static void AssertEverythingThrowsFast(GpuDevice d, GpuDeviceLostException expected)
    {
        var sw = Stopwatch.StartNew();
        Assert.Same(expected, Assert.Throws<GpuDeviceLostException>(() => d.BeginCommands()));
        Assert.Same(expected, Assert.Throws<GpuDeviceLostException>(() => d.CreateBuffer(new BufferDesc(64, BufferUsage.Storage | BufferUsage.CopySource | BufferUsage.CopyDestination))));
        Assert.Same(expected, Assert.Throws<GpuDeviceLostException>(d.WaitIdle));
        Assert.Same(expected, Assert.Throws<GpuDeviceLostException>(() => d.CreateSampler(new SamplerDesc())));
        Assert.True(sw.Elapsed < Bound(d, TimeSpan.FromSeconds(1)), $"calls on a lost device took {sw.Elapsed}");
    }

    [Fact]
    public void ASubmissionThatNeverFinishesEndsInNoProgress()
    {
        using var gpu = new GpuFixture(Short);
        var d = Native(gpu);
        var raised = new List<(int Thread, GpuDeviceLostException Error, bool IsLost)>();
        d.Lost += (_, e) => raised.Add((Environment.CurrentManagedThreadId, e.Error, d.IsLost));
        Assert.False(d.IsLost);
        Assert.Null(d.LostError);

        d.HangNextSubmission();
        SubmitEmpty(d);
        var sw = Stopwatch.StartNew();
        var ex = Assert.Throws<GpuDeviceLostException>(d.WaitIdle);
        var took = sw.Elapsed;

        Assert.Equal(GpuDeviceLostReason.NoProgress, ex.Reason);
        Assert.Contains("last completed 0", ex.Message);
        Assert.Contains("waiting for 1", ex.Message);
        Assert.Contains("0.4 s", ex.Message);
        Assert.InRange(took, Short, Short + Bound(d, TimeSpan.FromSeconds(3)));
        Assert.True(d.IsLost);
        Assert.Same(ex, d.LostError);

        // Raised once, on the thread that found the loss, with IsLost already true.
        var one = Assert.Single(raised);
        Assert.Equal(Environment.CurrentManagedThreadId, one.Thread);
        Assert.Same(ex, one.Error);
        Assert.True(one.IsLost);

        AssertEverythingThrowsFast(d, ex);
        Assert.Single(raised);

        // Let the held submission finish so the layer sees an orderly shutdown; the loss itself is already recorded.
        d.ReleaseHang();
    }

    [Fact]
    public void ALongQueueOfShortSubmissionsIsNotAHang()
    {
        // The limit is time without a completed submission, not total waiting time: a wait that outlasts the limit while submissions
        // keep finishing must not trip it.
        using var gpu = new GpuFixture(TimeSpan.FromMilliseconds(250));
        var d = Native(gpu);
        using var buffer = d.CreateBuffer<byte>(1 << 20);
        var data = new byte[1 << 20];
        var sw = Stopwatch.StartNew();
        while (sw.Elapsed < TimeSpan.FromMilliseconds(800))
        {
            d.WriteBuffer(buffer.Buffer, 0, data);
            SubmitEmpty(d);
            d.WaitIdle();
        }

        Assert.False(d.IsLost);
    }

    [Theory]
    [InlineData("vkWaitSemaphores")]
    [InlineData("vkQueueSubmit2")]
    [InlineData("vkGetSemaphoreCounterValue")]
    public void ADriverReportedLossBecomesTheSameContract(string call)
    {
        using var gpu = new GpuFixture();
        var d = Native(gpu);
        var raised = 0;
        d.Lost += (_, _) => raised++;

        // A held submission makes the wait really enter the driver, so the injected result is the one the wait reports.
        d.HangNextSubmission();
        d.InjectLostAt = call;
        GpuDeviceLostException ex;
        try
        {
            SubmitEmpty(d);
            ex = Assert.Throws<GpuDeviceLostException>(d.WaitIdle);
        }
        catch (GpuDeviceLostException submitLost)
        {
            ex = submitLost;
        }

        Assert.Equal(GpuDeviceLostReason.Reported, ex.Reason);
        Assert.Equal(call, ex.Operation);
        Assert.Same(ex, d.LostError);
        Assert.Equal(1, raised);
        AssertEverythingThrowsFast(d, ex);
        Assert.Equal(1, raised);
        d.ReleaseHang();
    }

    [Fact]
    public async Task AReadbackWhoseSubmissionFailsLeavesNothingBehind()
    {
        using var gpu = new GpuFixture();
        var d = Native(gpu);
        string[] messages;
        using (var buffer = d.CreateBuffer<uint>(256, BufferUsage.Storage | BufferUsage.CopySource | BufferUsage.CopyDestination))
        {
            d.WaitIdle();
            d.InjectLostAt = "vkQueueSubmit2";
            var destination = new byte[1024];
            await Assert.ThrowsAsync<GpuDeviceLostException>(async () => await d.ReadBufferAsync(buffer.Buffer, 0, destination));
            Assert.True(d.IsLost);
        }

        // The staging memory made for the read is destroyed with the device; a leak would show as a validation message.
        d.Dispose();
        messages = d.TakeValidationMessages();
        Assert.True(messages.Length == 0, "validation layer reported:\n" + string.Join("\n", messages));
    }

    [Fact]
    public void ABlockingReadWhoseSubmissionFailsLeavesNothingBehind()
    {
        using var gpu = new GpuFixture();
        var d = Native(gpu);
        using (var buffer = d.CreateBuffer<uint>(256, BufferUsage.Storage | BufferUsage.CopySource | BufferUsage.CopyDestination))
        {
            d.WaitIdle();
            d.InjectLostAt = "vkQueueSubmit2";
            var destination = new uint[256];
            Assert.Throws<GpuDeviceLostException>(() => buffer.Read(destination));
            Assert.True(d.IsLost);
        }

        // The staging memory of the read is destroyed with the device; a leak would show as a validation message.
        d.Dispose();
        var messages = d.TakeValidationMessages();
        Assert.True(messages.Length == 0, "validation layer reported:\n" + string.Join("\n", messages));
    }

    [Fact]
    public void ASubscriberAddedAfterTheLossIsCalledAtOnce()
    {
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        d.SimulateLoss();
        GpuDeviceLostEventArgs? seen = null;
        var thread = 0;
        d.Lost += (_, e) =>
        {
            seen = e;
            thread = Environment.CurrentManagedThreadId;
        };

        Assert.NotNull(seen);
        Assert.Same(d.LostError, seen!.Error);
        Assert.Equal(Environment.CurrentManagedThreadId, thread);
    }

    [Fact]
    public void AHandlerThatThrowsDoesNotHideTheLossFromTheFailingCall()
    {
        using var gpu = new GpuFixture();
        var d = Native(gpu);
        var second = 0;
        d.Lost += (_, _) => throw new InvalidOperationException("a subscriber bug");
        d.Lost += (_, _) => second++;
        d.InjectLostAt = "vkQueueSubmit2";
        var ex = Assert.Throws<GpuDeviceLostException>(() => SubmitEmpty(d));
        Assert.Equal(GpuDeviceLostReason.Reported, ex.Reason);
        Assert.Equal(1, second);
    }

    [Fact]
    public async Task AReadbackInFlightFaultsItsTaskAndRaisesTheEventOnTheWaiterThread()
    {
        using var gpu = new GpuFixture(Short);
        var d = Native(gpu);
        using var buffer = d.CreateBuffer<uint>([1u, 2, 3, 4]);
        var raisedOn = new TaskCompletionSource<int>(TaskCreationOptions.RunContinuationsAsynchronously);
        d.Lost += (_, _) => raisedOn.TrySetResult(Environment.CurrentManagedThreadId);

        d.HangNextSubmission();
        var result = new uint[4];
        var read = buffer.ReadAsync(result);
        var ex = await Assert.ThrowsAsync<GpuDeviceLostException>(async () => await read);
        Assert.Equal(GpuDeviceLostReason.NoProgress, ex.Reason);
        Assert.Contains("readback", ex.Message);
        var thread = await raisedOn.Task.WaitAsync(TimeSpan.FromSeconds(5), TestContext.Current.CancellationToken);
        Assert.NotEqual(Environment.CurrentManagedThreadId, thread);
        Assert.Same(ex, d.LostError);
        d.ReleaseHang();
    }

    [Fact]
    public async Task SimulatedLossEndsAWaitOnAnotherThread()
    {
        // No limit at all: only the simulated loss can end this wait.
        using var gpu = new GpuFixture(Timeout.InfiniteTimeSpan);
        var d = Native(gpu);
        var raised = 0;
        d.Lost += (_, _) => Interlocked.Increment(ref raised);
        d.HangNextSubmission();
        SubmitEmpty(d);
        var waiting = Task.Run(d.WaitIdle, TestContext.Current.CancellationToken);
        await Task.Delay(300, TestContext.Current.CancellationToken);
        Assert.False(waiting.IsCompleted);

        var sw = Stopwatch.StartNew();
        d.SimulateLoss();
        var ex = await Assert.ThrowsAsync<GpuDeviceLostException>(() => waiting.WaitAsync(TimeSpan.FromSeconds(5), TestContext.Current.CancellationToken));
        Assert.Equal(GpuDeviceLostReason.Simulated, ex.Reason);
        Assert.True(sw.Elapsed < Bound(d, TimeSpan.FromSeconds(2)), $"the wait ended {sw.Elapsed} after the simulated loss");
        Assert.Same(ex, d.LostError);
        Assert.Equal(1, raised);

        d.SimulateLoss();
        Assert.Equal(1, raised);
        AssertEverythingThrowsFast(d, ex);
        d.ReleaseHang();
    }

    [Fact]
    public void DisposingALostDeviceMakesNoWaitOnTheGpu()
    {
        var fixture = new GpuFixture(Short);
        var d = Native(fixture);
        d.HangNextSubmission();
        SubmitEmpty(d);
        Assert.Throws<GpuDeviceLostException>(d.WaitIdle);

        // Let the held work finish so the layer has nothing to say, then count the calls that can block on the GPU across Dispose.
        d.ReleaseHang();
        var before = Volatile.Read(ref d.GpuWaitCalls);
        var sw = Stopwatch.StartNew();
        d.Dispose();
        Assert.Equal(before, Volatile.Read(ref d.GpuWaitCalls));
        Assert.True(sw.Elapsed < Bound(d, TimeSpan.FromSeconds(2)), $"Dispose of a lost device took {sw.Elapsed}");
        Assert.Empty(d.TakeValidationMessages());
        d.Dispose();
    }

    [Fact]
    public void DisposingWhileTheGpuIsStillStuckReturnsAtOnce()
    {
        // The queue is still held when Dispose runs, as after a real hang. A driver may block while it destroys what that queue uses, so the
        // teardown runs on a background thread; Dispose itself returns. The layer complains about objects in use, and its messages about
        // objects it cannot attribute reach other devices' sinks, so this runs only when asked for.
        Assert.SkipUnless(Environment.GetEnvironmentVariable("ONEGPU_TEST_STUCK_DISPOSE") == "1", "set ONEGPU_TEST_STUCK_DISPOSE=1 to run (expected validation noise)");
        var fixture = new GpuFixture(Short);
        var d = Native(fixture);
        d.HangNextSubmission();
        SubmitEmpty(d);
        Assert.Throws<GpuDeviceLostException>(d.WaitIdle);
        var sw = Stopwatch.StartNew();
        d.Dispose();
        Assert.True(sw.Elapsed < Bound(d, TimeSpan.FromSeconds(2)), $"Dispose of a lost device took {sw.Elapsed}");
        d.Dispose();
    }

    [Fact]
    public async Task DisposeFromAnotherThreadWhileTheWaiterThreadIsInTheHandlerReturns()
    {
        using var gpu = new GpuFixture(Short);
        var d = Native(gpu);
        using var buffer = d.CreateBuffer<uint>([1u, 2, 3, 4]);
        var inHandler = new ManualResetEventSlim();
        var handlerThread = 0;
        d.Lost += (_, _) =>
        {
            handlerThread = Environment.CurrentManagedThreadId;
            inHandler.Set();

            // A handler that takes a moment: Dispose runs on the game thread while this is still going.
            Thread.Sleep(500);
        };

        d.HangNextSubmission();
        var read = buffer.ReadAsync(new uint[4]);
        Assert.True(inHandler.Wait(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken), "the waiter thread never found the loss");
        Assert.NotEqual(Environment.CurrentManagedThreadId, handlerThread);

        d.ReleaseHang();
        buffer.Dispose();
        var sw = Stopwatch.StartNew();
        var disposing = Task.Run(d.Dispose, TestContext.Current.CancellationToken);
        await disposing.WaitAsync(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken);
        Assert.True(sw.Elapsed < Bound(d, TimeSpan.FromSeconds(6)), $"Dispose took {sw.Elapsed}");
        await Assert.ThrowsAsync<GpuDeviceLostException>(async () => await read);
    }

    [Fact]
    public async Task ALostHandlerThatDisposesTheDeviceOnTheWaiterThreadDoesNotDeadlock()
    {
        var fixture = new GpuFixture(Short);
        var d = Native(fixture);
        using var buffer = d.CreateBuffer<uint>([1u, 2, 3, 4]);
        var disposed = new TaskCompletionSource<Exception?>(TaskCreationOptions.RunContinuationsAsynchronously);
        d.Lost += (_, _) =>
        {
            try
            {
                d.ReleaseHang();
                d.Dispose();
                disposed.TrySetResult(null);
            }
            catch (Exception e)
            {
                disposed.TrySetResult(e);
            }
        };

        d.HangNextSubmission();
        var read = buffer.ReadAsync(new uint[4]);
        Assert.Null(await disposed.Task.WaitAsync(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken));
        await Assert.ThrowsAsync<GpuDeviceLostException>(async () => await read);
        d.Dispose();
    }

    [Fact]
    public void ALostHandlerThatDisposesTheDeviceInsideTheFailingCallDoesNotDeadlock()
    {
        var fixture = new GpuFixture();
        var d = Native(fixture);
        Exception? inHandler = null;
        d.Lost += (_, _) =>
        {
            try
            {
                d.ReleaseHang();
                d.Dispose();
            }
            catch (Exception e)
            {
                inHandler = e;
            }
        };

        d.InjectLostAt = "vkQueueSubmit2";
        var ex = Assert.Throws<GpuDeviceLostException>(() => SubmitEmpty(d));
        Assert.Equal(GpuDeviceLostReason.Reported, ex.Reason);
        Assert.Null(inHandler);
        d.Dispose();
    }

    [Fact]
    public async Task AnInjectedLossOnTheWaiterThreadThenDisposeFromAnotherThread()
    {
        var fixture = new GpuFixture();
        var d = Native(fixture);
        using var buffer = d.CreateBuffer<uint>([1u, 2, 3, 4]);
        d.HangNextSubmission();
        d.InjectLostAt = "vkWaitSemaphores";
        var read = buffer.ReadAsync(new uint[4]);
        var ex = await Assert.ThrowsAsync<GpuDeviceLostException>(async () => await read);
        Assert.Equal(GpuDeviceLostReason.Reported, ex.Reason);
        Assert.True(d.IsLost);

        d.ReleaseHang();
        await Task.Run(d.Dispose, TestContext.Current.CancellationToken).WaitAsync(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken);
    }

    /// <summary>Prints a result line, and appends it to the file named by ONEGPU_TEST_NOTES when set (a passing test's output is not shown).</summary>
    static void Note(string line)
    {
        Console.WriteLine(line);
        if (Environment.GetEnvironmentVariable("ONEGPU_TEST_NOTES") is { Length: > 0 } path)
        {
            File.AppendAllText(path, line + Environment.NewLine);
        }
    }

    static GpuComputeKernel SpinKernel(GpuDevice d) =>
        d.CreateComputeKernel(new ShaderSource(ShaderStage.Compute, Shaders.Spin.Burn.EntryPoint) { SpirV = Shaders.Spin.Burn.SpirV, Wgsl = Shaders.Spin.Burn.Wgsl, WgslEntryPoint = Shaders.Spin.Burn.WgslEntryPoint, Msl = Shaders.Spin.Burn.Msl, MslFunctionName = Shaders.Spin.Burn.MslFunctionName, Layout = Shaders.Spin.Burn.Layout });

    /// <summary>Records one submission whose single workgroup spins for about <paramref name="passes"/> passes of <paramref name="iterations"/> dependent multiply-adds.</summary>
    static void SubmitSpin(GpuDevice d, GpuComputeKernel kernel, GpuBindGroup group, uint iterations, int passes)
    {
        var enc = d.BeginCommands();
        for (var i = 0; i < passes; i++)
        {
            var pass = enc.BeginComputePass();
            pass.SetPipeline(kernel.Pipeline);
            pass.SetBindGroup(0, group);
            pass.SetPushConstants(0, BitConverter.GetBytes(iterations));
            pass.Dispatch(1);
            pass.EndPass();
        }

        d.Submit(enc);
    }

    /// <summary>
    /// A real GPU hang, made safe: a kernel that is busy for far longer than the limit but ends by itself (a fixed iteration count), so the GPU
    /// always comes back. Runs only when asked for, on a device that may be used for it, and prints what the driver did.
    /// </summary>
    [Fact]
    public async Task ABusyGpuIsGivenUpOnAtTheLimitAndComesBackHealthy()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("ONEGPU_TEST_REAL_HANG") == "1", "set ONEGPU_TEST_REAL_HANG=1 to run (keeps the GPU busy for about 12 s)");
        const double TargetMs = 12000;
        const uint PassIterations = 4_000_000_000;

        // How long one pass of 2^24 iterations takes here, to size the real thing.
        double unitMs;
        using (var calibration = new GpuFixture())
        {
            var c = calibration.Device;
            using var kernel = SpinKernel(c);
            using var result = c.CreateBuffer<float>(64);
            using var group = kernel.CreateBindGroup(c, 0, [BindGroupEntry.ForBuffer(0, result.Buffer)]);
            SubmitSpin(c, kernel, group, 1 << 12, 1);
            c.WaitIdle();
            var sw0 = Stopwatch.StartNew();
            SubmitSpin(c, kernel, group, 1 << 24, 1);
            c.WaitIdle();
            unitMs = sw0.Elapsed.TotalMilliseconds;
        }

        var totalIterations = (long)((1 << 24) * TargetMs / Math.Max(unitMs, 0.05));
        var passes = (int)Math.Max(1, (totalIterations + PassIterations - 1) / PassIterations);
        var iterations = (uint)Math.Min(PassIterations, totalIterations / passes);
        Note($"real hang: 2^24 iterations took {unitMs:0.###} ms; spinning {passes} x {iterations} iterations (about {TargetMs / 1000:0} s)");

        var limit = TimeSpan.FromSeconds(2);
        var fixture = new GpuFixture(limit);
        var d = Native(fixture);
        var kernelHang = SpinKernel(d);
        var resultHang = d.CreateBuffer<float>(64);
        var groupHang = kernelHang.CreateBindGroup(d, 0, [BindGroupEntry.ForBuffer(0, resultHang.Buffer)]);
        var raised = 0;
        d.Lost += (_, _) => Interlocked.Increment(ref raised);

        var total = Stopwatch.StartNew();
        SubmitSpin(d, kernelHang, groupHang, iterations, passes);
        var sw = Stopwatch.StartNew();
        var ex = Assert.Throws<GpuDeviceLostException>(d.WaitIdle);
        var detected = sw.Elapsed;
        Note($"real hang: device lost after {detected.TotalSeconds:0.00} s with reason {ex.Reason}, operation {ex.Operation}: {ex.Message}");
        Assert.Equal(1, raised);
        Assert.InRange(detected, limit, limit + TimeSpan.FromSeconds(3));

        // Dispose of the lost device makes no wait. The kernel is let finish first: destroying objects a running kernel uses is not something to
        // do on a shared GPU.
        d.ReleaseHang();
        Note($"real hang: the GPU finished {total.Elapsed.TotalSeconds:0.0} s after the submission");
        groupHang.Dispose();
        resultHang.Dispose();
        kernelHang.Dispose();
        var waitsBefore = Volatile.Read(ref d.GpuWaitCalls);
        var disposeClock = Stopwatch.StartNew();
        d.Dispose();
        Assert.Equal(waitsBefore, Volatile.Read(ref d.GpuWaitCalls));
        Note($"real hang: Dispose took {disposeClock.Elapsed.TotalMilliseconds:0} ms");

        // The GPU is healthy afterwards: a fresh device runs ordinary work and reads it back.
        using var healthy = new GpuFixture();
        var h = healthy.Device;
        using var data = h.CreateBuffer<uint>([1u, 2, 3, 4]);
        var back = new uint[4];
        await data.ReadAsync(back);
        Assert.Equal(new uint[] { 1, 2, 3, 4 }, back);
        using var kernelOk = SpinKernel(h);
        using var resultOk = h.CreateBuffer<float>(64);
        using var groupOk = kernelOk.CreateBindGroup(h, 0, [BindGroupEntry.ForBuffer(0, resultOk.Buffer)]);
        SubmitSpin(h, kernelOk, groupOk, 1 << 12, 1);
        h.WaitIdle();
    }

    [Fact]
    public void ALostTimeoutOfZeroOrLessIsRejected()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new GpuDeviceOptions { LostTimeout = TimeSpan.Zero });
        Assert.Throws<ArgumentOutOfRangeException>(() => new GpuDeviceOptions { LostTimeout = TimeSpan.FromSeconds(-1) });
        Assert.Equal(Timeout.InfiniteTimeSpan, new GpuDeviceOptions { LostTimeout = Timeout.InfiniteTimeSpan }.LostTimeout);
    }
}
