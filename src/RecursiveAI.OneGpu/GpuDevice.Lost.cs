namespace RecursiveAI.OneGpu;

public abstract partial class GpuDevice
{
    /// <summary>The environment variable that sets the default <see cref="GpuDeviceOptions.LostTimeout"/>, in seconds; <c>0</c> or <c>inf</c> waits without a limit.</summary>
    internal const string LostTimeoutVariable = "ONEGPU_DEVICE_LOST_TIMEOUT";

    /// <summary>How long a wait for the GPU may see no submission finish before the device counts as lost, when nothing else says.</summary>
    internal static readonly TimeSpan DefaultLostTimeout = TimeSpan.FromSeconds(10);

    readonly object _lostGate = new();
    volatile GpuDeviceLostException? _lostError;
    EventHandler<GpuDeviceLostEventArgs>? _lost;
    bool _lostRaised;

    /// <summary>
    /// True once the device has been lost (the driver reset it, the GPU was removed, no submission finished for
    /// <see cref="GpuDeviceOptions.LostTimeout"/>, or <see cref="SimulateLoss"/> was called). It never goes back to false: make a new device.
    /// Safe to read from any thread. It is set before <see cref="Lost"/> is raised.
    /// </summary>
    public bool IsLost => _lostError is not null;

    /// <summary>The exception that describes the loss, or null while the device is working. Safe to read from any thread.</summary>
    public GpuDeviceLostException? LostError => _lostError;

    /// <summary>
    /// Raised once, when the device is lost, on the thread that found the loss: the thread inside the failing call, the thread that
    /// finishes asynchronous readbacks, or the browser's main thread. A handler added after the loss is called at once, on the adding thread,
    /// so a subscriber never misses the signal. Keep handlers short and do not call back into the lost device except to
    /// <see cref="Dispose"/> it. An exception thrown by a handler is swallowed; it never replaces the <see cref="GpuDeviceLostException"/>
    /// the failing call throws.
    /// </summary>
    public event EventHandler<GpuDeviceLostEventArgs>? Lost
    {
        add
        {
            if (value is null)
            {
                return;
            }

            bool late;
            lock (_lostGate)
            {
                late = _lostRaised;
                if (!late)
                {
                    _lost += value;
                }
            }

            if (late)
            {
                Invoke(value, _lostError!);
            }
        }

        remove
        {
            lock (_lostGate)
            {
                _lost -= value;
            }
        }
    }

    /// <summary>
    /// Marks the device lost as if the driver had reported it: <see cref="IsLost"/> and <see cref="LostError"/> are set,
    /// <see cref="Lost"/> is raised once on the calling thread, a wait in progress on another thread ends with the exception, and every later
    /// call that needs the GPU throws <see cref="GpuDeviceLostException"/> with <see cref="GpuDeviceLostReason.Simulated"/>.
    /// <see cref="Dispose"/> still works: it waits for work still running on the GPU only up to the no-progress limit, then leaves the teardown to a background thread. For testing a consumer's device-loss handling. Does nothing if the
    /// device is already lost. Safe to call from any thread.
    /// </summary>
    public void SimulateLoss() => OnSimulateLoss();

    /// <summary>What <see cref="SimulateLoss"/> does; the browser backend also destroys its device.</summary>
    internal virtual void OnSimulateLoss() => MarkLost(new GpuDeviceLostException("the device loss was simulated", "SimulateLoss", GpuDeviceLostReason.Simulated));

    /// <summary>
    /// Records a loss and raises <see cref="Lost"/> if this is the first one. Returns the exception that describes the loss: the given one for
    /// the first report, the stored one for later reports, so every caller throws the same error.
    /// </summary>
    internal GpuDeviceLostException MarkLost(GpuDeviceLostException error)
    {
        EventHandler<GpuDeviceLostEventArgs>? handlers;
        lock (_lostGate)
        {
            if (_lostError is { } first)
            {
                return first;
            }

            _lostError = error;
            _lostRaised = true;
            handlers = _lost;
            _lost = null;
        }

        if (handlers is not null)
        {
            foreach (var h in handlers.GetInvocationList())
            {
                Invoke((EventHandler<GpuDeviceLostEventArgs>)h, error);
            }
        }

        return error;
    }

    void Invoke(EventHandler<GpuDeviceLostEventArgs> handler, GpuDeviceLostException error)
    {
        try
        {
            handler(this, new GpuDeviceLostEventArgs(error));
        }
        catch (Exception)
        {
            // A subscriber's bug must not hide the loss from the call that found it.
        }
    }

    volatile bool _disposedFlag;

    /// <summary>Called by a backend's <c>Dispose</c> once it no longer lets the device be used; every later call is refused.</summary>
    internal void MarkDisposed() => _disposedFlag = true;

    /// <summary>True once the backend has started tearing the device down; objects released after that are left to the teardown.</summary>
    internal bool IsDeviceDisposed => _disposedFlag;

    /// <summary>Throws when the device was disposed, or the stored loss, if any. Every method that needs the GPU calls this first.</summary>
    /// <exception cref="ObjectDisposedException">The device was disposed.</exception>
    /// <exception cref="GpuDeviceLostException">The device is lost.</exception>
    internal void ThrowIfLost()
    {
        if (_disposedFlag)
        {
            throw new ObjectDisposedException(GetType().Name, "the device was disposed");
        }

        if (_lostError is { } e)
        {
            throw e;
        }
    }

    /// <summary>The no-progress limit in effect: the option, else the environment variable, else ten seconds on hardware and none on a software adapter. <see cref="Timeout.InfiniteTimeSpan"/> means none.</summary>
    internal static TimeSpan ResolveLostTimeout(TimeSpan? option, AdapterKind kind = AdapterKind.Other)
    {
        if (option is { } o)
        {
            if (o != Timeout.InfiniteTimeSpan && o <= TimeSpan.Zero)
            {
                throw new ArgumentOutOfRangeException(nameof(option), "LostTimeout must be positive or Timeout.InfiniteTimeSpan");
            }

            return o;
        }

        var text = Environment.GetEnvironmentVariable(LostTimeoutVariable);
        if (string.IsNullOrWhiteSpace(text))
        {
            // A software driver has no channel to reset, so a long silence there is slow work, not a lost device; a false loss is permanent.
            return kind == AdapterKind.Software ? Timeout.InfiniteTimeSpan : DefaultLostTimeout;
        }

        text = text.Trim();
        if (text.Equals("inf", StringComparison.OrdinalIgnoreCase) || text.Equals("infinity", StringComparison.OrdinalIgnoreCase))
        {
            return Timeout.InfiniteTimeSpan;
        }

        if (!double.TryParse(text, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var seconds) || double.IsNaN(seconds) || seconds < 0)
        {
            throw new GpuUnsupportedException($"{LostTimeoutVariable} must be a number of seconds, 0 or inf, not '{text}'");
        }

        return seconds == 0 || seconds > TimeSpan.MaxValue.TotalSeconds / 2 ? Timeout.InfiniteTimeSpan : TimeSpan.FromSeconds(seconds);
    }
}

/// <summary>Why a device was lost, see <see cref="GpuDeviceLostException.Reason"/>.</summary>
public enum GpuDeviceLostReason
{
    /// <summary>The cause is not known.</summary>
    Unknown = 0,

    /// <summary>The graphics API reported the loss (Vulkan <c>VK_ERROR_DEVICE_LOST</c>, a Metal device-removed error, WebGPU's <c>unknown</c> reason): a driver reset, a GPU fault or a removed GPU.</summary>
    Reported = 1,

    /// <summary>No submission finished within <see cref="GpuDeviceOptions.LostTimeout"/> while a call waited for the GPU.</summary>
    NoProgress = 2,

    /// <summary>The device was destroyed on purpose, for example <c>GPUDevice.destroy()</c> in the browser.</summary>
    Destroyed = 3,

    /// <summary>The loss was requested by <see cref="GpuDevice.SimulateLoss"/>.</summary>
    Simulated = 4,
}

/// <summary>Data for <see cref="GpuDevice.Lost"/>.</summary>
public sealed class GpuDeviceLostEventArgs : EventArgs
{
    /// <summary>Creates the event data.</summary>
    /// <param name="error">The exception that describes the loss.</param>
    public GpuDeviceLostEventArgs(GpuDeviceLostException error)
    {
        ArgumentNullException.ThrowIfNull(error);
        Error = error;
    }

    /// <summary>The exception that describes the loss; the same one every later call throws.</summary>
    public GpuDeviceLostException Error { get; }
}
