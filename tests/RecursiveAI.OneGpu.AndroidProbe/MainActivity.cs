using System.Runtime.InteropServices;
using System.Text;
using Android.App;
using Android.Content.PM;
using Android.OS;
using Android.Runtime;
using Android.Views;
using Android.Widget;
using Activity = Android.App.Activity;

namespace RecursiveAI.OneGpu.AndroidProbe;

/// <summary>Runs the checks once the surface exists, writes the report to the screen and the log, and draws the triangle into the window.</summary>
[Activity(Name = "ai.recursive.onegpu.probe.MainActivity", MainLauncher = true, Exported = true,
    ConfigurationChanges = ConfigChanges.Orientation | ConfigChanges.ScreenSize | ConfigChanges.ScreenLayout)]
public sealed class MainActivity : Activity, ISurfaceHolderCallback
{
    const string Tag = "onegpu";

    readonly object _lock = new();
    TextView _text = null!;
    GpuDevice? _device;
    GpuSwapchain? _swapchain;
    nint _window;

    protected override void OnCreate(Bundle? savedInstanceState)
    {
        base.OnCreate(savedInstanceState);
        var root = new LinearLayout(this) { Orientation = Android.Widget.Orientation.Vertical };
        _text = new TextView(this) { TextSize = 10 };
        var scroll = new ScrollView(this);
        scroll.AddView(_text);
        var surface = new SurfaceView(this);
        surface.Holder!.AddCallback(this);
        root.AddView(scroll, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MatchParent, 0, 1));
        root.AddView(surface, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MatchParent, 0, 1));
        SetContentView(root);
    }

    public void SurfaceCreated(ISurfaceHolder holder)
    {
    }

    public void SurfaceChanged(ISurfaceHolder holder, [GeneratedEnum] Android.Graphics.Format format, int width, int height)
    {
        var report = new StringBuilder();
        lock (_lock)
        {
            report.AppendLine($"Android {Build.VERSION.Release} (API {(int)Build.VERSION.SdkInt}), {Build.Manufacturer} {Build.Model}, {RuntimeInformation.ProcessArchitecture}");
            Checks.Step("device", () =>
            {
                if (_device is null)
                {
                    // Validation is used when the app carries the layer's library; without it the device is made all the same.
                    _device = GpuBackends.CreateDevice(new GpuDeviceOptions { ApplicationName = "onegpu probe", Validation = true });
                    Checks.Run(_device, report);
                }

                return "ok";
            }, report);
            if (_device is { } device)
            {
                Checks.Step("surface", () => Present(device, holder, width, height), report);
                foreach (var message in device.TakeValidationMessages())
                {
                    report.AppendLine(message);
                }
            }
            else
            {
                report.AppendLine(GpuBackends.UnavailableReason);
            }
        }

        foreach (var line in report.ToString().Split('\n'))
        {
            Android.Util.Log.Info(Tag, line);
        }

        Android.Util.Log.Info(Tag, "done");
        _text.Text = report.ToString();
    }

    string Present(GpuDevice device, ISurfaceHolder holder, int width, int height)
    {
        if (_swapchain is null)
        {
            _window = ANativeWindow_fromSurface(JNIEnv.Handle, holder.Surface!.Handle);
            _swapchain = device.CreateSwapchain(SurfaceSource.Android(_window), new SwapchainDesc((uint)width, (uint)height));
        }
        else
        {
            _swapchain.Resize((uint)width, (uint)height);
        }

        var presented = 0;
        for (var frame = 0; frame < 30; frame++)
        {
            if (_swapchain.TryAcquire(out var backbuffer) != AcquireStatus.Ready)
            {
                continue;
            }

            Checks.Draw(device, backbuffer);
            _swapchain.Present();
            presented++;
        }

        return $"{(presented > 0 ? "ok" : "FAILED")} {presented} frames, {_swapchain.Width}x{_swapchain.Height} {_swapchain.Format}, {_swapchain.ImageCount} images";
    }

    public void SurfaceDestroyed(ISurfaceHolder holder)
    {
        lock (_lock)
        {
            _swapchain?.Dispose();
            _swapchain = null;
            if (_window != 0)
            {
                ANativeWindow_release(_window);
                _window = 0;
            }
        }
    }

    protected override void OnDestroy()
    {
        lock (_lock)
        {
            _device?.Dispose();
            _device = null;
        }

        base.OnDestroy();
    }

#pragma warning disable CA5392, SYSLIB1054 // A system library of Android; plain blittable calls.
    [DllImport("libandroid.so")]
    static extern nint ANativeWindow_fromSurface(nint env, nint surface);

    [DllImport("libandroid.so")]
    static extern void ANativeWindow_release(nint window);
#pragma warning restore CA5392, SYSLIB1054
}
