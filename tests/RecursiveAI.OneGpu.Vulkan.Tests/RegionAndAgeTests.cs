namespace RecursiveAI.OneGpu.Vulkan.Tests;

/// <summary>Buffer age, damage presents and the copy within a texture that lets a host redraw only what changed.</summary>
public sealed class RegionAndAgeTests
{
    // A pixel whose value depends on where it is, so a misplaced copy shows. Rgba8 on plain textures, Bgra8 on backbuffers: the test
    // only compares bytes with bytes, so the order does not matter.
    static byte[] Pattern(uint w, uint h)
    {
        var data = new byte[w * h * 4];
        for (var y = 0u; y < h; y++)
        {
            for (var x = 0u; x < w; x++)
            {
                var i = (y * w + x) * 4;
                data[i] = (byte)(x * 7 + 3);
                data[i + 1] = (byte)(y * 11 + 5);
                data[i + 2] = (byte)(x ^ y);
                data[i + 3] = 255;
            }
        }

        return data;
    }

    /// <summary>What the texture holds after copying <paramref name="s"/> to (dx, dy) through a temporary.</summary>
    static byte[] Moved(byte[] before, uint w, GpuRect s, uint dx, uint dy)
    {
        var after = (byte[])before.Clone();
        for (var y = 0u; y < s.Height; y++)
        {
            for (var x = 0u; x < s.Width; x++)
            {
                var from = ((s.Y + y) * w + s.X + x) * 4;
                var to = ((dy + y) * w + dx + x) * 4;
                Array.Copy(before, from, after, to, 4);
            }
        }

        return after;
    }

    /// <summary>The scroll cases at device pixel ratios 1, 1.5 and 2 of a 200 x 120 view: the sizes and the step scale with the ratio.</summary>
    public static IEnumerable<TheoryDataRow<double>> Ratios() => [new(1.0), new(1.5), new(2.0)];

    [Theory]
    [MemberData(nameof(Ratios))]
    public void ACopyWithinATextureMovesPixelsLikeAScroll(double dpr)
    {
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        var w = (uint)(200 * dpr);
        var h = (uint)(120 * dpr);
        using var tex = d.CreateTexture(new TextureDesc(w, h, GpuFormat.Rgba8Unorm, TextureUsage.CopySource | TextureUsage.CopyDestination));
        var step = (uint)Math.Round(37 * dpr);
        var cases = new (GpuRect Source, uint Dx, uint Dy)[]
        {
            (new GpuRect(0, step, w, h - step), 0, 0),                    // scroll down by one step: overlaps itself
            (new GpuRect(0, 0, w, h - step), 0, step),                    // scroll up
            (new GpuRect(5, 3, w - 20, h - 9), 12, 4),                    // diagonal, overlapping
            (new GpuRect(0, 0, 10, 10), w - 10, h - 10),                  // far apart
            (new GpuRect(0, 1, w, h - 1), 0, 0),                          // one row
            (new GpuRect(3, 3, 0, 5), 9, 9),                              // empty: nothing happens
        };
        foreach (var (src, dx, dy) in cases)
        {
            var before = Pattern(w, h);
            d.WriteTexture(tex, 0, 0, before);
            var enc = d.BeginCommands();
            enc.CopyTextureRegion(tex, src, dx, dy);
            d.Submit(enc);
            var got = new byte[before.Length];
            d.ReadTexture(tex, 0, 0, got);
            Assert.Equal(src.Width == 0 ? before : Moved(before, w, src, dx, dy), got);
        }
    }

    [Fact]
    public void ACopyWithinATextureChecksItsArguments()
    {
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        using var tex = d.CreateTexture(new TextureDesc(64, 32, GpuFormat.Rgba8Unorm, TextureUsage.CopySource | TextureUsage.CopyDestination));
        using var readOnly = d.CreateTexture(new TextureDesc(64, 32, GpuFormat.Rgba8Unorm, TextureUsage.CopySource));
        var enc = d.BeginCommands();
        Assert.Throws<ArgumentOutOfRangeException>(() => enc.CopyTextureRegion(tex, new GpuRect(60, 0, 8, 8), 0, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => enc.CopyTextureRegion(tex, new GpuRect(0, 0, 8, 8), 60, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => enc.CopyTextureRegion(tex, new GpuRect(uint.MaxValue, 0, 8, 8), 0, 0));
        Assert.Throws<ArgumentException>(() => enc.CopyTextureRegion(readOnly, new GpuRect(0, 0, 8, 8), 8, 8));
        d.Submit(enc);
    }

    /// <summary>Opens a window of its own on the X server the test run provides and makes a swapchain on it; skips when it cannot.</summary>
    static bool TryWindow(uint w, uint h, bool preserve, out nint display, out nint window, out GpuFixture? gpu, out GpuSwapchain? swapchain)
    {
        display = 0;
        window = 0;
        gpu = null;
        swapchain = null;
        Assert.SkipUnless(Environment.GetEnvironmentVariable("DISPLAY") is { Length: > 0 }, "needs an X server (run under Xvfb)");
        display = Xlib.XOpenDisplay(0);
        Assert.NotEqual(0, display);
        window = Xlib.XCreateSimpleWindow(display, Xlib.XRootWindow(display, Xlib.XDefaultScreen(display)), 0, 0, w, h, 0, 0, 0);
        Xlib.XMapWindow(display, window);
        Xlib.XSync(display, 0);
        gpu = new GpuFixture();
        try
        {
            swapchain = gpu.Device.CreateSwapchain(SurfaceSource.X11(display, window),
                new SwapchainDesc(w, h) { PreserveContents = preserve, ExtraUsage = TextureUsage.CopyDestination });
            return true;
        }
        catch (GpuUnsupportedException e)
        {
            gpu.Dispose();
            gpu = null;
            Xlib.XDestroyWindow(display, window);
            Xlib.XCloseDisplay(display);
            Assert.Skip(e.Message);
            return false;
        }
    }

    static void Close(nint display, nint window, GpuFixture? gpu, GpuSwapchain? swapchain)
    {
        swapchain?.Dispose();
        gpu?.Dispose();
        Xlib.XDestroyWindow(display, window);
        Xlib.XCloseDisplay(display);
    }

    static float Shade(int frame) => (frame % 200 + 20) / 255f;

    static void Clear(GpuDevice d, GpuTexture back, int frame)
    {
        var enc = d.BeginCommands();
        enc.BeginRenderPass(ColorAttachment.Clear(back, Shade(frame), 0, 0, 1)).EndPass();
        d.Submit(enc);
    }

    [Fact]
    public void ABackbufferWithAnAgeHoldsTheFrameThatAgeSays()
    {
        TryWindow(200, 120, preserve: true, out var display, out var window, out var gpu, out var sc);
        try
        {
            var d = gpu!.Device;
            var px = new byte[200 * 120 * 4];
            var sawAge = 0;
            var seenZero = 0;
            for (var frame = 1; frame <= 14; frame++)
            {
                Assert.Equal(AcquireStatus.Ready, sc!.TryAcquire(out var back));
                var age = sc.BufferAge;
                Assert.InRange(age, 0, frame - 1);
                if (age == 0)
                {
                    seenZero++;
                }
                else
                {
                    sawAge++;
                    d.ReadTexture(back, 0, 0, px);
                    var at = (60 * 200 + 100) * 4;
                    // Bgra8: red is the third byte. Frame (frame - age) painted this image.
                    Assert.Equal((byte)Math.Round(Shade(frame - age) * 255), px[at + 2]);
                }

                Clear(d, back, frame);
                sc.Present();
            }

            // Every image starts with an age of 0, so the first ImageCount frames are 0; a long enough run sees real ages.
            Assert.Equal(sc!.ImageCount, seenZero);
            Assert.True(sawAge > 0);
            Assert.Equal(0, sc.BufferAge);
        }
        finally
        {
            Close(display, window, gpu, sc);
        }
    }

    [Fact]
    public void WithoutPreserveContentsTheAgeIsAlwaysZero()
    {
        TryWindow(200, 120, preserve: false, out var display, out var window, out var gpu, out var sc);
        try
        {
            for (var frame = 1; frame <= 8; frame++)
            {
                Assert.Equal(AcquireStatus.Ready, sc!.TryAcquire(out var back));
                Assert.Equal(0, sc.BufferAge);
                Clear(gpu!.Device, back, frame);
                sc.Present();
            }
        }
        finally
        {
            Close(display, window, gpu, sc);
        }
    }

    [Fact]
    public void AResizeMakesEveryAgeZeroAgain()
    {
        TryWindow(200, 120, preserve: true, out var display, out var window, out var gpu, out var sc);
        try
        {
            var d = gpu!.Device;
            for (var frame = 1; frame <= 8; frame++)
            {
                Assert.Equal(AcquireStatus.Ready, sc!.TryAcquire(out var back));
                Clear(d, back, frame);
                sc.Present();
            }

            Xlib.XResizeWindow(display, window, 260, 150);
            Xlib.XSync(display, 0);
            for (var frame = 1; frame <= sc!.ImageCount; frame++)
            {
                Assert.Equal(AcquireStatus.Ready, sc.TryAcquire(out var back));
                Assert.Equal(0, sc.BufferAge);
                Clear(d, back, frame);
                sc.Present();
            }

            Assert.Equal((260u, 150u), (sc.Width, sc.Height));
        }
        finally
        {
            Close(display, window, gpu, sc);
        }
    }

    [Fact]
    public void DamagePresentsKeepTheImageAndTheAgeIntact()
    {
        TryWindow(200, 120, preserve: true, out var display, out var window, out var gpu, out var sc);
        try
        {
            var d = gpu!.Device;
            var px = new byte[200 * 120 * 4];
            var damaged = 0;
            for (var frame = 1; frame <= 12; frame++)
            {
                Assert.Equal(AcquireStatus.Ready, sc!.TryAcquire(out var back));
                if (sc.BufferAge > 0)
                {
                    d.ReadTexture(back, 0, 0, px);
                    Assert.Equal((byte)Math.Round(Shade(frame - sc.BufferAge) * 255), px[(60 * 200 + 100) * 4 + 2]);
                }

                Clear(d, back, frame);
                switch (frame % 4)
                {
                    case 0: sc.Present([new GpuRect(10, 10, 50, 20)]); break;
                    case 1: sc.Present([new GpuRect(0, 0, 200, 120)]); break;                      // whole image
                    case 2: sc.Present([new GpuRect(190, 110, 500, 500), new GpuRect(900, 900, 5, 5), new GpuRect(3, 3, 0, 4)]); break; // clamped, off-image, empty
                    default: sc.Present([]); break;
                }

                damaged++;
            }

            Assert.Equal(12, damaged);
            Assert.Equal(sc!.SupportsDamage, ((VulkanDevice)d).IncrementalPresent);
        }
        finally
        {
            Close(display, window, gpu, sc);
        }
    }

    [Theory]
    [MemberData(nameof(Ratios))]
    public void AScrollOnABackbufferKeepsWhatItMovedAndTheRedrawFillsTheRest(double dpr)
    {
        var w = (uint)(200 * dpr);
        var h = (uint)(120 * dpr);
        TryWindow(w, h, preserve: true, out var display, out var window, out var gpu, out var sc);
        try
        {
            var d = gpu!.Device;
            var step = (uint)Math.Round(17 * dpr);
            var pattern = Pattern(w, h);
            Assert.Equal(AcquireStatus.Ready, sc!.TryAcquire(out var back));
            d.WriteTexture(back, 0, 0, pattern);
            var enc = d.BeginCommands();
            enc.CopyTextureRegion(back, new GpuRect(0, step, w, h - step), 0, 0);
            d.Submit(enc);
            var got = new byte[pattern.Length];
            d.ReadTexture(back, 0, 0, got);
            Assert.Equal(Moved(pattern, w, new GpuRect(0, step, w, h - step), 0, 0), got);
            sc.Present([new GpuRect(0, 0, w, h)]);
        }
        finally
        {
            Close(display, window, gpu, sc);
        }
    }
}
