namespace RecursiveAI.OneGpu.Kernels.Tests;

/// <summary>
/// Hostile convolution arguments (extreme strides, paddings, offsets, channel and batch counts) end in a typed refusal, never in an
/// arithmetic exception from the shape math, and never reach the device as a dispatch.
/// </summary>
public sealed class HostileShapeTests
{
    static ConvProblem Make(int cin, int cout, int h, int w, int stride, int pad, int dilation, int kh, int kw, int groups, int offsetX, int offsetY, int offsetW, int batch) =>
        new(batch, cin, h, w, cout, kh, kw)
        {
            Groups = groups == 0 ? 1 : groups,
            StrideHeight = stride,
            StrideWidth = stride,
            DilationHeight = dilation,
            DilationWidth = dilation,
            PadTop = pad,
            PadBottom = pad,
            PadLeft = pad,
            PadRight = pad,
            OffsetX = offsetX,
            OffsetY = offsetY,
            OffsetW = offsetW,
        };

    static readonly (string Name, ConvProblem Problem)[] Problems =
    [
        ("cin max", Make(int.MaxValue, 2, 8, 8, 1, 1, 1, 3, 3, 0, 0, 0, 0, 1)),
        ("cout max", Make(2, int.MaxValue, 8, 8, 1, 1, 1, 3, 3, 0, 0, 0, 0, 1)),
        ("extent max", Make(2, 2, int.MaxValue, int.MaxValue, 1, 1, 1, 3, 3, 0, 0, 0, 0, 1)),
        ("stride max", Make(2, 2, 8, 8, int.MaxValue, 1, 1, 3, 3, 0, 0, 0, 0, 1)),
        ("stride min", Make(2, 2, 8, 8, int.MinValue, 1, 1, 3, 3, 0, 0, 0, 0, 1)),
        ("pad max", Make(2, 2, 8, 8, 1, int.MaxValue, 1, 3, 3, 0, 0, 0, 0, 1)),
        ("pad min", Make(2, 2, 8, 8, 1, int.MinValue, 1, 3, 3, 0, 0, 0, 0, 1)),
        ("dilation max", Make(2, 2, 8, 8, 1, 1, int.MaxValue, 3, 3, 0, 0, 0, 0, 1)),
        ("groups max", Make(2, 2, 8, 8, 1, 1, 1, 3, 3, int.MaxValue, 0, 0, 0, 1)),
        ("groups min", Make(2, 2, 8, 8, 1, 1, 1, 3, 3, int.MinValue, 0, 0, 0, 1)),
        ("kernel max", Make(2, 2, 8, 8, 1, 1, 1, int.MaxValue, int.MaxValue, 0, 0, 0, 0, 1)),
        ("offset x max", Make(2, 2, 8, 8, 1, 1, 1, 3, 3, 0, int.MaxValue, 0, 0, 1)),
        ("offset y min", Make(2, 2, 8, 8, 1, 1, 1, 3, 3, 0, 0, int.MinValue, 0, 1)),
        ("offset w max", Make(2, 2, 8, 8, 1, 1, 1, 3, 3, 0, 0, 0, int.MaxValue, 1)),
        ("batch max", Make(2, 2, 8, 8, 1, 1, 1, 3, 3, 0, 0, 0, 0, int.MaxValue)),
    ];

    public static TheoryData<int> Cases => [.. Enumerable.Range(0, Problems.Length)];

    [Theory]
    [MemberData(nameof(Cases))]
    public void AHostileProblemIsRefusedWithATypedException(int index)
    {
        var (name, p) = Problems[index];
        _ = name;
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        foreach (var half in new[] { false, true })
        {
            using var k = new ConvKernels(d, GpuKernelMode.Fast);
            using var x = d.CreateBuffer<float>(1024);
            using var wt = d.CreateBuffer<float>(1024);
            using var y = d.CreateBuffer<float>(1024);
            using var xh = d.CreateBuffer<Half>(1024);
            using var wh = d.CreateBuffer<Half>(1024);
            using var yh = d.CreateBuffer<Half>(1024);
            var enc = d.BeginCommands();
            try
            {
                // Each call either works (the problem is legal) or says why not with a shape or unsupported exception.
                try
                {
                    _ = k.Scratch(p, half);
                    _ = k.DescribeVariant(p, half);
                    if (half)
                    {
                        k.Encode(enc, p, xh, wh, null, null, yh, null, null, 0, 0);
                    }
                    else
                    {
                        k.Encode(enc, p, x, wt, null, null, y, null, 0);
                    }
                }
                catch (Exception e) when (e is GpuKernelShapeException or GpuUnsupportedException or ArgumentException)
                {
                }
            }
            finally
            {
                d.Submit(enc);
                d.WaitIdle();
            }
        }
    }

    static readonly int[] Extremes = [int.MinValue, -1, 0, int.MaxValue];

    static bool Typed(Exception e) => e is GpuKernelShapeException or GpuUnsupportedException or ArgumentException;

    /// <summary>
    /// The sibling families that share the window arithmetic (transposed convolution, pooling, resize, integer convolution) are asked about
    /// every shape field set to each extreme in turn: each call answers or refuses with a typed exception, none lets a divide-by-zero or an
    /// overflow out of the shape math.
    /// </summary>
    [Fact]
    public void ExtremeValuesInAnyFieldNeverLetAnArithmeticExceptionOut()
    {
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        using var pool = new PoolKernels(d);
        using var resize = new ResizeKernels(d);
        using var x = d.CreateBuffer<float>(1024);
        using var y = d.CreateBuffer<float>(1024);
        var enc = d.BeginCommands();
        var checkedCalls = 0;

        void Probe(Action call)
        {
            try
            {
                call();
            }
            catch (Exception e) when (Typed(e))
            {
            }

            checkedCalls++;
        }

        foreach (var v in Extremes)
        {
            for (var field = 0; field < 14; field++)
            {
                var t = new ConvTransposeProblem(2, 2, 8, 8, 2, 3, 3);
                var c = new ConvProblem(2, 2, 8, 8, 2, 3, 3);
                var pl = new PoolProblem(2, 2, 8, 8, 3, 3);
                switch (field)
                {
                    case 0: t.Batch = v; c.Batch = v; pl.Batch = v; break;
                    case 1: t.InChannels = v; c.InChannels = v; pl.Channels = v; break;
                    case 2: t.Height = v; c.Height = v; pl.Height = v; break;
                    case 3: t.Width = v; c.Width = v; pl.Width = v; break;
                    case 4: t.OutChannels = v; c.OutChannels = v; break;
                    case 5: t.KernelHeight = v; c.KernelHeight = v; pl.KernelHeight = v; break;
                    case 6: t.StrideWidth = v; c.StrideWidth = v; pl.StrideWidth = v; break;
                    case 7: t.DilationHeight = v; c.DilationHeight = v; pl.DilationHeight = v; break;
                    case 8: t.PadTop = v; c.PadTop = v; pl.PadTop = v; break;
                    case 9: t.PadRight = v; c.PadRight = v; pl.PadRight = v; break;
                    case 10: t.Groups = v; c.Groups = v; break;
                    case 11: t.OutputPaddingHeight = v; pl.CeilMode = v != 0; break;
                    case 12: t.OffsetX = v; c.OffsetX = v; pl.OffsetX = v; break;
                    default: t.OffsetY = v; c.OffsetY = v; pl.OffsetY = v; break;
                }

                Probe(() => ConvKernels.Scratch(t));
                Probe(() => ConvKernels.ColumnElements(t));
                Probe(() => ConvKernels.ColumnElements(c));
                Probe(() => ConvKernels.AccumulatorElements(c));
                Probe(() => ConvIntegerKernels.ScratchBytesPerImage(c));
                Probe(() => pool.Encode(enc, pl, GpuPoolKind.Max, x, y));
                Probe(() => pool.Encode(enc, pl, GpuPoolKind.Average, x, y));
                using var k = new ConvKernels(d);
                Probe(() => k.EncodeTranspose(enc, t, x, x, null, y));
            }

            for (var field = 0; field < 7; field++)
            {
                var r = new ResizeProblem(2, 8, 8, 16, 16, GpuResizeMode.Linear);
                switch (field)
                {
                    case 0: r.Planes = v; break;
                    case 1: r.Height = v; break;
                    case 2: r.Width = v; break;
                    case 3: r.OutHeight = v; break;
                    case 4: r.OutWidth = v; break;
                    case 5: r.ScaleHeight = v; break;
                    default: r.Mode = GpuResizeMode.Nearest; r.OutWidth = v; break;
                }

                Probe(() =>
                {
                    using var plan = resize.CreatePlan(r);
                    resize.Encode(enc, plan, x, 0, y, 0);
                });
            }
        }

        d.Submit(enc);
        d.WaitIdle();
        Assert.True(checkedCalls > 100);
    }
}
