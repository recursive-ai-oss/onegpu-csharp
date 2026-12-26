using System.Runtime.InteropServices;
using RecursiveAI.OneGpu.Vulkan.Tests.Shaders;

namespace RecursiveAI.OneGpu.Vulkan.Tests;

/// <summary>Stencil, blending, swizzles, vertex formats, texture formats, copies and queries, each drawn and compared pixel by pixel.</summary>
public sealed class DrawingTests
{
    const uint Size = 8;

    [StructLayout(LayoutKind.Sequential)]
    record struct Push(float R, float G, float B, float A, float Depth = 0, float P1 = 0, float P2 = 0, float P3 = 0);

    static readonly Push Red = new(1, 0, 0, 1);
    static readonly Push Green = new(0, 1, 0, 1);
    static readonly Push Blue = new(0, 0, 1, 1);

    sealed class Kit : IDisposable
    {
        public readonly GpuFixture Gpu = new();
        public GpuDevice D => Gpu.Device;
        public readonly GpuPipelineLayout Layout;
        public readonly GpuShader Cover, Position, Float, Signed, Unsigned, Color, Varying;
        readonly List<IDisposable> _owned = [];

        public Kit()
        {
            if (GpuBackends.Selected != GpuBackend.Vulkan)
            {
                Gpu.Dispose();
                Assert.Skip("needs the Vulkan backend: the other backends refuse part of these features");
            }

            Layout = Own(D.CreatePipelineLayout([], new PushConstantRange(32, ShaderStage.Vertex | ShaderStage.Pixel)));
            Cover = Own(D.CreateShader(new ShaderSource(ShaderStage.Vertex, Gl.VSCover.EntryPoint) { SpirV = Gl.VSCover.SpirV }));
            Position = Own(D.CreateShader(new ShaderSource(ShaderStage.Vertex, Gl.VSPosition.EntryPoint) { SpirV = Gl.VSPosition.SpirV }));
            Float = Own(D.CreateShader(new ShaderSource(ShaderStage.Vertex, Gl.VSFloat.EntryPoint) { SpirV = Gl.VSFloat.SpirV }));
            Signed = Own(D.CreateShader(new ShaderSource(ShaderStage.Vertex, Gl.VSSigned.EntryPoint) { SpirV = Gl.VSSigned.SpirV }));
            Unsigned = Own(D.CreateShader(new ShaderSource(ShaderStage.Vertex, Gl.VSUnsigned.EntryPoint) { SpirV = Gl.VSUnsigned.SpirV }));
            Color = Own(D.CreateShader(new ShaderSource(ShaderStage.Pixel, Gl.PSColor.EntryPoint) { SpirV = Gl.PSColor.SpirV }));
            Varying = Own(D.CreateShader(new ShaderSource(ShaderStage.Pixel, Gl.PSVarying.EntryPoint) { SpirV = Gl.PSVarying.SpirV }));
        }

        public T Own<T>(T item)
            where T : IDisposable
        {
            _owned.Add(item);
            return item;
        }

        public GpuTexture Target(GpuFormat format = GpuFormat.Rgba8Unorm, uint size = Size, uint samples = 1, uint mips = 1) =>
            Own(D.CreateTexture(new TextureDesc(size, size, format, TextureUsage.RenderTarget | TextureUsage.CopySource | TextureUsage.CopyDestination | (samples == 1 ? TextureUsage.Sampled : 0))
            {
                SampleCount = samples,
                MipLevels = mips,
                ZeroInitialize = true,
            }));

        public GpuGraphicsPipeline Pipeline(DepthStencilState? depth = null, BlendState? blend = null, GpuFormat format = GpuFormat.Rgba8Unorm, FrontFace front = FrontFace.CounterClockwise) =>
            Own(D.CreateGraphicsPipeline(new GraphicsPipelineDesc
            {
                Layout = Layout,
                Vertex = Cover,
                Pixel = Color,
                Front = front,
                ColorTargets = [new ColorTargetState(format) { Blend = blend }],
                DepthStencil = depth,
            }));

        public byte[] Read(GpuTexture t, uint mip = 0)
        {
            var bytes = new byte[GpuDevice.LevelByteSize(t.Format, t.Width, t.Height, mip)];
            D.ReadTexture(t, mip, 0, bytes);
            return bytes;
        }

        public void Run(Action<GpuCommandEncoder> record)
        {
            var e = D.BeginCommands();
            record(e);
            D.Submit(e);
        }

        public void Dispose()
        {
            for (var i = _owned.Count - 1; i >= 0; i--)
            {
                _owned[i].Dispose();
            }

            Gpu.Dispose();
        }
    }

    static void Draw(GpuRenderPass pass, GpuGraphicsPipeline pipeline, Push push)
    {
        pass.SetPipeline(pipeline);
        pass.SetPushConstants(0, MemoryMarshal.AsBytes(new ReadOnlySpan<Push>(in push)));
        pass.Draw(3);
    }

    static byte[] Pixel(byte[] image, uint x, uint y, uint width = Size) => image.AsSpan((int)(y * width + x) * 4, 4).ToArray();

    static void Near(byte[] expected, byte[] actual, string what, int tolerance = 2)
    {
        Assert.True(expected.Length == actual.Length && expected.Zip(actual).All(p => Math.Abs(p.First - p.Second) <= tolerance),
            $"{what}: expected {string.Join(",", expected)}, got {string.Join(",", actual)}");
    }

    static readonly byte[] R = [255, 0, 0, 255];
    static readonly byte[] G = [0, 255, 0, 255];
    static readonly byte[] B = [0, 0, 255, 255];

    [Theory]
    [InlineData(GpuFormat.Depth32FloatStencil8)]
    [InlineData(GpuFormat.Depth24UnormStencil8)]
    [InlineData(GpuFormat.Stencil8)]
    public void StencilTestsMasksAndOperations(GpuFormat format)
    {
        using var k = new Kit();
        if (!k.D.GetFormatCapabilities(format).Renderable)
        {
            Assert.Skip(format + " is not offered by this device");
        }

        var color = k.Target();
        var ds = k.Target(format);

        DepthStencilState State(StencilFaceState front, StencilFaceState? back = null) => new(format)
        {
            DepthCompare = CompareFunction.Always,
            DepthWrite = false,
            Stencil = new StencilState { Front = front, Back = back ?? front },
        };

        var replace = new StencilFaceState { PassOperation = StencilOperation.Replace };
        var write = k.Pipeline(State(replace));
        var writeLow = k.Pipeline(State(replace with { WriteMask = 0x0F }));
        var increment = k.Pipeline(State(new StencilFaceState { PassOperation = StencilOperation.IncrementWrap }));
        var equal = k.Pipeline(State(new StencilFaceState { Compare = CompareFunction.Equal }));
        var equalHigh = k.Pipeline(State(new StencilFaceState { Compare = CompareFunction.Equal, ReadMask = 0xF0 }));
        // The covering triangle is counter-clockwise, so with clockwise fronts it is a back face.
        var twoSided = k.Pipeline(State(new StencilFaceState { Compare = CompareFunction.Never }, new StencilFaceState { Compare = CompareFunction.Equal }), front: FrontFace.Clockwise);

        k.Run(e =>
        {
            var pass = e.BeginRenderPass(ColorAttachment.Clear(color, 1, 0, 0, 1), new DepthAttachment { Target = ds, Load = LoadOp.Clear, ClearDepth = 1, ClearStencil = 1 });
            pass.SetStencilReference(0xFF, 0xFF);
            pass.SetScissor(0, 0, 4, Size);
            Draw(pass, writeLow, Red); // left: 1 becomes 0x0F
            pass.SetScissor(4, 0, 4, Size);
            Draw(pass, increment, Red); // right: 1 becomes 2
            pass.EndPass();
        });
        k.Run(e =>
        {
            // A second pass keeps the stencil values.
            var pass = e.BeginRenderPass(new ColorAttachment { Target = color, Load = LoadOp.Load }, new DepthAttachment { Target = ds, ClearStencil = 99 });
            pass.SetStencilReference(0x0F, 0x0F);
            pass.SetScissor(0, 0, Size, 4);
            Draw(pass, equal, Green); // top left only
            pass.SetStencilReference(0x07, 0x07);
            pass.SetScissor(0, 4, Size, 4);
            Draw(pass, equalHigh, Blue); // high nibble 0: bottom, both halves
            pass.EndPass();
        });
        var image = k.Read(color);
        Near(G, Pixel(image, 1, 1), "replace under a write mask, then equal");
        Near(R, Pixel(image, 6, 1), "reference differs on the right");
        Near(B, Pixel(image, 1, 6), "read mask, left");
        Near(B, Pixel(image, 6, 6), "read mask, right");

        k.Run(e =>
        {
            var pass = e.BeginRenderPass(ColorAttachment.Clear(color, 1, 0, 0, 1), new DepthAttachment { Target = ds });
            pass.SetStencilReference(0x0F, 2);
            Draw(pass, twoSided, Green);
            pass.EndPass();
        });
        image = k.Read(color);
        Near(R, Pixel(image, 1, 1), "back reference 2 does not match 0x0F");
        Near(G, Pixel(image, 6, 1), "back reference 2 matches");

        var bytes = k.Read(ds);
        var texel = (int)GpuDevice.BytesPerTexel(format);
        var at = format switch { GpuFormat.Stencil8 => 0, GpuFormat.Depth24UnormStencil8 => 3, _ => 4 };
        Assert.Equal(0x0F, bytes[at]);
        Assert.Equal(2, bytes[7 * texel + at]);
    }

    [Fact]
    public void BlendConstantsAndSaturate()
    {
        using var k = new Kit();
        var target = k.Target();
        var add = BlendOperation.Add;
        var constant = k.Pipeline(blend: new BlendState(new(BlendFactor.Constant, BlendFactor.Zero, add), new(BlendFactor.One, BlendFactor.Zero, add)));
        var inverse = k.Pipeline(blend: new BlendState(new(BlendFactor.OneMinusConstant, BlendFactor.Zero, add), new(BlendFactor.One, BlendFactor.Zero, add)));
        var saturate = k.Pipeline(blend: new BlendState(new(BlendFactor.SourceAlphaSaturated, BlendFactor.Zero, add), new(BlendFactor.SourceAlphaSaturated, BlendFactor.Zero, add)));

        byte[] Run(GpuGraphicsPipeline p, float destinationAlpha)
        {
            k.Run(e =>
            {
                var pass = e.BeginRenderPass(ColorAttachment.Clear(target, 0, 0, 0, destinationAlpha));
                pass.SetBlendConstant(0.2f, 0.4f, 0.6f, 0.8f);
                Draw(pass, p, new Push(1, 1, 1, 0.5f));
                pass.EndPass();
            });
            return Pixel(k.Read(target), 3, 3);
        }

        Near([51, 102, 153, 128], Run(constant, 0), "constant color");
        Near([204, 153, 102, 128], Run(inverse, 0), "one minus constant");
        Near([64, 64, 64, 128], Run(saturate, 0.75f), "source alpha saturate");
        if (k.D.Capabilities.BlendConstantAlpha)
        {
            var alpha = k.Pipeline(blend: new BlendState(new(BlendFactor.ConstantAlpha, BlendFactor.Zero, add), new(BlendFactor.One, BlendFactor.Zero, add)));
            Near([204, 204, 204, 128], Run(alpha, 0), "constant alpha");
        }

        Assert.Throws<ArgumentException>(() => k.Pipeline(blend: BlendState.AlphaBlend, format: GpuFormat.Rgba8Uint));
    }

    [Fact]
    public void SwizzledViewsShowLuminanceAndAlpha()
    {
        using var k = new Kit();
        Assert.SkipUnless(k.D.Capabilities.TextureSwizzle, "no swizzle");
        var source = k.Own(k.D.CreateTexture(new TextureDesc(1, 1, GpuFormat.Rg8Unorm, TextureUsage.Sampled | TextureUsage.CopyDestination)));
        k.D.WriteTexture(source, 0, 0, [100, 200]);
        var sampler = k.Own(k.D.CreateSampler(SamplerDesc.Nearest));
        var layout = k.Own(k.D.CreatePipelineLayout([new ResourceBinding(0, 0, 1, ResourceKind.SampledTexture, ShaderStage.Pixel), new ResourceBinding(0, 1, 1, ResourceKind.Sampler, ShaderStage.Pixel)], new PushConstantRange(32, ShaderStage.Vertex)));
        var sample = k.Own(k.D.CreateShader(new ShaderSource(ShaderStage.Pixel, Gl.PSSample.EntryPoint) { SpirV = Gl.PSSample.SpirV }));
        var pipeline = k.Own(k.D.CreateGraphicsPipeline(new GraphicsPipelineDesc { Layout = layout, Vertex = k.Cover, Pixel = sample, ColorTargets = [new(GpuFormat.Rgba8Unorm)] }));
        var target = k.Target();

        byte[] Sample(TextureSwizzle swizzle)
        {
            using var group = k.D.CreateBindGroup(layout, 0, [BindGroupEntry.ForTexture(0, source, new TextureViewDesc { Swizzle = swizzle }), BindGroupEntry.ForSampler(1, sampler)]);
            k.Run(e =>
            {
                var pass = e.BeginRenderPass(ColorAttachment.Clear(target, 0, 0, 0, 0));
                pass.SetPipeline(pipeline);
                pass.SetBindGroup(0, group);
                pass.SetPushConstants(0, new byte[32]);
                pass.Draw(3);
                pass.EndPass();
            });
            return Pixel(k.Read(target), 2, 2);
        }

        Near([100, 200, 0, 255], Sample(default), "identity");
        Near([100, 100, 100, 255], Sample(new(ComponentSource.Red, ComponentSource.Red, ComponentSource.Red, ComponentSource.One)), "luminance");
        Near([0, 0, 0, 100], Sample(new(ComponentSource.Zero, ComponentSource.Zero, ComponentSource.Zero, ComponentSource.Red)), "alpha");
        Near([100, 100, 100, 200], Sample(new(ComponentSource.Red, ComponentSource.Red, ComponentSource.Red, ComponentSource.Green)), "luminance and alpha");
    }

    [Fact]
    public void EveryVertexFormatReadsAsAConstantAttribute()
    {
        using var k = new Kit();
        var target = k.Target();
        var tested = 0;
        var missing = new List<VertexFormat>();
        foreach (var format in Enum.GetValues<VertexFormat>())
        {
            if (!k.D.SupportsVertexFormat(format))
            {
                missing.Add(format);
                continue;
            }

            var name = format.ToString();
            var packed = name.EndsWith("10x10x10x2", StringComparison.Ordinal);
            var count = packed ? 4 : name is "UNorm8x4" or "UInt8x4" or "UNorm16x4" || name.EndsWith("x4", StringComparison.Ordinal) ? 4
                : name.EndsWith("x3", StringComparison.Ordinal) || name.EndsWith('3') ? 3
                : name.EndsWith("x2", StringComparison.Ordinal) || name.EndsWith('2') ? 2 : name.EndsWith("x1", StringComparison.Ordinal) || name.EndsWith('1') ? 1 : 4;
            var bits = name.Contains("16", StringComparison.Ordinal) || name.StartsWith("Half", StringComparison.Ordinal) ? 16 : name.Contains('8') ? 8 : 32;
            var normalized = name.StartsWith("UNorm", StringComparison.Ordinal) || name.StartsWith("SNorm", StringComparison.Ordinal);
            var isFloat = name.StartsWith("Float", StringComparison.Ordinal) || name.StartsWith("Half", StringComparison.Ordinal);
            var signed = name.StartsWith("SNorm", StringComparison.Ordinal);
            var intInput = name.StartsWith("SInt", StringComparison.Ordinal);
            var uintInput = name.StartsWith("UInt", StringComparison.Ordinal);

            var data = new byte[32];
            var expected = new double[] { 0, 0, 0, 1 };
            var scale = 1f;
            if (packed)
            {
                // 10/10/10/2: x in the lowest bits.
                uint[] raw = normalized ? (signed ? [511, 255, 0, 1] : [1023, 511, 0, 3]) : [1, 2, 3, 1];
                MemoryMarshal.Write(data, raw[0] | raw[1] << 10 | raw[2] << 20 | raw[3] << 30);
                if (normalized)
                {
                    expected = signed ? [1, 255 / 511.0, 0, 1] : [1, 511 / 1023.0, 0, 1];
                }
                else
                {
                    scale = 0.25f;
                    expected = [0.25, 0.5, 0.75, 0.25];
                }
            }
            else
            {
                for (var i = 0; i < count; i++)
                {
                    var wanted = (i + 1) / 4.0;
                    var at = i * bits / 8;
                    if (isFloat)
                    {
                        if (bits == 16)
                        {
                            MemoryMarshal.Write(data.AsSpan(at), (Half)wanted);
                        }
                        else
                        {
                            MemoryMarshal.Write(data.AsSpan(at), (float)wanted);
                        }
                    }
                    else
                    {
                        var max = (1L << (name.StartsWith('S') ? bits - 1 : bits)) - 1;
                        var raw = normalized ? (long)Math.Round(wanted * max) : i + 1;
                        for (var b = 0; b < bits / 8; b++)
                        {
                            data[at + b] = (byte)(raw >> (8 * b));
                        }
                    }

                    expected[i] = wanted;
                }

                if (!isFloat && !normalized)
                {
                    scale = 0.25f;
                }

                // A missing fourth component reads as 1 (an integer 1 for integer inputs, which the scale applies to as well).
                if (count < 4)
                {
                    expected[3] = scale;
                }
            }

            var buffer = k.Own(k.D.CreateBuffer(new BufferDesc(32, BufferUsage.Vertex | BufferUsage.CopyDestination)));
            k.D.WriteBuffer(buffer, 0, data);
            var pipeline = k.Own(k.D.CreateGraphicsPipeline(new GraphicsPipelineDesc
            {
                Layout = k.Layout,
                Vertex = intInput ? k.Signed : uintInput ? k.Unsigned : k.Float,
                Pixel = k.Varying,
                ColorTargets = [new(GpuFormat.Rgba8Unorm)],
                // Stride 0: every vertex reads the same element.
                VertexBuffers = [new VertexBufferLayout { Stride = 0, Attributes = new VertexElement[] { new(0, format, 0) } }],
            }));
            k.Run(e =>
            {
                var pass = e.BeginRenderPass(ColorAttachment.Clear(target, 0, 0, 0, 0));
                pass.SetPipeline(pipeline);
                pass.SetVertexBuffer(0, buffer);
                var push = new Push(scale, scale, scale, scale);
                pass.SetPushConstants(0, MemoryMarshal.AsBytes(new ReadOnlySpan<Push>(in push)));
                pass.Draw(3);
                pass.EndPass();
            });
            Near(expected.Select(v => (byte)Math.Round(v * 255)).ToArray(), Pixel(k.Read(target), 4, 4), name);
            tested++;
        }

        TestContext.Current.TestOutputHelper?.WriteLine($"{tested} formats drawn; not offered: {string.Join(", ", missing)}");
        Assert.True(tested >= 40, $"only {tested} formats");
    }

    [Fact]
    public void FansStripsAndRestart()
    {
        using var k = new Kit();
        var target = k.Target();
        float[] quad = [-1, -1, 1, -1, 1, 1, -1, 1];
        var vertices = k.Own(k.D.CreateBuffer(new BufferDesc(32, BufferUsage.Vertex | BufferUsage.CopyDestination)));
        k.D.WriteBuffer(vertices, 0, MemoryMarshal.AsBytes<float>(quad));
        var indices = k.Own(k.D.CreateBuffer(new BufferDesc(16, BufferUsage.Index | BufferUsage.CopyDestination)));
        k.D.WriteBuffer(indices, 0, MemoryMarshal.AsBytes<ushort>([0, 1, 0xFFFF, 3, 2, 0, 0, 0]));

        byte[] Run(PrimitiveTopology topology, bool indexed)
        {
            using var pipeline = k.D.CreateGraphicsPipeline(new GraphicsPipelineDesc
            {
                Layout = k.Layout,
                Vertex = k.Position,
                Pixel = k.Color,
                Topology = topology,
                PrimitiveRestart = indexed,
                ColorTargets = [new(GpuFormat.Rgba8Unorm)],
                VertexBuffers = [new VertexBufferLayout { Stride = 8, Attributes = new VertexElement[] { new(0, VertexFormat.Float2, 0) } }],
            });
            k.Run(e =>
            {
                var pass = e.BeginRenderPass(ColorAttachment.Clear(target, 0, 0, 0, 1));
                pass.SetPipeline(pipeline);
                pass.SetVertexBuffer(0, vertices);
                pass.SetPushConstants(0, MemoryMarshal.AsBytes(new ReadOnlySpan<Push>(in Green)));
                if (indexed)
                {
                    pass.SetIndexBuffer(indices, IndexFormat.Index16);
                    pass.DrawIndexed(5);
                }
                else
                {
                    pass.Draw(4);
                }

                pass.EndPass();
            });
            return k.Read(target);
        }

        if (k.D.Capabilities.TriangleFans)
        {
            var fan = Run(PrimitiveTopology.TriangleFan, false);
            Assert.All(Enumerable.Range(0, (int)(Size * Size)), i => Near(G, fan.AsSpan(i * 4, 4).ToArray(), "fan covers the quad"));
        }

        var lines = Run(PrimitiveTopology.LineStrip, false);
        Near(G, Pixel(lines, 7, 4), "the strip's right side");
        Near([0, 0, 0, 255], Pixel(lines, 3, 4), "inside stays empty");
        // With restart the strip is cut after two indices: a segment along the bottom, then one along the top, and no side between them.
        var cut = Run(PrimitiveTopology.LineStrip, true);
        Near(G, Pixel(cut, 3, 7), "bottom segment");
        Near([0, 0, 0, 255], Pixel(cut, 7, 3), "no right side across the restart");
    }

    [Fact]
    public void EveryFormatStartsZeroAndRoundTrips()
    {
        using var k = new Kit();
        var tested = 0;
        var missing = new List<GpuFormat>();
        foreach (var format in Enum.GetValues<GpuFormat>().Where(f => f != GpuFormat.Undefined))
        {
            var caps = k.D.GetFormatCapabilities(format);
            if (!caps.Sampled && !caps.Renderable)
            {
                missing.Add(format);
                continue;
            }

            var usage = TextureUsage.CopySource | TextureUsage.CopyDestination
                | (caps.Sampled ? TextureUsage.Sampled : 0) | (caps.Renderable ? TextureUsage.RenderTarget : 0);
            using var t = k.D.CreateTexture(new TextureDesc(5, 3, format, usage) { MipLevels = 2, ZeroInitialize = true });
            var bytes = new byte[GpuDevice.LevelByteSize(format, 5, 3, 1)];
            bytes.AsSpan().Fill(0xAB);
            k.D.ReadTexture(t, 1, 0, bytes);
            Assert.True(bytes.All(b => b == 0), $"{format} is not zero");

            var data = new byte[GpuDevice.LevelByteSize(format, 5, 3, 0)];
            for (var i = 0; i < data.Length; i++)
            {
                // Small values keep every depth and packed float format valid.
                data[i] = (byte)(i % 7 + 1);
            }

            if (format is GpuFormat.Depth32Float or GpuFormat.Depth32FloatStencil8)
            {
                var texel = (int)GpuDevice.BytesPerTexel(format);
                data.AsSpan().Clear();
                for (var i = 0; i < 15; i++)
                {
                    MemoryMarshal.Write(data.AsSpan(i * texel), i / 16f);
                    if (texel == 8)
                    {
                        data[i * 8 + 4] = (byte)i;
                    }
                }
            }

            k.D.WriteTexture(t, 0, 0, data);
            var back = new byte[data.Length];
            k.D.ReadTexture(t, 0, 0, back);
            Assert.True(data.AsSpan().SequenceEqual(back), $"{format} does not round trip");
            tested++;
        }

        var buffer = k.Own(k.D.CreateBuffer(new BufferDesc(1023, BufferUsage.CopySource) { ZeroInitialize = true }));
        var all = new byte[1023];
        all.AsSpan().Fill(1);
        k.D.ReadBuffer(buffer, 0, all);
        Assert.All(all, b => Assert.Equal(0, b));
        TestContext.Current.TestOutputHelper?.WriteLine($"{tested} formats; not offered: {string.Join(", ", missing)}");
        // Some formats are optional, and software drivers differ: an older lavapipe has no Rgba4Unorm.
        Assert.True(tested >= 40, $"only {tested} formats");
    }

    [Fact]
    public void IntegerTargetsClearExactly()
    {
        using var k = new Kit();
        var u = k.Target(GpuFormat.Rgba32Uint);
        var s = k.Target(GpuFormat.Rgba8Sint);
        k.Run(e =>
        {
            e.BeginRenderPass(new ColorAttachment { Target = u, Load = LoadOp.Clear, IntegerClear = new GpuClearInteger(uint.MaxValue, 1u << 24 | 1, 7, 0) }).EndPass();
            e.BeginRenderPass(new ColorAttachment { Target = s, Load = LoadOp.Clear, ClearR = -5, ClearG = 100 }).EndPass();
        });
        Assert.Equal([uint.MaxValue, 1u << 24 | 1, 7, 0], MemoryMarshal.Cast<byte, uint>(k.Read(u)).Slice(0, 4).ToArray());
        Assert.Equal([(byte)251, 100, 0, 0], k.Read(s).Take(4).ToArray());
    }

    [Fact]
    public void RegionCopiesBlitsResolvesAndMips()
    {
        using var k = new Kit();
        Assert.True(k.D.Capabilities.TextureRegionCopies);
        var source = k.Target();
        var pixels = new byte[Size * Size * 4];
        for (var i = 0; i < Size * Size; i++)
        {
            pixels[i * 4] = (byte)(i % Size * 20);
            pixels[i * 4 + 1] = (byte)(i / Size * 20);
            pixels[i * 4 + 3] = 255;
        }

        k.D.WriteTexture(source, 0, 0, pixels);
        byte[] At(uint x, uint y) => [(byte)(x * 20), (byte)(y * 20), 0, 255];
        byte[] zero = [0, 0, 0, 0];

        var copy = k.Target();
        k.Run(e => e.CopyTextureRegion(source, TextureRegion.Rect(0, 0, 1, 2, 3, 4), copy, new TextureLocation(0, 0, 4, 3)));
        var image = k.Read(copy);
        Near(At(1, 2), Pixel(image, 4, 3), "copy, first texel", 0);
        Near(At(3, 5), Pixel(image, 6, 6), "copy, last texel", 0);
        Near(zero, Pixel(image, 7, 3), "outside the copy", 0);

        // Within one texture, between boxes that do not overlap.
        k.Run(e => e.CopyTextureRegion(copy, TextureRegion.Rect(0, 0, 4, 3, 3, 4), copy, new TextureLocation(0, 0, 0, 0)));
        Near(At(1, 2), Pixel(k.Read(copy), 0, 0), "copy within", 0);
        Assert.Throws<ArgumentException>(() => k.D.BeginCommands().CopyTextureRegion(copy, TextureRegion.Rect(0, 0, 0, 0, 4, 4), copy, new TextureLocation(0, 0, 2, 2)));
        Assert.Throws<ArgumentOutOfRangeException>(() => k.D.BeginCommands().CopyTextureRegion(source, TextureRegion.Rect(0, 0, 6, 0, 3, 1), copy, new TextureLocation(0, 0, 0, 0)));
        Assert.Throws<ArgumentOutOfRangeException>(() => k.D.BeginCommands().CopyTextureRegion(source, TextureRegion.Rect(0, 0, 0, 0, 3, 1), copy, new TextureLocation(0, 0, uint.MaxValue, 0)));

        var doubled = k.Target(size: 16);
        k.Run(e => e.BlitTexture(source, TextureRegion.Rect(0, 0, 0, 0, 8, 8), doubled, TextureRegion.Rect(0, 0, 0, 0, 16, 16), FilterMode.Nearest, true, false));
        image = k.Read(doubled);
        Near(At(7, 0), Pixel(image, 0, 0, 16), "flipped blit, left edge", 0);
        Near(At(0, 7), Pixel(image, 15, 15, 16), "flipped blit, right edge", 0);
        var half = k.Target(size: 4);
        k.Run(e => e.BlitTexture(source, TextureRegion.Rect(0, 0, 0, 0, 8, 8), half, TextureRegion.Rect(0, 0, 0, 0, 4, 4), FilterMode.Linear, false, true));
        Near([10, 130, 0, 255], Pixel(k.Read(half), 0, 0, 4), "linear blit averages, flipped in y");

        // Region reads, directly and through a buffer with padded rows.
        var region = new byte[2 * 3 * 4];
        k.D.ReadTexture(source, TextureRegion.Rect(0, 0, 5, 4, 2, 3), region);
        Near(At(5, 4), Pixel(region, 0, 0, 2), "read region", 0);
        Near(At(6, 6), Pixel(region, 1, 2, 2), "read region end", 0);
        var buffer = k.Own(k.D.CreateBuffer(new BufferDesc(4 + 16 * 2 + 8, BufferUsage.CopySource | BufferUsage.CopyDestination) { ZeroInitialize = true }));
        var target = k.Target();
        k.Run(e =>
        {
            e.CopyTextureRegionToBuffer(source, TextureRegion.Rect(0, 0, 5, 4, 2, 3), buffer, 4, 16);
            e.CopyBufferToTextureRegion(buffer, 4, 16, target, TextureRegion.Rect(0, 0, 1, 1, 2, 3));
        });
        image = k.Read(target);
        Near(At(5, 4), Pixel(image, 1, 1), "through a buffer", 0);
        Near(At(6, 6), Pixel(image, 2, 3), "through a buffer, end", 0);
        Assert.Throws<ArgumentOutOfRangeException>(() => k.D.BeginCommands().CopyTextureRegionToBuffer(source, TextureRegion.Rect(0, 0, 0, 0, 8, 8), buffer, 0, 0));
        Assert.Throws<ArgumentException>(() => k.D.BeginCommands().CopyTextureRegionToBuffer(source, TextureRegion.Rect(0, 0, 0, 0, 1, 1), buffer, 2, 0));

        var msaa = k.Target(samples: 4);
        var resolved = k.Target();
        k.Run(e =>
        {
            e.BeginRenderPass(ColorAttachment.Clear(msaa, 0, 1, 0, 1)).EndPass();
            e.ResolveTexture(msaa, TextureRegion.Rect(0, 0, 2, 2, 3, 3), resolved, new TextureLocation(0, 0, 1, 1));
        });
        image = k.Read(resolved);
        Near(G, Pixel(image, 1, 1), "resolved", 0);
        Near(G, Pixel(image, 3, 3), "resolved end", 0);
        Near(zero, Pixel(image, 4, 4), "outside the resolve", 0);

        var mipped = k.Target(mips: 4);
        k.D.WriteTexture(mipped, 0, 0, pixels);
        var marker = new byte[16];
        marker.AsSpan().Fill(9);
        k.D.WriteTexture(mipped, 2, 0, marker);
        k.Run(e => e.GenerateMips(mipped, 0, 2));
        Near([10, 10, 0, 255], Pixel(k.Read(mipped, 1), 0, 0, 4), "level 1 generated");
        Assert.Equal(marker, k.Read(mipped, 2));
        k.Run(e => e.GenerateMips(mipped, 1, 3));
        Near([30, 30, 0, 255], Pixel(k.Read(mipped, 2), 0, 0, 2), "level 2 generated from level 1");
    }

    [Fact]
    public void DepthStencilRegionsVolumesAndCubeFaces()
    {
        using var k = new Kit();
        var format = GpuFormat.Depth32FloatStencil8;
        var from = k.Target(format);
        var to = k.Target(format);
        k.Run(e => e.BeginRenderPass([], new DepthAttachment { Target = from, Load = LoadOp.Clear, ClearDepth = 0.25f, ClearStencil = 7 }).EndPass());
        k.Run(e => e.CopyTextureRegion(from, TextureRegion.Rect(0, 0, 2, 2, 4, 4), to, new TextureLocation(0, 0, 0, 0)));
        var texel = new byte[2 * 8];
        k.D.ReadTexture(to, TextureRegion.Rect(0, 0, 3, 0, 2, 1), texel);
        Assert.Equal(0.25f, MemoryMarshal.Read<float>(texel));
        Assert.Equal(7, texel[4]);
        Assert.Equal(0f, MemoryMarshal.Read<float>(texel.AsSpan(8)));
        Assert.Equal(0, texel[12]);

        var usage = TextureUsage.Sampled | TextureUsage.CopySource | TextureUsage.CopyDestination;
        var volume = k.Own(k.D.CreateTexture(new TextureDesc(4, 4, GpuFormat.Rgba8Unorm, usage) { Dimension = TextureDimension.D3, Depth = 4, ZeroInitialize = true }));
        var cube = k.Own(k.D.CreateTexture(new TextureDesc(4, 4, GpuFormat.Rgba8Unorm, usage) { Dimension = TextureDimension.Cube, ArrayLayers = 6, ZeroInitialize = true }));
        k.D.WriteTexture(volume, new TextureRegion(0, 0, 1, 1, 2, 1, 1), [1, 2, 3, 4]);
        k.Run(e => e.CopyTextureRegion(volume, new TextureRegion(0, 0, 1, 1, 2, 1, 1), cube, new TextureLocation(0, 5, 3, 3)));
        var one = new byte[4];
        k.D.ReadTexture(cube, new TextureRegion(0, 5, 3, 3, 0, 1, 1), one);
        Assert.Equal([1, 2, 3, 4], one);
        k.Run(e => e.CopyTextureRegion(cube, new TextureRegion(0, 5, 3, 3, 0, 1, 1), volume, new TextureLocation(0, 0, 0, 0, 3)));
        k.D.ReadTexture(volume, new TextureRegion(0, 0, 0, 0, 3, 1, 1), one);
        Assert.Equal([1, 2, 3, 4], one);
    }

    [Fact]
    public void OcclusionQueriesAnswerWhetherSamplesPassed()
    {
        using var k = new Kit();
        Assert.SkipUnless(k.D.Capabilities.OcclusionQueries, "no occlusion queries");
        var target = k.Target();
        var depth = k.Target(GpuFormat.Depth32Float);
        var pipeline = k.Pipeline(new DepthStencilState(GpuFormat.Depth32Float) { DepthCompare = CompareFunction.Less });
        var queries = k.Own(k.D.CreateOcclusionQuerySet(2));
        var results = new ulong[2];
        Assert.False(k.D.TryReadOcclusionQueries(queries, 0, results));

        void Record(GpuCommandEncoder e)
        {
            var pass = e.BeginRenderPass(ColorAttachment.Clear(target, 0, 0, 0, 1), new DepthAttachment { Target = depth, Load = LoadOp.Clear, ClearDepth = 0.5f });
            pass.BeginOcclusionQuery(queries, 0);
            Draw(pass, pipeline, Red with { Depth = 0.25f });
            pass.EndOcclusionQuery();
            pass.BeginOcclusionQuery(queries, 1);
            Draw(pass, pipeline, Red with { Depth = 0.75f });
            pass.EndOcclusionQuery();
            Assert.Throws<InvalidOperationException>(() => pass.BeginOcclusionQuery(queries, 1));
            Assert.Throws<InvalidOperationException>(pass.EndOcclusionQuery);
            pass.EndPass();
        }

        for (var round = 0; round < 2; round++)
        {
            var e = k.D.BeginCommands();
            Record(e);
            // Recorded and not submitted: no answer, not even the previous round's.
            Assert.False(k.D.TryReadOcclusionQueries(queries, 0, results));
            k.D.Submit(e);
            k.D.WaitIdle();
            Assert.True(k.D.TryReadOcclusionQueries(queries, 0, results));
            Assert.NotEqual(0UL, results[0]);
            Assert.Equal(0UL, results[1]);
        }
    }

    [Fact]
    public void RobustAccessKeepsAVertexFetchPastTheEndDefined()
    {
        Assert.SkipUnless(GpuBackends.Selected == GpuBackend.Vulkan, "robust access is a Vulkan device option");
        using var d = TestDevices.OrSkip(() => GpuBackends.CreateDevice(new GpuDeviceOptions { Validation = true, RequireValidation = true, RobustAccess = true }));
        Assert.True(d.Capabilities.RobustBufferAccess);
        {
            using var layout = d.CreatePipelineLayout([], new PushConstantRange(32, ShaderStage.Vertex | ShaderStage.Pixel));
            using var vs = d.CreateShader(new ShaderSource(ShaderStage.Vertex, Gl.VSFloat.EntryPoint) { SpirV = Gl.VSFloat.SpirV });
            using var ps = d.CreateShader(new ShaderSource(ShaderStage.Pixel, Gl.PSVarying.EntryPoint) { SpirV = Gl.PSVarying.SpirV });
            using var buffer = d.CreateBuffer(new BufferDesc(16, BufferUsage.Vertex) { ZeroInitialize = true });
            using var target = d.CreateTexture(new TextureDesc(Size, Size, GpuFormat.Rgba8Unorm, TextureUsage.RenderTarget | TextureUsage.CopySource));
            using var pipeline = d.CreateGraphicsPipeline(new GraphicsPipelineDesc
            {
                Layout = layout,
                Vertex = vs,
                Pixel = ps,
                ColorTargets = [new(GpuFormat.Rgba8Unorm)],
                VertexBuffers = [new VertexBufferLayout { Stride = 16, Attributes = new VertexElement[] { new(0, VertexFormat.Float4, 0) } }],
            });
            var e = d.BeginCommands();
            var pass = e.BeginRenderPass(ColorAttachment.Clear(target, 0, 0, 0, 1));
            pass.SetPipeline(pipeline);
            pass.SetVertexBuffer(0, buffer);
            pass.SetPushConstants(0, MemoryMarshal.AsBytes(new ReadOnlySpan<Push>(in Red)));
            pass.Draw(3);
            pass.EndPass();
            d.Submit(e);
            d.WaitIdle();
        }

        Assert.Empty(d.TakeValidationMessages());
    }
}
