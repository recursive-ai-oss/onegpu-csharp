using RecursiveAI.OneGpu.Metal.Interop;

namespace RecursiveAI.OneGpu.Metal;

/// <summary>Conversions from the backend-neutral enums to Metal's.</summary>
internal static class MetalMap
{
    public static nuint Pixel(GpuFormat f) => f switch
    {
        GpuFormat.R8Unorm => MT.R8Unorm,
        GpuFormat.Rg8Unorm => MT.Rg8Unorm,
        GpuFormat.Rgba8Unorm => MT.Rgba8Unorm,
        GpuFormat.Rgba8UnormSrgb => MT.Rgba8UnormSrgb,
        GpuFormat.Bgra8Unorm => MT.Bgra8Unorm,
        GpuFormat.Bgra8UnormSrgb => MT.Bgra8UnormSrgb,
        GpuFormat.R16Float => MT.R16Float,
        GpuFormat.Rg16Float => MT.Rg16Float,
        GpuFormat.Rgba16Float => MT.Rgba16Float,
        GpuFormat.R32Float => MT.R32Float,
        GpuFormat.Rg32Float => MT.Rg32Float,
        GpuFormat.Rgba32Float => MT.Rgba32Float,
        GpuFormat.R32Uint => MT.R32Uint,
        GpuFormat.Rg11B10Float => MT.Rg11B10Float,
        GpuFormat.Rgb10A2Unorm => MT.Rgb10A2Unorm,
        GpuFormat.Depth16Unorm => MT.Depth16Unorm,
        // MTLPixelFormat values.
        GpuFormat.R8Snorm => 12,
        GpuFormat.R8Uint => 13,
        GpuFormat.R8Sint => 14,
        GpuFormat.Rg8Snorm => 32,
        GpuFormat.Rg8Uint => 33,
        GpuFormat.Rg8Sint => 34,
        GpuFormat.Rgba8Snorm => 72,
        GpuFormat.Rgba8Uint => 73,
        GpuFormat.Rgba8Sint => 74,
        GpuFormat.R16Uint => 23,
        GpuFormat.R16Sint => 24,
        GpuFormat.Rg16Uint => 63,
        GpuFormat.Rg16Sint => 64,
        GpuFormat.Rgba16Uint => 113,
        GpuFormat.Rgba16Sint => 114,
        GpuFormat.R32Sint => 54,
        GpuFormat.Rg32Uint => 103,
        GpuFormat.Rg32Sint => 104,
        GpuFormat.Rgba32Uint => 123,
        GpuFormat.Rgba32Sint => 124,
        GpuFormat.R5G6B5Unorm => 40,
        GpuFormat.Rgb5A1Unorm => 41,
        GpuFormat.Rgba4Unorm => 42,
        GpuFormat.Rgb10A2Uint => 91,
        GpuFormat.Rgb9E5Float => 93,
        GpuFormat.Depth32Float => MT.Depth32Float,
        GpuFormat.Depth32FloatStencil8 => MT.Depth32FloatStencil8,
        _ => throw new ArgumentException($"format {f} is not supported", nameof(f)),
    };

    public static bool IsDepth(GpuFormat f) => f is GpuFormat.Depth16Unorm or GpuFormat.Depth32Float or GpuFormat.Depth32FloatStencil8;

    public static bool HasStencil(GpuFormat f) => f == GpuFormat.Depth32FloatStencil8;

    /// <summary>Refuses the fixed-function state this backend does not set yet.</summary>
    public static void CheckSupported(GraphicsPipelineDesc desc)
    {
        ArgumentNullException.ThrowIfNull(desc);
        if (desc.Topology == PrimitiveTopology.TriangleFan)
        {
            throw new GpuUnsupportedException("Metal has no triangle fans", nameof(GpuCapabilities.TriangleFans), "triangle fans");
        }

        if (desc.DepthStencil?.Stencil is not null)
        {
            throw new GpuUnsupportedException("the Metal backend does not test stencil yet", nameof(GpuCapabilities.Stencil), "stencil");
        }

        foreach (var t in desc.ColorTargets)
        {
            if (t.Blend is { } b && (Constant(b.Color.Source) || Constant(b.Color.Destination) || Constant(b.Alpha.Source) || Constant(b.Alpha.Destination)))
            {
                throw new GpuUnsupportedException("the Metal backend does not set a blend constant yet", "BlendConstant", "a blend constant");
            }
        }

        static bool Constant(BlendFactor f) => f is BlendFactor.Constant or BlendFactor.OneMinusConstant or BlendFactor.ConstantAlpha or BlendFactor.OneMinusConstantAlpha;
    }

    /// <summary>An integer clear value as Metal takes it: a double holds every 32-bit integer exactly.</summary>
    public static MTLClearColor ClearInteger(GpuFormat format, in GpuClearInteger v)
    {
        var signed = FormatTraits.IsSignedInteger(format);
        double Value(uint bits) => signed ? unchecked((int)bits) : bits;
        return new MTLClearColor { Red = Value(v.R), Green = Value(v.G), Blue = Value(v.B), Alpha = Value(v.A) };
    }

    // MTLVertexFormat
    public static nuint Vertex(VertexFormat f) => f switch
    {
        VertexFormat.Float1 => 28,
        VertexFormat.Float2 => 29,
        VertexFormat.Float3 => 30,
        VertexFormat.Float4 => 31,
        VertexFormat.Half2 => 25,
        VertexFormat.Half4 => 27,
        VertexFormat.UInt1 => 36,
        VertexFormat.UInt2 => 37,
        VertexFormat.UInt4 => 39,
        VertexFormat.SInt1 => 32,
        VertexFormat.SInt2 => 33,
        VertexFormat.UNorm8x4 => 9,
        VertexFormat.UInt8x4 => 3,
        VertexFormat.UNorm16x2 => 19,
        VertexFormat.UNorm16x4 => 21,
        VertexFormat.UNorm8x1 => 47,
        VertexFormat.UNorm8x2 => 7,
        VertexFormat.UNorm8x3 => 8,
        VertexFormat.SNorm8x1 => 48,
        VertexFormat.SNorm8x2 => 10,
        VertexFormat.SNorm8x3 => 11,
        VertexFormat.SNorm8x4 => 12,
        VertexFormat.UInt8x1 => 45,
        VertexFormat.UInt8x2 => 1,
        VertexFormat.UInt8x3 => 2,
        VertexFormat.SInt8x1 => 46,
        VertexFormat.SInt8x2 => 4,
        VertexFormat.SInt8x3 => 5,
        VertexFormat.SInt8x4 => 6,
        VertexFormat.UNorm16x1 => 51,
        VertexFormat.UNorm16x3 => 20,
        VertexFormat.SNorm16x1 => 52,
        VertexFormat.SNorm16x2 => 22,
        VertexFormat.SNorm16x3 => 23,
        VertexFormat.SNorm16x4 => 24,
        VertexFormat.UInt16x1 => 49,
        VertexFormat.UInt16x2 => 13,
        VertexFormat.UInt16x3 => 14,
        VertexFormat.UInt16x4 => 15,
        VertexFormat.SInt16x1 => 50,
        VertexFormat.SInt16x2 => 16,
        VertexFormat.SInt16x3 => 17,
        VertexFormat.SInt16x4 => 18,
        VertexFormat.Half1 => 53,
        VertexFormat.Half3 => 26,
        VertexFormat.UInt3 => 38,
        VertexFormat.SInt3 => 34,
        VertexFormat.SInt4 => 35,
        VertexFormat.SNorm10x10x10x2 => 40,
        VertexFormat.UNorm10x10x10x2 => 41,
        _ => throw new ArgumentException($"vertex format {f} is not supported", nameof(f)),
    };

    public static nuint Primitive(PrimitiveTopology t) => t switch
    {
        PrimitiveTopology.TriangleList => MT.Triangle,
        PrimitiveTopology.TriangleStrip => MT.TriangleStrip,
        PrimitiveTopology.LineList => MT.Line,
        PrimitiveTopology.LineStrip => 2, // MTLPrimitiveTypeLineStrip
        _ => MT.Point,
    };

    // MTLPrimitiveTopologyClass
    public static nuint TopologyClass(PrimitiveTopology t) => t switch
    {
        PrimitiveTopology.LineList or PrimitiveTopology.LineStrip => 2,
        PrimitiveTopology.PointList => 1,
        _ => 3,
    };

    public static nuint Compare(CompareFunction c) => c switch
    {
        CompareFunction.Never => 0,
        CompareFunction.Less => 1,
        CompareFunction.Equal => 2,
        CompareFunction.LessEqual => 3,
        CompareFunction.Greater => 4,
        CompareFunction.NotEqual => 5,
        CompareFunction.GreaterEqual => 6,
        _ => 7,
    };

    public static nuint Blend(BlendFactor f) => f switch
    {
        BlendFactor.Zero => 0,
        BlendFactor.One => 1,
        BlendFactor.Source => 2,
        BlendFactor.OneMinusSource => 3,
        BlendFactor.SourceAlpha => 4,
        BlendFactor.OneMinusSourceAlpha => 5,
        BlendFactor.Destination => 6,
        BlendFactor.OneMinusDestination => 7,
        BlendFactor.DestinationAlpha => 8,
        BlendFactor.SourceAlphaSaturated => 10,
        _ => 9,
    };

    public static nuint BlendOp(BlendOperation o) => o switch
    {
        BlendOperation.Add => 0,
        BlendOperation.Subtract => 1,
        BlendOperation.ReverseSubtract => 2,
        BlendOperation.Min => 3,
        _ => 4,
    };

    // MTLColorWriteMask: alpha is bit 0, blue bit 1, green bit 2, red bit 3.
    public static nuint WriteMask(ColorWriteMask m)
    {
        nuint r = 0;
        if ((m & ColorWriteMask.Red) != 0)
        {
            r |= 8;
        }

        if ((m & ColorWriteMask.Green) != 0)
        {
            r |= 4;
        }

        if ((m & ColorWriteMask.Blue) != 0)
        {
            r |= 2;
        }

        if ((m & ColorWriteMask.Alpha) != 0)
        {
            r |= 1;
        }

        return r;
    }

    public static nuint Filter(FilterMode f) => f == FilterMode.Linear ? 1u : 0u;

    // MTLSamplerAddressMode: ClampToEdge 0, Repeat 2, MirrorRepeat 3.
    public static nuint Address(AddressMode a) => a switch
    {
        AddressMode.Repeat => 2,
        AddressMode.MirrorRepeat => 3,
        _ => 0,
    };

    public static nuint Load(LoadOp l) => l switch
    {
        LoadOp.Clear => MT.LoadClear,
        LoadOp.Load => MT.LoadLoad,
        _ => MT.LoadDontCare,
    };
}
