using System.Runtime.InteropServices;
using System.Text;
using RecursiveAI.OneGpu.Vulkan.Interop;

namespace RecursiveAI.OneGpu.Vulkan;

/// <summary>Short-lived native memory for building Vulkan create-info chains; freed all at once.</summary>
internal sealed unsafe class Arena : IDisposable
{
    readonly List<nint> _blocks = [];

    public T* Alloc<T>(int count = 1)
        where T : unmanaged
    {
        var bytes = (nuint)(Math.Max(count, 1) * sizeof(T));
        var p = NativeMemory.AllocZeroed(bytes);
        _blocks.Add((nint)p);
        return (T*)p;
    }

    public T* Copy<T>(ReadOnlySpan<T> items)
        where T : unmanaged
    {
        var p = Alloc<T>(items.Length);
        items.CopyTo(new Span<T>(p, items.Length));
        return p;
    }

    public byte* Utf8(string text)
    {
        var bytes = Encoding.UTF8.GetByteCount(text);
        var p = Alloc<byte>(bytes + 1);
        Encoding.UTF8.GetBytes(text, new Span<byte>(p, bytes));
        return p;
    }

    public void Dispose()
    {
        foreach (var b in _blocks)
        {
            NativeMemory.Free((void*)b);
        }

        _blocks.Clear();
    }
}

/// <summary>Maps portable enums to Vulkan.</summary>
internal static class VkMap
{
    public static VkFormat Format(GpuFormat f) => f switch
    {
        GpuFormat.R8Unorm => VkFormat.R8Unorm,
        GpuFormat.Rg8Unorm => VkFormat.R8G8Unorm,
        GpuFormat.Rgba8Unorm => VkFormat.R8G8B8A8Unorm,
        GpuFormat.Rgba8UnormSrgb => VkFormat.R8G8B8A8Srgb,
        GpuFormat.Bgra8Unorm => VkFormat.B8G8R8A8Unorm,
        GpuFormat.Bgra8UnormSrgb => VkFormat.B8G8R8A8Srgb,
        GpuFormat.R16Float => VkFormat.R16Sfloat,
        GpuFormat.Rgba16Float => VkFormat.R16G16B16A16Sfloat,
        GpuFormat.R32Float => VkFormat.R32Sfloat,
        GpuFormat.Rg32Float => VkFormat.R32G32Sfloat,
        GpuFormat.Rgba32Float => VkFormat.R32G32B32A32Sfloat,
        GpuFormat.R32Uint => VkFormat.R32Uint,
        GpuFormat.Depth32Float => VkFormat.D32Sfloat,
        GpuFormat.Depth32FloatStencil8 => VkFormat.D32SfloatS8Uint,
        GpuFormat.Rg16Float => VkFormat.R16G16Sfloat,
        GpuFormat.Rg11B10Float => VkFormat.B10G11R11UfloatPack32,
        GpuFormat.Rgb10A2Unorm => VkFormat.A2B10G10R10UnormPack32,
        GpuFormat.Depth16Unorm => VkFormat.D16Unorm,
        GpuFormat.Depth24UnormStencil8 => VkFormat.D24UnormS8Uint,
        GpuFormat.Stencil8 => VkFormat.S8Uint,
        GpuFormat.R8Snorm => VkFormat.R8Snorm,
        GpuFormat.R8Uint => VkFormat.R8Uint,
        GpuFormat.R8Sint => VkFormat.R8Sint,
        GpuFormat.Rg8Snorm => VkFormat.R8G8Snorm,
        GpuFormat.Rg8Uint => VkFormat.R8G8Uint,
        GpuFormat.Rg8Sint => VkFormat.R8G8Sint,
        GpuFormat.Rgba8Snorm => VkFormat.R8G8B8A8Snorm,
        GpuFormat.Rgba8Uint => VkFormat.R8G8B8A8Uint,
        GpuFormat.Rgba8Sint => VkFormat.R8G8B8A8Sint,
        GpuFormat.R16Uint => VkFormat.R16Uint,
        GpuFormat.R16Sint => VkFormat.R16Sint,
        GpuFormat.Rg16Uint => VkFormat.R16G16Uint,
        GpuFormat.Rg16Sint => VkFormat.R16G16Sint,
        GpuFormat.Rgba16Uint => VkFormat.R16G16B16A16Uint,
        GpuFormat.Rgba16Sint => VkFormat.R16G16B16A16Sint,
        GpuFormat.R32Sint => VkFormat.R32Sint,
        GpuFormat.Rg32Uint => VkFormat.R32G32Uint,
        GpuFormat.Rg32Sint => VkFormat.R32G32Sint,
        GpuFormat.Rgba32Uint => VkFormat.R32G32B32A32Uint,
        GpuFormat.Rgba32Sint => VkFormat.R32G32B32A32Sint,
        GpuFormat.R5G6B5Unorm => VkFormat.R5G6B5UnormPack16,
        GpuFormat.Rgba4Unorm => VkFormat.R4G4B4A4UnormPack16,
        GpuFormat.Rgb5A1Unorm => VkFormat.R5G5B5A1UnormPack16,
        GpuFormat.Rgb9E5Float => VkFormat.E5B9G9R9UfloatPack32,
        GpuFormat.Rgb10A2Uint => VkFormat.A2B10G10R10UintPack32,
        _ => throw new ArgumentOutOfRangeException(nameof(f), f, "unsupported format"),
    };

    public static GpuFormat FromVk(VkFormat f) => f switch
    {
        VkFormat.B8G8R8A8Unorm => GpuFormat.Bgra8Unorm,
        VkFormat.B8G8R8A8Srgb => GpuFormat.Bgra8UnormSrgb,
        VkFormat.R8G8B8A8Unorm => GpuFormat.Rgba8Unorm,
        VkFormat.R8G8B8A8Srgb => GpuFormat.Rgba8UnormSrgb,
        _ => GpuFormat.Undefined,
    };

    /// <summary>Whether the format is a depth, stencil or combined format.</summary>
    public static bool IsDepth(GpuFormat f) => FormatTraits.HasDepth(f) || FormatTraits.HasStencil(f);

    /// <summary>The aspect a sampled view of a depth or stencil format shows: depth, or stencil where there is no depth.</summary>
    public static VkImageAspectFlagBits SampledAspect(GpuFormat f) => FormatTraits.HasDepth(f) ? VkImageAspectFlagBits.Depth : VkImageAspectFlagBits.Stencil;

    public static VkImageAspectFlagBits Aspect(GpuFormat f) => f switch
    {
        GpuFormat.Depth32Float or GpuFormat.Depth16Unorm => VkImageAspectFlagBits.Depth,
        GpuFormat.Depth32FloatStencil8 or GpuFormat.Depth24UnormStencil8 => VkImageAspectFlagBits.Depth | VkImageAspectFlagBits.Stencil,
        GpuFormat.Stencil8 => VkImageAspectFlagBits.Stencil,
        _ => VkImageAspectFlagBits.Color,
    };

    public static VkFormat Vertex(VertexFormat f) => f switch
    {
        VertexFormat.Float1 => VkFormat.R32Sfloat,
        VertexFormat.Float2 => VkFormat.R32G32Sfloat,
        VertexFormat.Float3 => VkFormat.R32G32B32Sfloat,
        VertexFormat.Float4 => VkFormat.R32G32B32A32Sfloat,
        VertexFormat.Half2 => VkFormat.R16G16Sfloat,
        VertexFormat.Half4 => VkFormat.R16G16B16A16Sfloat,
        VertexFormat.UInt1 => VkFormat.R32Uint,
        VertexFormat.UInt2 => VkFormat.R32G32Uint,
        VertexFormat.UInt4 => VkFormat.R32G32B32A32Uint,
        VertexFormat.SInt1 => VkFormat.R32Sint,
        VertexFormat.SInt2 => VkFormat.R32G32Sint,
        VertexFormat.UNorm8x4 => VkFormat.R8G8B8A8Unorm,
        VertexFormat.UInt8x4 => VkFormat.R8G8B8A8Uint,
        VertexFormat.UNorm16x2 => VkFormat.R16G16Unorm,
        VertexFormat.UNorm16x4 => VkFormat.R16G16B16A16Unorm,
        VertexFormat.UNorm8x1 => VkFormat.R8Unorm,
        VertexFormat.UNorm8x2 => VkFormat.R8G8Unorm,
        VertexFormat.UNorm8x3 => VkFormat.R8G8B8Unorm,
        VertexFormat.SNorm8x1 => VkFormat.R8Snorm,
        VertexFormat.SNorm8x2 => VkFormat.R8G8Snorm,
        VertexFormat.SNorm8x3 => VkFormat.R8G8B8Snorm,
        VertexFormat.SNorm8x4 => VkFormat.R8G8B8A8Snorm,
        VertexFormat.UInt8x1 => VkFormat.R8Uint,
        VertexFormat.UInt8x2 => VkFormat.R8G8Uint,
        VertexFormat.UInt8x3 => VkFormat.R8G8B8Uint,
        VertexFormat.SInt8x1 => VkFormat.R8Sint,
        VertexFormat.SInt8x2 => VkFormat.R8G8Sint,
        VertexFormat.SInt8x3 => VkFormat.R8G8B8Sint,
        VertexFormat.SInt8x4 => VkFormat.R8G8B8A8Sint,
        VertexFormat.UScaled8x1 => VkFormat.R8Uscaled,
        VertexFormat.UScaled8x2 => VkFormat.R8G8Uscaled,
        VertexFormat.UScaled8x3 => VkFormat.R8G8B8Uscaled,
        VertexFormat.UScaled8x4 => VkFormat.R8G8B8A8Uscaled,
        VertexFormat.SScaled8x1 => VkFormat.R8Sscaled,
        VertexFormat.SScaled8x2 => VkFormat.R8G8Sscaled,
        VertexFormat.SScaled8x3 => VkFormat.R8G8B8Sscaled,
        VertexFormat.SScaled8x4 => VkFormat.R8G8B8A8Sscaled,
        VertexFormat.UNorm16x1 => VkFormat.R16Unorm,
        VertexFormat.UNorm16x3 => VkFormat.R16G16B16Unorm,
        VertexFormat.SNorm16x1 => VkFormat.R16Snorm,
        VertexFormat.SNorm16x2 => VkFormat.R16G16Snorm,
        VertexFormat.SNorm16x3 => VkFormat.R16G16B16Snorm,
        VertexFormat.SNorm16x4 => VkFormat.R16G16B16A16Snorm,
        VertexFormat.UInt16x1 => VkFormat.R16Uint,
        VertexFormat.UInt16x2 => VkFormat.R16G16Uint,
        VertexFormat.UInt16x3 => VkFormat.R16G16B16Uint,
        VertexFormat.UInt16x4 => VkFormat.R16G16B16A16Uint,
        VertexFormat.SInt16x1 => VkFormat.R16Sint,
        VertexFormat.SInt16x2 => VkFormat.R16G16Sint,
        VertexFormat.SInt16x3 => VkFormat.R16G16B16Sint,
        VertexFormat.SInt16x4 => VkFormat.R16G16B16A16Sint,
        VertexFormat.UScaled16x1 => VkFormat.R16Uscaled,
        VertexFormat.UScaled16x2 => VkFormat.R16G16Uscaled,
        VertexFormat.UScaled16x3 => VkFormat.R16G16B16Uscaled,
        VertexFormat.UScaled16x4 => VkFormat.R16G16B16A16Uscaled,
        VertexFormat.SScaled16x1 => VkFormat.R16Sscaled,
        VertexFormat.SScaled16x2 => VkFormat.R16G16Sscaled,
        VertexFormat.SScaled16x3 => VkFormat.R16G16B16Sscaled,
        VertexFormat.SScaled16x4 => VkFormat.R16G16B16A16Sscaled,
        VertexFormat.Half1 => VkFormat.R16Sfloat,
        VertexFormat.Half3 => VkFormat.R16G16B16Sfloat,
        VertexFormat.UInt3 => VkFormat.R32G32B32Uint,
        VertexFormat.SInt3 => VkFormat.R32G32B32Sint,
        VertexFormat.SInt4 => VkFormat.R32G32B32A32Sint,
        VertexFormat.UNorm10x10x10x2 => VkFormat.A2B10G10R10UnormPack32,
        VertexFormat.SNorm10x10x10x2 => VkFormat.A2B10G10R10SnormPack32,
        VertexFormat.UScaled10x10x10x2 => VkFormat.A2B10G10R10UscaledPack32,
        VertexFormat.SScaled10x10x10x2 => VkFormat.A2B10G10R10SscaledPack32,
        _ => throw new ArgumentOutOfRangeException(nameof(f), f, "unsupported vertex format"),
    };

    public static VkStencilOp Stencil(StencilOperation o) => o switch
    {
        StencilOperation.Keep => VkStencilOp.Keep,
        StencilOperation.Zero => VkStencilOp.Zero,
        StencilOperation.Replace => VkStencilOp.Replace,
        StencilOperation.IncrementClamp => VkStencilOp.IncrementAndClamp,
        StencilOperation.DecrementClamp => VkStencilOp.DecrementAndClamp,
        StencilOperation.Invert => VkStencilOp.Invert,
        StencilOperation.IncrementWrap => VkStencilOp.IncrementAndWrap,
        StencilOperation.DecrementWrap => VkStencilOp.DecrementAndWrap,
        _ => throw new ArgumentOutOfRangeException(nameof(o)),
    };

    public static VkStencilOpState Face(in StencilFaceState f) => new()
    {
        failOp = Stencil(f.FailOperation),
        passOp = Stencil(f.PassOperation),
        depthFailOp = Stencil(f.DepthFailOperation),
        compareOp = Compare(f.Compare),
        compareMask = f.ReadMask,
        writeMask = f.WriteMask,
    };

    public static VkComponentSwizzle Component(ComponentSource c) => c switch
    {
        ComponentSource.Identity => VkComponentSwizzle.Identity,
        ComponentSource.Zero => VkComponentSwizzle.Zero,
        ComponentSource.One => VkComponentSwizzle.One,
        ComponentSource.Red => VkComponentSwizzle.R,
        ComponentSource.Green => VkComponentSwizzle.G,
        ComponentSource.Blue => VkComponentSwizzle.B,
        ComponentSource.Alpha => VkComponentSwizzle.A,
        _ => throw new ArgumentOutOfRangeException(nameof(c)),
    };

    public static VkShaderStageFlagBits Stages(ShaderStage s)
    {
        var r = (VkShaderStageFlagBits)0;
        if ((s & ShaderStage.Vertex) != 0)
        {
            r |= VkShaderStageFlagBits.Vertex;
        }

        if ((s & ShaderStage.Pixel) != 0)
        {
            r |= VkShaderStageFlagBits.Fragment;
        }

        if ((s & ShaderStage.Compute) != 0)
        {
            r |= VkShaderStageFlagBits.Compute;
        }

        return r;
    }

    public static VkDescriptorType Descriptor(ResourceKind k, bool dynamic = false) => k switch
    {
        ResourceKind.ConstantBuffer => dynamic ? VkDescriptorType.UniformBufferDynamic : VkDescriptorType.UniformBuffer,
        ResourceKind.StorageBuffer or ResourceKind.ReadOnlyStorageBuffer => dynamic ? VkDescriptorType.StorageBufferDynamic : VkDescriptorType.StorageBuffer,
        ResourceKind.SampledTexture => VkDescriptorType.SampledImage,
        ResourceKind.Sampler => VkDescriptorType.Sampler,
        ResourceKind.StorageTexture => VkDescriptorType.StorageImage,
        _ => throw new ArgumentOutOfRangeException(nameof(k)),
    };

    public static VkBlendFactor Factor(BlendFactor f) => f switch
    {
        BlendFactor.Zero => VkBlendFactor.Zero,
        BlendFactor.One => VkBlendFactor.One,
        BlendFactor.Source => VkBlendFactor.SrcColor,
        BlendFactor.OneMinusSource => VkBlendFactor.OneMinusSrcColor,
        BlendFactor.SourceAlpha => VkBlendFactor.SrcAlpha,
        BlendFactor.OneMinusSourceAlpha => VkBlendFactor.OneMinusSrcAlpha,
        BlendFactor.Destination => VkBlendFactor.DstColor,
        BlendFactor.OneMinusDestination => VkBlendFactor.OneMinusDstColor,
        BlendFactor.DestinationAlpha => VkBlendFactor.DstAlpha,
        BlendFactor.OneMinusDestinationAlpha => VkBlendFactor.OneMinusDstAlpha,
        BlendFactor.SourceAlphaSaturated => VkBlendFactor.SrcAlphaSaturate,
        BlendFactor.Constant => VkBlendFactor.ConstantColor,
        BlendFactor.OneMinusConstant => VkBlendFactor.OneMinusConstantColor,
        BlendFactor.ConstantAlpha => VkBlendFactor.ConstantAlpha,
        BlendFactor.OneMinusConstantAlpha => VkBlendFactor.OneMinusConstantAlpha,
        _ => throw new ArgumentOutOfRangeException(nameof(f)),
    };

    public static VkBlendOp Op(BlendOperation o) => o switch
    {
        BlendOperation.Add => VkBlendOp.Add,
        BlendOperation.Subtract => VkBlendOp.Subtract,
        BlendOperation.ReverseSubtract => VkBlendOp.ReverseSubtract,
        BlendOperation.Min => VkBlendOp.Min,
        BlendOperation.Max => VkBlendOp.Max,
        _ => throw new ArgumentOutOfRangeException(nameof(o)),
    };

    public static VkCompareOp Compare(CompareFunction c) => c switch
    {
        CompareFunction.Never => VkCompareOp.Never,
        CompareFunction.Less => VkCompareOp.Less,
        CompareFunction.Equal => VkCompareOp.Equal,
        CompareFunction.LessEqual => VkCompareOp.LessOrEqual,
        CompareFunction.Greater => VkCompareOp.Greater,
        CompareFunction.NotEqual => VkCompareOp.NotEqual,
        CompareFunction.GreaterEqual => VkCompareOp.GreaterOrEqual,
        CompareFunction.Always => VkCompareOp.Always,
        _ => throw new ArgumentOutOfRangeException(nameof(c)),
    };

    public static VkSamplerAddressMode Address(AddressMode a) => a switch
    {
        AddressMode.ClampToEdge => VkSamplerAddressMode.ClampToEdge,
        AddressMode.Repeat => VkSamplerAddressMode.Repeat,
        AddressMode.MirrorRepeat => VkSamplerAddressMode.MirroredRepeat,
        _ => throw new ArgumentOutOfRangeException(nameof(a)),
    };

    public static VkImageViewType ViewType(TextureViewKind k) => k switch
    {
        TextureViewKind.D2 => VkImageViewType._2D,
        TextureViewKind.D2Array => VkImageViewType._2DArray,
        TextureViewKind.Cube => VkImageViewType.Cube,
        TextureViewKind.CubeArray => VkImageViewType.CubeArray,
        TextureViewKind.D3 => VkImageViewType._3D,
        _ => throw new ArgumentOutOfRangeException(nameof(k)),
    };

    public static VkFilter Filter(FilterMode f) => f == FilterMode.Linear ? VkFilter.Linear : VkFilter.Nearest;

    public static VkSampleCountFlagBits Samples(uint n) => n switch
    {
        1 => VkSampleCountFlagBits._1,
        2 => VkSampleCountFlagBits._2,
        4 => VkSampleCountFlagBits._4,
        8 => VkSampleCountFlagBits._8,
        _ => throw new ArgumentOutOfRangeException(nameof(n), n, "sample count must be 1, 2, 4 or 8"),
    };

    public static VkBufferUsageFlagBits BufferUsage(BufferUsage u)
    {
        var r = (VkBufferUsageFlagBits)0;
        if ((u & RecursiveAI.OneGpu.BufferUsage.Vertex) != 0)
        {
            r |= VkBufferUsageFlagBits.VertexBuffer;
        }

        if ((u & RecursiveAI.OneGpu.BufferUsage.Index) != 0)
        {
            r |= VkBufferUsageFlagBits.IndexBuffer;
        }

        if ((u & RecursiveAI.OneGpu.BufferUsage.Uniform) != 0)
        {
            r |= VkBufferUsageFlagBits.UniformBuffer;
        }

        if ((u & RecursiveAI.OneGpu.BufferUsage.Storage) != 0)
        {
            r |= VkBufferUsageFlagBits.StorageBuffer;
        }

        if ((u & RecursiveAI.OneGpu.BufferUsage.CopySource) != 0)
        {
            r |= VkBufferUsageFlagBits.TransferSrc;
        }

        if ((u & RecursiveAI.OneGpu.BufferUsage.CopyDestination) != 0)
        {
            r |= VkBufferUsageFlagBits.TransferDst;
        }

        if ((u & RecursiveAI.OneGpu.BufferUsage.Indirect) != 0)
        {
            r |= VkBufferUsageFlagBits.IndirectBuffer;
        }

        return r;
    }
}
