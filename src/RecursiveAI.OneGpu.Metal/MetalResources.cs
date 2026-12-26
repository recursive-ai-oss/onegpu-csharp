using RecursiveAI.OneGpu.Metal.Interop;

namespace RecursiveAI.OneGpu.Metal;

/// <summary>An NSRange.</summary>
[System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
internal struct NSRange
{
    public nuint Location, Length;

    public NSRange(nuint location, nuint length)
    {
        Location = location;
        Length = length;
    }
}

/// <summary>Argument checks for the Metal backend's own objects.</summary>
internal static class MetalChecks
{
    /// <summary>Refuses null, disposed, foreign-device and foreign-backend objects, and returns the object as its Metal type.</summary>
    internal static T Use<T>(GpuDevice device, GpuObject? item, string parameter)
        where T : GpuObject
    {
        var o = GpuChecks.Use(device, item, parameter);
        return o as T ?? throw new ArgumentException($"{parameter} belongs to another backend", parameter);
    }
}

internal sealed class MetalBuffer : GpuBuffer
{
    readonly MetalDevice? _owner;
    public nint Handle;

    public MetalBuffer(nint handle, in BufferDesc desc, MetalDevice? owner = null)
    {
        Handle = handle;
        Size = desc.Size;
        Usage = desc.Usage;
        Label = desc.Label;
        _owner = owner;
        _owner?.BufferCreated(this, desc.Size);
    }

    internal override GpuDevice? OwnerDevice => _owner;

    public override void Dispose()
    {
        MarkDisposed();
        if (Handle == 0)
        {
            return;
        }

        Objc.Release(ref Handle);
        _owner?.BufferReleased(this, Size);
    }
}

internal sealed class MetalTexture : GpuTexture
{
    /// <summary>The device that made this object.</summary>
    internal MetalDevice? Owner { get; init; }

    internal override GpuDevice? OwnerDevice => Owner;

    public nint Handle;
    readonly bool _owned;
    readonly List<(TextureViewDesc Desc, nint View)> _views = [];

    public MetalTexture(nint handle, bool owned, in TextureDesc desc)
    {
        Handle = handle;
        _owned = owned;
        Width = desc.Width;
        Height = desc.Height;
        Format = desc.Format;
        Usage = desc.Usage;
        MipLevels = desc.MipLevels;
        ArrayLayers = desc.ArrayLayers;
        SampleCount = desc.SampleCount;
        Dimension = desc.Dimension;
        Depth = desc.Dimension == TextureDimension.D3 ? desc.Depth : 1;
        Label = desc.Label;
    }

    /// <summary>The Metal texture a shader binds: the texture itself, or a view of part of it.</summary>
    public nint ShaderView(TextureViewDesc? desc)
    {
        if (desc is not { } d)
        {
            return Handle;
        }

        if (d.Swizzle != default)
        {
            throw new GpuUnsupportedException("the Metal backend does not swizzle texture views yet", nameof(GpuCapabilities.TextureSwizzle), "texture view swizzles");
        }

        foreach (var v in _views)
        {
            if (v.Desc == d)
            {
                return v.View;
            }
        }

        var levels = d.MipCount == 0 ? MipLevels - Math.Min(d.BaseMip, MipLevels) : d.MipCount;
        var layers = Dimension == TextureDimension.D3 ? 1u : d.LayerCount == 0 ? ArrayLayers - Math.Min(d.BaseLayer, ArrayLayers) : d.LayerCount;
        if (d.BaseMip + levels > MipLevels || d.BaseLayer + layers > ArrayLayers || levels == 0 || layers == 0)
        {
            throw new ArgumentOutOfRangeException(nameof(desc), "texture view range extends past the texture's mip levels or layers");
        }

        var kind = d.Kind;
        if (kind == TextureViewKind.Auto)
        {
            kind = Dimension switch
            {
                TextureDimension.D3 => TextureViewKind.D3,
                TextureDimension.Cube => layers == 1 ? TextureViewKind.D2 : layers == 6 ? TextureViewKind.Cube : layers % 6 == 0 ? TextureViewKind.CubeArray : TextureViewKind.D2Array,
                _ => layers == 1 ? TextureViewKind.D2 : TextureViewKind.D2Array,
            };
        }

        if (kind == TextureViewKind.D3 != (Dimension == TextureDimension.D3))
        {
            throw new ArgumentException("only 3D textures have 3D views, and 3D textures only have 3D views", nameof(desc));
        }

        if ((kind == TextureViewKind.Cube && layers != 6) || (kind == TextureViewKind.CubeArray && (layers % 6 != 0 || layers == 0)) || (kind == TextureViewKind.D2 && layers != 1))
        {
            throw new ArgumentException($"a {kind} view cannot show {layers} layers", nameof(desc));
        }

        if (kind is TextureViewKind.Cube or TextureViewKind.CubeArray && Dimension != TextureDimension.Cube)
        {
            throw new ArgumentException("cube views need a cube texture", nameof(desc));
        }

        var type = kind switch
        {
            TextureViewKind.D2 => MT.Tex2D,
            TextureViewKind.D2Array => MT.Tex2DArray,
            TextureViewKind.Cube => MT.TexCube,
            TextureViewKind.CubeArray => MT.TexCubeArray,
            _ => MT.Tex3D,
        };
        using var pool = new Pool();
        var view = Msg.Obj(Handle, Sel.newTextureViewWithPixelFormat_textureType_levels_slices_,
            MetalMap.Pixel(Format), type, new NSRange(d.BaseMip, levels), new NSRange(d.BaseLayer, layers));
        if (view == 0)
        {
            throw new GpuException("could not create a texture view");
        }

        _views.Add((d, view));
        return view;
    }

    public override void Dispose()
    {
        MarkDisposed();
        foreach (var (_, v) in _views)
        {
            Objc.objc_release(v);
        }

        _views.Clear();
        if (_owned)
        {
            Objc.Release(ref Handle);
        }
        else
        {
            Handle = 0;
        }
    }
}

internal sealed class MetalSampler : GpuSampler
{
    /// <summary>The device that made this object.</summary>
    internal MetalDevice? Owner { get; init; }

    internal override GpuDevice? OwnerDevice => Owner;

    public nint Handle;

    public MetalSampler(nint handle) => Handle = handle;

    public override void Dispose()
    {
        MarkDisposed();
        Objc.Release(ref Handle);
    }
}

/// <summary>Where an entry point's resources sit in each Metal argument table, found by (set, binding).</summary>
internal sealed class SlotTable
{
    static readonly OneShader.Layouts.ResourceLayout[] None = [];
    readonly OneShader.Layouts.ResourceLayout[] _resources;

    public SlotTable(OneShader.Layouts.EntryLayout? layout) => _resources = layout is null ? None : [.. layout.Resources];

    public static SlotTable Empty { get; } = new(null);

    /// <summary>The Metal index of a resource, or -1 when the entry point does not use it.</summary>
    public int Lookup(uint set, uint binding)
    {
        foreach (var r in _resources)
        {
            if (r.Set == set && r.Binding == binding)
            {
                return r.MetalIndex == OneShader.Layouts.LayoutSlots.None ? -1 : (int)r.MetalIndex;
            }
        }

        return -1;
    }
}

internal sealed class MetalShader : GpuShader
{
    /// <summary>The device that made this object.</summary>
    internal MetalDevice? Owner { get; init; }

    internal override GpuDevice? OwnerDevice => Owner;

    public nint Library, Function;
    public readonly SlotTable Slots;
    public readonly (uint X, uint Y, uint Z) GroupSize;
    public readonly uint VertexBufferBase;
    public readonly int PushIndex;

    public MetalShader(nint library, nint function, ShaderStage stage, string entry, SlotTable slots, (uint, uint, uint) group, uint vertexBufferBase, int pushIndex)
    {
        PushIndex = pushIndex;
        Library = library;
        Function = function;
        Stage = stage;
        EntryPoint = entry;
        Slots = slots;
        GroupSize = group;
        VertexBufferBase = vertexBufferBase;
    }

    public override void Dispose()
    {
        MarkDisposed();
        Objc.Release(ref Function);
        Objc.Release(ref Library);
    }
}

internal sealed class MetalPipelineLayout : GpuPipelineLayout
{
    /// <summary>The device that made this object.</summary>
    internal MetalDevice? Owner { get; init; }

    internal override GpuDevice? OwnerDevice => Owner;

    public readonly ResourceBinding[][] Sets;
    public readonly PushConstantRange Push;

    public MetalPipelineLayout(ResourceBinding[][] sets, PushConstantRange push)
    {
        Sets = sets;
        Push = push;
        SetCount = sets.Length;
    }

    public override void Dispose() => MarkDisposed();
}

/// <summary>One binding of a bind group: the Metal objects (with offsets for buffers) behind it.</summary>
internal struct BoundBinding
{
    public uint Binding;
    public ResourceKind Kind;
    public ShaderStage Stages;
    public int DynamicIndex;
    public nint[] Handles;
    public ulong[] Offsets;

    /// <summary>For a dynamic buffer binding: the size of the buffer and the explicit range size, so a dynamic offset can be checked against them.</summary>
    public ulong BufferSize;
    public ulong RangeSize;
}

internal sealed class MetalBindGroup : GpuBindGroup
{
    /// <summary>The device that made this object.</summary>
    internal MetalDevice? Owner { get; init; }

    internal override GpuDevice? OwnerDevice => Owner;

    public readonly MetalPipelineLayout Layout;
    public readonly uint Set;
    public readonly BoundBinding[] Bindings;
    public readonly int DynamicCount;
    bool _disposed;

    public MetalBindGroup(MetalPipelineLayout layout, uint set, BoundBinding[] bindings, int dynamicCount)
    {
        Layout = layout;
        Set = set;
        Bindings = bindings;
        DynamicCount = dynamicCount;
    }

    public override void Dispose()
    {
        MarkDisposed();
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        foreach (var b in Bindings)
        {
            foreach (var h in b.Handles)
            {
                Objc.objc_release(h);
            }
        }
    }
}

internal sealed class MetalGraphicsPipeline : GpuGraphicsPipeline
{
    public MetalGraphicsPipeline(string? label) => Label = label;

    /// <summary>The device that made this object.</summary>
    internal MetalDevice? Owner { get; init; }

    internal override GpuDevice? OwnerDevice => Owner;

    public nint State, DepthState;
    public MetalPipelineLayout Layout = null!;
    public SlotTable VertexSlots = null!;
    public SlotTable PixelSlots = null!;
    public nuint Primitive, Cull, Winding, DepthClip;
    public float DepthBias, SlopeScale, BiasClamp;
    public uint VertexBufferBase;
    public int VertexPushIndex = -1, PixelPushIndex = -1;

    public override void Dispose()
    {
        MarkDisposed();
        Objc.Release(ref State);
        Objc.Release(ref DepthState);
    }
}

internal sealed class MetalComputePipeline : GpuComputePipeline
{
    /// <summary>The device that made this object.</summary>
    internal MetalDevice? Owner { get; init; }

    internal override GpuDevice? OwnerDevice => Owner;

    public MetalComputePipeline(string? label) => Label = label;

    public nint State;
    public MetalPipelineLayout Layout = null!;
    public SlotTable Slots = null!;
    public (uint X, uint Y, uint Z) Group;
    public int PushIndex = -1;

    public override uint ReportedWorkgroupMemoryBytes => State == 0 ? 0 : (uint)Msg.UL(State, Sel.staticThreadgroupMemoryLength);

    public override void Dispose()
    {
        MarkDisposed();
        Objc.Release(ref State);
    }
}

/// <summary>A counter sample buffer holding GPU timestamps, plus what the host needs to know about them: which are written and when the writer finishes.</summary>
internal sealed class MetalTimestampSet : GpuTimestampSet
{
    nint _buffer;
    readonly ulong[] _written;
    readonly ulong[] _pairStart;

    internal MetalTimestampSet(nint buffer, uint count)
    {
        _buffer = buffer;
        Count = count;
        _written = new ulong[(count + 63) / 64];
        _pairStart = new ulong[(count + 63) / 64];
    }

    /// <summary>The MTLCounterSampleBuffer.</summary>
    internal nint Buffer => _buffer;

    /// <summary>Serial of the latest submission that records into the set; its results are readable once that submission has completed.</summary>
    internal ulong PendingSerial;

    /// <summary>One past the highest slot any pass has been given.</summary>
    internal uint Extent;

    /// <summary>Notes that a pass writes slots <paramref name="start"/> (its beginning) and <paramref name="start"/> + 1 (its end).</summary>
    internal void MarkPair(uint start)
    {
        _written[start >> 6] |= 1UL << (int)(start & 63);
        var end = start + 1;
        _written[end >> 6] |= 1UL << (int)(end & 63);
        _pairStart[start >> 6] |= 1UL << (int)(start & 63);
        _pairStart[end >> 6] &= ~(1UL << (int)(end & 63));
        Extent = Math.Max(Extent, end + 1);
    }

    internal bool IsWritten(uint query) => (_written[query >> 6] & (1UL << (int)(query & 63))) != 0;

    /// <summary>The slot recorded together with <paramref name="query"/>: the end of the pass for a beginning, the beginning for an end.</summary>
    internal uint PartnerOf(uint query) => (_pairStart[query >> 6] & (1UL << (int)(query & 63))) != 0 ? query + 1 : query - 1;

    public override void Dispose() => Objc.Release(ref _buffer);
}
