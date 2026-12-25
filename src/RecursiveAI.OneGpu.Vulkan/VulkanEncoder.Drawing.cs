using RecursiveAI.OneGpu.Vulkan.Interop;

namespace RecursiveAI.OneGpu.Vulkan;

/// <summary>Clears, region copies, blits and resolves.</summary>
internal sealed unsafe partial class VulkanEncoder
{
    readonly List<(VulkanOcclusionQuerySet Set, uint Index)> _queries = [];

    internal void NoteQuery(VulkanOcclusionQuerySet set, uint index)
    {
        set.Serials[index] = ulong.MaxValue;
        _queries.Add((set, index));
    }

    internal void StampQueries(ulong serial)
    {
        foreach (var (set, index) in _queries)
        {
            set.Serials[index] = serial;
        }
    }

    internal void ClearToZero(VulkanBuffer buffer)
    {
        Barrier(buffer, Use.CopyDestination);
        _dev.Fns.vkCmdFillBuffer(Current, buffer.Handle, 0, VulkanDevice.WholeSize, 0);
    }

    internal void ClearToZero(VulkanTexture t)
    {
        Barrier(t, Use.CopyDestination);
        var range = new VkImageSubresourceRange { aspectMask = t.Aspect, baseMipLevel = 0, levelCount = t.MipLevels, baseArrayLayer = 0, layerCount = t.ArrayLayers };
        if (VkMap.IsDepth(t.Format))
        {
            VkClearDepthStencilValue value = default;
            _dev.Fns.vkCmdClearDepthStencilImage(Current, t.Handle, VkImageLayout.TransferDstOptimal, &value, 1, &range);
        }
        else
        {
            VkClearColorValue value = default;
            _dev.Fns.vkCmdClearColorImage(Current, t.Handle, VkImageLayout.TransferDstOptimal, &value, 1, &range);
        }
    }

    static void SetClearColor(ref VkClearValue value, GpuFormat format, in ColorAttachment c)
    {
        if (!FormatTraits.IsInteger(format))
        {
            value.color.float32[0] = c.ClearR;
            value.color.float32[1] = c.ClearG;
            value.color.float32[2] = c.ClearB;
            value.color.float32[3] = c.ClearA;
            return;
        }

        var signed = FormatTraits.IsSignedInteger(format);
        var v = c.IntegerClear ?? new GpuClearInteger(Convert(c.ClearR), Convert(c.ClearG), Convert(c.ClearB), Convert(c.ClearA));
        value.color.uint32[0] = v.R;
        value.color.uint32[1] = v.G;
        value.color.uint32[2] = v.B;
        value.color.uint32[3] = v.A;

        // Conversions from float to integer saturate, and NaN becomes 0.
        uint Convert(float f) => signed ? unchecked((uint)(int)f) : (uint)f;
    }

    // Source and destination of a copy between two textures, or the two ends inside one.
    (VkImageLayout Source, VkImageLayout Destination) CopyLayouts(VulkanTexture source, VulkanTexture destination)
    {
        if (ReferenceEquals(source, destination))
        {
            Barrier(source, Use.CopyBoth);
            return (VkImageLayout.General, VkImageLayout.General);
        }

        Barrier(source, Use.CopySource);
        Barrier(destination, Use.CopyDestination);
        return (VkImageLayout.TransferSrcOptimal, VkImageLayout.TransferDstOptimal);
    }

    (VulkanTexture Source, VulkanTexture Destination) CopyPair(GpuTexture source, GpuTexture destination)
    {
        EnsureNoPass();
        var s = (VulkanTexture)GpuChecks.Use(_dev, source, nameof(source));
        var d = (VulkanTexture)GpuChecks.Use(_dev, destination, nameof(destination));
        if ((s.Usage & TextureUsage.CopySource) == 0 || (d.Usage & TextureUsage.CopyDestination) == 0)
        {
            throw new ArgumentException("copy needs CopySource on the source and CopyDestination on the destination texture");
        }

        return (s, d);
    }

    static TextureRegion At(in TextureLocation at, in TextureRegion size) =>
        new(at.MipLevel, at.Layer, at.X, at.Y, at.Z, size.Width, size.Height, size.Depth);

    static bool Empty(in TextureRegion r) => r.Width == 0 || r.Height == 0 || r.Depth == 0;

    static VkOffset3D Corner(in TextureRegion r) => new() { x = (int)r.X, y = (int)r.Y, z = (int)r.Z };

    public override void CopyTextureRegion(GpuTexture source, in TextureRegion sourceRegion, GpuTexture destination, in TextureLocation destinationLocation)
    {
        var (s, d) = CopyPair(source, destination);
        if (s.Format != d.Format || s.SampleCount != d.SampleCount)
        {
            throw new ArgumentException("a region copy needs textures of one format and sample count", nameof(destination));
        }

        var to = At(destinationLocation, sourceRegion);
        GpuChecks.Box(s, sourceRegion, nameof(sourceRegion));
        GpuChecks.Box(d, to, nameof(destinationLocation));
        if (Empty(sourceRegion))
        {
            return;
        }

        if (ReferenceEquals(s, d) && GpuChecks.Overlap(sourceRegion, to))
        {
            throw new ArgumentException("source and destination boxes overlap", nameof(destinationLocation));
        }

        var copy = new VkImageCopy
        {
            srcSubresource = Layers(s, sourceRegion.MipLevel, sourceRegion.Layer),
            srcOffset = Corner(sourceRegion),
            dstSubresource = Layers(d, to.MipLevel, to.Layer),
            dstOffset = Corner(to),
            extent = new VkExtent3D { width = to.Width, height = to.Height, depth = to.Depth },
        };
        var (from, into) = CopyLayouts(s, d);
        _dev.Fns.vkCmdCopyImage(Current, s.Handle, from, d.Handle, into, 1, &copy);
    }

    public override void BlitTexture(GpuTexture source, in TextureRegion sourceRegion, GpuTexture destination, in TextureRegion destinationRegion, FilterMode filter, bool flipX, bool flipY)
    {
        var (s, d) = CopyPair(source, destination);
        if (s.SampleCount != 1 || d.SampleCount != 1)
        {
            throw new ArgumentException("blits need single-sample textures; resolve first", nameof(source));
        }

        if (VkMap.IsDepth(s.Format) || VkMap.IsDepth(d.Format))
        {
            if (s.Format != d.Format || filter != FilterMode.Nearest)
            {
                throw new ArgumentException("depth and stencil blits need one format and Nearest", nameof(filter));
            }
        }
        else if (FormatTraits.IsUnsignedInteger(s.Format) != FormatTraits.IsUnsignedInteger(d.Format)
            || FormatTraits.IsSignedInteger(s.Format) != FormatTraits.IsSignedInteger(d.Format))
        {
            throw new ArgumentException($"{s.Format} cannot blit to {d.Format}: the kinds of value differ", nameof(destination));
        }

        GpuChecks.Box(s, sourceRegion, nameof(sourceRegion));
        GpuChecks.Box(d, destinationRegion, nameof(destinationRegion));
        if (Empty(sourceRegion) || Empty(destinationRegion))
        {
            return;
        }

        if (ReferenceEquals(s, d) && GpuChecks.Overlap(sourceRegion, destinationRegion))
        {
            throw new ArgumentException("source and destination boxes overlap", nameof(destinationRegion));
        }

        var from = _dev.GetFormatCapabilities(s.Format);
        if (!from.BlitSource || !_dev.GetFormatCapabilities(d.Format).BlitDestination || (filter == FilterMode.Linear && !from.Filterable))
        {
            throw new GpuUnsupportedException($"{_dev.Adapter.Name} cannot blit {s.Format} to {d.Format} with {filter} filtering", "Blit", $"a blit of {s.Format} to {d.Format}", "not offered");
        }

        var blit = new VkImageBlit
        {
            srcSubresource = Layers(s, sourceRegion.MipLevel, sourceRegion.Layer),
            dstSubresource = Layers(d, destinationRegion.MipLevel, destinationRegion.Layer),
        };
        blit.srcOffsets[0] = Corner(sourceRegion);
        blit.srcOffsets[1] = FarCorner(sourceRegion);
        var near = Corner(destinationRegion);
        var far = FarCorner(destinationRegion);
        if (flipX)
        {
            (near.x, far.x) = (far.x, near.x);
        }

        if (flipY)
        {
            (near.y, far.y) = (far.y, near.y);
        }

        blit.dstOffsets[0] = near;
        blit.dstOffsets[1] = far;
        var (sl, dl) = CopyLayouts(s, d);
        _dev.Fns.vkCmdBlitImage(Current, s.Handle, sl, d.Handle, dl, 1, &blit, VkMap.Filter(filter));

        static VkOffset3D FarCorner(in TextureRegion r) => new() { x = (int)(r.X + r.Width), y = (int)(r.Y + r.Height), z = (int)(r.Z + r.Depth) };
    }

    public override void ResolveTexture(GpuTexture source, in TextureRegion sourceRegion, GpuTexture destination, in TextureLocation destinationLocation)
    {
        var (s, d) = CopyPair(source, destination);
        if (s.SampleCount == 1 || d.SampleCount != 1 || s.Format != d.Format || VkMap.IsDepth(s.Format))
        {
            throw new ArgumentException("a resolve goes from a multisampled color texture to a single-sample one of the same format", nameof(destination));
        }

        var to = At(destinationLocation, sourceRegion);
        GpuChecks.Box(s, sourceRegion, nameof(sourceRegion));
        GpuChecks.Box(d, to, nameof(destinationLocation));
        if (Empty(sourceRegion))
        {
            return;
        }

        if (!_dev.GetFormatCapabilities(d.Format).Renderable)
        {
            throw new GpuUnsupportedException($"{_dev.Adapter.Name} cannot resolve {d.Format}", "Renderable", $"rendering into {d.Format}", "not offered");
        }

        var resolve = new VkImageResolve
        {
            srcSubresource = Layers(s, sourceRegion.MipLevel, sourceRegion.Layer),
            srcOffset = Corner(sourceRegion),
            dstSubresource = Layers(d, to.MipLevel, to.Layer),
            dstOffset = Corner(to),
            extent = new VkExtent3D { width = to.Width, height = to.Height, depth = 1 },
        };
        Barrier(s, Use.CopySource);
        Barrier(d, Use.CopyDestination);
        _dev.Fns.vkCmdResolveImage(Current, s.Handle, VkImageLayout.TransferSrcOptimal, d.Handle, VkImageLayout.TransferDstOptimal, 1, &resolve);
    }

    (VulkanTexture Texture, VulkanBuffer Buffer, VkBufferImageCopy Copy) BufferCopy(GpuTexture texture, in TextureRegion region, GpuBuffer buffer, ulong offset, uint bytesPerRow, bool intoTexture)
    {
        EnsureNoPass();
        var t = (VulkanTexture)GpuChecks.Use(_dev, texture, nameof(texture));
        var b = (VulkanBuffer)GpuChecks.Use(_dev, buffer, nameof(buffer));
        if ((b.Usage & (intoTexture ? BufferUsage.CopySource : BufferUsage.CopyDestination)) == 0
            || (t.Usage & (intoTexture ? TextureUsage.CopyDestination : TextureUsage.CopySource)) == 0)
        {
            throw new ArgumentException("the buffer and texture need the copy usages of their side", nameof(buffer));
        }

        if (t.SampleCount != 1 || FormatTraits.HasDepthAndStencil(t.Format))
        {
            throw new ArgumentException("buffer copies need a single-sample texture that is not combined depth and stencil", nameof(texture));
        }

        GpuChecks.Box(t, region, nameof(region));
        var row = GpuChecks.BufferRows(b, offset, bytesPerRow, t.Format, region);
        var copy = new VkBufferImageCopy
        {
            bufferOffset = offset,
            bufferRowLength = row,
            imageSubresource = Layers(t, region.MipLevel, region.Layer),
            imageOffset = Corner(region),
            imageExtent = new VkExtent3D { width = region.Width, height = region.Height, depth = region.Depth },
        };
        return (t, b, copy);
    }

    public override void CopyTextureRegionToBuffer(GpuTexture source, in TextureRegion sourceRegion, GpuBuffer destination, ulong destinationOffset, uint bytesPerRow)
    {
        var (t, b, copy) = BufferCopy(source, sourceRegion, destination, destinationOffset, bytesPerRow, intoTexture: false);
        if (Empty(sourceRegion))
        {
            return;
        }

        Barrier(t, Use.CopySource);
        Barrier(b, Use.CopyDestination);
        _dev.Fns.vkCmdCopyImageToBuffer(Current, t.Handle, VkImageLayout.TransferSrcOptimal, b.Handle, 1, &copy);
    }

    public override void CopyBufferToTextureRegion(GpuBuffer source, ulong sourceOffset, uint bytesPerRow, GpuTexture destination, in TextureRegion destinationRegion)
    {
        var (t, b, copy) = BufferCopy(destination, destinationRegion, source, sourceOffset, bytesPerRow, intoTexture: true);
        if (Empty(destinationRegion))
        {
            return;
        }

        Barrier(b, Use.CopySource);
        Barrier(t, Use.CopyDestination);
        _dev.Fns.vkCmdCopyBufferToImage(Current, b.Handle, t.Handle, VkImageLayout.TransferDstOptimal, 1, &copy);
    }
}

internal sealed unsafe partial class VulkanRenderPass
{
    // Query indices already used in this pass: their reset sits in the buffer before the pass, so each can begin only once.
    readonly HashSet<(VulkanOcclusionQuerySet, uint)> _usedQueries = [];
    (VulkanOcclusionQuerySet Set, uint Index)? _openQuery;

    void ResetQueryState()
    {
        _usedQueries.Clear();
        _openQuery = null;
    }

    void CheckNoOpenQuery()
    {
        if (_openQuery is not null)
        {
            throw new InvalidOperationException("an occlusion query is still open; end it before the pass ends");
        }
    }

    public override void SetStencilReference(uint front, uint back)
    {
        Check();
        Dev.Fns.vkCmdSetStencilReference(_pass, VkStencilFaceFlagBits.Front, front & 0xFF);
        Dev.Fns.vkCmdSetStencilReference(_pass, VkStencilFaceFlagBits.Back, back & 0xFF);
    }

    public override void SetBlendConstant(float r, float g, float b, float a)
    {
        Check();
        var v = stackalloc float[4] { r, g, b, a };
        Dev.Fns.vkCmdSetBlendConstants(_pass, v);
    }

    public override void BeginOcclusionQuery(GpuOcclusionQuerySet queries, uint index)
    {
        Check();
        var s = (VulkanOcclusionQuerySet)GpuChecks.Use(Dev, queries, nameof(queries));
        if (index >= s.Count)
        {
            throw new ArgumentOutOfRangeException(nameof(index), "the query set has no such query");
        }

        if (_openQuery is not null || !_usedQueries.Add((s, index)))
        {
            throw new InvalidOperationException("one occlusion query can be open at a time, and a query index is used once per pass");
        }

        Dev.Fns.vkCmdResetQueryPool(_pre, s.Handle, index, 1);
        Dev.Fns.vkCmdBeginQuery(_pass, s.Handle, index, 0);
        _openQuery = (s, index);
        _enc.NoteQuery(s, index);
    }

    public override void EndOcclusionQuery()
    {
        Check();
        if (_openQuery is not { } q)
        {
            throw new InvalidOperationException("no occlusion query is open");
        }

        Dev.Fns.vkCmdEndQuery(_pass, q.Set.Handle, q.Index);
        _openQuery = null;
    }
}
