using RecursiveAI.OneGpu.Vulkan.Interop;

namespace RecursiveAI.OneGpu.Vulkan;

/// <summary>
/// Records commands into a pool of Vulkan command buffers. A render pass uses two buffers: one for the barriers that must precede
/// it (they cannot be recorded inside a pass) and one for the pass itself; they are submitted in that order.
/// </summary>
internal sealed unsafe partial class VulkanEncoder : GpuCommandEncoder
{
    readonly VulkanDevice _dev;
    VkCommandPool _pool;
    // Sized for a busy frame (two buffers per pass) so a pooled encoder that last recorded a small upload does not grow these on the
    // first big frame it gets; which encoder a frame gets depends on how fast the GPU retires earlier ones.
    const int CommandBufferHeadroom = 128;
    readonly List<VkCommandBuffer> _all = new(CommandBufferHeadroom);
    int _used;
    VkCommandBuffer _cur;
    bool _curOpen;
    bool _finished;
    readonly List<VulkanTexture> _swapTouched = [];
    readonly VulkanRenderPass _render;
    readonly VulkanComputePass _compute;
    internal bool InPass;
    VulkanTimestampSet? _timingSet;
    uint _timingFirst, _timingMax, _timingUsed;
    int _endQuery = -1;
    VulkanTimestampSet? _endSet;

    /// <summary>Command buffers to submit, in order.</summary>
    internal readonly List<VkCommandBuffer> Done = new(CommandBufferHeadroom);

    internal VulkanDevice Device => _dev;

    internal bool Touches(VulkanTexture image) => _swapTouched.Contains(image);

    public VulkanEncoder(VulkanDevice dev)
    {
        _dev = dev;
        var ci = new VkCommandPoolCreateInfo { queueFamilyIndex = dev.QueueFamily };
        VkCommandPool pool;
        dev.Check(dev.Fns.vkCreateCommandPool(dev.Handle, &ci, null, &pool), "vkCreateCommandPool");
        dev.Own(VkObjectType.CommandPool, (ulong)pool.Value);
        _pool = pool;
        _render = new VulkanRenderPass(this);
        _compute = new VulkanComputePass(this);
    }

    VkCommandBuffer NextBuffer(bool begin = true)
    {
        VkCommandBuffer cb;
        if (_used < _all.Count)
        {
            cb = _all[_used];
        }
        else
        {
            var ai = new VkCommandBufferAllocateInfo { commandPool = _pool, level = VkCommandBufferLevel.Primary, commandBufferCount = 1 };
            _dev.Check(_dev.Fns.vkAllocateCommandBuffers(_dev.Handle, &ai, &cb), "vkAllocateCommandBuffers");
            _dev.Own(VkObjectType.CommandBuffer, (ulong)cb.Value);
            _all.Add(cb);
        }

        _used++;
        if (begin)
        {
            Begin(cb);
        }

        return cb;
    }

    void Begin(VkCommandBuffer cb)
    {
        var bi = new VkCommandBufferBeginInfo { flags = VkCommandBufferUsageFlagBits.OneTimeSubmit };
        _dev.Check(_dev.Fns.vkBeginCommandBuffer(cb, &bi), "vkBeginCommandBuffer");
    }

    void End(VkCommandBuffer cb) => _dev.Check(_dev.Fns.vkEndCommandBuffer(cb), "vkEndCommandBuffer");

    /// <summary>The buffer for work outside render passes, opened on demand.</summary>
    internal VkCommandBuffer Current
    {
        get
        {
            if (_finished)
            {
                throw new InvalidOperationException("this encoder was already submitted; call BeginCommands for a new one");
            }

            if (!_curOpen)
            {
                _cur = NextBuffer();
                _curOpen = true;
            }

            return _cur;
        }
    }

    bool _stagingOrdered;

    void CloseCurrent()
    {
        if (_curOpen)
        {
            End(_cur);
            Done.Add(_cur);
            _curOpen = false;
            _stagingOrdered = false;
        }
    }

    void EnsureNoPass()
    {
        if (InPass)
        {
            throw new InvalidOperationException("a render or compute pass is open; call End() on it first");
        }
    }

    /// <param name="later">The encoder submitted after this one in the same submission, if any. Images it touches are left in whatever
    /// layout this one's commands end in, because its own commands start from the layout recorded last and return the image to presentation.</param>
    internal void Finish(VulkanEncoder? later = null)
    {
        EnsureNoPass();
        if (_finished)
        {
            throw new InvalidOperationException("this encoder was already submitted");
        }

        // Backbuffers go back to the presentation layout once all drawing is recorded.
        foreach (var t in _swapTouched)
        {
            if (later is null || !later.Touches(t))
            {
                Barrier(t, Use.Present);
            }
        }

        CloseCurrent();
        _finished = true;
    }

    internal void Reset()
    {
        _dev.Check(_dev.Fns.vkResetCommandPool(_dev.Handle, _pool, 0), "vkResetCommandPool");
        _used = 0;
        Done.Clear();
        _queries.Clear();
        _swapTouched.Clear();
        _curOpen = false;
        _stagingOrdered = false;
        _finished = false;
        InPass = false;
        _timingSet = null;
        _endSet = null;
        _endQuery = -1;
        ResetCounts();
    }

    // ---- pass timing ----

    public override void BeginPassTiming(in PassTiming timing)
    {
        EnsureNoPass();
        var set = (VulkanTimestampSet)GpuChecks.Use(_dev, timing.Set, "timing");
        if ((ulong)timing.First + (ulong)timing.MaxPasses * 2 > set.Count)
        {
            throw new ArgumentOutOfRangeException(nameof(timing), "timing range extends past the end of the timestamp set");
        }

        _timingSet = set;
        _timingFirst = timing.First;
        _timingMax = timing.MaxPasses;
        _timingUsed = 0;
    }

    public override uint EndPassTiming()
    {
        EnsureNoPass();
        var n = _timingUsed;
        _timingSet = null;
        _timingUsed = 0;
        return n;
    }

    /// <summary>Takes the next pair of queries for a pass about to begin and resets them (outside any render pass). Returns -1 when passes are not being timed.</summary>
    int TakeTiming(out VulkanTimestampSet? set)
    {
        set = _timingSet;
        if (set is null || _timingUsed >= _timingMax)
        {
            set = null;
            return -1;
        }

        var q = _timingFirst + 2 * _timingUsed++;
        _dev.Fns.vkCmdResetQueryPool(Current, set.Handle, q, 2);
        return (int)q;
    }

    void WriteTimestamp(VkCommandBuffer cb, VulkanTimestampSet set, uint query) =>
        _dev.Fns.vkCmdWriteTimestamp2(cb, VkPipelineStageFlagBits2.AllCommands, set.Handle, query);

    internal void Destroy()
    {
        if (_pool.Value != 0)
        {
            _dev.Fns.vkDestroyCommandPool(_dev.Handle, _pool, null);
            _pool = default;
        }
    }

    internal static void CheckOffsets(VulkanBindGroup g, ReadOnlySpan<uint> offsets)
    {
        if (offsets.Length != g.DynamicCount)
        {
            throw new ArgumentException($"the bind group has {g.DynamicCount} dynamic bindings but {offsets.Length} offsets were given");
        }

        for (var i = 0; i < offsets.Length; i++)
        {
            var o = offsets[i];
            if (o % GpuDevice.DynamicOffsetAlignment != 0)
            {
                throw new ArgumentException($"dynamic offset {o} is not a multiple of {GpuDevice.DynamicOffsetAlignment}");
            }

            // The offset moves the binding's range; the moved range must stay inside the buffer
            // (VUID-vkCmdBindDescriptorSets-pDescriptorSets-01979, -06715).
            if (i < g.Dynamics.Length)
            {
                var r = g.Dynamics[i];
                var start = r.Offset + o;
                if (start < r.Offset || start > r.Buffer.Size || r.Size > r.Buffer.Size - start)
                {
                    throw new ArgumentException($"dynamic offset {o} moves binding {r.Binding} past the end of its buffer ({r.Buffer.Size} bytes)");
                }
            }
        }
    }

    internal static void PushConstants(VulkanDevice dev, VkCommandBuffer cb, VulkanPipelineLayout? layout, uint offset, ReadOnlySpan<byte> data)
    {
        if (layout is null)
        {
            throw new InvalidOperationException("set a pipeline before pushing constants");
        }

        if (offset % 4 != 0 || data.Length % 4 != 0 || (ulong)offset + (ulong)data.Length > layout.Push.Size)
        {
            throw new ArgumentOutOfRangeException(nameof(data), $"push constants must be 4-byte aligned and inside the {layout.Push.Size} bytes the pipeline layout declared");
        }

        if (data.IsEmpty)
        {
            return;
        }

        fixed (byte* p = data)
        {
            dev.Fns.vkCmdPushConstants(cb, layout.Handle, VkMap.Stages(layout.Push.Stages), offset, (uint)data.Length, p);
        }
    }

    // ---- barriers ----

    internal void Barrier(VulkanTexture t, Use use, VkCommandBuffer? into = null)
    {
        if (t.IsSwapchainImage && !_swapTouched.Contains(t))
        {
            _swapTouched.Add(t);
        }

        if (!t.Sync.Transition(use, out var ss, out var sa, out var ds, out var da, out var ol, out var nl))
        {
            return;
        }

        var b = new VkImageMemoryBarrier2
        {
            srcStageMask = ss,
            srcAccessMask = sa,
            dstStageMask = ds,
            dstAccessMask = da,
            oldLayout = ol,
            newLayout = nl,
            srcQueueFamilyIndex = VulkanDevice.QueueFamilyIgnored,
            dstQueueFamilyIndex = VulkanDevice.QueueFamilyIgnored,
            image = t.Handle,
            subresourceRange = new VkImageSubresourceRange { aspectMask = t.Aspect, baseMipLevel = 0, levelCount = t.MipLevels, baseArrayLayer = 0, layerCount = t.ArrayLayers },
        };
        var dep = new VkDependencyInfo { imageMemoryBarrierCount = 1, pImageMemoryBarriers = &b };
        _dev.Fns.vkCmdPipelineBarrier2(into ?? Current, &dep);
    }

    internal void Barrier(VulkanBuffer buf, Use use, VkCommandBuffer? into = null)
    {
        if (!buf.Sync.Transition(use, out var ss, out var sa, out var ds, out var da, out _, out _))
        {
            return;
        }

        var b = new VkBufferMemoryBarrier2
        {
            srcStageMask = ss,
            srcAccessMask = sa,
            dstStageMask = ds,
            dstAccessMask = da,
            srcQueueFamilyIndex = VulkanDevice.QueueFamilyIgnored,
            dstQueueFamilyIndex = VulkanDevice.QueueFamilyIgnored,
            buffer = buf.Handle,
            offset = 0,
            size = VulkanDevice.WholeSize,
        };
        var dep = new VkDependencyInfo { bufferMemoryBarrierCount = 1, pBufferMemoryBarriers = &b };
        _dev.Fns.vkCmdPipelineBarrier2(into ?? Current, &dep);
    }

    internal void SyncGroup(VulkanBindGroup g, VkCommandBuffer into)
    {
        foreach (var u in g.Uses)
        {
            if (u.Texture is not null)
            {
                Barrier(u.Texture, u.Use, into);
            }
            else if (u.Buffer is not null)
            {
                Barrier(u.Buffer, u.Use, into);
            }
        }
    }

    // ---- copies ----

    static VkImageSubresourceLayers Layers(VulkanTexture t, uint mip, uint layer) =>
        new() { aspectMask = t.Aspect, mipLevel = mip, baseArrayLayer = layer, layerCount = 1 };

    // A buffer copy names one aspect (VUID-VkBufferImageCopy-aspectMask-09103), so Depth32FloatStencil8 moves as two regions of one call:
    // depth (4 bytes per texel) at the staging offset and stencil (1 byte per texel) after it. DepthStencilLayout converts to the 8-byte texel.
    static VkImageSubresourceLayers AspectLayers(VulkanTexture t, uint mip, uint layer, VkImageAspectFlagBits aspect) =>
        new() { aspectMask = aspect, mipLevel = mip, baseArrayLayer = layer, layerCount = 1 };

    static void ValidateSubresource(VulkanTexture t, uint mip, uint layer)
    {
        if (mip >= t.MipLevels || layer >= t.ArrayLayers)
        {
            throw new ArgumentOutOfRangeException(nameof(mip), "mip level or layer out of range");
        }
    }

    static VkExtent3D LevelExtent(VulkanTexture t, uint mip) =>
        new() { width = Math.Max(t.Width >> (int)mip, 1), height = Math.Max(t.Height >> (int)mip, 1), depth = Math.Max(t.Depth >> (int)mip, 1) };

    public override void CopyBuffer(GpuBuffer source, ulong sourceOffset, GpuBuffer destination, ulong destinationOffset, ulong size)
    {
        EnsureNoPass();
        var s = (VulkanBuffer)GpuChecks.Use(_dev, source, nameof(source));
        var d = (VulkanBuffer)GpuChecks.Use(_dev, destination, nameof(destination));
        if ((s.Usage & BufferUsage.CopySource) == 0 || (d.Usage & BufferUsage.CopyDestination) == 0)
        {
            throw new ArgumentException("copy needs CopySource on the source and CopyDestination on the destination buffer");
        }

        // Overflow-safe: an offset or size near 2^64 must not wrap past the end check (VUID-vkCmdCopyBuffer-srcOffset-00113, -dstOffset-00114, -size-00115).
        GpuChecks.Range(s.Size, sourceOffset, size, nameof(size), "copy extends past the end of the source buffer");
        GpuChecks.Range(d.Size, destinationOffset, size, nameof(size), "copy extends past the end of the destination buffer");
        if (size == 0)
        {
            // A zero-sized region is invalid for the driver call (VUID-VkBufferCopy-size-01988) and copies nothing.
            return;
        }

        Barrier(s, Use.CopySource);
        Barrier(d, Use.CopyDestination);
        var region = new VkBufferCopy { srcOffset = sourceOffset, dstOffset = destinationOffset, size = size };
        _dev.Fns.vkCmdCopyBuffer(Current, s.Handle, d.Handle, 1, &region);
    }

    // Staging buffers are reused, and their memory is also handed back to the allocator and bound to other buffers, so earlier queue work
    // may have read or written the same bytes. The host wait that proved that work finished is not a dependency the queue can rely on (the
    // spec orders memory accesses only through barriers, semaphores and fences on the device side), so every copy that touches staging
    // says in its own command buffer that all earlier work must finish first.
    void OrderStagingAccess()
    {
        // One barrier per command buffer is enough: it orders everything submitted before the buffer against every copy recorded after it.
        if (_stagingOrdered)
        {
            return;
        }

        _stagingOrdered = true;
        var b = new VkMemoryBarrier2
        {
            srcStageMask = VkPipelineStageFlagBits2.AllCommands,
            srcAccessMask = VkAccessFlagBits2.MemoryRead | VkAccessFlagBits2.MemoryWrite,
            dstStageMask = VkPipelineStageFlagBits2.AllTransfer,
            dstAccessMask = VkAccessFlagBits2.TransferRead | VkAccessFlagBits2.TransferWrite,
        };
        var dep = new VkDependencyInfo { memoryBarrierCount = 1, pMemoryBarriers = &b };
        _dev.Fns.vkCmdPipelineBarrier2(Current, &dep);
    }

    internal void CopyRawToBuffer(VkBuffer staging, ulong srcOffset, VulkanBuffer dst, ulong dstOffset, ulong size)
    {
        Barrier(dst, Use.CopyDestination);
        OrderStagingAccess();
        var region = new VkBufferCopy { srcOffset = srcOffset, dstOffset = dstOffset, size = size };
        _dev.Fns.vkCmdCopyBuffer(Current, staging, dst.Handle, 1, &region);
    }

    internal void CopyBufferToRaw(VulkanBuffer src, ulong srcOffset, VkBuffer staging, ulong size)
    {
        Barrier(src, Use.CopySource);
        OrderStagingAccess();
        var region = new VkBufferCopy { srcOffset = srcOffset, dstOffset = 0, size = size };
        _dev.Fns.vkCmdCopyBuffer(Current, src.Handle, staging, 1, &region);
    }

    internal void CopyRawToTexture(VkBuffer staging, ulong srcOffset, VulkanTexture dst, in TextureRegion r)
    {
        Barrier(dst, Use.CopyDestination);
        OrderStagingAccess();
        var regions = stackalloc VkBufferImageCopy[2];
        var n = 1;
        regions[0] = new VkBufferImageCopy
        {
            bufferOffset = srcOffset,
            imageSubresource = Layers(dst, r.MipLevel, r.Layer),
            imageOffset = new VkOffset3D { x = (int)r.X, y = (int)r.Y, z = (int)r.Z },
            imageExtent = new VkExtent3D { width = r.Width, height = r.Height, depth = r.Depth },
        };
        if (FormatTraits.HasDepthAndStencil(dst.Format))
        {
            regions[0].imageSubresource = AspectLayers(dst, r.MipLevel, r.Layer, VkImageAspectFlagBits.Depth);
            regions[1] = regions[0];
            regions[1].bufferOffset = srcOffset + DepthStencilLayout.DepthBytes((ulong)r.Width * r.Height * r.Depth);
            regions[1].imageSubresource = AspectLayers(dst, r.MipLevel, r.Layer, VkImageAspectFlagBits.Stencil);
            n = 2;
        }

        _dev.Fns.vkCmdCopyBufferToImage(Current, staging, dst.Handle, VkImageLayout.TransferDstOptimal, (uint)n, regions);
    }

    internal void CopyTextureToRaw(VulkanTexture src, uint mip, uint layer, VkBuffer staging)
    {
        var e = LevelExtent(src, mip);
        CopyTextureToRaw(src, new TextureRegion(mip, layer, 0, 0, 0, e.width, e.height, e.depth), staging);
    }

    internal void CopyTextureToRaw(VulkanTexture src, in TextureRegion r, VkBuffer staging)
    {
        var mip = r.MipLevel;
        var layer = r.Layer;
        Barrier(src, Use.CopySource);
        OrderStagingAccess();
        var regions = stackalloc VkBufferImageCopy[2];
        var n = 1;
        var extent = new VkExtent3D { width = r.Width, height = r.Height, depth = r.Depth };
        regions[0] = new VkBufferImageCopy
        {
            bufferOffset = 0,
            imageSubresource = Layers(src, mip, layer),
            imageOffset = new VkOffset3D { x = (int)r.X, y = (int)r.Y, z = (int)r.Z },
            imageExtent = extent,
        };
        if (FormatTraits.HasDepthAndStencil(src.Format))
        {
            regions[0].imageSubresource = AspectLayers(src, mip, layer, VkImageAspectFlagBits.Depth);
            regions[1] = regions[0];
            regions[1].bufferOffset = DepthStencilLayout.DepthBytes((ulong)extent.width * extent.height * extent.depth);
            regions[1].imageSubresource = AspectLayers(src, mip, layer, VkImageAspectFlagBits.Stencil);
            n = 2;
        }

        _dev.Fns.vkCmdCopyImageToBuffer(Current, src.Handle, VkImageLayout.TransferSrcOptimal, staging, (uint)n, regions);
    }

    public override void CopyTextureToBuffer(GpuTexture source, uint mipLevel, uint layer, GpuBuffer destination, ulong destinationOffset)
    {
        EnsureNoPass();
        var t = (VulkanTexture)GpuChecks.Use(_dev, source, nameof(source));
        var d = (VulkanBuffer)GpuChecks.Use(_dev, destination, nameof(destination));
        GpuChecks.BufferTextureCopy(d, destinationOffset, t, mipLevel, layer, intoTexture: false);
        Barrier(t, Use.CopySource);
        Barrier(d, Use.CopyDestination);
        var region = new VkBufferImageCopy { bufferOffset = destinationOffset, imageSubresource = Layers(t, mipLevel, layer), imageExtent = LevelExtent(t, mipLevel) };
        _dev.Fns.vkCmdCopyImageToBuffer(Current, t.Handle, VkImageLayout.TransferSrcOptimal, d.Handle, 1, &region);
    }

    public override void CopyBufferToTexture(GpuBuffer source, ulong sourceOffset, GpuTexture destination, uint mipLevel, uint layer)
    {
        EnsureNoPass();
        var s = (VulkanBuffer)GpuChecks.Use(_dev, source, nameof(source));
        var t = (VulkanTexture)GpuChecks.Use(_dev, destination, nameof(destination));
        GpuChecks.BufferTextureCopy(s, sourceOffset, t, mipLevel, layer, intoTexture: true);
        Barrier(s, Use.CopySource);
        Barrier(t, Use.CopyDestination);
        var region = new VkBufferImageCopy { bufferOffset = sourceOffset, imageSubresource = Layers(t, mipLevel, layer), imageExtent = LevelExtent(t, mipLevel) };
        _dev.Fns.vkCmdCopyBufferToImage(Current, s.Handle, t.Handle, VkImageLayout.TransferDstOptimal, 1, &region);
    }

    public override void CopyTexture(GpuTexture source, GpuTexture destination)
    {
        EnsureNoPass();
        var s = (VulkanTexture)GpuChecks.Use(_dev, source, nameof(source));
        var d = (VulkanTexture)GpuChecks.Use(_dev, destination, nameof(destination));
        if ((s.Usage & TextureUsage.CopySource) == 0 || (d.Usage & TextureUsage.CopyDestination) == 0)
        {
            throw new ArgumentException("copy needs CopySource on the source and CopyDestination on the destination texture");
        }

        if (s.Width != d.Width || s.Height != d.Height || s.Depth != d.Depth || s.Format != d.Format || s.Dimension != d.Dimension
            || s.MipLevels != d.MipLevels || s.ArrayLayers != d.ArrayLayers || s.SampleCount != 1 || d.SampleCount != 1)
        {
            throw new ArgumentException("textures must match in size, format, dimension, mip levels and layers, and not be multisampled", nameof(destination));
        }

        var regions = stackalloc VkImageCopy[(int)s.MipLevels];
        for (var level = 0u; level < s.MipLevels; level++)
        {
            regions[level] = new VkImageCopy
            {
                srcSubresource = new VkImageSubresourceLayers { aspectMask = s.Aspect, mipLevel = level, baseArrayLayer = 0, layerCount = s.ArrayLayers },
                dstSubresource = new VkImageSubresourceLayers { aspectMask = d.Aspect, mipLevel = level, baseArrayLayer = 0, layerCount = d.ArrayLayers },
                extent = LevelExtent(s, level),
            };
        }

        Barrier(s, Use.CopySource);
        Barrier(d, Use.CopyDestination);
        _dev.Fns.vkCmdCopyImage(Current, s.Handle, VkImageLayout.TransferSrcOptimal, d.Handle, VkImageLayout.TransferDstOptimal, s.MipLevels, regions);
    }

    public override void CopyTextureRegion(GpuTexture texture, GpuRect source, uint destinationX, uint destinationY)
    {
        EnsureNoPass();
        var t = (VulkanTexture)GpuChecks.Use(_dev, texture, nameof(texture));
        if ((t.Usage & TextureUsage.CopySource) == 0 || (t.Usage & TextureUsage.CopyDestination) == 0)
        {
            throw new ArgumentException("copying within a texture needs CopySource and CopyDestination (for a backbuffer, CopyDestination in SwapchainDesc.ExtraUsage)", nameof(texture));
        }

        if (t.SampleCount != 1 || VkMap.IsDepth(t.Format) || t.Dimension != TextureDimension.D2)
        {
            throw new ArgumentException("copying within a texture needs a 2D, color, single-sample texture", nameof(texture));
        }

        GpuChecks.RegionInside(t, source, destinationX, destinationY);
        if (source.Width == 0 || source.Height == 0 || (source.X == destinationX && source.Y == destinationY))
        {
            return;
        }

        // vkCmdCopyImage requires the regions not to overlap when source and destination are the same image (Vulkan 1.3, valid usage of
        // vkCmdCopyImage), and a scroll's regions overlap, so the pixels pass through a scratch image: two copies, any overlap.
        var scratch = _dev.RegionScratch(t.Format, source.Width, source.Height);
        var layers = new VkImageSubresourceLayers { aspectMask = t.Aspect, mipLevel = 0, baseArrayLayer = 0, layerCount = 1 };
        var extent = new VkExtent3D { width = source.Width, height = source.Height, depth = 1 };
        var down = new VkImageCopy { srcSubresource = layers, dstSubresource = layers, srcOffset = new VkOffset3D { x = (int)source.X, y = (int)source.Y }, extent = extent };
        Barrier(t, Use.CopySource);
        Barrier(scratch, Use.CopyDestination);
        _dev.Fns.vkCmdCopyImage(Current, t.Handle, VkImageLayout.TransferSrcOptimal, scratch.Handle, VkImageLayout.TransferDstOptimal, 1, &down);
        var back = new VkImageCopy { srcSubresource = layers, dstSubresource = layers, dstOffset = new VkOffset3D { x = (int)destinationX, y = (int)destinationY }, extent = extent };
        Barrier(scratch, Use.CopySource);
        Barrier(t, Use.CopyDestination);
        _dev.Fns.vkCmdCopyImage(Current, scratch.Handle, VkImageLayout.TransferSrcOptimal, t.Handle, VkImageLayout.TransferDstOptimal, 1, &back);
    }

    public override void GenerateMips(GpuTexture texture)
    {
        EnsureNoPass();
        var t = (VulkanTexture)GpuChecks.Use(_dev, texture, nameof(texture));
        if (t.MipLevels < 2)
        {
            return;
        }

        if (VkMap.IsDepth(t.Format))
        {
            throw new ArgumentException("depth textures cannot generate mips", nameof(texture));
        }

        CheckMipFormat(t.Format);
        BlitMips(t, 0, t.MipLevels);
    }

    void CheckMipFormat(GpuFormat format)
    {
        var c = _dev.GetFormatCapabilities(format);
        if (!c.Filterable || !c.BlitSource || !c.BlitDestination)
        {
            throw new GpuUnsupportedException($"{_dev.Adapter.Name} cannot generate mips of a {format} texture", "Filterable", $"linear blits of {format}", "not offered");
        }
    }

    public override void GenerateMips(GpuTexture texture, uint baseMip, uint mipCount)
    {
        EnsureNoPass();
        var t = (VulkanTexture)GpuChecks.Use(_dev, texture, nameof(texture));
        if ((ulong)baseMip + mipCount > t.MipLevels)
        {
            throw new ArgumentOutOfRangeException(nameof(mipCount), "the texture does not have these mip levels");
        }

        if (mipCount < 2)
        {
            return;
        }

        if (VkMap.IsDepth(t.Format))
        {
            throw new ArgumentException("depth textures cannot generate mips", nameof(texture));
        }

        CheckMipFormat(t.Format);
        BlitMips(t, baseMip, mipCount);
    }

    void BlitMips(VulkanTexture t, uint baseMip, uint mipCount)
    {

        // All levels start in the transfer-destination layout; each level is flipped to source just before it feeds the next.
        Barrier(t, Use.CopyDestination);
        var cb = Current;
        var last = baseMip + mipCount - 1;
        for (var level = baseMip + 1; level <= last; level++)
        {
            LevelBarrier(cb, t, level - 1);
            var blit = new VkImageBlit
            {
                srcSubresource = new VkImageSubresourceLayers { aspectMask = t.Aspect, mipLevel = level - 1, baseArrayLayer = 0, layerCount = t.ArrayLayers },
                dstSubresource = new VkImageSubresourceLayers { aspectMask = t.Aspect, mipLevel = level, baseArrayLayer = 0, layerCount = t.ArrayLayers },
            };
            var se = LevelExtent(t, level - 1);
            var de = LevelExtent(t, level);
            blit.srcOffsets[1] = new VkOffset3D { x = (int)se.width, y = (int)se.height, z = (int)se.depth };
            blit.dstOffsets[1] = new VkOffset3D { x = (int)de.width, y = (int)de.height, z = (int)de.depth };
            _dev.Fns.vkCmdBlitImage(cb, t.Handle, VkImageLayout.TransferSrcOptimal, t.Handle, VkImageLayout.TransferDstOptimal, 1, &blit, VkFilter.Linear);
        }

        // The levels that fed nothing join the others, so the whole image has one layout again.
        for (var level = 0u; level < t.MipLevels; level++)
        {
            if (level < baseMip || level >= last)
            {
                LevelBarrier(cb, t, level);
            }
        }

        // The whole image is now a transfer source, last written by the blits.
        t.Sync = new SyncState
        {
            Layout = VkImageLayout.TransferSrcOptimal,
            WriteStage = VkPipelineStageFlagBits2.AllTransfer,
            WriteAccess = VkAccessFlagBits2.TransferWrite,
            ReadStages = VkPipelineStageFlagBits2.None,
        };
    }

    void LevelBarrier(VkCommandBuffer cb, VulkanTexture t, uint level)
    {
        var b = new VkImageMemoryBarrier2
        {
            srcStageMask = VkPipelineStageFlagBits2.AllTransfer,
            srcAccessMask = VkAccessFlagBits2.TransferWrite,
            dstStageMask = VkPipelineStageFlagBits2.AllTransfer,
            dstAccessMask = VkAccessFlagBits2.TransferRead,
            oldLayout = VkImageLayout.TransferDstOptimal,
            newLayout = VkImageLayout.TransferSrcOptimal,
            srcQueueFamilyIndex = VulkanDevice.QueueFamilyIgnored,
            dstQueueFamilyIndex = VulkanDevice.QueueFamilyIgnored,
            image = t.Handle,
            subresourceRange = new VkImageSubresourceRange { aspectMask = t.Aspect, baseMipLevel = level, levelCount = 1, baseArrayLayer = 0, layerCount = t.ArrayLayers },
        };
        var dep = new VkDependencyInfo { imageMemoryBarrierCount = 1, pImageMemoryBarriers = &b };
        _dev.Fns.vkCmdPipelineBarrier2(cb, &dep);
    }

    // ---- passes ----

    public override GpuRenderPass BeginRenderPass(ReadOnlySpan<ColorAttachment> colors, DepthAttachment? depth)
    {
        EnsureNoPass();
        if (_finished)
        {
            throw new InvalidOperationException("this encoder was already submitted");
        }

        if (colors.Length == 0 && depth is null)
        {
            throw new ArgumentException("a render pass needs at least one attachment");
        }

        if (colors.Length > 8)
        {
            throw new ArgumentException("at most 8 color attachments", nameof(colors));
        }

        var timed = TakeTiming(out var timingSet);
        CloseCurrent();
        var pre = NextBuffer();
        var pass = NextBuffer();
        _render.Begin(pre, pass);
        InPass = true;
        if (timed >= 0)
        {
            WriteTimestamp(pass, timingSet!, (uint)timed);
            _endSet = timingSet;
            _endQuery = timed + 1;
        }
        else
        {
            _endSet = null;
            _endQuery = -1;
        }

        VulkanTexture? first = null;
        uint mip0 = 0;
        var infos = stackalloc VkRenderingAttachmentInfo[8];
        for (var i = 0; i < colors.Length; i++)
        {
            ref readonly var c = ref colors[i];
            var t = (VulkanTexture)GpuChecks.Use(_dev, c.Target, "color");
            if ((t.Usage & TextureUsage.RenderTarget) == 0)
            {
                throw new ArgumentException("attachment texture lacks TextureUsage.RenderTarget");
            }

            Barrier(t, Use.ColorAttachment, pre);
            var info = new VkRenderingAttachmentInfo
            {
                imageView = t.AttachmentView(c.MipLevel, c.Layer),
                imageLayout = VkImageLayout.ColorAttachmentOptimal,
                loadOp = LoadOpOf(c.Load),
                storeOp = c.Store == StoreOp.Store ? VkAttachmentStoreOp.Store : VkAttachmentStoreOp.DontCare,
            };
            SetClearColor(ref info.clearValue, t.Format, c);
            if (c.Resolve is VulkanTexture r)
            {
                if (t.SampleCount == 1 || r.SampleCount != 1)
                {
                    throw new ArgumentException("Resolve needs a multisampled Target and a single-sample Resolve texture");
                }

                Barrier(r, Use.ColorAttachment, pre);
                info.resolveMode = VkResolveModeFlagBits.Average;
                info.resolveImageView = r.AttachmentView(c.MipLevel, c.Layer);
                info.resolveImageLayout = VkImageLayout.ColorAttachmentOptimal;
            }

            infos[i] = info;
            if (first is null)
            {
                first = t;
                mip0 = c.MipLevel;
            }
        }

        VkRenderingAttachmentInfo depthInfo = default;
        VkRenderingAttachmentInfo stencilInfo = default;
        var hasDepth = false;
        var stencil = false;
        if (depth is { } d)
        {
            var t = (VulkanTexture)GpuChecks.Use(_dev, d.Target, "depth");
            if ((t.Usage & TextureUsage.RenderTarget) == 0 || !VkMap.IsDepth(t.Format))
            {
                throw new ArgumentException("depth attachment must be a depth texture with TextureUsage.RenderTarget");
            }

            Barrier(t, Use.DepthAttachment, pre);
            depthInfo = new VkRenderingAttachmentInfo
            {
                imageView = t.AttachmentView(d.MipLevel, d.Layer),
                imageLayout = VkImageLayout.DepthStencilAttachmentOptimal,
                loadOp = LoadOpOf(d.Load),
                storeOp = d.Store == StoreOp.Store ? VkAttachmentStoreOp.Store : VkAttachmentStoreOp.DontCare,
            };
            depthInfo.clearValue.depthStencil.depth = d.ClearDepth;
            depthInfo.clearValue.depthStencil.stencil = d.ClearStencil;
            stencilInfo = depthInfo;
            stencilInfo.loadOp = LoadOpOf(d.StencilLoad ?? d.Load);
            stencilInfo.storeOp = (d.StencilStore ?? d.Store) == StoreOp.Store ? VkAttachmentStoreOp.Store : VkAttachmentStoreOp.DontCare;
            hasDepth = FormatTraits.HasDepth(t.Format);
            stencil = FormatTraits.HasStencil(t.Format);
            if (first is null)
            {
                first = t;
                mip0 = d.MipLevel;
            }
        }

        var target = first!;
        var area = LevelExtent(target, mip0);
        var ri = new VkRenderingInfo
        {
            renderArea = new VkRect2D { offset = default, extent = new VkExtent2D { width = area.width, height = area.height } },
            layerCount = 1,
            colorAttachmentCount = (uint)colors.Length,
            pColorAttachments = infos,
            pDepthAttachment = hasDepth ? &depthInfo : null,
            pStencilAttachment = stencil ? &stencilInfo : null,
        };
        _dev.Fns.vkCmdBeginRendering(pass, &ri);
        _render.SetViewport(0, 0, area.width, area.height);
        _render.SetScissor(0, 0, area.width, area.height);
        _render.SetStencilReference(0, 0);
        _render.SetBlendConstant(0, 0, 0, 0);
        return _render;
    }

    static VkAttachmentLoadOp LoadOpOf(LoadOp op) => op switch
    {
        LoadOp.Load => VkAttachmentLoadOp.Load,
        LoadOp.Clear => VkAttachmentLoadOp.Clear,
        _ => VkAttachmentLoadOp.DontCare,
    };

    internal void EndRender(VkCommandBuffer pre, VkCommandBuffer pass)
    {
        _dev.Fns.vkCmdEndRendering(pass);
        if (_endSet is not null)
        {
            WriteTimestamp(pass, _endSet, (uint)_endQuery);
            _endSet = null;
        }

        End(pre);
        End(pass);
        Done.Add(pre);
        Done.Add(pass);
        InPass = false;
    }

    public override GpuComputePass BeginComputePass()
    {
        EnsureNoPass();
        NoteComputePass();
        var timed = TakeTiming(out var timingSet);
        var cb = Current;
        if (timed >= 0)
        {
            WriteTimestamp(cb, timingSet!, (uint)timed);
            _endSet = timingSet;
            _endQuery = timed + 1;
        }
        else
        {
            _endSet = null;
        }

        _compute.Begin(cb);
        InPass = true;
        return _compute;
    }

    internal void EndCompute()
    {
        if (_endSet is not null)
        {
            WriteTimestamp(Current, _endSet, (uint)_endQuery);
            _endSet = null;
        }

        InPass = false;
    }
}

internal sealed unsafe partial class VulkanRenderPass : GpuRenderPass
{
    readonly VulkanEncoder _enc;
    VkCommandBuffer _pre, _pass;
    bool _open;
    VulkanPipelineLayout? _layout;

    public VulkanRenderPass(VulkanEncoder enc) => _enc = enc;

    public void Begin(VkCommandBuffer pre, VkCommandBuffer pass)
    {
        _pre = pre;
        _pass = pass;
        _open = true;
        _layout = null;
        ResetQueryState();
    }

    void Check()
    {
        if (!_open)
        {
            throw new InvalidOperationException("the render pass has ended");
        }
    }

    VulkanDevice Dev => _enc.Device;

    public override void SetPipeline(GpuGraphicsPipeline pipeline)
    {
        Check();
        var p = (VulkanGraphicsPipeline)GpuChecks.Use(Dev, pipeline, nameof(pipeline));
        _layout = p.Layout;
        Dev.Fns.vkCmdBindPipeline(_pass, VkPipelineBindPoint.Graphics, p.Handle);
    }

    public override void SetBindGroup(uint setIndex, GpuBindGroup group, ReadOnlySpan<uint> dynamicOffsets)
    {
        Check();
        var g = (VulkanBindGroup)GpuChecks.Use(Dev, group, nameof(group));
        if (g.Set != setIndex)
        {
            throw new ArgumentException($"bind group was created for set {g.Set}, not {setIndex}", nameof(group));
        }

        VulkanEncoder.CheckOffsets(g, dynamicOffsets);
        _enc.SyncGroup(g, _pre);
        var h = g.Handle;
        fixed (uint* offsets = dynamicOffsets)
        {
            Dev.Fns.vkCmdBindDescriptorSets(_pass, VkPipelineBindPoint.Graphics, g.Layout.Handle, setIndex, 1, &h, (uint)dynamicOffsets.Length, offsets);
        }
    }

    public override void SetPushConstants(uint offset, ReadOnlySpan<byte> data)
    {
        Check();
        VulkanEncoder.PushConstants(Dev, _pass, _layout, offset, data);
    }

    public override void DrawIndirect(GpuBuffer arguments, ulong offset, uint drawCount = 1) => Indirect(arguments, offset, drawCount, indexed: false);

    public override void DrawIndexedIndirect(GpuBuffer arguments, ulong offset, uint drawCount = 1) => Indirect(arguments, offset, drawCount, indexed: true);

    void Indirect(GpuBuffer arguments, ulong offset, uint count, bool indexed)
    {
        Check();
        var b = (VulkanBuffer)GpuChecks.Use(Dev, arguments, nameof(arguments));
        var stride = (uint)(indexed ? DrawIndexedIndirectArgs.Size : DrawIndirectArgs.Size);
        if ((b.Usage & BufferUsage.Indirect) == 0)
        {
            throw new ArgumentException("buffer lacks BufferUsage.Indirect", nameof(arguments));
        }

        if (offset % 4 != 0 || offset > b.Size || (ulong)count * stride > b.Size - offset)
        {
            throw new ArgumentOutOfRangeException(nameof(offset), "indirect arguments must be 4-byte aligned and lie inside the buffer");
        }

        _enc.Barrier(b, Use.IndirectBuffer, _pre);
        var f = Dev.Fns;
        if (count == 0)
        {
            return;
        }

        // Without the multi-draw feature, the same records are issued one by one; the result is identical.
        var batch = Dev.MultiDraw ? count : 1;
        for (uint i = 0; i < count; i += batch)
        {
            var o = offset + (ulong)i * stride;
            if (indexed)
            {
                f.vkCmdDrawIndexedIndirect(_pass, b.Handle, o, batch, stride);
            }
            else
            {
                f.vkCmdDrawIndirect(_pass, b.Handle, o, batch, stride);
            }
        }
    }

    public override void SetVertexBuffer(uint slot, GpuBuffer buffer, ulong offset = 0)
    {
        Check();
        var b = (VulkanBuffer)GpuChecks.Use(Dev, buffer, nameof(buffer));
        if ((b.Usage & BufferUsage.Vertex) == 0)
        {
            throw new ArgumentException("buffer lacks BufferUsage.Vertex", nameof(buffer));
        }

        _enc.Barrier(b, Use.VertexBuffer, _pre);
        var h = b.Handle;
        Dev.Fns.vkCmdBindVertexBuffers(_pass, slot, 1, &h, &offset);
    }

    public override void SetIndexBuffer(GpuBuffer buffer, IndexFormat format, ulong offset = 0)
    {
        Check();
        var b = (VulkanBuffer)GpuChecks.Use(Dev, buffer, nameof(buffer));
        if ((b.Usage & BufferUsage.Index) == 0)
        {
            throw new ArgumentException("buffer lacks BufferUsage.Index", nameof(buffer));
        }

        _enc.Barrier(b, Use.IndexBuffer, _pre);
        Dev.Fns.vkCmdBindIndexBuffer(_pass, b.Handle, offset, format == IndexFormat.Index16 ? VkIndexType.Uint16 : VkIndexType.Uint32);
    }

    public override void SetViewport(float x, float y, float width, float height, float minDepth = 0, float maxDepth = 1)
    {
        Check();
        // A negative height flips Y (Vulkan 1.1 core, maintenance1) so clip space is +Y up like Metal and WebGPU.
        var vp = new VkViewport { x = x, y = y + height, width = width, height = -height, minDepth = minDepth, maxDepth = maxDepth };
        Dev.Fns.vkCmdSetViewport(_pass, 0, 1, &vp);
    }

    public override void SetScissor(int x, int y, uint width, uint height)
    {
        Check();
        var r = new VkRect2D { offset = new VkOffset2D { x = x, y = y }, extent = new VkExtent2D { width = width, height = height } };
        Dev.Fns.vkCmdSetScissor(_pass, 0, 1, &r);
    }

    public override void Draw(uint vertexCount, uint instanceCount = 1, uint firstVertex = 0, uint firstInstance = 0)
    {
        Check();
        Dev.Fns.vkCmdDraw(_pass, vertexCount, instanceCount, firstVertex, firstInstance);
    }

    public override void DrawIndexed(uint indexCount, uint instanceCount = 1, uint firstIndex = 0, int baseVertex = 0, uint firstInstance = 0)
    {
        Check();
        Dev.Fns.vkCmdDrawIndexed(_pass, indexCount, instanceCount, firstIndex, baseVertex, firstInstance);
    }

    public override void EndPass()
    {
        Check();
        CheckNoOpenQuery();
        _open = false;
        _enc.EndRender(_pre, _pass);
    }
}

internal sealed unsafe class VulkanComputePass : GpuComputePass
{
    readonly VulkanEncoder _enc;
    VkCommandBuffer _cb;
    bool _open;
    readonly VulkanBindGroup?[] _bound = new VulkanBindGroup?[8];
    VulkanPipelineLayout? _layout;

    public VulkanComputePass(VulkanEncoder enc) => _enc = enc;

    public void Begin(VkCommandBuffer cb)
    {
        _cb = cb;
        _open = true;
        _layout = null;
        Array.Clear(_bound);
    }

    void Check()
    {
        if (!_open)
        {
            throw new InvalidOperationException("the compute pass has ended");
        }
    }

    public override void SetPipeline(GpuComputePipeline pipeline)
    {
        Check();
        var p = (VulkanComputePipeline)GpuChecks.Use(_enc.Device, pipeline, nameof(pipeline));
        _layout = p.Layout;
        _enc.Device.Fns.vkCmdBindPipeline(_cb, VkPipelineBindPoint.Compute, p.Handle);
    }

    public override void SetPushConstants(uint offset, ReadOnlySpan<byte> data)
    {
        Check();
        VulkanEncoder.PushConstants(_enc.Device, _cb, _layout, offset, data);
    }

    public override void DispatchIndirect(GpuBuffer arguments, ulong offset)
    {
        Check();
        _enc.NoteDispatch();
        var b = (VulkanBuffer)GpuChecks.Use(_enc.Device, arguments, nameof(arguments));
        if ((b.Usage & BufferUsage.Indirect) == 0)
        {
            throw new ArgumentException("buffer lacks BufferUsage.Indirect", nameof(arguments));
        }

        if (offset % 4 != 0 || offset > b.Size || DispatchIndirectArgs.Size > b.Size - offset)
        {
            throw new ArgumentOutOfRangeException(nameof(offset), "indirect arguments must be 4-byte aligned and lie inside the buffer");
        }

        foreach (var g in _bound)
        {
            if (g is not null)
            {
                _enc.SyncGroup(g, _cb);
            }
        }

        _enc.Barrier(b, Use.IndirectBuffer, _cb);
        _enc.Device.Fns.vkCmdDispatchIndirect(_cb, b.Handle, offset);
    }

    public override void SetBindGroup(uint setIndex, GpuBindGroup group, ReadOnlySpan<uint> dynamicOffsets)
    {
        Check();
        var g = (VulkanBindGroup)GpuChecks.Use(_enc.Device, group, nameof(group));
        if (g.Set != setIndex || setIndex >= _bound.Length)
        {
            throw new ArgumentException($"bind group was created for set {g.Set}, not {setIndex} (or the set index is above 7)", nameof(group));
        }

        VulkanEncoder.CheckOffsets(g, dynamicOffsets);
        _bound[setIndex] = g;
        var h = g.Handle;
        fixed (uint* offsets = dynamicOffsets)
        {
            _enc.Device.Fns.vkCmdBindDescriptorSets(_cb, VkPipelineBindPoint.Compute, g.Layout.Handle, setIndex, 1, &h, (uint)dynamicOffsets.Length, offsets);
        }
    }

    public override void Dispatch(uint x, uint y = 1, uint z = 1)
    {
        Check();
        // The limits are per axis and checked on the host (VUID-vkCmdDispatch-groupCountX-00386, -groupCountY-00387, -groupCountZ-00388).
        GpuChecks.DispatchCounts(_enc.Device, x, y, z);
        _enc.NoteDispatch();
        // Earlier dispatches may have written what this one reads; barriers go between dispatches, outside any render pass.
        foreach (var g in _bound)
        {
            if (g is not null)
            {
                _enc.SyncGroup(g, _cb);
            }
        }

        _enc.Device.Fns.vkCmdDispatch(_cb, x, y, z);
    }

    public override void EndPass()
    {
        Check();
        _open = false;
        _enc.EndCompute();
    }
}
