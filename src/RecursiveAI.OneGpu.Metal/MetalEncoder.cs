using RecursiveAI.OneGpu.Metal.Interop;

namespace RecursiveAI.OneGpu.Metal;

/// <summary>Records one command buffer. Passes and copies encode straight into Metal encoders; nothing is committed until the device submits it.</summary>
internal sealed unsafe class MetalEncoder : GpuCommandEncoder
{
    readonly MetalDevice _dev;
    nint _cb;
    nint _blit;

    // The compute encoder consecutive compute passes share. Opening a Metal encoder costs the driver tens of microseconds, and a serial
    // compute encoder (the default dispatch type) already runs each dispatch to completion, with its writes visible, before the next one starts,
    // which is the ordering the end of a pass promises. So a pass that ends leaves the encoder open for the next one; anything that is not
    // a compute pass (copies, render passes, submission) closes it first. Passes that are timed get an encoder each, because Metal samples
    // the counters at encoder boundaries.
    nint _compute;
    bool _inPass;
    bool _finished;
    MetalRenderPass? _renderPass;
    MetalComputePass? _computePass;

    // Pass timing: which sample buffer the passes write into, and which of its slots are next.
    MetalTimestampSet? _timingSet;
    uint _timingFirst;
    uint _timingMax;
    uint _timingUsed;

    /// <summary>Timestamp sets this recording writes into; the device marks them pending on the submission that carries it.</summary>
    internal readonly List<MetalTimestampSet> TimedSets = new(2);

    // Arithmetic recorded since the last cut, and what the command buffer in progress holds (for the error of a failed submission).
    double _work;
    internal string? LastLabel;
    internal int Passes;

    internal MetalEncoder(MetalDevice dev)
    {
        _dev = dev;
        _finished = true;
    }

    /// <summary>Starts a recording on a recycled encoder object, so steady-state frames allocate nothing.</summary>
    internal void Begin()
    {
        // The command buffer is made when the first command needs one: Metal's queue blocks the caller once about 64 uncommitted command
        // buffers exist, and an encoder that is begun and never used must not count against that.
        _cb = 0;
        _blit = 0;
        _compute = 0;
        _inPass = false;
        _finished = false;
        _timingSet = null;
        _timingUsed = 0;
        TimedSets.Clear();
        _work = 0;
        LastLabel = null;
        Passes = 0;
        ResetCounts();
    }

    /// <summary>Notes a compute pass using a pipeline, for the description of a failed submission.</summary>
    internal void NotePass(string? label)
    {
        LastLabel = label ?? LastLabel;
        Passes++;
    }

    /// <summary>Ends any open blit encoder and hands the command buffer in progress (and its one reference) to the device, which commits it.</summary>
    internal nint TakeBuffer()
    {
        EndBlit();
        EndCompute();
        var cb = Cb;
        _cb = 0;
        _dev.CommandBufferLeft();
        return cb;
    }

    /// <summary>The command buffer being recorded, made on first use.</summary>
    nint Cb => _cb != 0 ? _cb : (_cb = _dev.NewCommandBuffer());

    /// <summary>Continues recording in a new command buffer after the previous one was committed.</summary>
    internal void ContinueIn()
    {
        _cb = 0;
        _blit = 0;
        _compute = 0;
        LastLabel = null;
        Passes = 0;
    }

    /// <inheritdoc />
    public override void ReportWork(double operations)
    {
        EnsureOpen();
        _work += operations;
        if (_work >= MetalDevice.SubmissionWorkBudget)
        {
            SplitSubmission();
        }
    }

    /// <inheritdoc />
    public override void SplitSubmission()
    {
        EnsureOpen();
        _dev.CommitPartial(this);
        _work = 0;
    }

    internal MetalDevice Device => _dev;

    internal void PassEnded() => _inPass = false;

    /// <summary>Ends any open blit encoder and hands the command buffer (and its one reference) to the caller.</summary>
    internal nint Finish()
    {
        if (_finished)
        {
            throw new InvalidOperationException("this encoder was already submitted");
        }

        if (_inPass)
        {
            throw new InvalidOperationException("a render or compute pass is still open");
        }

        EndBlit();
        EndCompute();
        _finished = true;
        var cb = Cb;
        _cb = 0;
        _dev.CommandBufferLeft();
        return cb;
    }

    void EnsureOpen()
    {
        if (_finished)
        {
            throw new InvalidOperationException("this encoder was already submitted");
        }

        if (_inPass)
        {
            throw new InvalidOperationException("end the current pass before recording other commands");
        }
    }

    /// <summary>Closes the compute encoder the passes share, if one is open.</summary>
    void EndCompute()
    {
        if (_compute != 0)
        {
            Msg.Void(_compute, Sel.endEncoding);
            Objc.Release(ref _compute);
        }
    }

    /// <summary>Called when a compute pass ends: a shareable encoder stays open for the next pass, any other closes now.</summary>
    internal void ComputePassEnded(bool timed)
    {
        _inPass = false;
        if (timed)
        {
            EndCompute();
        }
    }

    void EndBlit()
    {
        if (_blit != 0)
        {
            Msg.Void(_blit, Sel.endEncoding);
            Objc.objc_release(_blit);
            _blit = 0;
        }
    }

    nint Blit()
    {
        EnsureOpen();
        if (_blit == 0)
        {
            EndCompute();
            using var pool = new Pool();
            _blit = Objc.objc_retain(Msg.Obj(Cb, Sel.blitCommandEncoder));
        }

        return _blit;
    }

    // ---- passes ----

    /// <inheritdoc />
    public override GpuRenderPass BeginRenderPass(ReadOnlySpan<ColorAttachment> colors, DepthAttachment? depth)
    {
        EnsureOpen();
        if (colors.Length == 0 && depth is null)
        {
            throw new ArgumentException("a render pass needs at least one attachment");
        }

        if (colors.Length > 8)
        {
            throw new ArgumentException("at most 8 color attachments", nameof(colors));
        }

        EndBlit();
        EndCompute();
        using var pool = new Pool();
        var rpd = Msg.Obj(Cls.MTLRenderPassDescriptor, Sel.renderPassDescriptor);
        var cas = Msg.Obj(rpd, Sel.colorAttachments);
        for (var i = 0; i < colors.Length; i++)
        {
            var c = colors[i];
            var t = MetalChecks.Use<MetalTexture>(_dev, c.Target, "attachment");
            if ((t.Usage & TextureUsage.RenderTarget) == 0)
            {
                throw new ArgumentException("attachment texture lacks TextureUsage.RenderTarget");
            }

            if (t.Dimension == TextureDimension.D3)
            {
                throw new ArgumentException("3D textures cannot be render targets");
            }

            var ca = Msg.Obj(cas, Sel.objectAtIndexedSubscript_, (nuint)i);
            Msg.Void(ca, Sel.setTexture_, t.Handle);
            Msg.Void(ca, Sel.setLevel_, (nuint)c.MipLevel);
            Msg.Void(ca, Sel.setSlice_, (nuint)c.Layer);
            Msg.Void(ca, Sel.setLoadAction_, MetalMap.Load(c.Load));
            if (c.Resolve is { } resolve)
            {
                var r = MetalChecks.Use<MetalTexture>(_dev, resolve, "attachment");
                if (t.SampleCount <= 1 || r.SampleCount != 1)
                {
                    throw new ArgumentException("Resolve needs a multisampled Target and a single-sample Resolve texture");
                }

                Msg.Void(ca, Sel.setResolveTexture_, r.Handle);
                Msg.Void(ca, Sel.setStoreAction_, c.Store == StoreOp.Store ? MT.StoreAndResolve : MT.StoreResolve);
            }
            else
            {
                Msg.Void(ca, Sel.setStoreAction_, c.Store == StoreOp.Store ? MT.StoreStore : MT.StoreDontCare);
            }

            if (c.Load == LoadOp.Clear)
            {
                Msg.Void(ca, Sel.setClearColor_, c.IntegerClear is { } integer
                    ? MetalMap.ClearInteger(t.Format, integer)
                    : new MTLClearColor { Red = c.ClearR, Green = c.ClearG, Blue = c.ClearB, Alpha = c.ClearA });
            }
        }

        if (depth is { } d)
        {
            var t = MetalChecks.Use<MetalTexture>(_dev, d.Target, "attachment");
            if (!MetalMap.IsDepth(t.Format) || (t.Usage & TextureUsage.RenderTarget) == 0)
            {
                throw new ArgumentException("depth attachment must be a depth texture with TextureUsage.RenderTarget");
            }

            if (d.StencilLoad is not null || d.StencilStore is not null || d.ClearStencil != 0)
            {
                throw new GpuUnsupportedException("the Metal backend does not keep stencil values yet", nameof(GpuCapabilities.Stencil), "stencil");
            }

            var da = Msg.Obj(rpd, Sel.depthAttachment);
            Msg.Void(da, Sel.setTexture_, t.Handle);
            Msg.Void(da, Sel.setLevel_, (nuint)d.MipLevel);
            Msg.Void(da, Sel.setSlice_, (nuint)d.Layer);
            Msg.Void(da, Sel.setLoadAction_, MetalMap.Load(d.Load));
            Msg.Void(da, Sel.setStoreAction_, d.Store == StoreOp.Store ? MT.StoreStore : MT.StoreDontCare);
            Msg.Void(da, Sel.setClearDepth_, (double)d.ClearDepth);
            if (MetalMap.HasStencil(t.Format))
            {
                var sa = Msg.Obj(rpd, Sel.stencilAttachment);
                Msg.Void(sa, Sel.setTexture_, t.Handle);
                Msg.Void(sa, Sel.setLevel_, (nuint)d.MipLevel);
                Msg.Void(sa, Sel.setSlice_, (nuint)d.Layer);
                Msg.Void(sa, Sel.setLoadAction_, MT.LoadDontCare);
                Msg.Void(sa, Sel.setStoreAction_, MT.StoreDontCare);
            }
        }

        var timed = TakeTiming();
        if (timed >= 0)
        {
            // The pass is bracketed by its first vertex work and its last fragment work, the widest span stage-boundary sampling offers.
            var a = Msg.Obj(Msg.Obj(rpd, Sel.sampleBufferAttachments), Sel.objectAtIndexedSubscript_, (nuint)0);
            Msg.Void(a, Sel.setSampleBuffer_, _timingSet!.Buffer);
            Msg.Void(a, Sel.setStartOfVertexSampleIndex_, (nuint)timed);
            Msg.Void(a, Sel.setEndOfFragmentSampleIndex_, (nuint)timed + 1);
        }

        var enc = Msg.Obj(Cb, Sel.renderCommandEncoderWithDescriptor_, rpd);
        if (enc == 0)
        {
            throw new GpuException("Metal could not begin a render pass");
        }

        _inPass = true;
        var pass = _renderPass ??= new MetalRenderPass(this);
        pass.Begin(Objc.objc_retain(enc));
        return pass;
    }

    /// <inheritdoc />
    public override GpuComputePass BeginComputePass()
    {
        EnsureOpen();
        NoteComputePass();
        EndBlit();
        var timed = TakeTiming();
        var pass = _computePass ??= new MetalComputePass(this);
        if (timed < 0 && _compute != 0)
        {
            _inPass = true;
            pass.Begin(_compute, shared: true);
            return pass;
        }

        EndCompute();
        using var pool = new Pool();
        nint enc;
        if (timed >= 0)
        {
            var pd = Msg.Obj(Cls.MTLComputePassDescriptor, Sel.computePassDescriptor);
            var a = Msg.Obj(Msg.Obj(pd, Sel.sampleBufferAttachments), Sel.objectAtIndexedSubscript_, (nuint)0);
            Msg.Void(a, Sel.setSampleBuffer_, _timingSet!.Buffer);
            Msg.Void(a, Sel.setStartOfEncoderSampleIndex_, (nuint)timed);
            Msg.Void(a, Sel.setEndOfEncoderSampleIndex_, (nuint)timed + 1);
            enc = Msg.Obj(Cb, Sel.computeCommandEncoderWithDescriptor_, pd);
        }
        else
        {
            enc = Msg.Obj(Cb, Sel.computeCommandEncoder);
        }

        if (enc == 0)
        {
            throw new GpuException("Metal could not begin a compute pass");
        }

        _compute = Objc.objc_retain(enc);
        _inPass = true;
        pass.Begin(_compute, shared: timed < 0);
        return pass;
    }

    // ---- copies ----

    /// <inheritdoc />
    public override void CopyBuffer(GpuBuffer source, ulong sourceOffset, GpuBuffer destination, ulong destinationOffset, ulong size)
    {
        var s = (MetalBuffer)GpuChecks.Use(_dev, source, nameof(source));
        var d = (MetalBuffer)GpuChecks.Use(_dev, destination, nameof(destination));
        if ((s.Usage & BufferUsage.CopySource) == 0 || (d.Usage & BufferUsage.CopyDestination) == 0)
        {
            throw new ArgumentException("buffers need CopySource on the source and CopyDestination on the destination");
        }

        GpuChecks.Range(s.Size, sourceOffset, size, nameof(size), "copy extends past the end of the source buffer");
        GpuChecks.Range(d.Size, destinationOffset, size, nameof(size), "copy extends past the end of the destination buffer");

        if (size == 0)
        {
            return;
        }

        Msg.Void(Blit(), Sel.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size_, s.Handle, (nuint)sourceOffset, d.Handle, (nuint)destinationOffset, (nuint)size);
    }

    static (uint W, uint H, uint D) LevelSize(MetalTexture t, uint mip) =>
        (Math.Max(t.Width >> (int)mip, 1), Math.Max(t.Height >> (int)mip, 1), Math.Max(t.Depth >> (int)mip, 1));

    internal static void EncodeTextureToBuffer(nint blit, MetalTexture t, uint mip, uint layer, nint buffer, ulong offset)
    {
        var (w, h, d) = LevelSize(t, mip);
        var bpt = GpuDevice.BytesPerTexel(t.Format);
        var size = new MTLSize(w, h, d);
        var rowBytes = (nuint)(w * bpt);
        var imageBytes = (nuint)((ulong)w * h * bpt);
        if (t.Format == GpuFormat.Depth32FloatStencil8)
        {
            // Planar: depth (4 bytes per texel) at the offset, stencil (1 byte per texel) after it; ReadTexture interleaves them.
            Msg.Void(blit, Sel.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options_,
                t.Handle, (nuint)layer, (nuint)mip, new MTLOrigin(0, 0, 0), size, buffer, (nuint)offset, rowBytes / 2, imageBytes / 2, MT.BlitDepthFromDepthStencil);
            Msg.Void(blit, Sel.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options_,
                t.Handle, (nuint)layer, (nuint)mip, new MTLOrigin(0, 0, 0), size, buffer, (nuint)(offset + DepthStencilLayout.DepthBytes((ulong)w * h * d)), rowBytes / 8, imageBytes / 8, MT.BlitStencilFromDepthStencil);
        }
        else
        {
            Msg.Void(blit, Sel.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_,
                t.Handle, (nuint)layer, (nuint)mip, new MTLOrigin(0, 0, 0), size, buffer, (nuint)offset, rowBytes, imageBytes);
        }
    }

    /// <inheritdoc />
    public override void CopyTextureToBuffer(GpuTexture source, uint mipLevel, uint layer, GpuBuffer destination, ulong destinationOffset)
    {
        var t = MetalChecks.Use<MetalTexture>(_dev, source, nameof(source));
        var b = (MetalBuffer)GpuChecks.Use(_dev, destination, nameof(destination));
        GpuChecks.BufferTextureCopy(b, destinationOffset, t, mipLevel, layer, intoTexture: false);

        EncodeTextureToBuffer(Blit(), t, mipLevel, layer, b.Handle, destinationOffset);
    }

    /// <inheritdoc />
    public override void CopyBufferToTexture(GpuBuffer source, ulong sourceOffset, GpuTexture destination, uint mipLevel, uint layer)
    {
        var b = (MetalBuffer)GpuChecks.Use(_dev, source, nameof(source));
        var t = MetalChecks.Use<MetalTexture>(_dev, destination, nameof(destination));
        GpuChecks.BufferTextureCopy(b, sourceOffset, t, mipLevel, layer, intoTexture: true);

        var (w, h, d) = LevelSize(t, mipLevel);
        var bpt = GpuDevice.BytesPerTexel(t.Format);

        Msg.Void(Blit(), Sel.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_,
            b.Handle, (nuint)sourceOffset, (nuint)(w * bpt), (nuint)((ulong)w * h * bpt), new MTLSize(w, h, d), t.Handle, (nuint)layer, (nuint)mipLevel, new MTLOrigin(0, 0, 0));
    }

    /// <inheritdoc />
    public override void CopyTexture(GpuTexture source, GpuTexture destination)
    {
        var s = MetalChecks.Use<MetalTexture>(_dev, source, nameof(source));
        var d = MetalChecks.Use<MetalTexture>(_dev, destination, nameof(destination));
        if ((s.Usage & TextureUsage.CopySource) == 0 || (d.Usage & TextureUsage.CopyDestination) == 0)
        {
            throw new ArgumentException("textures need CopySource on the source and CopyDestination on the destination texture");
        }

        if (s.Width != d.Width || s.Height != d.Height || s.Format != d.Format || s.Dimension != d.Dimension || s.MipLevels != d.MipLevels
            || s.ArrayLayers != d.ArrayLayers || s.Depth != d.Depth || s.SampleCount != 1 || d.SampleCount != 1)
        {
            throw new ArgumentException("textures must match in size, format, dimension, mip levels and layers, and not be multisampled", nameof(destination));
        }

        Msg.Void(Blit(), Sel.copyFromTexture_sourceSlice_sourceLevel_toTexture_destinationSlice_destinationLevel_sliceCount_levelCount_,
            s.Handle, (nuint)0, (nuint)0, d.Handle, (nuint)0, (nuint)0, (nuint)s.ArrayLayers, (nuint)s.MipLevels);
    }

    /// <inheritdoc />
    public override void CopyTextureRegion(GpuTexture texture, GpuRect source, uint destinationX, uint destinationY)
    {
        var t = MetalChecks.Use<MetalTexture>(_dev, texture, nameof(texture));
        if ((t.Usage & TextureUsage.CopySource) == 0 || (t.Usage & TextureUsage.CopyDestination) == 0)
        {
            throw new ArgumentException("copying within a texture needs CopySource and CopyDestination", nameof(texture));
        }

        if (t.SampleCount != 1 || MetalMap.IsDepth(t.Format) || t.Dimension != TextureDimension.D2)
        {
            throw new ArgumentException("copying within a texture needs a 2D, color, single-sample texture", nameof(texture));
        }

        GpuChecks.RegionInside(t, source, destinationX, destinationY);
        if (source.Width == 0 || source.Height == 0 || (source.X == destinationX && source.Y == destinationY))
        {
            return;
        }

        // Metal does not promise a blit whose source and destination overlap in one texture, so the pixels pass through a scratch
        // texture, with the blit encoder ended between the two copies so the second sees the first.
        var scratch = _dev.RegionScratch(t.Format, source.Width, source.Height);
        var size = new MTLSize(source.Width, source.Height, 1);
        Msg.Void(Blit(), Sel.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_,
            t.Handle, (nuint)0, (nuint)0, new MTLOrigin(source.X, source.Y, 0), size, scratch.Handle, (nuint)0, (nuint)0, new MTLOrigin(0, 0, 0));
        EndBlit();
        Msg.Void(Blit(), Sel.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_,
            scratch.Handle, (nuint)0, (nuint)0, new MTLOrigin(0, 0, 0), size, t.Handle, (nuint)0, (nuint)0, new MTLOrigin(destinationX, destinationY, 0));
    }

    /// <inheritdoc />
    public override void GenerateMips(GpuTexture texture)
    {
        var t = MetalChecks.Use<MetalTexture>(_dev, texture, nameof(texture));
        if (MetalMap.IsDepth(t.Format))
        {
            throw new ArgumentException("depth textures cannot generate mips", nameof(texture));
        }

        if (t.MipLevels <= 1)
        {
            return;
        }

        Msg.Void(Blit(), Sel.generateMipmapsForTexture_, t.Handle);
    }

    /// <inheritdoc />
    public override void BeginPassTiming(in PassTiming timing)
    {
        EnsureOpen();
        var set = timing.Set as MetalTimestampSet ?? throw new ArgumentException("timestamp set belongs to another backend", nameof(timing));
        if ((ulong)timing.First + (ulong)timing.MaxPasses * 2 > set.Count)
        {
            throw new ArgumentOutOfRangeException(nameof(timing), "timing range extends past the end of the timestamp set");
        }

        _timingSet = set;
        _timingFirst = timing.First;
        _timingMax = timing.MaxPasses;
        _timingUsed = 0;
    }

    /// <inheritdoc />
    public override uint EndPassTiming()
    {
        EnsureOpen();
        var n = _timingUsed;
        _timingSet = null;
        _timingUsed = 0;
        return n;
    }

    /// <summary>The first of the two slots the next pass writes, or -1 when timing is off or its passes are used up.</summary>
    int TakeTiming()
    {
        if (_timingSet is null || _timingUsed >= _timingMax)
        {
            return -1;
        }

        var query = _timingFirst + (_timingUsed * 2);
        _timingUsed++;
        _timingSet.MarkPair(query);
        // Not readable until a submission carrying this recording completes; the device replaces the marker when it submits.
        _timingSet.PendingSerial = ulong.MaxValue;
        if (!TimedSets.Contains(_timingSet))
        {
            TimedSets.Add(_timingSet);
        }

        return (int)query;
    }
}

/// <summary>State shared by render and compute passes: the bound groups and which still need to be written to the encoder.</summary>
internal static class BindingRules
{
    public const int MaxSets = 8;

    /// <summary>Dynamic offsets one bind group may take.</summary>
    public const int MaxDynamic = 16;

    public static void CheckGroup(GpuDevice device, GpuBindGroup group, uint setIndex, ReadOnlySpan<uint> dynamicOffsets, out MetalBindGroup g)
    {
        g = (MetalBindGroup)GpuChecks.Use(device, group, nameof(group));
        if (g.Set != setIndex || setIndex >= MaxSets)
        {
            throw new ArgumentException($"bind group was created for set {g.Set}, not {setIndex} (or the set index is above 7)", nameof(group));
        }

        if (dynamicOffsets.Length != g.DynamicCount)
        {
            throw new ArgumentException($"the bind group has {g.DynamicCount} dynamic bindings but {dynamicOffsets.Length} offsets were given", nameof(dynamicOffsets));
        }

        if (dynamicOffsets.Length > MaxDynamic)
        {
            throw new ArgumentException($"a bind group takes at most {MaxDynamic} dynamic offsets", nameof(dynamicOffsets));
        }

        foreach (var o in dynamicOffsets)
        {
            if (o % GpuDevice.DynamicOffsetAlignment != 0)
            {
                throw new ArgumentException($"dynamic offsets must be multiples of {GpuDevice.DynamicOffsetAlignment}", nameof(dynamicOffsets));
            }
        }

        // A dynamic offset moves the binding's range; the moved range must stay inside its buffer.
        foreach (var b in g.Bindings)
        {
            if (b.DynamicIndex >= 0)
            {
                var start = b.Offsets[0] + dynamicOffsets[b.DynamicIndex];
                if (start > b.BufferSize || b.RangeSize > b.BufferSize - start)
                {
                    throw new ArgumentException($"dynamic offset {dynamicOffsets[b.DynamicIndex]} moves binding {b.Binding} past the end of its buffer ({b.BufferSize} bytes)", nameof(dynamicOffsets));
                }
            }
        }
    }
}

/// <summary>The push-constant bytes of a pass. Metal has no push constants of its own: the block goes to the shader as an inline buffer argument at the index the shader build reports.</summary>
internal struct PushBlock
{
    public byte[] Bytes;
    public bool Dirty;

    public void Set(MetalPipelineLayout? layout, uint offset, ReadOnlySpan<byte> data)
    {
        var size = layout?.Push.Size ?? 0u;
        if (offset % 4 != 0 || data.Length % 4 != 0 || (ulong)offset + (ulong)data.Length > size)
        {
            throw new ArgumentOutOfRangeException(nameof(data), "pushed data must be 4-byte aligned and fit the range the pipeline layout declares");
        }

        Bytes ??= new byte[GpuDevice.MaxPushConstantBytes];
        data.CopyTo(Bytes.AsSpan((int)offset));
        Dirty = true;
    }
}

internal sealed unsafe class MetalRenderPass : GpuRenderPass
{
    readonly MetalEncoder _owner;
    nint _enc;
    MetalGraphicsPipeline? _pipeline;
    readonly MetalBindGroup?[] _groups = new MetalBindGroup?[BindingRules.MaxSets];
    readonly uint[] _offsets = new uint[BindingRules.MaxSets * BindingRules.MaxDynamic];
    uint _dirty;
    nint _indexBuffer;
    nuint _indexType;
    ulong _indexOffset;
    bool _ended;

    internal MetalRenderPass(MetalEncoder owner) => _owner = owner;

    internal void Begin(nint encoder)
    {
        _enc = encoder;
        _pipeline = null;
        Array.Clear(_groups);
        _dirty = 0;
        _indexBuffer = 0;
        _push.Dirty = false;
        _ended = false;
    }

    void Check()
    {
        if (_ended)
        {
            throw new InvalidOperationException("the render pass has ended");
        }
    }

    public override void SetPipeline(GpuGraphicsPipeline pipeline)
    {
        Check();
        var p = MetalChecks.Use<MetalGraphicsPipeline>(_owner.Device, pipeline, nameof(pipeline));
        _pipeline = p;
        Msg.Void(_enc, Sel.setRenderPipelineState_, p.State);
        Msg.Void(_enc, Sel.setDepthStencilState_, p.DepthState != 0 ? p.DepthState : _owner.Device.NoDepthState);
        Msg.Void(_enc, Sel.setCullMode_, p.Cull);
        Msg.Void(_enc, Sel.setFrontFacingWinding_, p.Winding);
        Msg.Void(_enc, Sel.setDepthBias_slopeScale_clamp_, p.DepthBias, p.SlopeScale, p.BiasClamp);
        Msg.Void(_enc, Sel.setDepthClipMode_, p.DepthClip);

        // Another pipeline may number the same resources differently, so everything bound is written again.
        _dirty = 0xFF;
        _push.Dirty = _push.Bytes is not null;
    }

    public override void SetBindGroup(uint setIndex, GpuBindGroup group, ReadOnlySpan<uint> dynamicOffsets)
    {
        Check();
        BindingRules.CheckGroup(_owner.Device, group, setIndex, dynamicOffsets, out var g);
        _groups[setIndex] = g;
        dynamicOffsets.CopyTo(_offsets.AsSpan((int)setIndex * BindingRules.MaxDynamic));
        _dirty |= 1u << (int)setIndex;
    }

    PushBlock _push;

    public override void SetPushConstants(uint offset, ReadOnlySpan<byte> data)
    {
        Check();
        _push.Set(_pipeline?.Layout, offset, data);
    }

    public override void SetVertexBuffer(uint slot, GpuBuffer buffer, ulong offset = 0)
    {
        Check();
        var b = (MetalBuffer)GpuChecks.Use(_owner.Device, buffer, nameof(buffer));
        if ((b.Usage & BufferUsage.Vertex) == 0)
        {
            throw new ArgumentException("buffer lacks BufferUsage.Vertex", nameof(buffer));
        }

        if (slot > 15 || offset > b.Size)
        {
            throw new ArgumentOutOfRangeException(nameof(slot), "vertex buffer slot must be below 16 and the offset inside the buffer");
        }

        Msg.Void(_enc, Sel.setVertexBuffer_offset_atIndex_, b.Handle, (nuint)offset, (nuint)(MetalDevice.VertexBufferBase - slot));
    }

    public override void SetIndexBuffer(GpuBuffer buffer, IndexFormat format, ulong offset = 0)
    {
        Check();
        var b = (MetalBuffer)GpuChecks.Use(_owner.Device, buffer, nameof(buffer));
        if ((b.Usage & BufferUsage.Index) == 0)
        {
            throw new ArgumentException("buffer lacks BufferUsage.Index", nameof(buffer));
        }

        _indexBuffer = b.Handle;
        _indexType = format == IndexFormat.Index16 ? MT.Index16 : MT.Index32;
        _indexOffset = offset;
    }

    public override void SetViewport(float x, float y, float width, float height, float minDepth = 0, float maxDepth = 1)
    {
        Check();
        Msg.Void(_enc, Sel.setViewport_, new MTLViewport { OriginX = x, OriginY = y, Width = width, Height = height, ZNear = minDepth, ZFar = maxDepth });
    }

    public override void SetScissor(int x, int y, uint width, uint height)
    {
        Check();
        // Metal rejects rectangles outside the attachment; clamp the origin to zero like a rasterizer would clip.
        var x0 = Math.Max(x, 0);
        var y0 = Math.Max(y, 0);
        Msg.Void(_enc, Sel.setScissorRect_, new MTLScissorRect { X = (nuint)x0, Y = (nuint)y0, Width = width - (uint)(x0 - x), Height = height - (uint)(y0 - y) });
    }

    /// <summary>Writes the resources of every group whose binding changed to the vertex and fragment stages that use them.</summary>
    void Apply()
    {
        var p = _pipeline ?? throw new InvalidOperationException("set a pipeline before drawing");
        if (_push.Dirty && p.Layout.Push.Size > 0)
        {
            fixed (byte* bytes = _push.Bytes)
            {
                if ((p.Layout.Push.Stages & ShaderStage.Vertex) != 0 && p.VertexPushIndex >= 0)
                {
                    Msg.Void(_enc, Sel.setVertexBytes_length_atIndex_, (nint)bytes, (nuint)p.Layout.Push.Size, (nuint)p.VertexPushIndex);
                }

                if ((p.Layout.Push.Stages & ShaderStage.Pixel) != 0 && p.PixelPushIndex >= 0)
                {
                    Msg.Void(_enc, Sel.setFragmentBytes_length_atIndex_, (nint)bytes, (nuint)p.Layout.Push.Size, (nuint)p.PixelPushIndex);
                }
            }

            _push.Dirty = false;
        }

        if (_dirty == 0)
        {
            return;
        }

        for (var s = 0; s < BindingRules.MaxSets; s++)
        {
            if ((_dirty & (1u << s)) == 0 || _groups[s] is not { } g)
            {
                continue;
            }

            var offsets = _offsets.AsSpan(s * BindingRules.MaxDynamic, BindingRules.MaxDynamic);
            foreach (var b in g.Bindings)
            {
                var vi = (b.Stages & ShaderStage.Vertex) != 0 ? p.VertexSlots.Lookup((uint)s, b.Binding) : -1;
                var fi = (b.Stages & ShaderStage.Pixel) != 0 ? p.PixelSlots.Lookup((uint)s, b.Binding) : -1;
                for (var k = 0; k < b.Handles.Length; k++)
                {
                    var offset = b.Offsets[k] + (b.DynamicIndex >= 0 ? offsets[b.DynamicIndex] : 0);
                    switch (b.Kind)
                    {
                        case ResourceKind.ConstantBuffer:
                        case ResourceKind.StorageBuffer:
                        case ResourceKind.ReadOnlyStorageBuffer:
                            if (vi >= 0)
                            {
                                Msg.Void(_enc, Sel.setVertexBuffer_offset_atIndex_, b.Handles[k], (nuint)offset, (nuint)(vi + k));
                            }

                            if (fi >= 0)
                            {
                                Msg.Void(_enc, Sel.setFragmentBuffer_offset_atIndex_, b.Handles[k], (nuint)offset, (nuint)(fi + k));
                            }

                            break;
                        case ResourceKind.SampledTexture:
                        case ResourceKind.StorageTexture:
                            if (vi >= 0)
                            {
                                Msg.Void(_enc, Sel.setVertexTexture_atIndex_, b.Handles[k], (nuint)(vi + k));
                            }

                            if (fi >= 0)
                            {
                                Msg.Void(_enc, Sel.setFragmentTexture_atIndex_, b.Handles[k], (nuint)(fi + k));
                            }

                            break;
                        default:
                            if (vi >= 0)
                            {
                                Msg.Void(_enc, Sel.setVertexSamplerState_atIndex_, b.Handles[k], (nuint)(vi + k));
                            }

                            if (fi >= 0)
                            {
                                Msg.Void(_enc, Sel.setFragmentSamplerState_atIndex_, b.Handles[k], (nuint)(fi + k));
                            }

                            break;
                    }
                }
            }
        }

        _dirty = 0;
    }

    public override void Draw(uint vertexCount, uint instanceCount = 1, uint firstVertex = 0, uint firstInstance = 0)
    {
        Check();
        Apply();
        Msg.Void(_enc, Sel.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance_, _pipeline!.Primitive, (nuint)firstVertex, (nuint)vertexCount, (nuint)instanceCount, (nuint)firstInstance);
    }

    public override void DrawIndexed(uint indexCount, uint instanceCount = 1, uint firstIndex = 0, int baseVertex = 0, uint firstInstance = 0)
    {
        Check();
        if (_indexBuffer == 0)
        {
            throw new InvalidOperationException("set an index buffer before DrawIndexed");
        }

        Apply();
        var size = _indexType == MT.Index16 ? 2ul : 4ul;
        Msg.Void(_enc, Sel.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount_baseVertex_baseInstance_,
            _pipeline!.Primitive, (nuint)indexCount, _indexType, _indexBuffer, (nuint)(_indexOffset + firstIndex * size), (nuint)instanceCount, (nint)baseVertex, (nuint)firstInstance);
    }

    public override void DrawIndirect(GpuBuffer arguments, ulong offset, uint drawCount = 1) => Indirect(arguments, offset, drawCount, indexed: false);

    public override void DrawIndexedIndirect(GpuBuffer arguments, ulong offset, uint drawCount = 1) => Indirect(arguments, offset, drawCount, indexed: true);

    void Indirect(GpuBuffer arguments, ulong offset, uint count, bool indexed)
    {
        Check();
        var b = (MetalBuffer)GpuChecks.Use(_owner.Device, arguments, nameof(arguments));
        var stride = (ulong)(indexed ? DrawIndexedIndirectArgs.Size : DrawIndirectArgs.Size);
        if ((b.Usage & BufferUsage.Indirect) == 0)
        {
            throw new ArgumentException("buffer lacks BufferUsage.Indirect", nameof(arguments));
        }

        if (offset % 4 != 0 || offset > b.Size || count * stride > b.Size - offset)
        {
            throw new ArgumentOutOfRangeException(nameof(offset), "indirect arguments must be 4-byte aligned and lie inside the buffer");
        }

        if (indexed && _indexBuffer == 0)
        {
            throw new InvalidOperationException("set an index buffer before DrawIndexedIndirect");
        }

        Apply();
        for (uint i = 0; i < count; i++)
        {
            var o = (nuint)(offset + i * stride);
            if (indexed)
            {
                Msg.Void(_enc, Sel.drawIndexedPrimitives_indexType_indexBuffer_indexBufferOffset_indirectBuffer_indirectBufferOffset_,
                    _pipeline!.Primitive, _indexType, _indexBuffer, (nuint)_indexOffset, b.Handle, o);
            }
            else
            {
                Msg.Void(_enc, Sel.drawPrimitives_indirectBuffer_indirectBufferOffset_, _pipeline!.Primitive, b.Handle, o);
            }
        }
    }

    public override void EndPass()
    {
        if (_ended)
        {
            return;
        }

        _ended = true;
        Msg.Void(_enc, Sel.endEncoding);
        Objc.Release(ref _enc);
        _owner.PassEnded();
    }
}

internal sealed unsafe class MetalComputePass : GpuComputePass
{
    readonly MetalEncoder _owner;
    nint _enc;
    MetalComputePipeline? _pipeline;
    readonly MetalBindGroup?[] _groups = new MetalBindGroup?[BindingRules.MaxSets];
    readonly uint[] _offsets = new uint[BindingRules.MaxSets * BindingRules.MaxDynamic];
    uint _dirty;
    bool _ended;
    bool _shared;

    internal MetalComputePass(MetalEncoder owner) => _owner = owner;

    internal void Begin(nint encoder, bool shared)
    {
        _enc = encoder;
        _shared = shared;
        _pipeline = null;
        Array.Clear(_groups);
        _dirty = 0;
        _push.Dirty = false;
        _ended = false;
    }

    void Check()
    {
        if (_ended)
        {
            throw new InvalidOperationException("the compute pass has ended");
        }
    }

    public override void SetPipeline(GpuComputePipeline pipeline)
    {
        Check();
        var p = MetalChecks.Use<MetalComputePipeline>(_owner.Device, pipeline, nameof(pipeline));
        _pipeline = p;
        _owner.NotePass(p.Label);
        Msg.Void(_enc, Sel.setComputePipelineState_, p.State);
        _dirty = 0xFF;
        _push.Dirty = _push.Bytes is not null;
    }

    public override void SetBindGroup(uint setIndex, GpuBindGroup group, ReadOnlySpan<uint> dynamicOffsets)
    {
        Check();
        BindingRules.CheckGroup(_owner.Device, group, setIndex, dynamicOffsets, out var g);
        _groups[setIndex] = g;
        dynamicOffsets.CopyTo(_offsets.AsSpan((int)setIndex * BindingRules.MaxDynamic));
        _dirty |= 1u << (int)setIndex;
    }

    PushBlock _push;

    public override void SetPushConstants(uint offset, ReadOnlySpan<byte> data)
    {
        Check();
        _push.Set(_pipeline?.Layout, offset, data);
    }

    void Apply()
    {
        var p = _pipeline ?? throw new InvalidOperationException("set a pipeline before dispatching");
        if (_push.Dirty && p.Layout.Push.Size > 0 && (p.Layout.Push.Stages & ShaderStage.Compute) != 0 && p.PushIndex >= 0)
        {
            fixed (byte* bytes = _push.Bytes)
            {
                Msg.Void(_enc, Sel.setBytes_length_atIndex_, (nint)bytes, (nuint)p.Layout.Push.Size, (nuint)p.PushIndex);
            }

            _push.Dirty = false;
        }

        if (_dirty == 0)
        {
            return;
        }

        for (var s = 0; s < BindingRules.MaxSets; s++)
        {
            if ((_dirty & (1u << s)) == 0 || _groups[s] is not { } g)
            {
                continue;
            }

            var offsets = _offsets.AsSpan(s * BindingRules.MaxDynamic, BindingRules.MaxDynamic);
            foreach (var b in g.Bindings)
            {
                var index = (b.Stages & ShaderStage.Compute) != 0 ? p.Slots.Lookup((uint)s, b.Binding) : -1;
                if (index < 0)
                {
                    continue;
                }

                for (var k = 0; k < b.Handles.Length; k++)
                {
                    switch (b.Kind)
                    {
                        case ResourceKind.ConstantBuffer:
                        case ResourceKind.StorageBuffer:
                        case ResourceKind.ReadOnlyStorageBuffer:
                            Msg.Void(_enc, Sel.setBuffer_offset_atIndex_, b.Handles[k], (nuint)(b.Offsets[k] + (b.DynamicIndex >= 0 ? offsets[b.DynamicIndex] : 0)), (nuint)(index + k));
                            break;
                        case ResourceKind.SampledTexture:
                        case ResourceKind.StorageTexture:
                            Msg.Void(_enc, Sel.setTexture_atIndex_, b.Handles[k], (nuint)(index + k));
                            break;
                        default:
                            Msg.Void(_enc, Sel.setSamplerState_atIndex_, b.Handles[k], (nuint)(index + k));
                            break;
                    }
                }
            }
        }

        _dirty = 0;
    }

    public override void Dispatch(uint x, uint y = 1, uint z = 1)
    {
        Check();
        GpuChecks.DispatchCounts(_owner.Device, x, y, z);
        _owner.NoteDispatch();
        Apply();
        var g = _pipeline!.Group;
        if (x == 0 || y == 0 || z == 0)
        {
            return;
        }

        Msg.Void(_enc, Sel.dispatchThreadgroups_threadsPerThreadgroup_, new MTLSize(x, y, z), new MTLSize(g.X, g.Y, g.Z));
    }

    public override void DispatchIndirect(GpuBuffer arguments, ulong offset)
    {
        Check();
        _owner.NoteDispatch();
        var b = (MetalBuffer)GpuChecks.Use(_owner.Device, arguments, nameof(arguments));
        if ((b.Usage & BufferUsage.Indirect) == 0)
        {
            throw new ArgumentException("buffer lacks BufferUsage.Indirect", nameof(arguments));
        }

        if (offset % 4 != 0 || offset > b.Size || DispatchIndirectArgs.Size > b.Size - offset)
        {
            throw new ArgumentOutOfRangeException(nameof(offset), "indirect arguments must be 4-byte aligned and lie inside the buffer");
        }

        Apply();
        var g = _pipeline!.Group;
        Msg.Void(_enc, Sel.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup_, b.Handle, (nuint)offset, new MTLSize(g.X, g.Y, g.Z));
    }

    public override void EndPass()
    {
        if (_ended)
        {
            return;
        }

        _ended = true;
        _enc = 0;
        _owner.ComputePassEnded(timed: !_shared);
    }
}
