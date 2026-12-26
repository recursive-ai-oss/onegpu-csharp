using System.Buffers;

namespace RecursiveAI.OneGpu.WebGpu;

/// <summary>
/// The WebGPU device. Everything it does is recorded into a byte stream that the browser-side script runs when the stream is
/// flushed (on every submit, and before a read). Reads are asynchronous because a browser cannot block on the GPU; use
/// <see cref="ReadTextureAsync"/> and <see cref="ReadBufferAsync"/>.
/// </summary>
internal sealed class WebGpuDevice : GpuDevice
{
    private const int FlushThreshold = 8 * 1024 * 1024;

    private readonly GpuAdapterInfo _adapter;
    private readonly GpuCapabilities _caps;
    private readonly OpStream _stream = new();
    private readonly Stack<OpStream> _spare = new();
    private int _nextId = 1;
    private bool _disposed;

    // Commands name objects by handle and only run when their encoder is submitted, and the browser forbids using a destroyed object. A
    // resource released while encoders are open (Vulkan defers the same way) is destroyed after the commands of every encoder that was open
    // at that moment, whatever order they are submitted in. An encoder that is never submitted holds the destruction back until the device
    // is disposed.
    private readonly List<WebEncoder> _openEncoders = new(8);
    private readonly List<(int Id, uint Kind, List<WebEncoder> Waiting)> _deferred = new(8);

    public WebGpuDevice(GpuAdapterInfo adapter, GpuCapabilities caps, int context, uint uniformOffsetAlignment = 256)
    {
        UniformOffsetAlignment = uniformOffsetAlignment;
        _adapter = adapter;
        _caps = caps;
        Context = context;

        // The browser tells us on its main thread when GPUDevice.lost resolves; this is the only place a loss is found without a failing call.
        Js.OnLost(context, OnBrowserLost);
    }

    private void OnBrowserLost(string reason, string message)
    {
        // WebGPU spec, GPUDeviceLostInfo: reason is "destroyed" (destroy() was called) or "unknown".
        var destroyed = reason == "destroyed";
        MarkLost(new GpuDeviceLostException(
            $"the browser reports the WebGPU device lost ({reason}){(string.IsNullOrEmpty(message) ? "" : ": " + message)}",
            "GPUDevice.lost",
            destroyed ? GpuDeviceLostReason.Destroyed : GpuDeviceLostReason.Reported));
    }

    internal override void OnSimulateLoss()
    {
        // Mark first, so the lost promise that destroy() resolves finds the loss already recorded and raises nothing a second time.
        MarkLost(new GpuDeviceLostException("the device loss was simulated", "SimulateLoss", GpuDeviceLostReason.Simulated));
        if (!_disposed)
        {
            Js.DestroyDevice(Context);
        }
    }

    /// <summary>The script-side context of this device: its WebGPU device, handle table and pass state.</summary>
    internal int Context { get; }

    public override GpuAdapterInfo Adapter => _adapter;

    public override GpuCapabilities Capabilities => _caps;

    /// <inheritdoc />
    public override GpuBackend Backend => GpuBackend.WebGpu;

    /// <summary>minUniformBufferOffsetAlignment of the browser's device (WebGPU spec, supported limits; the default is 256).</summary>
    internal uint UniformOffsetAlignment { get; }

    internal int NextId() => _nextId++;

    internal OpStream Stream => _stream;

    internal OpStream RentStream() => _spare.Count > 0 ? _spare.Pop() : new OpStream();

    private readonly Stack<List<WebBindGroup>> _sparePins = new();

    internal List<WebBindGroup> RentPins() => _sparePins.Count > 0 ? _sparePins.Pop() : [];

    internal void ReturnPins(List<WebBindGroup> pins)
    {
        pins.Clear();
        _sparePins.Push(pins);
    }

    internal void ReturnStream(OpStream s)
    {
        s.Clear();
        _spare.Push(s);
    }

    /// <summary>Runs everything recorded so far in the browser.</summary>
    internal void Flush()
    {
        ThrowIfLost();
        if (_stream.Length == 0)
        {
            return;
        }

        Js.Exec(Context, _stream.Mutable);
        _stream.Clear();
    }

    internal void Destroy(int id, uint kind)
    {
        if (_disposed)
        {
            return;
        }

        if (_openEncoders.Count == 0)
        {
            _stream.U(Op.Destroy).U(id).U(kind);
            return;
        }

        _deferred.Add((id, kind, [.. _openEncoders]));
    }

    /// <summary>Called after <paramref name="encoder"/>'s commands went into the stream: destroys that were waiting only for it follow them.</summary>
    private void EncoderSubmitted(WebEncoder encoder)
    {
        _openEncoders.Remove(encoder);
        for (var i = 0; i < _deferred.Count;)
        {
            var d = _deferred[i];
            d.Waiting.Remove(encoder);
            if (d.Waiting.Count == 0)
            {
                _stream.U(Op.Destroy).U(d.Id).U(d.Kind);
                _deferred.RemoveAt(i);
            }
            else
            {
                i++;
            }
        }
    }

    private void ReleaseAllDeferred()
    {
        foreach (var d in _deferred)
        {
            _stream.U(Op.Destroy).U(d.Id).U(d.Kind);
        }

        _deferred.Clear();
        _openEncoders.Clear();
    }

    /// <inheritdoc />
    public override GpuBuffer CreateBuffer(in BufferDesc desc)
    {
        ThrowIfLost();
        if (desc.Size == 0)
        {
            throw new ArgumentOutOfRangeException(nameof(desc), "buffer size must be greater than zero");
        }

        // WebGPU spec, supported limits: createBuffer fails above maxBufferSize, and the browser says so only through an asynchronous error.
        var limit = _caps.Compute.MaxBufferBytes;
        if (limit != 0 && desc.Size > limit)
        {
            throw new GpuUnsupportedException($"a buffer of {desc.Size} bytes is larger than {Adapter.Name} allows", nameof(GpuComputeCapabilities.MaxBufferBytes), $"at most {limit} bytes", $"{desc.Size} bytes requested");
        }

        var id = NextId();
        _stream.U(Op.CreateBuffer).U(id).U(desc.Size).U((uint)desc.Usage).Str(desc.Label);
        return new WebBuffer(this, id, desc);
    }

    /// <inheritdoc />
    public override GpuTexture CreateTexture(in TextureDesc desc)
    {
        ThrowIfLost();
        Validate.TextureDesc(desc, _caps);
        if (desc.Format > GpuFormat.Depth16Unorm)
        {
            throw new GpuUnsupportedException($"the browser backend has no {desc.Format} textures", "TextureFormat", desc.Format.ToString(), "not offered");
        }

        var id = NextId();
        var layersOrDepth = desc.Dimension == TextureDimension.D3 ? desc.Depth : desc.ArrayLayers;
        _stream.U(Op.CreateTexture).U(id).U(desc.Width).U(desc.Height).U(layersOrDepth).U((uint)desc.Format).U((uint)desc.Dimension)
            .U(desc.MipLevels).U(desc.SampleCount).U((uint)desc.Usage).Str(desc.Label);
        return new WebTexture(this, id, desc);
    }

    /// <inheritdoc />
    public override GpuSampler CreateSampler(in SamplerDesc desc)
    {
        ThrowIfLost();
        var id = NextId();
        _stream.U(Op.CreateSampler).U(id).U((uint)desc.MagFilter).U((uint)desc.MinFilter).U((uint)desc.MipFilter)
            .U((uint)desc.AddressU).U((uint)desc.AddressV).U((uint)desc.AddressW)
            .U(desc.Compare is { } c ? (uint)c : 255u).F(desc.MinLod).F(desc.MaxLod).F(desc.MaxAnisotropy);
        return new WebSampler(this, id);
    }

    /// <inheritdoc />
    public override GpuShader CreateShader(ShaderStage stage, ReadOnlySpan<byte> spirv, string entryPoint) =>
        throw new GpuUnsupportedException("WebGPU runs WGSL, not SPIR-V. Create the shader from a ShaderSource that carries Wgsl.");

    /// <inheritdoc />
    public override GpuShader CreateShader(in ShaderSource source)
    {
        ThrowIfLost();
        var (stage, entryPoint) = (source.Stage, source.EntryPoint);
        var wgsl = source.Wgsl;
        var wgslEntryPoint = source.WgslEntryPoint ?? entryPoint;
        if (wgsl.IsEmpty)
        {
            throw new GpuUnsupportedException($"The shader '{entryPoint}' has no WGSL. Build it with OneShaderTargets including Wgsl.");
        }

        var id = NextId();
        var push = source.Layout?.PushConstant;
        var hasPush = push is { } p && p.WgslGroup != OneShader.Layouts.LayoutSlots.None;
        _stream.U(Op.CreateShader).U(id).U((uint)stage).Str(wgslEntryPoint).Bytes(wgsl).Str(entryPoint)
            .U(hasPush ? push!.Value.WgslGroup + 1 : 0u).U(hasPush ? push!.Value.WgslBinding + 1 : 0u);
        return new WebShader(this, id, stage, entryPoint);
    }

    /// <inheritdoc />
    public override GpuPipelineLayout CreatePipelineLayout(ReadOnlySpan<ResourceBinding> bindings) => CreatePipelineLayout(bindings, default);

    /// <inheritdoc />
    public override GpuPipelineLayout CreatePipelineLayout(ReadOnlySpan<ResourceBinding> bindings, in PushConstantRange pushConstants)
    {
        ThrowIfLost();
        if (pushConstants.Size > MaxPushConstantBytes || pushConstants.Size % 4 != 0)
        {
            throw new ArgumentException($"push constants are a multiple of 4 bytes, at most {MaxPushConstantBytes}", nameof(pushConstants));
        }

        // Entries for one (set, binding) merge when they are identical apart from their stages; any other difference is a conflict, which
        // is refused here so the script never sees two entries for one slot.
        var merged = new List<ResourceBinding>(bindings.Length);
        foreach (var b in bindings)
        {
            if (b.Count != 1)
            {
                throw new GpuUnsupportedException("WebGPU has no binding arrays: declare each resource separately or use a texture array.");
            }

            var at = merged.FindIndex(x => x.Set == b.Set && x.Binding == b.Binding);
            if (at < 0)
            {
                merged.Add(b);
            }
            else if (merged[at].Kind != b.Kind || merged[at].Count != b.Count || merged[at].Dynamic != b.Dynamic)
            {
                throw new ArgumentException($"binding {b.Set}:{b.Binding} is declared with two different kinds, counts or dynamic settings", nameof(bindings));
            }
            else
            {
                merged[at] = merged[at] with { Stages = merged[at].Stages | b.Stages };
            }
        }

        var id = NextId();
        var sets = 0;
        _stream.U(Op.CreateLayout).U(id).U((uint)merged.Count).Str(null).U(pushConstants.Size).U((uint)pushConstants.Stages);
        foreach (var b in merged)
        {
            sets = Math.Max(sets, (int)b.Set + 1);
            _stream.U(b.Set).U(b.Binding).U((uint)b.Kind).U((uint)b.Stages).U(b.Dynamic ? 1u : 0u).U(0u);
        }

        return new WebPipelineLayout(this, id, sets, merged.ToArray(), pushConstants.Size);
    }

    /// <inheritdoc />
    public override GpuTimestampSet CreateTimestampSet(uint count)
    {
        ThrowIfLost();

        // The backend does not use the browser's optional timestamp-query feature, so Capabilities.Timestamps is false and no set can be made.
        throw new GpuUnsupportedException($"{Adapter.Name} cannot sample GPU timestamps through WebGPU", nameof(GpuCapabilities.Timestamps), "timestamps", "not available");
    }

    /// <inheritdoc />
    public override bool TryReadTimestamps(GpuTimestampSet timestamps, uint first, Span<ulong> nanoseconds) => false;

    /// <inheritdoc />
    public override GpuBindGroup CreateBindGroup(GpuPipelineLayout layout, uint setIndex, ReadOnlySpan<BindGroupEntry> entries)
    {
        ThrowIfLost();
        var wl = (WebPipelineLayout)layout;
        _ = Validate.BindGroup(this, wl, setIndex, entries, out var dynamics);
        var id = NextId();
        _stream.U(Op.CreateBindGroup).U(id).U(((WebPipelineLayout)layout).Id).U(setIndex).U((uint)entries.Length).Str(null);
        foreach (var e in entries)
        {
            if (e.Textures is not null || e.Samplers is not null || e.Buffers is not null)
            {
                throw new GpuUnsupportedException("WebGPU has no binding arrays.");
            }

            if (e.Buffer is { } buffer)
            {
                _stream.U(e.Binding).U(0u).U(((WebBuffer)buffer).Id).U(e.Offset).U(e.Size);
            }
            else if (e.Texture is { } texture)
            {
                _stream.U(e.Binding).U(1u).U(((IWebGpuObject)texture).Id).U(0UL).U(0UL);
                var v = e.View ?? default;
                var kind = v.Kind;
                if (kind == TextureViewKind.Auto && e.View is not null && v.LayerCount == 1 && texture.Dimension != TextureDimension.D3)
                {
                    kind = TextureViewKind.D2;
                }

                _stream.U((uint)kind).U(v.BaseMip).U(v.MipCount).U(v.BaseLayer).U(v.LayerCount);
            }
            else if (e.Sampler is { } sampler)
            {
                _stream.U(e.Binding).U(2u).U(((WebSampler)sampler).Id).U(0UL).U(0UL);
            }
            else
            {
                throw new ArgumentException($"Bind group entry {e.Binding} names no resource.", nameof(entries));
            }
        }

        return new WebBindGroup(this, id, setIndex, dynamics);
    }

    /// <inheritdoc />
    public override GpuGraphicsPipeline CreateGraphicsPipeline(GraphicsPipelineDesc desc)
    {
        Validate.Pipeline(desc);
        ThrowIfLost();
        ArgumentNullException.ThrowIfNull(desc);
        var id = NextId();
        _stream.U(Op.CreateGraphicsPipeline).U(id).U(((WebPipelineLayout)desc.Layout).Id).U(((WebShader)desc.Vertex).Id)
            .U(desc.Pixel is { } ps ? ((WebShader)ps).Id : 0)
            .U((uint)desc.VertexBuffers.Count);
        foreach (var vb in desc.VertexBuffers)
        {
            var attrs = vb.Attributes.Span;
            _stream.U(vb.Stride).U((uint)vb.StepMode).U((uint)attrs.Length);
            foreach (var a in attrs)
            {
                _stream.U(a.Location).U((uint)a.Format).U(a.Offset);
            }
        }

        _stream.U((uint)desc.Topology).U((uint)desc.Cull).U((uint)desc.Front).U((uint)desc.ColorTargets.Count);
        foreach (var t in desc.ColorTargets)
        {
            _stream.U((uint)t.Format);
            if (t.Blend is { } b)
            {
                _stream.U(1u)
                    .U((uint)b.Color.Source).U((uint)b.Color.Destination).U((uint)b.Color.Operation)
                    .U((uint)b.Alpha.Source).U((uint)b.Alpha.Destination).U((uint)b.Alpha.Operation);
            }
            else
            {
                _stream.U(0u);
            }

            _stream.U((uint)t.WriteMask);
        }

        if (desc.DepthStencil is { } d)
        {
            _stream.U(1u).U((uint)d.Format).U(d.DepthWrite ? 1u : 0u).U((uint)d.DepthCompare).U(d.DepthBias).F(d.DepthBiasSlopeScale).F(d.DepthBiasClamp);
        }
        else
        {
            _stream.U(0u);
        }

        _stream.U(desc.SampleCount).U(desc.DepthClamp ? 1u : 0u).Str(desc.Label);
        return new WebGraphicsPipeline(this, id, (WebPipelineLayout)desc.Layout, desc.Label);
    }

    /// <inheritdoc />
    public override GpuComputePipeline CreateComputePipeline(ComputePipelineDesc desc)
    {
        ThrowIfLost();
        CheckSubgroupRequirements(desc);
        var id = NextId();
        _stream.U(Op.CreateComputePipeline).U(id).U(((WebPipelineLayout)desc.Layout).Id).U(((WebShader)desc.Compute).Id).Str(desc.Label);
        return new WebComputePipeline(this, id, (WebPipelineLayout)desc.Layout, desc.Label);
    }

    /// <inheritdoc />
    public override GpuSwapchain CreateSwapchain(in SurfaceSource surface, in SwapchainDesc desc)
    {
        ThrowIfLost();
        GpuChecks.SwapchainImageCount(desc.ImageCount);
        if (surface.Kind != SurfaceKind.Canvas || string.IsNullOrEmpty(surface.CanvasId))
        {
            throw new GpuUnsupportedException("The WebGPU backend draws to a canvas: use SurfaceSource.Canvas(id).");
        }

        return new WebSwapchain(this, surface.CanvasId, desc);
    }

    /// <inheritdoc />
    public override GpuCommandEncoder BeginCommands()
    {
        ThrowIfLost();
        var encoder = new WebEncoder(this);
        _openEncoders.Add(encoder);
        return encoder;
    }

    /// <inheritdoc />
    public override void Submit(GpuCommandEncoder commands)
    {
        ThrowIfLost();
        ArgumentNullException.ThrowIfNull(commands);
        var e = (WebEncoder)commands;
        e.Finish(_stream);
        EncoderSubmitted(e);
        Flush();
    }

    /// <inheritdoc />
    public override void WriteBuffer(GpuBuffer buffer, ulong offset, ReadOnlySpan<byte> data)
    {
        ThrowIfLost();
        var wb = (WebBuffer)GpuChecks.Use(this, buffer, nameof(buffer));
        if ((wb.Usage & BufferUsage.CopyDestination) == 0)
        {
            throw new ArgumentException("buffer was not created with BufferUsage.CopyDestination", nameof(buffer));
        }

        GpuChecks.Range(wb.Size, offset, (ulong)data.Length, nameof(data), "write extends past the end of the buffer");

        if (data.IsEmpty)
        {
            return;
        }

        _stream.U(Op.WriteBuffer).U(((WebBuffer)buffer).Id).U(offset).Bytes(data);
        if (_stream.Length > FlushThreshold)
        {
            Flush();
        }
    }

    /// <inheritdoc />
    public override void WriteTexture(GpuTexture texture, uint mipLevel, uint layer, ReadOnlySpan<byte> data)
    {
        ThrowIfLost();
        Validate.Subresource(texture, mipLevel, layer);
        var w = Math.Max(texture.Width >> (int)mipLevel, 1u);
        var h = Math.Max(texture.Height >> (int)mipLevel, 1u);
        var d = texture.Dimension == TextureDimension.D3 ? Math.Max(texture.Depth >> (int)mipLevel, 1u) : 1u;
        WriteTexture(texture, new TextureRegion(mipLevel, layer, 0, 0, 0, w, h, d), data);
    }

    /// <inheritdoc />
    public override void WriteTexture(GpuTexture texture, in TextureRegion region, ReadOnlySpan<byte> data)
    {
        ThrowIfLost();
        Validate.Write(texture, region, data.Length);

        _stream.U(Op.WriteTexture).U(((IWebGpuObject)texture).Id).U(region.MipLevel).U(region.Layer).U(region.X).U(region.Y).U(region.Z)
            .U(region.Width).U(region.Height).U(region.Depth).Bytes(data);
        if (_stream.Length > FlushThreshold)
        {
            Flush();
        }
    }

    /// <inheritdoc />
    public override void ReadBuffer(GpuBuffer buffer, ulong offset, Span<byte> destination) =>
        throw new GpuUnsupportedException("A browser cannot wait for the GPU: use ReadBufferAsync.");

    /// <inheritdoc />
    public override void ReadTexture(GpuTexture texture, uint mipLevel, uint layer, Span<byte> destination) =>
        throw new GpuUnsupportedException("A browser cannot wait for the GPU: use ReadTextureAsync.");

    /// <inheritdoc />
    public override async ValueTask ReadBufferAsync(GpuBuffer buffer, ulong offset, Memory<byte> destination)
    {
        ThrowIfLost();
        GpuChecks.Use(this, buffer, nameof(buffer));
        if ((buffer.Usage & BufferUsage.CopySource) == 0)
        {
            throw new ArgumentException("buffer was not created with BufferUsage.CopySource", nameof(buffer));
        }

        GpuChecks.Range(buffer.Size, offset, (ulong)destination.Length, nameof(destination), "read extends past the end of the buffer");

        Flush();
        var ticket = await ReadOrLost(() => Js.ReadBuffer(Context, ((WebBuffer)buffer).Id, offset, destination.Length)).ConfigureAwait(true);
        Js.TakeRead(ticket, destination.Span[..destination.Length]);
    }

    /// <inheritdoc />
    public override async ValueTask ReadTextureAsync(GpuTexture texture, uint mipLevel, uint layer, Memory<byte> destination)
    {
        if ((texture.Usage & TextureUsage.CopySource) == 0)
        {
            throw new ArgumentException("texture was not created with TextureUsage.CopySource", nameof(texture));
        }

        Validate.Subresource(texture, mipLevel, layer);
        Flush();
        var w = Math.Max(texture.Width >> (int)mipLevel, 1u);
        var h = Math.Max(texture.Height >> (int)mipLevel, 1u);
        var d = texture.Dimension == TextureDimension.D3 ? Math.Max(texture.Depth >> (int)mipLevel, 1u) : 1u;
        var bpt = BytesPerTexel(texture.Format);
        var need = (long)w * h * d * bpt;
        if (destination.Length != need)
        {
            throw new ArgumentException($"expected a destination of {need} bytes for mip {mipLevel}, got {destination.Length}", nameof(destination));
        }

        var ticket = await ReadOrLost(() => Js.ReadTexture(Context, ((IWebGpuObject)texture).Id, (int)mipLevel, (int)layer, (int)w, (int)h, (int)d, (int)bpt)).ConfigureAwait(true);
        Js.TakeRead(ticket, destination.Span[..(int)need]);
    }

    // A read that fails because the device was lost reports the loss; the script waits briefly for GPUDevice.lost before it gives up on that.
    private async Task<int> ReadOrLost(Func<Task<int>> read)
    {
        try
        {
            return await read().ConfigureAwait(true);
        }
        catch (System.Runtime.InteropServices.JavaScript.JSException) when (IsLost)
        {
            throw LostError!;
        }
    }

    /// <inheritdoc />
    public override void WaitIdle() => Flush();

    /// <inheritdoc />
    public override string[] TakeValidationMessages()
    {
        // After Dispose the final flush has already run and its messages are buffered in the script; reading them needs no GPU work,
        // and Vulkan and Metal also return what teardown produced.
        if (!IsLost && !_disposed)
        {
            Flush();
        }

        var text = Js.TakeMessages(Context);
        return string.IsNullOrEmpty(text) ? [] : text.Split('\n', StringSplitOptions.RemoveEmptyEntries);
    }

    /// <inheritdoc />
    public override void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        if (!IsLost)
        {
            try
            {
                ReleaseAllDeferred();
                Flush();
            }
            catch (GpuDeviceLostException)
            {
            }
        }

        MarkDisposed();
        _disposed = true;
    }
}
