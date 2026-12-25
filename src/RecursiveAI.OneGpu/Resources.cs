namespace RecursiveAI.OneGpu;

/// <summary>Base class of every GPU object. Disposing releases the object once the GPU has finished with it.</summary>
public abstract class GpuObject : IDisposable
{
    /// <summary>Releases the object. The GPU may still be using it; the backend defers the actual release until it is done.</summary>
    public abstract void Dispose();

    /// <summary>Name shown in debugging tools, if one was given.</summary>
    public string? Label { get; protected init; }

    int _disposed;

    /// <summary>True once <see cref="Dispose"/> has been called; backends set it first thing, so a later use is refused before it reaches the driver.</summary>
    internal bool IsDisposed => Volatile.Read(ref _disposed) != 0;

    internal void MarkDisposed() => Volatile.Write(ref _disposed, 1);

    /// <summary>The device that made this object, or null when the backend does not say; calls that mix objects of two devices are refused.</summary>
    internal virtual GpuDevice? OwnerDevice => null;
}

/// <summary>A block of GPU memory.</summary>
public abstract class GpuBuffer : GpuObject
{
    /// <summary>Size in bytes.</summary>
    public ulong Size { get; protected init; }

    /// <summary>Allowed uses.</summary>
    public BufferUsage Usage { get; protected init; }
}

/// <summary>A 2D image, 2D array, cube map, cube array or 3D volume.</summary>
public abstract class GpuTexture : GpuObject
{
    /// <summary>Width in texels.</summary>
    public uint Width { get; protected init; }

    /// <summary>Height in texels.</summary>
    public uint Height { get; protected init; }

    /// <summary>Pixel format.</summary>
    public GpuFormat Format { get; protected init; }

    /// <summary>Allowed uses.</summary>
    public TextureUsage Usage { get; protected init; }

    /// <summary>Number of mip levels.</summary>
    public uint MipLevels { get; protected init; }

    /// <summary>Number of array layers (6 per cube for cube textures).</summary>
    public uint ArrayLayers { get; protected init; }

    /// <summary>Shape of the texture.</summary>
    public TextureDimension Dimension { get; protected init; }

    /// <summary>Depth in texels of a 3D texture; 1 otherwise.</summary>
    public uint Depth { get; protected init; } = 1;

    /// <summary>Samples per texel.</summary>
    public uint SampleCount { get; protected init; }

    /// <summary>Number of levels in a full mip chain for the given size.</summary>
    public static uint FullMipCount(uint width, uint height) => (uint)(32 - int.LeadingZeroCount((int)Math.Max(Math.Max(width, height), 1u)));

    /// <summary>Number of levels in a full mip chain for a volume of the given size.</summary>
    public static uint FullMipCount(uint width, uint height, uint depth) => FullMipCount(Math.Max(width, height), depth);
}

/// <summary>A set of GPU timestamp queries. Passes write their start and end times into it; read them back once the work has finished.</summary>
public abstract class GpuTimestampSet : GpuObject
{
    /// <summary>Number of queries.</summary>
    public uint Count { get; protected init; }
}

/// <summary>Sampler state.</summary>
public abstract class GpuSampler : GpuObject
{
}

/// <summary>A compiled shader entry point.</summary>
public abstract class GpuShader : GpuObject
{
    /// <summary>Stage the shader runs in.</summary>
    public ShaderStage Stage { get; protected init; }

    /// <summary>Entry point name.</summary>
    public string EntryPoint { get; protected init; } = "";
}

/// <summary>The resource interface shared by pipelines and bind groups.</summary>
public abstract class GpuPipelineLayout : GpuObject
{
    /// <summary>Number of bind group sets (highest set index + 1).</summary>
    public int SetCount { get; protected init; }
}

/// <summary>A set of resources bound together to a pipeline.</summary>
public abstract class GpuBindGroup : GpuObject
{
}

/// <summary>A compiled graphics pipeline.</summary>
public abstract class GpuGraphicsPipeline : GpuObject
{
}

/// <summary>A compiled compute pipeline.</summary>
public abstract class GpuComputePipeline : GpuObject
{
    /// <summary>
    /// Bytes of workgroup memory the compiled pipeline reports it uses, or 0 when the backend does not report it. On Metal this is the pipeline's
    /// <c>staticThreadgroupMemoryLength</c>, which is larger than the declared size while shader validation is on (validation doubles it) and when a
    /// three-component vector takes 16 bytes; the limit is checked against that figure, so choose between kernel shapes from it, not from a formula.
    /// </summary>
    public virtual uint ReportedWorkgroupMemoryBytes => 0;
}

/// <summary>
/// Presents rendered images to a window. Per frame: <see cref="TryAcquire"/>, record and submit commands that render into the
/// returned texture, then <see cref="Present()"/>.
/// </summary>
public abstract class GpuSwapchain : GpuObject
{
    /// <summary>Current width in pixels.</summary>
    public abstract uint Width { get; }

    /// <summary>Current height in pixels.</summary>
    public abstract uint Height { get; }

    /// <summary>Format of the backbuffers.</summary>
    public abstract GpuFormat Format { get; }

    /// <summary>Number of backbuffers.</summary>
    public abstract int ImageCount { get; }

    /// <summary>
    /// How long <see cref="TryAcquire"/> waits for a free backbuffer before it gives up and returns <see cref="AcquireStatus.Skipped"/>.
    /// A window the system never shows (or never releases images for) would otherwise block the frame loop forever. Default 2 seconds: far longer than a healthy frame, short enough that a stalled window system shows up as skipped frames.
    /// At most 60 seconds: a longer value is clamped to 60 seconds when set, and the property reads back what is used. A negative value waits not at all.
    /// </summary>
    public TimeSpan AcquireTimeout
    {
        get => _acquireTimeout;
        set => _acquireTimeout = value > MaxAcquireTimeout ? MaxAcquireTimeout : value;
    }

    internal static readonly TimeSpan MaxAcquireTimeout = TimeSpan.FromSeconds(60);

    TimeSpan _acquireTimeout = TimeSpan.FromSeconds(2);

    /// <summary>Tells the swapchain the window's new size in pixels. It is rebuilt at the next acquire.</summary>
    public abstract void Resize(uint width, uint height);

    /// <summary>
    /// Gets the next backbuffer to render into. Rebuilds the swapchain first when the window changed. The texture is valid until
    /// <see cref="Present()"/>, and the next command submission must render into it.
    /// </summary>
    public abstract AcquireStatus TryAcquire(out GpuTexture backbuffer);

    /// <summary>Queues the acquired backbuffer for display. The commands that rendered into it must already be submitted.</summary>
    public abstract void Present();

    /// <summary>
    /// How many presented frames ago the backbuffer from the last successful <see cref="TryAcquire"/> was presented, which is how old the
    /// pixels it still holds are: 1 means it holds the previous frame, 2 the one before. 0 means the contents are unknown and the whole
    /// frame must be drawn: the swapchain was just created or rebuilt, this image was never presented, the backend gives no guarantee
    /// (Metal drawables and browser canvases are always 0), or <see cref="SwapchainDesc.PreserveContents"/> was not asked for.
    /// A host that redraws only the pixels that changed since frame N must redraw the union of its own damage over the last age - 1 frames.
    /// Not thread-safe: read it on the thread that acquires. Meaningful only between <see cref="TryAcquire"/> and <see cref="Present()"/>.
    /// </summary>
    public virtual int BufferAge => 0;

    /// <summary>
    /// True when <see cref="Present(ReadOnlySpan{GpuRect})"/> hands the damage to the presentation engine (Vulkan with
    /// <c>VK_KHR_incremental_present</c> on the device). When false, damage is accepted and the whole image is presented.
    /// </summary>
    public virtual bool SupportsDamage => false;

    /// <summary>
    /// Like <see cref="Present()"/>, telling the presentation engine that only <paramref name="damage"/> differs from the frame it last
    /// showed, so it can update less of the screen. The image itself must still hold the complete frame. Rectangles are in backbuffer pixels
    /// and are clamped to the image; an empty span presents the whole image. Pixels outside the damage that differ from the last shown frame
    /// may not appear, so pass everything that changed since the previous present.
    /// </summary>
    public virtual void Present(ReadOnlySpan<GpuRect> damage) => Present();
}

/// <summary>Records a sequence of copy, render and compute work, then is handed to <see cref="GpuDevice.Submit"/>. Encoders are reused after submission; do not touch one afterwards.</summary>
public abstract class GpuCommandEncoder
{
    uint _computePasses;
    uint _dispatches;

    /// <summary>
    /// How many compute passes were begun on this encoder since it was handed out by <see cref="GpuDevice.BeginCommands"/>. Counted by the
    /// encoder as it records: no timestamps are needed and reading it costs nothing. Backends that merge several passes into one native
    /// encoder still count each <see cref="BeginComputePass"/>. Read it before <see cref="GpuDevice.Submit"/>; afterwards the encoder may be reused.
    /// Not thread-safe, like the encoder itself.
    /// </summary>
    public uint ComputePassCount => _computePasses;

    /// <summary>
    /// How many <see cref="GpuComputePass.Dispatch"/> and <see cref="GpuComputePass.DispatchIndirect"/> calls were recorded on this encoder since
    /// it was handed out, empty grids included (a dispatch with a zero dimension is counted although it runs nothing). Same lifetime and
    /// threading as <see cref="ComputePassCount"/>.
    /// </summary>
    public uint DispatchCount => _dispatches;

    internal void NoteComputePass() => _computePasses++;

    internal void NoteDispatch() => _dispatches++;

    internal void ResetCounts()
    {
        _computePasses = 0;
        _dispatches = 0;
    }

    /// <summary>Begins a render pass into one color attachment, without a depth attachment. End it before recording anything else.</summary>
    public GpuRenderPass BeginRenderPass(in ColorAttachment color) => BeginRenderPass(color, null);

    /// <summary>Begins a render pass into one color attachment and a depth attachment (null for none). End it before recording anything else.</summary>
    public GpuRenderPass BeginRenderPass(in ColorAttachment color, DepthAttachment? depth)
    {
        ReadOnlySpan<ColorAttachment> one = [color];
        return BeginRenderPass(one, depth);
    }

    /// <summary>Begins a render pass into several color attachments, without a depth attachment.</summary>
    public GpuRenderPass BeginRenderPass(ReadOnlySpan<ColorAttachment> colors) => BeginRenderPass(colors, null);

    /// <summary>Begins a render pass into several color attachments, with an optional depth attachment (null for none).</summary>
    public abstract GpuRenderPass BeginRenderPass(ReadOnlySpan<ColorAttachment> colors, DepthAttachment? depth);

    /// <summary>Begins a compute pass.</summary>
    public abstract GpuComputePass BeginComputePass();

    /// <summary>Copies bytes between buffers.</summary>
    public abstract void CopyBuffer(GpuBuffer source, ulong sourceOffset, GpuBuffer destination, ulong destinationOffset, ulong size);

    /// <summary>
    /// Copies a texture mip level into a buffer with tightly packed rows. The texture needs <see cref="TextureUsage.CopySource"/> and the buffer
    /// <see cref="BufferUsage.CopyDestination"/>; the offset is a multiple of <see cref="GpuDevice.BytesPerTexel"/> and the level
    /// (<see cref="GpuDevice.LevelByteSize(GpuFormat, uint, uint, uint)"/> bytes) fits in the buffer after it. Not available for <see cref="GpuFormat.Depth32FloatStencil8"/>.
    /// </summary>
    /// <exception cref="ArgumentException">A usage is missing, or the offset is not a multiple of the texel size.</exception>
    /// <exception cref="ArgumentOutOfRangeException">The mip level or layer does not exist, or the level does not fit in the buffer.</exception>
    public abstract void CopyTextureToBuffer(GpuTexture source, uint mipLevel, uint layer, GpuBuffer destination, ulong destinationOffset);

    /// <summary>
    /// Copies tightly packed rows from a buffer into a texture mip level. The buffer needs <see cref="BufferUsage.CopySource"/> and the texture
    /// <see cref="TextureUsage.CopyDestination"/>; the offset is a multiple of <see cref="GpuDevice.BytesPerTexel"/> and the level fits in the buffer after it.
    /// Browsers copy through their own row padding, so rows of any width work there too.
    /// </summary>
    /// <exception cref="ArgumentException">A usage is missing, or the offset is not a multiple of the texel size.</exception>
    /// <exception cref="ArgumentOutOfRangeException">The mip level or layer does not exist, or the level does not fit in the buffer.</exception>
    /// <exception cref="GpuUnsupportedException">The texture is <see cref="GpuFormat.Depth32FloatStencil8"/> (use <see cref="GpuDevice.WriteTexture(GpuTexture, uint, uint, ReadOnlySpan{byte})"/> and <see cref="GpuDevice.ReadTexture(GpuTexture, uint, uint, Span{byte})"/>).</exception>
    public abstract void CopyBufferToTexture(GpuBuffer source, ulong sourceOffset, GpuTexture destination, uint mipLevel, uint layer);

    /// <summary>
    /// Copies every mip level and layer of one texture into another of the same size, format, dimension, mip count and layer count. Neither
    /// may be multisampled. The source needs <see cref="TextureUsage.CopySource"/> and the destination <see cref="TextureUsage.CopyDestination"/>.
    /// </summary>
    public abstract void CopyTexture(GpuTexture source, GpuTexture destination);

    /// <summary>
    /// Copies a rectangle of mip level 0 to another place in the same texture, as if through a temporary: source and destination may overlap
    /// (a scroll moves kept pixels this way). Works on a swapchain backbuffer created with <see cref="TextureUsage.CopyDestination"/> in
    /// <see cref="SwapchainDesc.ExtraUsage"/>. The texture needs <see cref="TextureUsage.CopySource"/> and <see cref="TextureUsage.CopyDestination"/>
    /// and must not be multisampled or a depth format. Both rectangles must lie inside the texture. Not available in browsers.
    /// </summary>
    /// <exception cref="ArgumentException">A usage is missing, or the texture is multisampled or depth.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A rectangle reaches outside the texture.</exception>
    /// <exception cref="GpuUnsupportedException">The backend cannot copy within a texture.</exception>
    public virtual void CopyTextureRegion(GpuTexture texture, GpuRect source, uint destinationX, uint destinationY) =>
        throw new GpuUnsupportedException("this backend cannot copy within a texture");

    /// <summary>Fills mip levels 1 and up of every layer (and every slice of a volume) by repeatedly halving level 0 with linear filtering. Not for depth textures.</summary>
    public abstract void GenerateMips(GpuTexture texture);

    /// <summary>
    /// Copies a box of one level and layer to a position in another texture of the same format and sample count. A texture can be copied to
    /// itself when the two boxes do not overlap. The source needs <see cref="TextureUsage.CopySource"/> and the destination
    /// <see cref="TextureUsage.CopyDestination"/>. An empty box does nothing.
    /// </summary>
    /// <exception cref="ArgumentException">A usage is missing, the formats or sample counts differ, or the boxes overlap.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A box reaches outside its texture.</exception>
    /// <exception cref="GpuUnsupportedException">The backend cannot copy texture regions.</exception>
    public virtual void CopyTextureRegion(GpuTexture source, in TextureRegion sourceRegion, GpuTexture destination, in TextureLocation destinationLocation) => throw NoRegionCopies();

    /// <summary>
    /// Copies one box into another of any size, filtering and converting the format. Both textures are single-sampled and need the copy
    /// usages of <see cref="CopyTextureRegion(GpuTexture, in TextureRegion, GpuTexture, in TextureLocation)"/>. Unsigned integer, signed
    /// integer and other formats only blit to their own kind; depth and stencil need equal formats and <c>Nearest</c>.
    /// <paramref name="flipX"/> and <paramref name="flipY"/> mirror the image on the way.
    /// </summary>
    /// <exception cref="ArgumentException">A usage is missing, a texture is multisampled, the kinds of format differ, or the boxes overlap.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A box reaches outside its texture.</exception>
    /// <exception cref="GpuUnsupportedException">The device cannot blit these formats, or cannot filter the source linearly.</exception>
    public virtual void BlitTexture(GpuTexture source, in TextureRegion sourceRegion, GpuTexture destination, in TextureRegion destinationRegion, FilterMode filter, bool flipX, bool flipY) => throw NoRegionCopies();

    /// <summary>Resolves a box of a multisampled color texture into a single-sample texture of the same format.</summary>
    /// <exception cref="ArgumentException">A usage is missing, the sample counts are wrong, or the formats differ or are depth.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A box reaches outside its texture.</exception>
    public virtual void ResolveTexture(GpuTexture source, in TextureRegion sourceRegion, GpuTexture destination, in TextureLocation destinationLocation) => throw NoRegionCopies();

    /// <summary>
    /// Copies a box of a texture into a buffer. Rows are <paramref name="bytesPerRow"/> apart (0 packs them tightly; otherwise a multiple of
    /// the texel size). Not available for the combined depth and stencil formats. The offset is a multiple of the texel size, and of 4 for depth.
    /// </summary>
    /// <exception cref="ArgumentException">A usage is missing, or the offset or row distance is misaligned.</exception>
    /// <exception cref="ArgumentOutOfRangeException">The box reaches outside the texture, or the rows outside the buffer.</exception>
    public virtual void CopyTextureRegionToBuffer(GpuTexture source, in TextureRegion sourceRegion, GpuBuffer destination, ulong destinationOffset, uint bytesPerRow) => throw NoRegionCopies();

    /// <summary>Copies rows from a buffer into a box of a texture; see <see cref="CopyTextureRegionToBuffer"/> for the layout.</summary>
    /// <exception cref="ArgumentException">A usage is missing, or the offset or row distance is misaligned.</exception>
    /// <exception cref="ArgumentOutOfRangeException">The box reaches outside the texture, or the rows outside the buffer.</exception>
    public virtual void CopyBufferToTextureRegion(GpuBuffer source, ulong sourceOffset, uint bytesPerRow, GpuTexture destination, in TextureRegion destinationRegion) => throw NoRegionCopies();

    /// <summary>
    /// Fills levels <paramref name="baseMip"/> + 1 up to <paramref name="baseMip"/> + <paramref name="mipCount"/> - 1 of every layer by
    /// halving the level before with linear filtering; other levels keep their contents.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The levels do not exist.</exception>
    /// <exception cref="GpuUnsupportedException">The format cannot be filtered and blitted.</exception>
    public virtual void GenerateMips(GpuTexture texture, uint baseMip, uint mipCount) => throw NoRegionCopies();

    static GpuUnsupportedException NoRegionCopies() => new("this backend cannot copy texture regions", nameof(GpuCapabilities.TextureRegionCopies), "texture region copies, blits and resolves");

    /// <summary>
    /// Times the render and compute passes begun after this call: pass <c>k</c> (counting from 0) writes its start and end to queries
    /// <c>First + 2k</c> and <c>First + 2k + 1</c>, up to <see cref="PassTiming.MaxPasses"/> passes. Call <see cref="EndPassTiming"/> to stop.
    /// </summary>
    public abstract void BeginPassTiming(in PassTiming timing);

    /// <summary>Stops timing passes and returns how many were timed since <see cref="BeginPassTiming"/>.</summary>
    public abstract uint EndPassTiming();

    /// <summary>
    /// Tells the encoder how much arithmetic the commands recorded since the last call carry, so a backend where the platform aborts a
    /// submission that runs too long can cut the recording into shorter submissions (see <see cref="GpuComputeCapabilities.SubmissionWorkBudget"/>).
    /// The cut falls between passes and keeps the order of the commands, so results do not change. Does nothing on backends without such a limit.
    /// Call it between passes, not inside one.
    /// </summary>
    /// <param name="operations">Arithmetic operations, counting a multiply-add as two. Not negative.</param>
    public virtual void ReportWork(double operations)
    {
    }

    /// <summary>
    /// Ends the submission recorded so far and continues in a new one: the commands before this call are handed to the GPU now, and the commands
    /// after it run once they have finished. Does nothing on backends where a long submission is harmless. Call it between passes, not inside one.
    /// </summary>
    public virtual void SplitSubmission()
    {
    }
}

/// <summary>Records draws inside a render pass.</summary>
public abstract class GpuRenderPass
{
    /// <summary>Sets the pipeline for the following draws.</summary>
    public abstract void SetPipeline(GpuGraphicsPipeline pipeline);

    /// <summary>Binds a bind group at a set index of the current pipeline layout.</summary>
    public void SetBindGroup(uint setIndex, GpuBindGroup group) => SetBindGroup(setIndex, group, default);

    /// <summary>
    /// Binds a bind group whose layout has dynamic bindings. <paramref name="dynamicOffsets"/> holds one byte offset per dynamic binding, in
    /// binding order, each a multiple of <see cref="GpuDevice.DynamicOffsetAlignment"/>.
    /// </summary>
    public abstract void SetBindGroup(uint setIndex, GpuBindGroup group, ReadOnlySpan<uint> dynamicOffsets);

    /// <summary>Writes push constants (up to the size the pipeline layout declared) visible to the following draws.</summary>
    public abstract void SetPushConstants(uint offset, ReadOnlySpan<byte> data);

    /// <summary>Binds a vertex buffer to a vertex buffer slot.</summary>
    public abstract void SetVertexBuffer(uint slot, GpuBuffer buffer, ulong offset = 0);

    /// <summary>Binds the index buffer.</summary>
    public abstract void SetIndexBuffer(GpuBuffer buffer, IndexFormat format, ulong offset = 0);

    /// <summary>Sets the viewport in pixels. Clip space has +Y up and depth 0..1 on every backend.</summary>
    public abstract void SetViewport(float x, float y, float width, float height, float minDepth = 0, float maxDepth = 1);

    /// <summary>Sets the scissor rectangle in pixels.</summary>
    public abstract void SetScissor(int x, int y, uint width, uint height);

    /// <summary>Draws vertices.</summary>
    public abstract void Draw(uint vertexCount, uint instanceCount = 1, uint firstVertex = 0, uint firstInstance = 0);

    /// <summary>Draws indexed vertices.</summary>
    public abstract void DrawIndexed(uint indexCount, uint instanceCount = 1, uint firstIndex = 0, int baseVertex = 0, uint firstInstance = 0);

    /// <summary>
    /// Draws with arguments read from a buffer (<see cref="DrawIndirectArgs"/>, 16 bytes each, packed). The buffer needs <see cref="BufferUsage.Indirect"/>.
    /// With <paramref name="drawCount"/> above 1, that many consecutive records are drawn.
    /// </summary>
    public abstract void DrawIndirect(GpuBuffer arguments, ulong offset, uint drawCount = 1);

    /// <summary>Draws indexed with arguments read from a buffer (<see cref="DrawIndexedIndirectArgs"/>, 20 bytes each, packed). See <see cref="DrawIndirect"/>.</summary>
    public abstract void DrawIndexedIndirect(GpuBuffer arguments, ulong offset, uint drawCount = 1);

    /// <summary>
    /// Sets the stencil reference values of front and back faces for the following draws. Both are 0 at the start of a pass. Only the low
    /// 8 bits count.
    /// </summary>
    /// <exception cref="GpuUnsupportedException">The backend has no stencil.</exception>
    public virtual void SetStencilReference(uint front, uint back) => throw Unsupported("stencil", nameof(GpuCapabilities.Stencil));

    /// <summary>Sets the blend constant for the following draws. It is (0, 0, 0, 0) at the start of a pass.</summary>
    /// <exception cref="GpuUnsupportedException">The backend has no blend constant.</exception>
    public virtual void SetBlendConstant(float r, float g, float b, float a) => throw Unsupported("a blend constant", "BlendConstant");

    /// <summary>
    /// Starts counting passing samples into query <paramref name="index"/>. One query can be open at a time, and it must end inside this
    /// pass; a question that spans passes uses one query per pass and combines the answers. A query index is used once per pass.
    /// </summary>
    /// <exception cref="GpuUnsupportedException">The device has no occlusion queries.</exception>
    public virtual void BeginOcclusionQuery(GpuOcclusionQuerySet queries, uint index) => throw Unsupported("occlusion queries", nameof(GpuCapabilities.OcclusionQueries));

    /// <summary>Ends the open occlusion query.</summary>
    public virtual void EndOcclusionQuery() => throw Unsupported("occlusion queries", nameof(GpuCapabilities.OcclusionQueries));

    static GpuUnsupportedException Unsupported(string what, string capability) => new($"this backend has no {what}", capability, what);

    /// <summary>Ends the pass.</summary>
    public abstract void EndPass();
}

/// <summary>Records compute dispatches.</summary>
public abstract class GpuComputePass
{
    /// <summary>Sets the pipeline for the following dispatches.</summary>
    public abstract void SetPipeline(GpuComputePipeline pipeline);

    /// <summary>Binds a bind group at a set index of the current pipeline layout.</summary>
    public void SetBindGroup(uint setIndex, GpuBindGroup group) => SetBindGroup(setIndex, group, default);

    /// <summary>Binds a bind group whose layout has dynamic bindings; see <see cref="GpuRenderPass.SetBindGroup(uint, GpuBindGroup, ReadOnlySpan{uint})"/>.</summary>
    public abstract void SetBindGroup(uint setIndex, GpuBindGroup group, ReadOnlySpan<uint> dynamicOffsets);

    /// <summary>Writes push constants visible to the following dispatches.</summary>
    public abstract void SetPushConstants(uint offset, ReadOnlySpan<byte> data);

    /// <summary>Runs the compute shader over a grid of workgroups.</summary>
    public abstract void Dispatch(uint x, uint y = 1, uint z = 1);

    /// <summary>Runs the compute shader over a grid of workgroups read from a buffer (<see cref="DispatchIndirectArgs"/>). The buffer needs <see cref="BufferUsage.Indirect"/>.</summary>
    public abstract void DispatchIndirect(GpuBuffer arguments, ulong offset);

    /// <summary>Ends the pass.</summary>
    public abstract void EndPass();
}
