using System.Threading.Tasks;

namespace RecursiveAI.OneGpu;

/// <summary>
/// A graphics device: creates resources, records and submits work. Methods are not thread-safe; use one device from one thread.
/// Work runs in submission order. Resources must not be disposed while an unsubmitted encoder still uses them.
/// </summary>
/// <remarks>
/// Conventions that hold on every backend: clip space has +Y up and depth 0..1; framebuffer origin is the top-left;
/// resource states and barriers are handled by the backend.
/// </remarks>
/// <example>
/// Clear an offscreen image and read it back. The device is the low-level layer; most games draw through the 2D and 3D renderers, which use it.
/// <code>
/// using var device = GpuBackends.CreateDevice();
/// using var target = device.CreateTexture(new TextureDesc(8, 8, GpuFormat.Rgba8Unorm, TextureUsage.RenderTarget | TextureUsage.CopySource));
///
/// var commands = device.BeginCommands();
/// commands.BeginRenderPass(ColorAttachment.Clear(target, 1f, 0.5f, 0f, 1f)).EndPass();
/// device.Submit(commands);
///
/// var pixels = new byte[8 * 8 * 4];
/// device.ReadTexture(target, mipLevel: 0, layer: 0, pixels);   // waits for the GPU; rows are tightly packed
/// </code>
/// </example>
public abstract partial class GpuDevice : IDisposable
{
    /// <summary>The adapter this device runs on.</summary>
    public abstract GpuAdapterInfo Adapter { get; }

    /// <summary>The graphics API this device runs on.</summary>
    public abstract GpuBackend Backend { get; }

    /// <summary>Number of submissions allowed in flight before <see cref="Submit"/> waits.</summary>
    public const int MaxFramesInFlight = 2;

    /// <summary>Dynamic buffer offsets must be multiples of this many bytes. 256 is valid on every backend.</summary>
    public const uint DynamicOffsetAlignment = 256;

    /// <summary>Most bytes of push constants a pipeline layout may declare. 128 is guaranteed on every backend.</summary>
    public const uint MaxPushConstantBytes = 128;

    /// <summary>
    /// Most bytes of host-visible staging memory a backend keeps for uploads (<see cref="WriteBuffer"/>, <see cref="WriteTexture(GpuTexture, uint, uint, ReadOnlySpan{byte})"/>).
    /// A burst of uploads larger than this makes the writing call wait for the GPU to drain earlier copies instead of growing the pool.
    /// </summary>
    public const ulong StagingBudgetBytes = 32UL << 20;

    /// <summary>Optional features and limits of this device.</summary>
    public abstract GpuCapabilities Capabilities { get; }

    /// <summary>
    /// The backend's own tally of device memory: what it holds from the driver and what live resources occupy. Resources that were disposed
    /// count until the GPU has finished with them. Backends without a tally report zeros.
    /// </summary>
    public virtual GpuMemoryStats MemoryStats => default;

    /// <summary>
    /// Gives memory the device holds but nothing is using back to the driver now: unused blocks of device memory and idle upload and
    /// readback staging. An app that has gone idle submits nothing, so the device's own trimming (which runs as work is submitted) never
    /// happens; call this from the idle path. It does not wait for the GPU: memory that submitted work still uses is released by a later
    /// call, and it is safe to call between frames. Later allocations grow the pools again. Compare <see cref="MemoryStats"/> before and after.
    /// Vulkan frees the device's blocks and staging; on Metal and in a browser the system owns the memory, so this does nothing.
    /// Must be called from the thread that uses the device, like the other methods.
    /// </summary>
    /// <exception cref="GpuDeviceLostException">The device is lost.</exception>
    public virtual void TrimMemory()
    {
    }

    /// <summary>Creates a buffer. Contents are undefined until written with <see cref="WriteBuffer"/>.</summary>
    /// <param name="desc">Size and allowed uses.</param>
    /// <exception cref="ArgumentException">The usage is <see cref="BufferUsage.None"/>; a buffer needs at least one use.</exception>
    /// <exception cref="GpuOutOfMemoryException">The device has no memory left.</exception>
    public abstract GpuBuffer CreateBuffer(in BufferDesc desc);

    /// <summary>Creates a texture. Contents are undefined until written (<see cref="WriteTexture(GpuTexture, uint, uint, ReadOnlySpan{byte})"/>) or rendered into.</summary>
    /// <param name="desc">Size, format, mip levels and allowed uses.</param>
    /// <exception cref="GpuOutOfMemoryException">The device has no memory left.</exception>
    /// <exception cref="ArgumentOutOfRangeException">The format is <see cref="GpuFormat.Undefined"/> or not a defined format, a size, mip, layer count is zero, or the sample count is not 1, 2, 4 or 8.</exception>
    /// <exception cref="ArgumentException">The usage is <see cref="TextureUsage.None"/> (a texture nothing can use), or the shape is inconsistent.</exception>
    /// <exception cref="GpuUnsupportedException">The format or usage is not supported by this device: <see cref="TextureUsage.Storage"/> with an sRGB, packed 11/11/10 float or depth format (on every backend), a sample count the device does not list for the format and usages, or a size over the device's limits.</exception>
    public abstract GpuTexture CreateTexture(in TextureDesc desc);

    /// <summary>Creates a sampler: how a shader filters and wraps texture reads.</summary>
    /// <param name="desc">Filters, addressing and level-of-detail range.</param>
    public abstract GpuSampler CreateSampler(in SamplerDesc desc);

    /// <summary>Creates a shader from SPIR-V code (4-byte aligned words, little-endian).</summary>
    /// <param name="stage">The shader stage.</param>
    /// <param name="spirv">The SPIR-V module.</param>
    /// <param name="entryPoint">The entry point's name.</param>
    public abstract GpuShader CreateShader(ShaderStage stage, ReadOnlySpan<byte> spirv, string entryPoint);

    /// <summary>
    /// Creates a shader from a compiled entry point, using the form this backend needs (SPIR-V for Vulkan, Metal Shading Language for Metal).
    /// Prefer this over the SPIR-V overload: it works on every backend.
    /// </summary>
    /// <exception cref="GpuUnsupportedException">The source has no code for this backend.</exception>
    public virtual GpuShader CreateShader(in ShaderSource source)
    {
        if (source.SpirV.IsEmpty)
        {
            throw new GpuUnsupportedException($"shader {source.EntryPoint} has no SPIR-V code, which the {Backend} backend needs");
        }

        return CreateShader(source.Stage, source.SpirV, source.EntryPoint);
    }

    /// <summary>Creates a pipeline layout from the resource bindings of the pipeline's shaders. Entries from several shaders may repeat; identical ones merge and their stages combine.</summary>
    public abstract GpuPipelineLayout CreatePipelineLayout(ReadOnlySpan<ResourceBinding> bindings);

    /// <summary>Creates a pipeline layout like <see cref="CreatePipelineLayout(ReadOnlySpan{ResourceBinding})"/> that also declares push constants.</summary>
    public abstract GpuPipelineLayout CreatePipelineLayout(ReadOnlySpan<ResourceBinding> bindings, in PushConstantRange pushConstants);

    /// <summary>Creates a set of timestamp queries for timing passes.</summary>
    /// <exception cref="GpuUnsupportedException">The device cannot time passes (<see cref="GpuCapabilities.Timestamps"/> is false).</exception>
    public abstract GpuTimestampSet CreateTimestampSet(uint count);

    /// <summary>
    /// Reads timestamps as nanoseconds since an arbitrary start, without waiting. Returns false when the passes that write them have not
    /// finished (nothing is written to <paramref name="nanoseconds"/> then).
    /// </summary>
    public abstract bool TryReadTimestamps(GpuTimestampSet timestamps, uint first, Span<ulong> nanoseconds);

    /// <summary>What the device can do with a texture format.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The format is not a defined format.</exception>
    /// <exception cref="GpuUnsupportedException">The backend does not answer this.</exception>
    public virtual GpuFormatCapabilities GetFormatCapabilities(GpuFormat format) => throw new GpuUnsupportedException($"the {Backend} backend does not report format capabilities");

    /// <summary>Whether vertex buffers can hold attributes of this format on this device.</summary>
    public virtual bool SupportsVertexFormat(VertexFormat format) => format is >= VertexFormat.Float1 and <= VertexFormat.UNorm16x4;

    /// <summary>Creates a set of occlusion queries, 1 to 8192.</summary>
    /// <exception cref="GpuUnsupportedException">The device has no occlusion queries.</exception>
    public virtual GpuOcclusionQuerySet CreateOcclusionQuerySet(uint count) => throw new GpuUnsupportedException($"the {Backend} backend has no occlusion queries", nameof(GpuCapabilities.OcclusionQueries), "occlusion queries");

    /// <summary>
    /// Reads occlusion results without waiting: each is non-zero when a sample passed. Returns false, writing nothing, while any of them has
    /// never been recorded or its submission has not finished.
    /// </summary>
    public virtual bool TryReadOcclusionQueries(GpuOcclusionQuerySet queries, uint first, Span<ulong> results) => throw new GpuUnsupportedException($"the {Backend} backend has no occlusion queries", nameof(GpuCapabilities.OcclusionQueries), "occlusion queries");

    /// <summary>Creates a bind group for one set of a pipeline layout. Entries must cover every binding of that set.</summary>
    public abstract GpuBindGroup CreateBindGroup(GpuPipelineLayout layout, uint setIndex, ReadOnlySpan<BindGroupEntry> entries);

    /// <summary>Creates a graphics pipeline: shaders, vertex layout, blend, depth and target formats fixed together. Create pipelines once and reuse them.</summary>
    /// <param name="desc">The pipeline description.</param>
    /// <exception cref="GpuException">The shaders and layout do not agree, or the backend rejected the description.</exception>
    public abstract GpuGraphicsPipeline CreateGraphicsPipeline(GraphicsPipelineDesc desc);

    /// <summary>Creates a compute pipeline.</summary>
    /// <param name="desc">The compute shader and layout.</param>
    /// <exception cref="GpuUnsupportedException">The description asks for full subgroups or a subgroup size the device cannot provide (<see cref="GpuUnsupportedException.Capability"/> is <c>FullSubgroups</c> or <c>RequiredSubgroupSize</c>).</exception>
    public abstract GpuComputePipeline CreateComputePipeline(ComputePipelineDesc desc);

    /// <summary>Throws the typed error for a subgroup requirement of <paramref name="desc"/> that this device cannot meet. Backends call it first.</summary>
    /// <param name="desc">The pipeline description.</param>
    /// <exception cref="GpuUnsupportedException">A requirement is not met.</exception>
    protected void CheckSubgroupRequirements(ComputePipelineDesc desc)
    {
        ArgumentNullException.ThrowIfNull(desc);
        var c = Capabilities.Compute;
        if (desc.RequireFullSubgroups && !c.FullSubgroups)
        {
            throw new GpuUnsupportedException($"{Adapter.Name} ({Backend}) cannot run compute pipelines with full subgroups", nameof(GpuComputeCapabilities.FullSubgroups), "full subgroups in compute pipelines", "not offered");
        }

        var size = desc.RequiredSubgroupSize;
        if (size != 0)
        {
            var fixedSize = c.SubgroupMinSize != 0 && c.SubgroupMinSize == c.SubgroupMaxSize;
            var inRange = c.SubgroupMaxSize != 0 && size >= c.SubgroupMinSize && size <= c.SubgroupMaxSize;
            if (!inRange || (!fixedSize && !c.SubgroupSizeControl) || (fixedSize && size != c.SubgroupMinSize))
            {
                var offered = c.SubgroupMaxSize == 0 ? "no subgroups" : fixedSize ? $"{c.SubgroupMinSize} lanes" : $"{c.SubgroupMinSize} to {c.SubgroupMaxSize} lanes{(c.SubgroupSizeControl ? "" : ", not selectable")}";
                throw new GpuUnsupportedException($"{Adapter.Name} ({Backend}) cannot run a compute pipeline with subgroup size {size}", nameof(ComputePipelineDesc.RequiredSubgroupSize), $"{size} lanes", offered);
            }
        }
    }

    /// <summary>
    /// Throws when a pipeline that asks for full subgroups has a workgroup that is not a whole number of subgroups: a partial subgroup
    /// cannot be made full (Vulkan 1.3 VUID-VkPipelineShaderStageCreateInfo-flags-02758 and -02759). Backends call it once the shader's size is known.
    /// </summary>
    /// <param name="desc">The pipeline description.</param>
    /// <param name="workgroupSize">The workgroup size the shader fixes, in the dimension (or total) the backend's rule names.</param>
    /// <param name="subgroupSize">The subgroup size in lanes the pipeline will run with.</param>
    /// <param name="measure">What <paramref name="workgroupSize"/> counts, for the message ("X" or "invocation").</param>
    /// <exception cref="GpuUnsupportedException">The size is not a multiple of the subgroup size.</exception>
    internal void CheckFullSubgroupWorkgroup(ComputePipelineDesc desc, ulong workgroupSize, uint subgroupSize, string measure)
    {
        ArgumentNullException.ThrowIfNull(desc);
        if (subgroupSize != 0 && workgroupSize % subgroupSize != 0)
        {
            throw new GpuUnsupportedException(
                $"{Adapter.Name} ({Backend}) runs this pipeline with full subgroups of {subgroupSize} lanes, but the shader's workgroup {measure} size is {workgroupSize}, not a multiple of {subgroupSize}",
                "FullSubgroups", $"workgroup {measure} size a multiple of {subgroupSize}", workgroupSize.ToString(System.Globalization.CultureInfo.InvariantCulture));
        }
    }

    /// <summary>Creates a swapchain: the images presented to a native window.</summary>
    /// <param name="surface">The window, from the platform layer.</param>
    /// <param name="desc">Initial size, format and presentation pacing.</param>
    /// <exception cref="GpuUnsupportedException">The adapter cannot present to this window.</exception>
    public abstract GpuSwapchain CreateSwapchain(in SurfaceSource surface, in SwapchainDesc desc);

    /// <summary>Starts recording commands. Nothing runs until the encoder is passed to <see cref="Submit"/>.</summary>
    public abstract GpuCommandEncoder BeginCommands();

    /// <summary>Queues recorded commands. Pending uploads run first. Waits when too many submissions are still in flight.</summary>
    /// <param name="commands">The encoder from <see cref="BeginCommands"/>; it is finished by this call and cannot be reused.</param>
    /// <exception cref="GpuDeviceLostException">The driver reset or the GPU was removed.</exception>
    public abstract void Submit(GpuCommandEncoder commands);

    /// <summary>Queues a copy of bytes into a buffer; it runs before the next submitted commands.</summary>
    /// <param name="buffer">The destination; it needs <see cref="BufferUsage.CopyDestination"/>.</param>
    /// <param name="offset">Byte offset into the buffer.</param>
    /// <param name="data">The bytes.</param>
    public abstract void WriteBuffer(GpuBuffer buffer, ulong offset, ReadOnlySpan<byte> data);

    /// <summary>Queues a copy of tightly packed rows into a whole texture mip level (all slices of a volume); it runs before the next submitted commands.</summary>
    /// <param name="texture">The destination; it needs <see cref="TextureUsage.CopyDestination"/>.</param>
    /// <param name="mipLevel">The mip level.</param>
    /// <param name="layer">The array layer or cube face.</param>
    /// <param name="data">Exactly <see cref="LevelByteSize(GpuFormat, uint, uint, uint)"/> bytes for the level.</param>
    public abstract void WriteTexture(GpuTexture texture, uint mipLevel, uint layer, ReadOnlySpan<byte> data);

    /// <summary>
    /// Queues a copy of tightly packed texel rows into a box of a texture (a sub-rectangle of a mip level, a range of slices of a volume).
    /// It runs before the next submitted commands. <paramref name="data"/> holds exactly width × height × depth texels.
    /// </summary>
    public abstract void WriteTexture(GpuTexture texture, in TextureRegion region, ReadOnlySpan<byte> data);

    /// <summary>Waits for all submitted work, then copies buffer bytes to <paramref name="destination"/>. Blocks, so keep it for tools and tests.</summary>
    /// <param name="buffer">The source; it needs <see cref="BufferUsage.CopySource"/>.</param>
    /// <param name="offset">Byte offset into the buffer.</param>
    /// <param name="destination">Receives the bytes; its length is the amount read.</param>
    public abstract void ReadBuffer(GpuBuffer buffer, ulong offset, Span<byte> destination);

    /// <summary>Waits for all submitted work, then copies a texture mip level into <paramref name="destination"/> with tightly packed rows. Blocks, so keep it for tools and tests.</summary>
    /// <param name="texture">The source; it needs <see cref="TextureUsage.CopySource"/>.</param>
    /// <param name="mipLevel">The mip level.</param>
    /// <param name="layer">The array layer or cube face.</param>
    /// <param name="destination">Receives <see cref="LevelByteSize(GpuFormat, uint, uint, uint)"/> bytes.</param>
    public abstract void ReadTexture(GpuTexture texture, uint mipLevel, uint layer, Span<byte> destination);

    /// <summary>Waits for all submitted work, then copies a box of a texture into <paramref name="destination"/> with tightly packed rows.</summary>
    /// <param name="texture">The source; it needs <see cref="TextureUsage.CopySource"/> and one sample per texel.</param>
    /// <param name="region">The box.</param>
    /// <param name="destination">Exactly width × height × depth texels.</param>
    /// <exception cref="GpuUnsupportedException">The backend cannot read a region.</exception>
    public virtual void ReadTexture(GpuTexture texture, in TextureRegion region, Span<byte> destination) => throw new GpuUnsupportedException($"the {Backend} backend cannot read a texture region", nameof(GpuCapabilities.TextureRegionCopies), "texture region reads");

    /// <summary>
    /// Like <see cref="ReadBuffer"/>, for backends that cannot block (the browser). Native backends complete before returning.
    /// </summary>
    public virtual ValueTask ReadBufferAsync(GpuBuffer buffer, ulong offset, Memory<byte> destination)
    {
        ReadBuffer(buffer, offset, destination.Span);
        return ValueTask.CompletedTask;
    }

    /// <summary>
    /// Like <see cref="ReadTexture(GpuTexture, uint, uint, Span{byte})"/>, for backends that cannot block (the browser). Native backends complete before returning.
    /// </summary>
    public virtual ValueTask ReadTextureAsync(GpuTexture texture, uint mipLevel, uint layer, Memory<byte> destination)
    {
        ReadTexture(texture, mipLevel, layer, destination.Span);
        return ValueTask.CompletedTask;
    }

    /// <summary>Blocks until the GPU has finished everything submitted.</summary>
    public abstract void WaitIdle();

    /// <summary>
    /// Returns and clears the warnings and errors the validation layer reported since the last call.
    /// Empty when validation is off.
    /// </summary>
    /// <remarks>
    /// A message reaches only the device it concerns, so devices alive at the same time do not see each other's. Call it again after
    /// <see cref="Dispose"/> to read what destroying the device reported. An object that was never disposed is destroyed with the device (so
    /// its memory comes back) and the device lists it there: one "leak" message per object on Vulkan, naming its kind and label, and on Metal one per buffer (Metal tracks no other kind).
    /// Vulkan reports only while validation is on; Metal always reports buffers. A device that was lost (<see cref="IsLost"/>) reports no leaks: its objects are destroyed silently. A tool that wants to know it is leak-free checks that
    /// list is empty.
    /// </remarks>
    public abstract string[] TakeValidationMessages();

    /// <summary>Waits for the GPU and releases the device and everything created from it.</summary>
    public abstract void Dispose();

    /// <summary>Bytes needed for one tightly packed mip level of a texture.</summary>
    public static ulong LevelByteSize(GpuFormat format, uint width, uint height, uint mipLevel) => LevelByteSize(format, width, height, 1, mipLevel);

    /// <summary>Bytes needed for one tightly packed mip level of a volume texture.</summary>
    public static ulong LevelByteSize(GpuFormat format, uint width, uint height, uint depth, uint mipLevel)
    {
        var w = Math.Max(width >> (int)mipLevel, 1u);
        var h = Math.Max(height >> (int)mipLevel, 1u);
        var d = Math.Max(depth >> (int)mipLevel, 1u);
        return (ulong)w * h * d * BytesPerTexel(format);
    }

    /// <summary>Bytes per texel of a format.</summary>
    public static uint BytesPerTexel(GpuFormat format) => format switch
    {
        GpuFormat.R8Unorm => 1,
        GpuFormat.Rg8Unorm or GpuFormat.R16Float or GpuFormat.Depth16Unorm => 2,
        GpuFormat.Rgba8Unorm or GpuFormat.Rgba8UnormSrgb or GpuFormat.Bgra8Unorm or GpuFormat.Bgra8UnormSrgb
            or GpuFormat.R32Float or GpuFormat.R32Uint or GpuFormat.Depth32Float or GpuFormat.Rg16Float
            or GpuFormat.Rg11B10Float or GpuFormat.Rgb10A2Unorm => 4,
        GpuFormat.Rgba16Float or GpuFormat.Rg32Float or GpuFormat.Depth32FloatStencil8 => 8,
        GpuFormat.Rgba32Float or GpuFormat.Rgba32Uint or GpuFormat.Rgba32Sint => 16,
        GpuFormat.Stencil8 or GpuFormat.R8Snorm or GpuFormat.R8Uint or GpuFormat.R8Sint => 1,
        GpuFormat.Rg8Snorm or GpuFormat.Rg8Uint or GpuFormat.Rg8Sint or GpuFormat.R16Uint or GpuFormat.R16Sint
            or GpuFormat.R5G6B5Unorm or GpuFormat.Rgba4Unorm or GpuFormat.Rgb5A1Unorm => 2,
        GpuFormat.Depth24UnormStencil8 or GpuFormat.Rgba8Snorm or GpuFormat.Rgba8Uint or GpuFormat.Rgba8Sint or GpuFormat.Rg16Uint or GpuFormat.Rg16Sint
            or GpuFormat.R32Sint or GpuFormat.Rgb9E5Float or GpuFormat.Rgb10A2Uint => 4,
        GpuFormat.Rgba16Uint or GpuFormat.Rgba16Sint or GpuFormat.Rg32Uint or GpuFormat.Rg32Sint => 8,
        _ => throw new ArgumentOutOfRangeException(nameof(format)),
    };
}

/// <summary>The window's drawing surface is gone, as when an app is sent to the background or the system rebuilds its window. Dispose the swapchain; make a new one once the window has a surface again.</summary>
public sealed class GpuSurfaceLostException : GpuException
{
    /// <summary>Creates the exception.</summary>
    public GpuSurfaceLostException()
        : base("the window surface was lost")
    {
    }
}

/// <summary>An error from the graphics layer.</summary>
public class GpuException : Exception
{
    /// <summary>Creates the exception.</summary>
    public GpuException(string message)
        : base(message)
    {
    }

    /// <summary>Creates the exception with a cause.</summary>
    public GpuException(string message, Exception inner)
        : base(message, inner)
    {
    }
}

/// <summary>The system has no usable graphics API, adapter or required feature, or a request exceeds a device limit.</summary>
public sealed class GpuUnsupportedException : GpuException
{
    /// <summary>Creates the exception.</summary>
    public GpuUnsupportedException(string message)
        : base(message)
    {
    }

    /// <summary>Creates the exception for a missing capability or an exceeded limit.</summary>
    /// <param name="message">What failed.</param>
    /// <param name="capability">The capability or limit, such as <c>Float16</c> or <c>MaxWorkgroupInvocations</c>.</param>
    /// <param name="expected">What was needed, such as <c>shader float16 arithmetic</c> or <c>at most 256</c>.</param>
    /// <param name="actual">What the device offers, or null when it has no such thing.</param>
    public GpuUnsupportedException(string message, string capability, string expected, string? actual = null)
        : base(message)
    {
        Capability = capability;
        Expected = expected;
        Actual = actual;
    }

    /// <summary>The capability or limit that is missing or exceeded; null when the failure is not about one.</summary>
    public string? Capability { get; }

    /// <summary>What was needed.</summary>
    public string? Expected { get; }

    /// <summary>What the device offers; null when it has none.</summary>
    public string? Actual { get; }
}

/// <summary>The device ran out of memory.</summary>
public sealed class GpuOutOfMemoryException : GpuException
{
    /// <summary>Creates the exception.</summary>
    public GpuOutOfMemoryException(string message)
        : base(message)
    {
    }

    /// <summary>Creates the exception for a request of known size.</summary>
    /// <param name="message">What failed.</param>
    /// <param name="requestedBytes">Bytes the failed request asked for.</param>
    public GpuOutOfMemoryException(string message, ulong requestedBytes)
        : base(message)
    {
        RequestedBytes = requestedBytes;
    }

    /// <summary>Bytes the failed request asked for; 0 when the backend does not know.</summary>
    public ulong RequestedBytes { get; }
}

/// <summary>Why a submission failed, see <see cref="GpuCommandFailedException"/>.</summary>
public enum GpuCommandFailure
{
    /// <summary>The platform gave no more specific reason.</summary>
    Unknown = 0,

    /// <summary>The platform's GPU watchdog aborted the submission because it ran too long or starved the display.</summary>
    Watchdog = 1,

    /// <summary>The GPU ran out of memory.</summary>
    OutOfMemory = 2,

    /// <summary>A command used a resource that was invalid, such as a buffer that was destroyed.</summary>
    InvalidResource = 3,
}

/// <summary>
/// The GPU did not complete a submission (it was aborted or failed). Everything the submission wrote is invalid, so the exception is raised
/// by the next call that waits for the GPU or reads results rather than letting wrong data through.
/// </summary>
public sealed class GpuCommandFailedException : GpuException
{
    /// <summary>Creates the exception.</summary>
    /// <param name="message">What failed, including what the submission was running when known.</param>
    /// <param name="reason">Why it failed.</param>
    /// <param name="platformCode">The platform's own error code, or 0 when there is none.</param>
    public GpuCommandFailedException(string message, GpuCommandFailure reason, long platformCode = 0)
        : base(message)
    {
        Reason = reason;
        PlatformCode = platformCode;
    }

    /// <summary>Why the submission failed.</summary>
    public GpuCommandFailure Reason { get; }

    /// <summary>The platform's error code (for Metal, the <c>MTLCommandBufferError</c> value), or 0.</summary>
    public long PlatformCode { get; }
}

/// <summary>
/// The device was lost (driver reset, GPU removed, no progress, or a simulated loss). The device and everything created from it must be
/// disposed; make a new device to continue. See <see cref="GpuDevice.Lost"/>.
/// </summary>
public sealed class GpuDeviceLostException : GpuException
{
    /// <summary>Creates the exception.</summary>
    public GpuDeviceLostException(string message)
        : base(message)
    {
    }

    /// <summary>Creates the exception with the API call that observed the loss.</summary>
    /// <param name="message">What failed.</param>
    /// <param name="operation">The API call that reported the loss, such as <c>vkQueueSubmit2</c>.</param>
    public GpuDeviceLostException(string message, string operation)
        : base(message)
    {
        Operation = operation;
    }

    /// <summary>Creates the exception with the API call that observed the loss and why the device was lost.</summary>
    /// <param name="message">What failed.</param>
    /// <param name="operation">The API call that reported the loss, such as <c>vkQueueSubmit2</c>; null when unknown.</param>
    /// <param name="reason">Why the device was lost.</param>
    public GpuDeviceLostException(string message, string? operation, GpuDeviceLostReason reason)
        : base(message)
    {
        Operation = operation;
        Reason = reason;
    }

    /// <summary>The API call that reported the loss; null when unknown.</summary>
    public string? Operation { get; }

    /// <summary>Why the device was lost. <see cref="GpuDeviceLostReason.Unknown"/> for exceptions made without a reason.</summary>
    public GpuDeviceLostReason Reason { get; }
}
