namespace RecursiveAI.OneGpu;

/// <summary>Describes one vertex attribute: where a shader input comes from inside a vertex.</summary>
/// <param name="Location">Shader input location.</param>
/// <param name="Format">Memory format.</param>
/// <param name="Offset">Byte offset inside the vertex.</param>
public readonly record struct VertexElement(uint Location, VertexFormat Format, uint Offset);

/// <summary>Describes one shader resource binding. Shader tooling emits these; pipeline layouts are built from them.</summary>
/// <param name="Set">Bind group index.</param>
/// <param name="Binding">Binding index inside the group.</param>
/// <param name="Count">Array size (1 for a single resource).</param>
/// <param name="Kind">Resource kind.</param>
/// <param name="Stages">Stages that use the resource.</param>
public readonly record struct ResourceBinding(uint Set, uint Binding, uint Count, ResourceKind Kind, ShaderStage Stages)
{
    /// <summary>
    /// For constant and storage buffers: the buffer range is moved at bind time by an offset given to <c>SetBindGroup</c>, so one bind
    /// group serves many objects. Offsets are given in binding order and are multiples of <see cref="GpuDevice.DynamicOffsetAlignment"/>.
    /// </summary>
    public bool Dynamic { get; init; }
}

/// <summary>Small constant data written straight into the command stream with <c>SetPushConstants</c>.</summary>
/// <param name="Size">Bytes, a multiple of 4 and at most <see cref="GpuDevice.MaxPushConstantBytes"/>.</param>
/// <param name="Stages">Stages that read it. Declare only those that do; the range must match the shaders.</param>
public readonly record struct PushConstantRange(uint Size, ShaderStage Stages);

/// <summary>Describes a buffer to create.</summary>
/// <param name="Size">Size in bytes. Uniform and storage buffers bound with a dynamic offset need their slices aligned to <see cref="GpuDevice.DynamicOffsetAlignment"/>.</param>
/// <param name="Usage">Every use the buffer will have, combined: a vertex buffer you upload to is <c>Vertex | CopyDestination</c>. A use not listed here is a validation error.</param>
public readonly record struct BufferDesc(ulong Size, BufferUsage Usage)
{
    /// <summary>
    /// Every byte reads as zero until it is written. Contents are otherwise undefined. Needs <see cref="GpuCapabilities.ZeroInitialization"/>.
    /// </summary>
    public bool ZeroInitialize { get; init; }

    /// <summary>Optional name shown in debugging tools.</summary>
    public string? Label { get; init; }
}

/// <summary>Describes a texture to create: 2D, 2D array, cube, cube array or 3D.</summary>
/// <param name="Width">Width of mip level 0 in texels; at least 1.</param>
/// <param name="Height">Height of mip level 0 in texels; at least 1.</param>
/// <param name="Format">Pixel format. The <c>Srgb</c> formats decode to linear light when sampled and encode when rendered into; the others store values as they are.</param>
/// <param name="Usage">Every use the texture will have, combined: a sampled image you upload to is <c>Sampled | CopyDestination</c>; an offscreen target you read back is <c>RenderTarget | CopySource</c>.</param>
public readonly record struct TextureDesc(uint Width, uint Height, GpuFormat Format, TextureUsage Usage)
{
    /// <summary>Number of mip levels; 1 by default. <see cref="GpuTexture.FullMipCount(uint, uint)"/> computes the full chain.</summary>
    public uint MipLevels { get; init; } = 1;

    /// <summary>
    /// Number of array layers. More than 1 makes a 2D texture an array that shaders sample as a 2D array. A cube texture has a multiple
    /// of 6 (6 faces per cube).
    /// </summary>
    public uint ArrayLayers { get; init; } = 1;

    /// <summary>Shape of the texture; 2D by default.</summary>
    public TextureDimension Dimension { get; init; }

    /// <summary>Depth in texels of a 3D texture; 1 otherwise.</summary>
    public uint Depth { get; init; } = 1;

    /// <summary>Samples per texel for multisampled render targets (1, 2, 4 or 8).</summary>
    public uint SampleCount { get; init; } = 1;

    /// <summary>
    /// Every level and layer reads as zero until it is written. Contents are otherwise undefined. Needs <see cref="GpuCapabilities.ZeroInitialization"/>.
    /// </summary>
    public bool ZeroInitialize { get; init; }

    /// <summary>Optional name shown in debugging tools.</summary>
    public string? Label { get; init; }
}

/// <summary>Describes a sampler to create.</summary>
public readonly record struct SamplerDesc
{
    /// <summary>Filter when a texel covers more than one pixel (the texture is magnified). <c>Nearest</c> gives hard pixels, <c>Linear</c> smooths them.</summary>
    public FilterMode MagFilter { get; init; }

    /// <summary>Filter when a pixel covers more than one texel (the texture is minified).</summary>
    public FilterMode MinFilter { get; init; }

    /// <summary>How two mip levels are blended; <c>Linear</c> is trilinear filtering, <c>Nearest</c> picks the closer level.</summary>
    public FilterMode MipFilter { get; init; }

    /// <summary>What a read outside 0..1 in U (horizontal) returns.</summary>
    public AddressMode AddressU { get; init; }

    /// <summary>What a read outside 0..1 in V (vertical) returns.</summary>
    public AddressMode AddressV { get; init; }

    /// <summary>Addressing in W (3D and cube textures).</summary>
    public AddressMode AddressW { get; init; }

    /// <summary>
    /// Makes this a comparison sampler for shadow lookups: <c>SampleCmp</c> returns how many of the filtered texels pass
    /// <c>reference &lt;op&gt; texel</c>. Only depth textures can be sampled with it.
    /// </summary>
    public CompareFunction? Compare { get; init; }

    /// <summary>Lowest (largest) mip level the sampler may read; 0 by default.</summary>
    public float MinLod { get; init; }

    /// <summary>Highest (smallest) mip level the sampler may read. The default allows every level the texture has.</summary>
    public float MaxLod { get; init; }

    /// <summary>Creates a sampler description with nearest filtering, clamped edges, no anisotropy and every mip level available.</summary>
    public SamplerDesc()
    {
        MaxLod = 1000f;
        MaxAnisotropy = 1f;
    }

    /// <summary>Maximum anisotropy; 1 disables it.</summary>
    public float MaxAnisotropy { get; init; }

    /// <summary>Linear filtering with clamped edges.</summary>
    public static SamplerDesc Linear => new() { MagFilter = FilterMode.Linear, MinFilter = FilterMode.Linear, MipFilter = FilterMode.Linear, MaxAnisotropy = 1 };

    /// <summary>Nearest filtering with clamped edges.</summary>
    public static SamplerDesc Nearest => new() { MaxAnisotropy = 1 };
}

/// <summary>Blend settings for one of color or alpha.</summary>
/// <param name="Source">Factor for the source value.</param>
/// <param name="Destination">Factor for the destination value.</param>
/// <param name="Operation">How the weighted source and destination combine; <c>Add</c> for ordinary blending.</param>
public readonly record struct BlendComponent(BlendFactor Source, BlendFactor Destination, BlendOperation Operation);

/// <summary>Blending of one color target.</summary>
/// <param name="Color">Color channels.</param>
/// <param name="Alpha">Alpha channel.</param>
public readonly record struct BlendState(BlendComponent Color, BlendComponent Alpha)
{
    /// <summary>Straight-alpha blending: source * alpha + destination * (1 - alpha).</summary>
    public static BlendState AlphaBlend { get; } = new(
        new BlendComponent(BlendFactor.SourceAlpha, BlendFactor.OneMinusSourceAlpha, BlendOperation.Add),
        new BlendComponent(BlendFactor.One, BlendFactor.OneMinusSourceAlpha, BlendOperation.Add));

    /// <summary>Additive blending: source * alpha + destination, for glow and particles.</summary>
    public static BlendState Additive { get; } = new(
        new BlendComponent(BlendFactor.SourceAlpha, BlendFactor.One, BlendOperation.Add),
        new BlendComponent(BlendFactor.One, BlendFactor.One, BlendOperation.Add));

    /// <summary>Premultiplied-alpha blending: source + destination * (1 - alpha).</summary>
    public static BlendState Premultiplied { get; } = new(
        new BlendComponent(BlendFactor.One, BlendFactor.OneMinusSourceAlpha, BlendOperation.Add),
        new BlendComponent(BlendFactor.One, BlendFactor.OneMinusSourceAlpha, BlendOperation.Add));
}

/// <summary>A color target of a graphics pipeline.</summary>
/// <param name="Format">Format of the attachment this pipeline renders to.</param>
public readonly record struct ColorTargetState(GpuFormat Format)
{
    /// <summary>Blending, or null to overwrite.</summary>
    public BlendState? Blend { get; init; }

    /// <summary>Channels written.</summary>
    public ColorWriteMask WriteMask { get; init; } = ColorWriteMask.All;
}

/// <summary>Depth testing of a graphics pipeline.</summary>
/// <param name="Format">Depth attachment format.</param>
public readonly record struct DepthStencilState(GpuFormat Format)
{
    /// <summary>Whether passing fragments write depth.</summary>
    public bool DepthWrite { get; init; } = true;

    /// <summary>Depth comparison.</summary>
    public CompareFunction DepthCompare { get; init; } = CompareFunction.Less;

    /// <summary>Constant depth offset in units of the smallest depth step, added to every fragment (shadow maps use it against acne).</summary>
    public int DepthBias { get; init; }

    /// <summary>Depth offset that grows with the polygon's slope.</summary>
    public float DepthBiasSlopeScale { get; init; }

    /// <summary>Largest absolute offset applied; 0 means no limit. Needs <see cref="GpuCapabilities.DepthBiasClamp"/> when non-zero.</summary>
    public float DepthBiasClamp { get; init; }

    /// <summary>
    /// Stencil testing, or null for none. Needs a format with a stencil channel. To test stencil without depth, set
    /// <see cref="DepthCompare"/> to <c>Always</c> and <see cref="DepthWrite"/> to false; with <see cref="GpuFormat.Stencil8"/> both are ignored.
    /// </summary>
    public StencilState? Stencil { get; init; }
}

/// <summary>Layout of one vertex buffer binding.</summary>
public sealed class VertexBufferLayout
{
    /// <summary>Bytes from one element to the next.</summary>
    public required uint Stride { get; init; }

    /// <summary>Whether the buffer advances per vertex or per instance.</summary>
    public VertexStepMode StepMode { get; init; }

    /// <summary>Attributes read from this buffer.</summary>
    public required ReadOnlyMemory<VertexElement> Attributes { get; init; }
}

/// <summary>Describes a graphics pipeline.</summary>
public sealed class GraphicsPipelineDesc
{
    /// <summary>Resource layout shared with bind groups.</summary>
    public required GpuPipelineLayout Layout { get; init; }

    /// <summary>Vertex stage.</summary>
    public required GpuShader Vertex { get; init; }

    /// <summary>Pixel stage; null for depth-only pipelines.</summary>
    public GpuShader? Pixel { get; init; }

    /// <summary>Vertex buffers, in binding order.</summary>
    public IReadOnlyList<VertexBufferLayout> VertexBuffers { get; init; } = [];

    /// <summary>Primitive assembly.</summary>
    public PrimitiveTopology Topology { get; init; }

    /// <summary>
    /// The largest index value (0xFFFF or 0xFFFFFFFF) ends the current strip or fan and starts a new one. Metal always does this for
    /// strips, whatever this says. Lists are not affected.
    /// </summary>
    public bool PrimitiveRestart { get; init; }

    /// <summary>Face culling.</summary>
    public CullMode Cull { get; init; }

    /// <summary>Front-face winding.</summary>
    public FrontFace Front { get; init; }

    /// <summary>Color targets, matching the pass's color attachments.</summary>
    public IReadOnlyList<ColorTargetState> ColorTargets { get; init; } = [];

    /// <summary>Depth testing, or null for none.</summary>
    public DepthStencilState? DepthStencil { get; init; }

    /// <summary>Samples per pixel; must match the pass's attachments.</summary>
    public uint SampleCount { get; init; } = 1;

    /// <summary>
    /// Clamps fragment depth to the viewport range instead of clipping the primitive, so shadow casters behind the light's near plane
    /// still write depth. Needs <see cref="GpuCapabilities.DepthClamp"/> (a feature WebGPU only offers optionally).
    /// </summary>
    public bool DepthClamp { get; init; }

    /// <summary>Optional name shown in debugging tools.</summary>
    public string? Label { get; init; }
}

/// <summary>Describes a compute pipeline.</summary>
public sealed class ComputePipelineDesc
{
    /// <summary>Resource layout shared with bind groups.</summary>
    public required GpuPipelineLayout Layout { get; init; }

    /// <summary>Compute shader.</summary>
    public required GpuShader Compute { get; init; }

    /// <summary>
    /// Every subgroup (SIMD group, warp) of every workgroup is full: the workgroup size is a multiple of the subgroup size, so no lane is
    /// switched off. Cooperative-matrix kernels need this below SPIR-V 1.6. Needs <see cref="GpuComputeCapabilities.FullSubgroups"/>;
    /// <see cref="GpuDevice.CreateComputePipeline"/> throws <see cref="GpuUnsupportedException"/> naming <c>FullSubgroups</c> without it.
    /// Metal always runs a threadgroup that is a multiple of the SIMD-group width as full SIMD groups, so the request is accepted there
    /// and needs no extra step; the WebGPU backend has no such control and rejects it.
    /// </summary>
    public bool RequireFullSubgroups { get; init; }

    /// <summary>
    /// Runs the pipeline with exactly this subgroup size in lanes, for kernels written for one width; 0 leaves the choice to the driver. The size must
    /// lie in <see cref="GpuComputeCapabilities.SubgroupMinSize"/> to <see cref="GpuComputeCapabilities.SubgroupMaxSize"/>, and a device that
    /// lets pipelines choose among several sizes (<see cref="GpuComputeCapabilities.SubgroupSizeControl"/>) is needed unless the range is one size.
    /// Otherwise <see cref="GpuDevice.CreateComputePipeline"/> throws <see cref="GpuUnsupportedException"/> naming <c>RequiredSubgroupSize</c>.
    /// </summary>
    public uint RequiredSubgroupSize { get; init; }

    /// <summary>Optional name shown in debugging tools.</summary>
    public string? Label { get; init; }
}

/// <summary>Selects part of a texture for a shader to see: some mip levels, some layers, and how they are presented.</summary>
public readonly record struct TextureViewDesc
{
    /// <summary>First mip level visible.</summary>
    public uint BaseMip { get; init; }

    /// <summary>Number of mip levels visible; 0 means all from <see cref="BaseMip"/>.</summary>
    public uint MipCount { get; init; }

    /// <summary>First array layer visible.</summary>
    public uint BaseLayer { get; init; }

    /// <summary>Number of layers visible; 0 means all from <see cref="BaseLayer"/>.</summary>
    public uint LayerCount { get; init; }

    /// <summary>How the shader sees it.</summary>
    public TextureViewKind Kind { get; init; }

    /// <summary>Rearranges the channels the shader reads. Anything but the identity needs <see cref="GpuCapabilities.TextureSwizzle"/>.</summary>
    public TextureSwizzle Swizzle { get; init; }

    /// <summary>One mip level of a texture.</summary>
    public static TextureViewDesc Mip(uint mip) => new() { BaseMip = mip, MipCount = 1 };

    /// <summary>One layer of an array or cube texture, seen as a 2D image.</summary>
    public static TextureViewDesc Layer(uint layer) => new() { BaseLayer = layer, LayerCount = 1, Kind = TextureViewKind.D2 };
}

/// <summary>One resource bound at a binding index of a bind group.</summary>
public readonly record struct BindGroupEntry
{
    /// <summary>Binding index inside the group.</summary>
    public uint Binding { get; init; }

    /// <summary>Bound buffer, for buffer kinds.</summary>
    public GpuBuffer? Buffer { get; init; }

    /// <summary>Byte offset into <see cref="Buffer"/>.</summary>
    public ulong Offset { get; init; }

    /// <summary>Bytes visible to the shader; 0 means the rest of the buffer.</summary>
    public ulong Size { get; init; }

    /// <summary>Bound texture, for texture kinds.</summary>
    public GpuTexture? Texture { get; init; }

    /// <summary>Bound sampler, for sampler kinds.</summary>
    public GpuSampler? Sampler { get; init; }

    /// <summary>Part of <see cref="Texture"/> (or of each of <see cref="Textures"/>) the shader sees; null means the whole texture.</summary>
    public TextureViewDesc? View { get; init; }

    /// <summary>Textures of a resource array (a binding whose count is more than 1); one per element.</summary>
    public IReadOnlyList<GpuTexture>? Textures { get; init; }

    /// <summary>Samplers of a resource array; one per element.</summary>
    public IReadOnlyList<GpuSampler>? Samplers { get; init; }

    /// <summary>Buffers of a resource array; one per element, each visible from offset 0 for <see cref="Size"/> bytes.</summary>
    public IReadOnlyList<GpuBuffer>? Buffers { get; init; }

    /// <summary>Binds a whole buffer.</summary>
    public static BindGroupEntry ForBuffer(uint binding, GpuBuffer buffer) => new() { Binding = binding, Buffer = buffer };

    /// <summary>Binds a range of a buffer.</summary>
    public static BindGroupEntry ForBuffer(uint binding, GpuBuffer buffer, ulong offset, ulong size) =>
        new() { Binding = binding, Buffer = buffer, Offset = offset, Size = size };

    /// <summary>Binds a texture.</summary>
    public static BindGroupEntry ForTexture(uint binding, GpuTexture texture) => new() { Binding = binding, Texture = texture };

    /// <summary>Binds part of a texture: chosen mip levels or layers, or a different presentation.</summary>
    public static BindGroupEntry ForTexture(uint binding, GpuTexture texture, in TextureViewDesc view) => new() { Binding = binding, Texture = texture, View = view };

    /// <summary>Binds an array of textures; the count must equal the binding's declared count.</summary>
    public static BindGroupEntry ForTextures(uint binding, IReadOnlyList<GpuTexture> textures) => new() { Binding = binding, Textures = textures };

    /// <summary>Binds an array of samplers; the count must equal the binding's declared count.</summary>
    public static BindGroupEntry ForSamplers(uint binding, IReadOnlyList<GpuSampler> samplers) => new() { Binding = binding, Samplers = samplers };

    /// <summary>Binds an array of buffers, each seen from offset 0 for <paramref name="size"/> bytes (0 means all).</summary>
    public static BindGroupEntry ForBuffers(uint binding, IReadOnlyList<GpuBuffer> buffers, ulong size = 0) => new() { Binding = binding, Buffers = buffers, Size = size };

    /// <summary>Binds a sampler.</summary>
    public static BindGroupEntry ForSampler(uint binding, GpuSampler sampler) => new() { Binding = binding, Sampler = sampler };
}

/// <summary>A color attachment of a render pass.</summary>
public readonly record struct ColorAttachment
{
    /// <summary>Texture rendered into; must have <see cref="TextureUsage.RenderTarget"/>.</summary>
    public required GpuTexture Target { get; init; }

    /// <summary>Mip level rendered into.</summary>
    public uint MipLevel { get; init; }

    /// <summary>Array layer rendered into.</summary>
    public uint Layer { get; init; }

    /// <summary>Single-sample texture that receives the resolved image when <see cref="Target"/> is multisampled.</summary>
    public GpuTexture? Resolve { get; init; }

    /// <summary>What happens at the start of the pass.</summary>
    public LoadOp Load { get; init; }

    /// <summary>What happens at the end of the pass.</summary>
    public StoreOp Store { get; init; }

    /// <summary>Clear red.</summary>
    public float ClearR { get; init; }

    /// <summary>Clear green.</summary>
    public float ClearG { get; init; }

    /// <summary>Clear blue.</summary>
    public float ClearB { get; init; }

    /// <summary>Clear alpha.</summary>
    public float ClearA { get; init; }

    /// <summary>The clear value of an integer target; when null, the float values above are converted to integers.</summary>
    public GpuClearInteger? IntegerClear { get; init; }

    /// <summary>A color attachment that clears to the given color and keeps the result.</summary>
    public static ColorAttachment Clear(GpuTexture target, float r, float g, float b, float a) =>
        new() { Target = target, Load = LoadOp.Clear, Store = StoreOp.Store, ClearR = r, ClearG = g, ClearB = b, ClearA = a };
}

/// <summary>The depth attachment of a render pass.</summary>
public readonly record struct DepthAttachment
{
    /// <summary>Depth texture; must have <see cref="TextureUsage.RenderTarget"/>.</summary>
    public required GpuTexture Target { get; init; }

    /// <summary>Mip level rendered into.</summary>
    public uint MipLevel { get; init; }

    /// <summary>Array layer rendered into (a cascade of a shadow map array, say).</summary>
    public uint Layer { get; init; }

    /// <summary>What happens at the start of the pass.</summary>
    public LoadOp Load { get; init; }

    /// <summary>What happens at the end of the pass.</summary>
    public StoreOp Store { get; init; }

    /// <summary>Depth value to clear to.</summary>
    public float ClearDepth { get; init; }

    /// <summary>What happens to the stencil values at the start of the pass; null does what <see cref="Load"/> does.</summary>
    public LoadOp? StencilLoad { get; init; }

    /// <summary>What happens to the stencil values at the end of the pass; null does what <see cref="Store"/> does.</summary>
    public StoreOp? StencilStore { get; init; }

    /// <summary>Stencil value to clear to.</summary>
    public byte ClearStencil { get; init; }
}

/// <summary>Where a swapchain draws: the native handles of a window the platform layer created.</summary>
public readonly record struct SurfaceSource
{
    /// <summary>Window system.</summary>
    public SurfaceKind Kind { get; init; }

    /// <summary>First handle: Display*, wl_display*, or HINSTANCE.</summary>
    public nint Display { get; init; }

    /// <summary>Second handle: the X11 Window id, wl_surface*, or HWND.</summary>
    public nint Window { get; init; }

    /// <summary>The id of the canvas element for <see cref="SurfaceKind.Canvas"/>.</summary>
    public string? CanvasId { get; init; }

    /// <summary>A canvas element of a web page.</summary>
    public static SurfaceSource Canvas(string canvasId) => new() { Kind = SurfaceKind.Canvas, CanvasId = canvasId };

    /// <summary>An X11 window.</summary>
    public static SurfaceSource X11(nint display, nint window) => new() { Kind = SurfaceKind.X11, Display = display, Window = window };

    /// <summary>A Wayland surface.</summary>
    public static SurfaceSource Wayland(nint display, nint surface) => new() { Kind = SurfaceKind.Wayland, Display = display, Window = surface };

    /// <summary>An Android window (an <c>ANativeWindow*</c>). The window must outlive the swapchain: dispose the swapchain when the platform reports the surface lost.</summary>
    public static SurfaceSource Android(nint nativeWindow) => new() { Kind = SurfaceKind.Android, Window = nativeWindow };

    /// <summary>A Win32 window.</summary>
    public static SurfaceSource Win32(nint hinstance, nint hwnd) => new() { Kind = SurfaceKind.Win32, Display = hinstance, Window = hwnd };

    /// <summary>A Metal layer (<c>CAMetalLayer*</c>) the window system created for a view.</summary>
    public static SurfaceSource MetalLayer(nint layer) => new() { Kind = SurfaceKind.Metal, Window = layer };
}

/// <summary>Describes a swapchain to create.</summary>
/// <param name="Width">Initial width in pixels; used when the window system does not report one.</param>
/// <param name="Height">Initial height in pixels.</param>
public readonly record struct SwapchainDesc(uint Width, uint Height)
{
    /// <summary>Whether images are sRGB-encoded (BGRA8 sRGB) or linear (BGRA8). The actual format is in <see cref="GpuSwapchain.Format"/>.</summary>
    public bool Srgb { get; init; }

    /// <summary>Presentation pacing.</summary>
    public PresentMode PresentMode { get; init; }

    /// <summary>
    /// How many backbuffers to ask for: 0 (the default) keeps the backend's own choice (3 on Metal; on Vulkan 3, or one more than the surface's minimum when that is higher), 2 or 3 asks for that many.
    /// Two is enough for an app that draws only when something changes and uses less memory (each image is width x height x 4 bytes).
    /// The request is honoured within what the surface allows (Vulkan clamps it to the surface's minimum and maximum image counts; a browser
    /// canvas always has 2); <see cref="GpuSwapchain.ImageCount"/> reports what was made. Any other value makes
    /// <see cref="GpuDevice.CreateSwapchain"/> throw <see cref="ArgumentOutOfRangeException"/>.
    /// </summary>
    public int ImageCount { get; init; }

    /// <summary>Extra usage flags for the backbuffers besides <see cref="TextureUsage.RenderTarget"/> and <see cref="TextureUsage.CopySource"/>.</summary>
    public TextureUsage ExtraUsage { get; init; }

    /// <summary>
    /// Asks for backbuffers that keep what was drawn into them, so <see cref="GpuSwapchain.BufferAge"/> can say how stale each one is and a
    /// host can redraw only what changed. On Vulkan this turns off the surface's "clipped" optimisation: pixels hidden behind other windows
    /// are then kept too, which costs some drivers a little. Off by default. Backends that cannot keep contents ignore it and report an age of 0.
    /// </summary>
    public bool PreserveContents { get; init; }
}

/// <summary>A rectangle of pixels in a texture or backbuffer, with the origin at the top left.</summary>
/// <param name="X">Left edge in pixels.</param>
/// <param name="Y">Top edge in pixels.</param>
/// <param name="Width">Width in pixels.</param>
/// <param name="Height">Height in pixels.</param>
public readonly record struct GpuRect(uint X, uint Y, uint Width, uint Height);

/// <summary>Information about a graphics adapter.</summary>
/// <param name="Name">Driver-reported device name.</param>
/// <param name="Kind">Adapter kind.</param>
/// <param name="VendorId">PCI vendor id.</param>
/// <param name="DeviceId">PCI device id.</param>
/// <param name="ApiVersion">Highest graphics API version supported, as "major.minor.patch".</param>
public sealed record GpuAdapterInfo(string Name, AdapterKind Kind, uint VendorId, uint DeviceId, string ApiVersion);

/// <summary>Options for creating a device.</summary>
public sealed class GpuDeviceOptions
{
    /// <summary>Turns on the graphics API's validation layer when available. The environment variable ONEGPU_VALIDATION=1 also turns it on.</summary>
    public bool Validation { get; init; }

    /// <summary>When set with <see cref="Validation"/>, creation fails if the validation layer is missing instead of running without it.</summary>
    public bool RequireValidation { get; init; }

    /// <summary>Picks the adapter whose name contains this text (case-insensitive) or whose kind is named by it ("software", "discrete", "integrated"). The environment variable ONEGPU_ADAPTER overrides it.</summary>
    public string? Adapter { get; init; }

    /// <summary>
    /// Asks the driver to keep every shader access to buffers and images inside their bounds, so an index from an untrusted shader cannot
    /// reach other memory. Costs some speed. <see cref="GpuCapabilities.RobustBufferAccess"/> says whether the device does it.
    /// </summary>
    public bool RobustAccess { get; init; }

    /// <summary>Application name reported to the driver.</summary>
    public string ApplicationName { get; init; } = "onegpu";

    /// <summary>
    /// How long a wait for the GPU may see no submission finish before the device counts as lost
    /// (<see cref="GpuDeviceLostReason.NoProgress"/>). The time runs from the start of the wait and restarts whenever a submission completes,
    /// so a long queue of short submissions never trips it. Null uses the environment variable ONEGPU_DEVICE_LOST_TIMEOUT (seconds; <c>0</c>
    /// or <c>inf</c> for no limit), else 10 seconds on a hardware adapter and no limit on a software one (lavapipe, SwiftShader: there is no driver reset to wait for, so silence means slow work). <see cref="System.Threading.Timeout.InfiniteTimeSpan"/> waits without a limit, so a hung GPU
    /// that the driver never reports hangs the caller. Other values must be positive. Applies to the Vulkan backend; Metal and the browser
    /// report losses the platform raises and have no progress timer.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">(on set) The value is zero or negative and not <see cref="System.Threading.Timeout.InfiniteTimeSpan"/>.</exception>
    public TimeSpan? LostTimeout
    {
        get;
        init
        {
            if (value is { } v && v != System.Threading.Timeout.InfiniteTimeSpan && v <= TimeSpan.Zero)
            {
                throw new ArgumentOutOfRangeException(nameof(value), "LostTimeout must be positive or Timeout.InfiniteTimeSpan");
            }

            field = value;
        }
    }
}

/// <summary>Where a group of passes writes its GPU start and end times: pass <c>k</c> of the group uses queries <c>First + 2k</c> and <c>First + 2k + 1</c>.</summary>
/// <param name="Set">The query set.</param>
/// <param name="First">Index of the first query used.</param>
/// <param name="MaxPasses">Number of passes that get timed; later ones are not.</param>
public readonly record struct PassTiming(GpuTimestampSet Set, uint First, uint MaxPasses);

/// <summary>Arguments of one indirect non-indexed draw, as stored in a buffer. Same layout on every backend.</summary>
/// <param name="VertexCount">Vertices per instance.</param>
/// <param name="InstanceCount">Instances.</param>
/// <param name="FirstVertex">First vertex.</param>
/// <param name="FirstInstance">First instance; must be 0 unless <see cref="GpuCapabilities.IndirectFirstInstance"/>.</param>
[System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
public readonly record struct DrawIndirectArgs(uint VertexCount, uint InstanceCount, uint FirstVertex, uint FirstInstance)
{
    /// <summary>Size in bytes.</summary>
    public const int Size = 16;
}

/// <summary>Arguments of one indirect indexed draw, as stored in a buffer. Same layout on every backend.</summary>
/// <param name="IndexCount">Indices per instance.</param>
/// <param name="InstanceCount">Instances.</param>
/// <param name="FirstIndex">First index.</param>
/// <param name="BaseVertex">Value added to every index.</param>
/// <param name="FirstInstance">First instance; must be 0 unless <see cref="GpuCapabilities.IndirectFirstInstance"/>.</param>
[System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
public readonly record struct DrawIndexedIndirectArgs(uint IndexCount, uint InstanceCount, uint FirstIndex, int BaseVertex, uint FirstInstance)
{
    /// <summary>Size in bytes.</summary>
    public const int Size = 20;
}

/// <summary>Arguments of one indirect dispatch, as stored in a buffer.</summary>
/// <param name="X">Workgroups in X.</param>
/// <param name="Y">Workgroups in Y.</param>
/// <param name="Z">Workgroups in Z.</param>
[System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
public readonly record struct DispatchIndirectArgs(uint X, uint Y, uint Z)
{
    /// <summary>Size in bytes.</summary>
    public const int Size = 12;
}

/// <summary>Optional features and limits of a device. Code that needs more than the portable baseline checks these.</summary>
/// <param name="Timestamps">GPU timestamp queries work (<see cref="GpuDevice.CreateTimestampSet"/>).</param>
/// <param name="MultiDrawIndirect">An indirect draw with a count above 1 is one GPU command; otherwise the backend issues them one by one with the same result.</param>
/// <param name="IndirectFirstInstance">Indirect draws may use a non-zero first instance.</param>
/// <param name="DepthClamp">Pipelines may set <see cref="GraphicsPipelineDesc.DepthClamp"/>.</param>
/// <param name="DepthBiasClamp">Pipelines may set <see cref="DepthStencilState.DepthBiasClamp"/>.</param>
/// <param name="NonUniformArrayIndexing">Shaders may index resource arrays with values that differ between invocations.</param>
/// <param name="MaxSampleCount">Largest MSAA sample count for color and depth targets (1, 2, 4 or 8).</param>
/// <param name="MaxTextureSize">Largest 2D texture width or height.</param>
/// <param name="MaxTextureSize3D">Largest 3D texture size in any dimension.</param>
/// <param name="MaxArrayLayers">Most layers in a texture.</param>
/// <param name="MaxResourceArrayCount">Most elements in a resource array binding.</param>
public readonly record struct GpuCapabilities(
    bool Timestamps,
    bool MultiDrawIndirect,
    bool IndirectFirstInstance,
    bool DepthClamp,
    bool DepthBiasClamp,
    bool NonUniformArrayIndexing,
    uint MaxSampleCount,
    uint MaxTextureSize,
    uint MaxTextureSize3D,
    uint MaxArrayLayers,
    uint MaxResourceArrayCount)
{
    /// <summary>Whether <c>SetPushConstants</c> works. False on a backend whose shader compiler cannot yet produce push-constant blocks.</summary>
    public bool PushConstants { get; init; } = true;

    /// <summary>The device was created with <see cref="GpuDeviceOptions.RobustAccess"/> and bounds every shader access to buffers.</summary>
    public bool RobustBufferAccess { get; init; }

    /// <summary>Stencil formats, stencil testing and <see cref="GpuRenderPass.SetStencilReference"/> work.</summary>
    public bool Stencil { get; init; }

    /// <summary><see cref="BlendFactor.ConstantAlpha"/> and <see cref="BlendFactor.OneMinusConstantAlpha"/> work.</summary>
    public bool BlendConstantAlpha { get; init; }

    /// <summary>Texture views may rearrange channels (<see cref="TextureViewDesc.Swizzle"/>).</summary>
    public bool TextureSwizzle { get; init; }

    /// <summary><see cref="PrimitiveTopology.TriangleFan"/> works.</summary>
    public bool TriangleFans { get; init; }

    /// <summary><see cref="BufferDesc.ZeroInitialize"/> and <see cref="TextureDesc.ZeroInitialize"/> work.</summary>
    public bool ZeroInitialization { get; init; }

    /// <summary>
    /// Region copies between textures and buffers, blits, resolves and region reads work (<see cref="GpuCommandEncoder.BlitTexture"/> and
    /// the calls beside it).
    /// </summary>
    public bool TextureRegionCopies { get; init; }

    /// <summary>Occlusion queries work (<see cref="GpuDevice.CreateOcclusionQuerySet"/>).</summary>
    public bool OcclusionQueries { get; init; }

    /// <summary>Compute features and limits: subgroups, 16-bit and 8-bit types, matrix hardware, workgroup and buffer limits.</summary>
    public GpuComputeCapabilities Compute { get; init; } = GpuComputeCapabilities.None;
}

/// <summary>Where a texture region is: a mip level, a layer, a box inside it.</summary>
/// <param name="MipLevel">Mip level.</param>
/// <param name="Layer">Array layer (cube face index for cube textures); 0 for 3D textures.</param>
/// <param name="X">Left edge in texels.</param>
/// <param name="Y">Top edge in texels.</param>
/// <param name="Z">Front slice of a 3D texture; 0 otherwise.</param>
/// <param name="Width">Width in texels.</param>
/// <param name="Height">Height in texels.</param>
/// <param name="Depth">Slices of a 3D texture; 1 otherwise.</param>
public readonly record struct TextureRegion(uint MipLevel, uint Layer, uint X, uint Y, uint Z, uint Width, uint Height, uint Depth = 1)
{
    /// <summary>A 2D rectangle of one layer.</summary>
    public static TextureRegion Rect(uint mip, uint layer, uint x, uint y, uint width, uint height) => new(mip, layer, x, y, 0, width, height);
}
