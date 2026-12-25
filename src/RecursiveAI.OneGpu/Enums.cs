namespace RecursiveAI.OneGpu;

/// <summary>Pixel formats of textures and render targets. Chosen to exist on Vulkan, Metal and WebGPU alike.</summary>
public enum GpuFormat
{
    /// <summary>No format.</summary>
    Undefined = 0,
    /// <summary>8-bit single channel, normalized.</summary>
    R8Unorm,
    /// <summary>8-bit two channels, normalized.</summary>
    Rg8Unorm,
    /// <summary>8-bit RGBA, normalized, linear.</summary>
    Rgba8Unorm,
    /// <summary>8-bit RGBA with sRGB encoding on color channels.</summary>
    Rgba8UnormSrgb,
    /// <summary>8-bit BGRA, normalized, linear.</summary>
    Bgra8Unorm,
    /// <summary>8-bit BGRA with sRGB encoding on color channels.</summary>
    Bgra8UnormSrgb,
    /// <summary>16-bit float single channel.</summary>
    R16Float,
    /// <summary>16-bit float RGBA.</summary>
    Rgba16Float,
    /// <summary>32-bit float single channel.</summary>
    R32Float,
    /// <summary>32-bit float two channels.</summary>
    Rg32Float,
    /// <summary>32-bit float RGBA.</summary>
    Rgba32Float,
    /// <summary>32-bit unsigned integer single channel.</summary>
    R32Uint,
    /// <summary>32-bit float depth.</summary>
    Depth32Float,
    /// <summary>
    /// 32-bit float depth with 8-bit stencil. <see cref="GpuDevice.WriteTexture(GpuTexture, uint, uint, ReadOnlySpan{byte})"/> and <see cref="GpuDevice.ReadTexture(GpuTexture, uint, uint, Span{byte})"/> move 8 bytes
    /// per texel: the depth as a little-endian float in bytes 0-3, the stencil in byte 4, and bytes 5-7 zero on read and ignored on write. The platforms copy the two
    /// aspects separately, so the library does too and interleaves them. Buffer copies of this format (<c>CopyBufferToTexture</c>, <c>CopyTextureToBuffer</c>) throw
    /// <see cref="GpuUnsupportedException"/>. In a browser <c>WriteTexture</c> throws it too, because WebGPU has no copy into the depth aspect of this format
    /// (WebGPU 13.5); reading works.
    /// </summary>
    Depth32FloatStencil8,
    /// <summary>16-bit float, two channels.</summary>
    Rg16Float,
    /// <summary>Packed 11/11/10-bit unsigned float RGB: a compact HDR color format. Not usable as a storage texture: <see cref="GpuDevice.CreateTexture"/> refuses <see cref="TextureUsage.Storage"/> with it on every backend (WebGPU has no such storage format).</summary>
    Rg11B10Float,
    /// <summary>Packed 10/10/10-bit RGB with 2-bit alpha, normalized.</summary>
    Rgb10A2Unorm,
    /// <summary>16-bit normalized depth.</summary>
    Depth16Unorm,
    /// <summary>
    /// 24-bit normalized depth with 8-bit stencil; not every device has it (<see cref="GpuDevice.GetFormatCapabilities"/>), and
    /// <see cref="Depth32FloatStencil8"/> is the replacement. Texture writes and reads move 4 bytes per texel: the depth in bytes 0-2
    /// (little endian), the stencil in byte 3.
    /// </summary>
    Depth24UnormStencil8,
    /// <summary>8-bit stencil without depth; not every device has it, and <see cref="Depth32FloatStencil8"/> is the replacement.</summary>
    Stencil8,
    /// <summary>8-bit single channel, signed normalized.</summary>
    R8Snorm,
    /// <summary>8-bit single channel, unsigned integer.</summary>
    R8Uint,
    /// <summary>8-bit single channel, signed integer.</summary>
    R8Sint,
    /// <summary>8-bit two channels, signed normalized.</summary>
    Rg8Snorm,
    /// <summary>8-bit two channels, unsigned integer.</summary>
    Rg8Uint,
    /// <summary>8-bit two channels, signed integer.</summary>
    Rg8Sint,
    /// <summary>8-bit RGBA, signed normalized.</summary>
    Rgba8Snorm,
    /// <summary>8-bit RGBA, unsigned integer.</summary>
    Rgba8Uint,
    /// <summary>8-bit RGBA, signed integer.</summary>
    Rgba8Sint,
    /// <summary>16-bit single channel, unsigned integer.</summary>
    R16Uint,
    /// <summary>16-bit single channel, signed integer.</summary>
    R16Sint,
    /// <summary>16-bit two channels, unsigned integer.</summary>
    Rg16Uint,
    /// <summary>16-bit two channels, signed integer.</summary>
    Rg16Sint,
    /// <summary>16-bit RGBA, unsigned integer.</summary>
    Rgba16Uint,
    /// <summary>16-bit RGBA, signed integer.</summary>
    Rgba16Sint,
    /// <summary>32-bit single channel, signed integer.</summary>
    R32Sint,
    /// <summary>32-bit two channels, unsigned integer.</summary>
    Rg32Uint,
    /// <summary>32-bit two channels, signed integer.</summary>
    Rg32Sint,
    /// <summary>32-bit RGBA, unsigned integer.</summary>
    Rgba32Uint,
    /// <summary>32-bit RGBA, signed integer.</summary>
    Rgba32Sint,
    /// <summary>Packed 16-bit RGB: 5, 6 and 5 bits, red in the highest bits.</summary>
    R5G6B5Unorm,
    /// <summary>Packed 16-bit RGBA with 4 bits each, red in the highest bits.</summary>
    Rgba4Unorm,
    /// <summary>Packed 16-bit RGBA: 5, 5, 5 and 1 bits, red in the highest bits.</summary>
    Rgb5A1Unorm,
    /// <summary>Packed RGB with 9-bit mantissas and a shared 5-bit exponent, red in the lowest bits.</summary>
    Rgb9E5Float,
    /// <summary>Packed 10/10/10-bit RGB with 2-bit alpha, unsigned integer, red in the lowest bits.</summary>
    Rgb10A2Uint,
}

/// <summary>The shape of a texture as shaders see it.</summary>
public enum TextureDimension
{
    /// <summary>A 2D image, or a 2D array when it has more than one layer.</summary>
    D2,
    /// <summary>A cube map (6 layers) or cube array (a multiple of 6 layers). Layer order is +X, -X, +Y, -Y, +Z, -Z.</summary>
    Cube,
    /// <summary>A volume texture.</summary>
    D3,
}

/// <summary>How a view of a texture presents it to a shader.</summary>
public enum TextureViewKind
{
    /// <summary>Derived from the texture: 2D, 2D array, cube, cube array or 3D; a view of exactly one layer of a 2D or cube texture is 2D.</summary>
    Auto,
    /// <summary>One 2D image.</summary>
    D2,
    /// <summary>A 2D array.</summary>
    D2Array,
    /// <summary>One cube map (6 layers).</summary>
    Cube,
    /// <summary>A cube array.</summary>
    CubeArray,
    /// <summary>A volume.</summary>
    D3,
}

/// <summary>How a texture may be used. Combine flags; a texture can only be used in the ways it was created for.</summary>
[Flags]
public enum TextureUsage
{
    /// <summary>No usage. Not a valid usage for a texture: <see cref="GpuDevice.CreateTexture"/> refuses it.</summary>
    None = 0,
    /// <summary>Read by shaders through a sampler (<c>Texture2D.Sample</c>).</summary>
    Sampled = 1,
    /// <summary>Written by shaders as a storage image.</summary>
    Storage = 2,
    /// <summary>Drawn into as a color or depth attachment of a render pass.</summary>
    RenderTarget = 4,
    /// <summary>Source of copies and of <see cref="GpuDevice.ReadTexture(GpuTexture, uint, uint, Span{byte})"/>.</summary>
    CopySource = 8,
    /// <summary>Destination of copies and of <c>WriteTexture</c> uploads.</summary>
    CopyDestination = 16,
}

/// <summary>How a buffer may be used.</summary>
[Flags]
public enum BufferUsage
{
    /// <summary>No usage.</summary>
    None = 0,
    /// <summary>Vertex data.</summary>
    Vertex = 1,
    /// <summary>Index data.</summary>
    Index = 2,
    /// <summary>Uniform (constant) buffer.</summary>
    Uniform = 4,
    /// <summary>Storage buffer, readable and writable by shaders.</summary>
    Storage = 8,
    /// <summary>Source of copies and of <see cref="GpuDevice.ReadBuffer"/>.</summary>
    CopySource = 16,
    /// <summary>Destination of copies and of <see cref="GpuDevice.WriteBuffer"/> uploads.</summary>
    CopyDestination = 32,
    /// <summary>Holds indirect draw or dispatch arguments.</summary>
    Indirect = 64,
}

/// <summary>Shader stage of a module or a resource's visibility.</summary>
[Flags]
public enum ShaderStage
{
    /// <summary>No stage.</summary>
    None = 0,
    /// <summary>Vertex stage.</summary>
    Vertex = 1,
    /// <summary>Pixel (fragment) stage.</summary>
    Pixel = 2,
    /// <summary>Compute stage.</summary>
    Compute = 4,
    /// <summary>Every stage.</summary>
    All = Vertex | Pixel | Compute,
}

/// <summary>Kind of a shader resource binding.</summary>
public enum ResourceKind
{
    /// <summary>Constant (uniform) buffer.</summary>
    ConstantBuffer,
    /// <summary>Read-write storage buffer.</summary>
    StorageBuffer,
    /// <summary>Storage buffer the shader only reads.</summary>
    ReadOnlyStorageBuffer,
    /// <summary>Sampled texture (separate from its sampler).</summary>
    SampledTexture,
    /// <summary>Sampler state.</summary>
    Sampler,
    /// <summary>Read-write storage texture.</summary>
    StorageTexture,
}

/// <summary>Format of one vertex attribute in memory.</summary>
public enum VertexFormat
{
    /// <summary>One 32-bit float.</summary>
    Float1,
    /// <summary>Two 32-bit floats.</summary>
    Float2,
    /// <summary>Three 32-bit floats.</summary>
    Float3,
    /// <summary>Four 32-bit floats.</summary>
    Float4,
    /// <summary>Two 16-bit floats.</summary>
    Half2,
    /// <summary>Four 16-bit floats.</summary>
    Half4,
    /// <summary>One 32-bit unsigned integer.</summary>
    UInt1,
    /// <summary>Two 32-bit unsigned integers.</summary>
    UInt2,
    /// <summary>Four 32-bit unsigned integers.</summary>
    UInt4,
    /// <summary>One 32-bit signed integer.</summary>
    SInt1,
    /// <summary>Two 32-bit signed integers.</summary>
    SInt2,
    /// <summary>Four 8-bit unsigned values, normalized to 0..1.</summary>
    UNorm8x4,
    /// <summary>Four 8-bit unsigned integers.</summary>
    UInt8x4,
    /// <summary>Two 16-bit unsigned values, normalized to 0..1.</summary>
    UNorm16x2,
    /// <summary>Four 16-bit unsigned values, normalized to 0..1.</summary>
    UNorm16x4,
    // The formats from here on need GpuDevice.SupportsVertexFormat to be asked first.
    /// <summary>One 8-bit unsigned value, normalized to 0..1.</summary>
    UNorm8x1,
    /// <summary>Two 8-bit unsigned values, normalized to 0..1.</summary>
    UNorm8x2,
    /// <summary>Three 8-bit unsigned values, normalized to 0..1.</summary>
    UNorm8x3,
    /// <summary>One 8-bit signed value, normalized to -1..1.</summary>
    SNorm8x1,
    /// <summary>Two 8-bit signed values, normalized to -1..1.</summary>
    SNorm8x2,
    /// <summary>Three 8-bit signed values, normalized to -1..1.</summary>
    SNorm8x3,
    /// <summary>Four 8-bit signed values, normalized to -1..1.</summary>
    SNorm8x4,
    /// <summary>One 8-bit unsigned integer.</summary>
    UInt8x1,
    /// <summary>Two 8-bit unsigned integers.</summary>
    UInt8x2,
    /// <summary>Three 8-bit unsigned integers.</summary>
    UInt8x3,
    /// <summary>One 8-bit signed integer.</summary>
    SInt8x1,
    /// <summary>Two 8-bit signed integers.</summary>
    SInt8x2,
    /// <summary>Three 8-bit signed integers.</summary>
    SInt8x3,
    /// <summary>Four 8-bit signed integers.</summary>
    SInt8x4,
    /// <summary>One 8-bit unsigned integer read by a float input.</summary>
    UScaled8x1,
    /// <summary>Two 8-bit unsigned integers read by a float input.</summary>
    UScaled8x2,
    /// <summary>Three 8-bit unsigned integers read by a float input.</summary>
    UScaled8x3,
    /// <summary>Four 8-bit unsigned integers read by a float input.</summary>
    UScaled8x4,
    /// <summary>One 8-bit signed integer read by a float input.</summary>
    SScaled8x1,
    /// <summary>Two 8-bit signed integers read by a float input.</summary>
    SScaled8x2,
    /// <summary>Three 8-bit signed integers read by a float input.</summary>
    SScaled8x3,
    /// <summary>Four 8-bit signed integers read by a float input.</summary>
    SScaled8x4,
    /// <summary>One 16-bit unsigned value, normalized to 0..1.</summary>
    UNorm16x1,
    /// <summary>Three 16-bit unsigned values, normalized to 0..1.</summary>
    UNorm16x3,
    /// <summary>One 16-bit signed value, normalized to -1..1.</summary>
    SNorm16x1,
    /// <summary>Two 16-bit signed values, normalized to -1..1.</summary>
    SNorm16x2,
    /// <summary>Three 16-bit signed values, normalized to -1..1.</summary>
    SNorm16x3,
    /// <summary>Four 16-bit signed values, normalized to -1..1.</summary>
    SNorm16x4,
    /// <summary>One 16-bit unsigned integer.</summary>
    UInt16x1,
    /// <summary>Two 16-bit unsigned integers.</summary>
    UInt16x2,
    /// <summary>Three 16-bit unsigned integers.</summary>
    UInt16x3,
    /// <summary>Four 16-bit unsigned integers.</summary>
    UInt16x4,
    /// <summary>One 16-bit signed integer.</summary>
    SInt16x1,
    /// <summary>Two 16-bit signed integers.</summary>
    SInt16x2,
    /// <summary>Three 16-bit signed integers.</summary>
    SInt16x3,
    /// <summary>Four 16-bit signed integers.</summary>
    SInt16x4,
    /// <summary>One 16-bit unsigned integer read by a float input.</summary>
    UScaled16x1,
    /// <summary>Two 16-bit unsigned integers read by a float input.</summary>
    UScaled16x2,
    /// <summary>Three 16-bit unsigned integers read by a float input.</summary>
    UScaled16x3,
    /// <summary>Four 16-bit unsigned integers read by a float input.</summary>
    UScaled16x4,
    /// <summary>One 16-bit signed integer read by a float input.</summary>
    SScaled16x1,
    /// <summary>Two 16-bit signed integers read by a float input.</summary>
    SScaled16x2,
    /// <summary>Three 16-bit signed integers read by a float input.</summary>
    SScaled16x3,
    /// <summary>Four 16-bit signed integers read by a float input.</summary>
    SScaled16x4,
    /// <summary>One 16-bit float.</summary>
    Half1,
    /// <summary>Three 16-bit floats.</summary>
    Half3,
    /// <summary>Three 32-bit unsigned integers.</summary>
    UInt3,
    /// <summary>Three 32-bit signed integers.</summary>
    SInt3,
    /// <summary>Four 32-bit signed integers.</summary>
    SInt4,
    /// <summary>Packed 10/10/10/2 bits, first value in the lowest bits, unsigned normalized.</summary>
    UNorm10x10x10x2,
    /// <summary>Packed 10/10/10/2 bits, first value in the lowest bits, signed normalized.</summary>
    SNorm10x10x10x2,
    /// <summary>Packed 10/10/10/2 bits, unsigned integers read by a float input.</summary>
    UScaled10x10x10x2,
    /// <summary>Packed 10/10/10/2 bits, signed integers read by a float input.</summary>
    SScaled10x10x10x2,
}

/// <summary>How vertices are assembled into primitives.</summary>
public enum PrimitiveTopology
{
    /// <summary>Every three vertices form a triangle.</summary>
    TriangleList,
    /// <summary>Each vertex after the second forms a triangle with the previous two.</summary>
    TriangleStrip,
    /// <summary>Every two vertices form a line.</summary>
    LineList,
    /// <summary>Each vertex is a point.</summary>
    PointList,
    /// <summary>Each vertex after the second forms a triangle with the previous one and the first. Needs <see cref="GpuCapabilities.TriangleFans"/>.</summary>
    TriangleFan,
    /// <summary>Each vertex after the first forms a line with the previous one.</summary>
    LineStrip,
}

/// <summary>Which triangle faces are discarded.</summary>
public enum CullMode
{
    /// <summary>Nothing is culled.</summary>
    None,
    /// <summary>Front faces are culled.</summary>
    Front,
    /// <summary>Back faces are culled.</summary>
    Back,
}

/// <summary>Winding order that makes a triangle front-facing, as seen with clip-space +Y up.</summary>
public enum FrontFace
{
    /// <summary>Counter-clockwise is front-facing.</summary>
    CounterClockwise,
    /// <summary>Clockwise is front-facing.</summary>
    Clockwise,
}

/// <summary>Comparison used by depth tests.</summary>
public enum CompareFunction
{
    /// <summary>Never passes.</summary>
    Never,
    /// <summary>Passes when less.</summary>
    Less,
    /// <summary>Passes when equal.</summary>
    Equal,
    /// <summary>Passes when less or equal.</summary>
    LessEqual,
    /// <summary>Passes when greater.</summary>
    Greater,
    /// <summary>Passes when not equal.</summary>
    NotEqual,
    /// <summary>Passes when greater or equal.</summary>
    GreaterEqual,
    /// <summary>Always passes.</summary>
    Always,
}

/// <summary>Factor applied to a blend operand.</summary>
public enum BlendFactor
{
    /// <summary>0.</summary>
    Zero,
    /// <summary>1.</summary>
    One,
    /// <summary>Source color.</summary>
    Source,
    /// <summary>1 - source color.</summary>
    OneMinusSource,
    /// <summary>Source alpha.</summary>
    SourceAlpha,
    /// <summary>1 - source alpha.</summary>
    OneMinusSourceAlpha,
    /// <summary>Destination color.</summary>
    Destination,
    /// <summary>1 - destination color.</summary>
    OneMinusDestination,
    /// <summary>Destination alpha.</summary>
    DestinationAlpha,
    /// <summary>1 - destination alpha.</summary>
    OneMinusDestinationAlpha,
    /// <summary>The smaller of source alpha and 1 - destination alpha for color; 1 for alpha.</summary>
    SourceAlphaSaturated,
    /// <summary>The blend constant of the pass (<see cref="GpuRenderPass.SetBlendConstant"/>).</summary>
    Constant,
    /// <summary>1 - the blend constant.</summary>
    OneMinusConstant,
    /// <summary>The alpha of the blend constant, for every channel. Needs <see cref="GpuCapabilities.BlendConstantAlpha"/>.</summary>
    ConstantAlpha,
    /// <summary>1 - the alpha of the blend constant. Needs <see cref="GpuCapabilities.BlendConstantAlpha"/>.</summary>
    OneMinusConstantAlpha,
}

/// <summary>Operation combining the blended source and destination.</summary>
public enum BlendOperation
{
    /// <summary>Source + destination.</summary>
    Add,
    /// <summary>Source - destination.</summary>
    Subtract,
    /// <summary>Destination - source.</summary>
    ReverseSubtract,
    /// <summary>Per-channel minimum.</summary>
    Min,
    /// <summary>Per-channel maximum.</summary>
    Max,
}

/// <summary>Color channels a pipeline writes.</summary>
[Flags]
public enum ColorWriteMask
{
    /// <summary>No channel.</summary>
    None = 0,
    /// <summary>Red.</summary>
    Red = 1,
    /// <summary>Green.</summary>
    Green = 2,
    /// <summary>Blue.</summary>
    Blue = 4,
    /// <summary>Alpha.</summary>
    Alpha = 8,
    /// <summary>All channels.</summary>
    All = 15,
}

/// <summary>Texture filtering.</summary>
public enum FilterMode
{
    /// <summary>Take the nearest texel: hard edges, right for pixel art.</summary>
    Nearest,
    /// <summary>Blend the neighbouring texels: smooth.</summary>
    Linear,
}

/// <summary>Texture coordinate handling outside 0..1.</summary>
public enum AddressMode
{
    /// <summary>Reads outside 0..1 return the edge texel.</summary>
    ClampToEdge,
    /// <summary>The texture tiles.</summary>
    Repeat,
    /// <summary>Repeat, mirroring every other tile.</summary>
    MirrorRepeat,
}

/// <summary>What happens to an attachment's contents when a pass begins.</summary>
public enum LoadOp
{
    /// <summary>Keep the existing contents.</summary>
    Load,
    /// <summary>Clear to the given value.</summary>
    Clear,
    /// <summary>Contents are undefined; the pass overwrites everything.</summary>
    DontCare,
}

/// <summary>What happens to an attachment's contents when a pass ends.</summary>
public enum StoreOp
{
    /// <summary>Keep the results.</summary>
    Store,
    /// <summary>Results are not needed afterwards.</summary>
    Discard,
}

/// <summary>Size of index values.</summary>
public enum IndexFormat
{
    /// <summary>16-bit indices.</summary>
    Index16,
    /// <summary>32-bit indices.</summary>
    Index32,
}

/// <summary>How often a vertex buffer advances.</summary>
public enum VertexStepMode
{
    /// <summary>Once per vertex.</summary>
    Vertex,
    /// <summary>Once per instance.</summary>
    Instance,
}

/// <summary>Kind of graphics adapter.</summary>
public enum AdapterKind
{
    /// <summary>Unknown.</summary>
    Other,
    /// <summary>Discrete GPU with its own memory.</summary>
    Discrete,
    /// <summary>GPU integrated with the CPU.</summary>
    Integrated,
    /// <summary>Virtualized GPU.</summary>
    Virtual,
    /// <summary>Software rasterizer running on the CPU.</summary>
    Software,
}

/// <summary>How a swapchain paces presentation.</summary>
public enum PresentMode
{
    /// <summary>Wait for vertical blank; always available.</summary>
    Vsync,
    /// <summary>Wait for vertical blank but replace the queued image with the newest, when supported.</summary>
    LowLatency,
    /// <summary>Present immediately, which may tear, when supported.</summary>
    Immediate,
}

/// <summary>Result of acquiring the next swapchain image.</summary>
public enum AcquireStatus
{
    /// <summary>An image was acquired.</summary>
    Ready,
    /// <summary>The surface has no drawable area right now (minimized), or no image became free within <see cref="GpuSwapchain.AcquireTimeout"/>. Skip the frame.</summary>
    Skipped,
}

/// <summary>Native window system a <see cref="SurfaceSource"/> belongs to.</summary>
public enum SurfaceKind
{
    /// <summary>X11: a Display pointer and a Window id.</summary>
    X11,
    /// <summary>Wayland: a wl_display pointer and a wl_surface pointer.</summary>
    Wayland,
    /// <summary>Win32: an HINSTANCE and an HWND.</summary>
    Win32,
    /// <summary>A browser canvas element, named by its id.</summary>
    Canvas,
    /// <summary>Android: an ANativeWindow pointer.</summary>
    Android,
    /// <summary>Metal: a CAMetalLayer pointer (macOS and iOS).</summary>
    Metal,
}

/// <summary>The graphics API a <see cref="GpuDevice"/> runs on.</summary>
public enum GpuBackend
{
    /// <summary>Vulkan 1.3.</summary>
    Vulkan,
    /// <summary>Metal.</summary>
    Metal,
    /// <summary>Browser WebGPU.</summary>
    WebGpu,
}
