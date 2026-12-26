# Drawing

Fixed-function state and texture work beyond the basics. Every optional feature is reported on `GpuDevice.Capabilities` or by a query, so
code asks first; a backend or device without a feature throws `GpuUnsupportedException`.

| Feature | Ask |
|---|---|
| Stencil | `Capabilities.Stencil`; `GetFormatCapabilities(format).Renderable` for `Depth24UnormStencil8` and `Stencil8` (`Depth32FloatStencil8` replaces them) |
| Texture formats | `GetFormatCapabilities(format)` |
| Vertex formats | `SupportsVertexFormat(format)` |
| Channel swizzles, triangle fans, constant-alpha factors | `Capabilities.TextureSwizzle`, `TriangleFans`, `BlendConstantAlpha` |
| Region copies, blits, resolves, region reads | `Capabilities.TextureRegionCopies` |
| Occlusion queries | `Capabilities.OcclusionQueries` |

Vulkan has all of these where the device does. Metal and the browser have only part; the rest throws.

## Stencil and depth

A pipeline declares a `DepthStencilState` whenever the pass has a depth or stencil attachment. For stencil without depth testing use
`DepthCompare = Always` and `DepthWrite = false`. Stencil references and the blend constant are set on the pass and are zero when it
starts. A point or line is front-facing.

## Occlusion queries

A query begins and ends inside one render pass, and a pass uses each query index once. A question that spans passes uses several queries
and combines the answers. Results are polled with `TryReadOcclusionQueries`; non-zero means a sample passed.

## Vertex data

A stride of 0 makes every vertex read the same element, which serves as a constant attribute. Scaled formats hand integers to float inputs.

## Untrusted shaders and data

`GpuDeviceOptions.RobustAccess` keeps shader accesses to buffers and images in bounds (`Capabilities.RobustBufferAccess` says whether the
device does). It does not cover index buffer reads: check index ranges yourself. `ZeroInitialize` on a buffer or texture makes it read as
zero until written.

## Limits

- Integer textures are sampled with nearest filtering only.
- A texture cannot be rendered into at one mip level or layer while another of its levels or layers is sampled.
- Buffer copies do not take combined depth and stencil formats; `ReadTexture` and `WriteTexture` do.
