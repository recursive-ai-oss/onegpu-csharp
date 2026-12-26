# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Drawing: stencil testing with per-face operations, masks and references; `Depth24UnormStencil8` and `Stencil8` where a device has them;
  blend constants and the remaining blend factors; triangle fans, line strips and primitive restart; 8 and 16-bit, three-component and
  packed 10/10/10/2 vertex formats; the integer, signed normalized and packed texture formats of OpenGL ES 3.0 with a per-format
  capability query; channel swizzles on texture views.
- Region copies, scaled blits, resolves, region reads, buffer copies with a row distance, mip generation over a range of levels and
  occlusion queries.
- `ZeroInitialize` on buffer and texture descriptions, and `GpuDeviceOptions.RobustAccess` for shaders you did not write.
- These are Vulkan features. Metal takes the new texture and vertex formats, line strips and integer clears; Metal and the browser refuse the
  rest with `GpuUnsupportedException`.

### Fixed

- `GpuBackends.IsAvailable` and `VulkanGpu.IsAvailable` were true on a machine with a Vulkan loader and no driver that could be used, where `CreateDevice` then failed. They are now true only when `CreateDevice` with default options would find an adapter. The first call makes a Vulkan instance, so it takes as long as the drivers take to load, and keeps it for the life of the process; the first device made afterwards takes less time, and later calls are cheap.
- `GpuBackends.UnavailableReason` gives the actual reason (no loader, an old loader, no driver, no suitable adapter) instead of always saying that no loader was found, and is empty when the backend is available.
- `MetalGpu.IsAvailable` asks for the same devices as `CreateDevice`, `ONEGPU_ADAPTER` included.
- `WebGpu.IsAvailable` and `GpuBackends.IsAvailable` are false in a browser without `navigator.gpu`, as documented.

### Changed

- On a Mac where Metal is not available and Vulkan is, `GpuBackends` now chooses Vulkan. A backend named in `ONEGPU_BACKEND` is still used as given.
- `MetalGpu.EnumerateAdapters` throws `GpuUnsupportedException` on every platform that `CreateDevice` refuses, not only on Windows.
- A Vulkan adapter that lacks dynamic rendering, synchronization2 or timeline semaphores is no longer listed or chosen.
- A library that loads but has no `vkGetInstanceProcAddr` is no longer taken for the Vulkan loader; the next candidate is tried.

## [1.3.1] - 2026-12-23

### Security

- Windows: `vulkan-1.dll` is now loaded from System32 only. Earlier versions of `RecursiveAI.OneGpu.Vulkan`, which `RecursiveAI.OneGpu.Backends` brings in, loaded it by bare name, so a DLL with that name in the program's folder was run in place of the system's; on a PC without Vulkan, one in the current directory or in a folder on `PATH` was run too. Windows programs that use either package should update. Linux, macOS and the browser are not affected.
- Windows: `MetalGpu.CreateDevice` and `MetalGpu.EnumerateAdapters` now throw `GpuUnsupportedException`. Before, they looked for the Apple libraries under the root of the current drive and in the program's folder, where a planted file could be loaded. This applied only to programs that asked for Metal on Windows, for example with `ONEGPU_BACKEND=metal`.

### Changed

- Windows: a bare file name in `ONEGPU_VULKAN_LIBRARY` is now looked for in System32 only, and a relative path is ignored: give a full path. The DLLs that a loader given by full path needs are looked for in its own folder and System32 only, no longer in the current directory, `PATH` or folders added with `SetDllDirectory` or `AddDllDirectory`.

## [1.3.0] - 2026-12-13

### Added

- `GpuSwapchain.BufferAge`: how many presents ago the acquired backbuffer was presented, so an app can redraw only what changed since (1 is the previous frame). Vulkan reports it when `SwapchainDesc.PreserveContents` is set (the images are created unclipped, and the Vulkan specification says a re-acquired image keeps what it was presented with); a new or rebuilt swapchain and an image never presented report 0, and so do Metal and the browser, whose images are undefined.
- `GpuSwapchain.Present(ReadOnlySpan<GpuRect> damage)` and `SupportsDamage`: Vulkan hands the rectangles to the presentation engine through `VK_KHR_incremental_present` when the device has it; elsewhere the whole image is presented.
- `GpuCommandEncoder.CopyTextureRegion(texture, source, x, y)` copies a rectangle to another place in the same texture, overlap allowed (a scroll moves kept pixels this way), on Vulkan and Metal. Browsers throw `GpuUnsupportedException`.
- `GpuDevice.TrimMemory()` gives idle memory back to the driver now: unused memory blocks and idle upload and readback staging (Vulkan; Metal and WebGPU leave memory to the system, so it does nothing there). An app that has gone idle submits nothing, so the device's own trimming, which runs as work is submitted, never ran; call this from the idle path. It does not wait for the GPU and is safe between frames.
- `SwapchainDesc.ImageCount`: ask for 2 or 3 backbuffers (0, the default, keeps today's choice). An app that draws only when something changes needs 2, and each image costs width x height x 4 bytes. The surface's own limits win; `GpuSwapchain.ImageCount` reports what was made. Metal sets the layer's drawable count; a browser canvas always has 2.

### Fixed

- Vulkan: writing a backbuffer with `WriteTexture` and then drawing or copying in the same submission no longer records a transition back to the presentation layout before the drawing; it named a layout the image was not in (the validation layer reported it), and the presentation transition now covers every stage the render-done semaphore signals.
- Vulkan: a submission that touches a backbuffer after an earlier one already did (a readback or copy before the frame is drawn) now chains the render-done semaphore, so the present waits for the last of them. It used to wait only for the first.

### Changed

- Vulkan: device memory blocks start at 4 MB and double up to 64 MB per memory type (they were always 64 MB), and upload staging chunks are made one at a time instead of four at once. A small app now holds a few megabytes of host-visible memory where it held about 84 MB; a busy one grows to the same sizes as before.

## [1.2.0] - 2026-12-05

### Fixed

- Vulkan: upload staging memory (`GpuMemoryStats.StagingBytes`) stays within `GpuDevice.StagingBudgetBytes` as documented. A burst of writes larger than a staging chunk used to get a buffer each; a write that would pass the budget now waits for the GPU to finish earlier uploads.
- A command encoder that is open when an object is disposed no longer risks using a destroyed object: on Vulkan a disposed buffer, texture or pipeline is released only after every encoder that was open at the time has been submitted and has run (before, another encoder submitted first could release it).
- `CreateBuffer<T>(data, usage)` without `BufferUsage.CopyDestination` throws before creating anything, so a refused call no longer leaves a buffer behind (Metal and Vulkan).
- `CreateBuffer` with `BufferUsage.None` throws `ArgumentException` instead of passing a zero usage to the driver (Vulkan, Metal).
- `CreateTimestampSet` on a queue without timestamps throws `GpuUnsupportedException` with `Capability` set to `Timestamps`.
- Metal: `GpuAdapterInfo.ApiVersion` is `major.minor.patch` (for example `4.0.0`), as documented, instead of `Metal 4`.
- Vulkan: `GpuComputeCapabilities.ShaderFeatures` includes `Int64Atomics` when the device reports 64-bit buffer or shared atomics, and kernels that need them are admitted.
- `GpuComputePipeline.Label` and `GpuGraphicsPipeline.Label` return the label given at creation on every backend.
- `GpuSwapchain.AcquireTimeout` is at most 60 seconds, as documented: a longer value is clamped to 60 seconds.
- Vulkan: a surface query that fails with `VK_ERROR_INITIALIZATION_FAILED` on a swapchain that was already built (NVIDIA's answer for a destroyed X window) is reported as `GpuSurfaceLostException`.
- Vulkan: `TryAcquire` and `Present` throw `GpuSurfaceLostException` whenever the driver reports `VK_ERROR_SURFACE_LOST_KHR`, including from the surface queries made before an acquire (after the window is destroyed).
- WebGPU: an object disposed while several encoders are open is destroyed after the commands of every one of them, not after whichever encoder is submitted first (the browser failed the later submission).
- Textures: a texture description or copy no backend can honour is refused with a typed exception before it reaches the driver, the same on Vulkan, Metal and WebGPU (found by conformance testing; before, the validation layer reported errors, Metal's API validation ended the process, or the browser rejected the command later).
  - `CreateTexture` refuses `GpuFormat.Undefined` and `TextureUsage.None`, a sample count that is not 1, 2, 4 or 8 (Metal aborted on 3), and, on Vulkan, a count the device does not list for the format and uses (lavapipe lists 1 and 4 but not 2).
  - `CreateTexture` refuses `TextureUsage.Storage` with sRGB, `Rg11B10Float` and depth formats (`GpuUnsupportedException`); `Rg11B10Float` is now refused on every backend, as its documentation always said.
  - `CopyBufferToTexture` and `CopyTextureToBuffer` check usages, mip and layer, that the buffer offset is a multiple of the texel size, and that the level fits in the buffer after the offset, on every backend; a browser rejected some of these later without raising.
  - `GpuFormat.Depth32FloatStencil8`: `WriteTexture` and `ReadTexture` copy depth and stencil as separate aspects (one aspect per copy, as Vulkan requires) and interleave them into 8 bytes per texel (depth, stencil, three zero bytes); see `GpuFormat.Depth32FloatStencil8`. Buffer copies of this format are refused on every backend, and so is `WriteTexture` in a browser (WebGPU has no copy into its depth aspect).
- WebGPU: a copy between a buffer and a one-row texture level whose row is not a multiple of 256 bytes (for example 9 texels of `R16Float`) no longer passes an unaligned `bytesPerRow`.
- WebGPU: a depth texture bound to a sampled-texture slot gets the layout its format needs (`unfilterable-float` with non-filtering samplers) instead of `float`.
- WebGPU: storage-texture bindings of formats WebGPU cannot read and write in one binding (everything except `r32float`, `r32uint`, `r32sint`) are write-only, whatever the shader's `read_write` declaration said; a shader that loads from such a texture still fails with the browser's message.
- WebGPU: sizes, ranges and layouts the browser would reject asynchronously are refused with a typed exception before they are recorded: a buffer above `MaxBufferBytes` (`GpuUnsupportedException`), a buffer binding whose offset is misaligned or whose range leaves the buffer, a dynamic offset that moves a range past the end of its buffer, and layout entries that give one `(set, binding)` two different kinds, counts or dynamic settings (`ArgumentException`; before, a count conflict ended in a script `RangeError` and a kind conflict was accepted).
- WebGPU: `CreateTimestampSet` throws `GpuUnsupportedException` (`Capability` is `Timestamps`) because the backend reports no timestamps, as its documentation says; it used to return a set that never read.
- WebGPU: `CreateSwapchain` on a canvas that does not exist throws `GpuUnsupportedException` instead of a `JSException`.
- WebGPU: a bind group set before the pipeline is no longer dropped when the pipeline's layout is another object that declares the same entries for that set ("No bind group set at group index 0").
- Kernels: `ConvKernels.Encode` for `Half` accepted a caller column buffer only when it held one element more than the shape needs; a buffer of exactly the size `Scratch` reports now works. A `Half` column scratch of an odd element count is now reported rounded up to a whole 32-bit word.
- Kernels: the recurrent family's float32 input projection uses the deterministic matrix product in both modes, so `Fast` and `Deterministic` give the same bits for RNN, GRU and LSTM on every device (on Apple GPUs `Fast` used matrix hardware with a different summation order). Half precision keeps the mode's product.
- Vulkan: a blocking or asynchronous read whose submission or wait fails (for example a lost device) returns its staging buffer to the pool instead of leaking it past device teardown.
- Documentation: `docs/kernels.md` said both that `Concat` accepts inputs in its output's buffer and that it refuses them; it accepts non-overlapping ranges (only `Slice` refuses a shared buffer). The attention docs now state that on matrix-hardware kernels a NaN or infinity in the V of a mask-hidden key can reach the output.

### Changed

- Vulkan: with validation on, `Dispose` of a device lists every object that was never disposed in `TakeValidationMessages` (one `leak:` line per object, with its kind and label; Metal lists each live buffer). A lost device lists none. WebGPU and Vulkan release an object disposed while encoders are open only after all of them were submitted. Since 1.1.1 such objects were destroyed quietly with the device, which hid leaks.
- WebGPU: a swapchain's canvas is configured with the format the browser prefers (`getPreferredCanvasFormat()`), which avoids an extra copy on every frame, and `GpuSwapchain.Format` reports it (`Rgba8Unorm` or `Bgra8Unorm`, with the `Srgb` variant when asked; before it was always `Bgra8`). Code that assumed a BGRA swapchain on the browser must read `Format`.
- Build: OneShader 1.7.3 (was 1.7.0).

## [1.1.2] - 2026-12-04

### Fixed

- WebGPU: a buffer, texture, pipeline or other resource disposed after commands using it were recorded but before they were submitted is now destroyed after those commands run, not before (the browser failed the submit, for example with "not of type GPUComputePipeline"). Vulkan and Metal already deferred this way.
- Documentation: `SimulateLoss` and the changelog no longer say `Dispose` never waits for the GPU after a loss; since 1.1.1 it waits for running work up to the no-progress limit (see `docs/compute.md`).
- WebGPU: `TakeValidationMessages` after `Dispose` returns the buffered messages again instead of throwing `ObjectDisposedException` (a 1.1.1 regression; Vulkan and Metal were not affected).

## [1.1.1] - 2026-12-04

### Security

- Vulkan: a SPIR-V module is checked before it reaches the driver. `CreateShader` and `CreateComputeKernel` now refuse a malformed module (a truncated
  or header-only blob, a bad id bound, an unknown opcode or enumerant, a missing or wrong operand, an id used but never defined, instructions out of
  order, an unclosed function) with `ArgumentException`, and a module that declares a capability or extension the device did not enable (such as
  `CooperativeMatrixKHR` on a device without cooperative matrices) with `GpuUnsupportedException` whose `Capability` names it. Before, such
  modules went to `vkCreateShaderModule`, where some drivers crash. The entry point named in the call must exist in the module for the stage.
  Found by conformance testing.
- Bad sizes, offsets, lifetimes and objects from another device are refused with a typed exception before they reach the driver. Conformance testing
  found inputs that made the Vulkan validation layer report errors and ended the process on a software driver:
  - Reads, writes and copies check `offset + length` without wrapping (an offset or length near 2^64 used to pass the bounds check).
    Indirect dispatch and draw ranges, texture/buffer copies and WebGPU copies are checked the same way.
  - Direct `Dispatch` refuses a workgroup count above `GpuComputeCapabilities.MaxWorkgroupCount` on any axis (`GpuUnsupportedException`).
  - `BindGroupEntry` offsets must be aligned and inside the buffer, and a dynamic offset that moves a range past the end of its buffer is
    refused (`ArgumentException`).
  - A buffer or texture larger than the device's memory heap is refused (`GpuUnsupportedException` or `GpuOutOfMemoryException`) instead of being
    passed to `vkAllocateMemory`; a refused allocation no longer leaves a Vulkan buffer or image behind. `MaxBufferBytes` now reports the
    largest allocation the device's memory can hold.
  - Vulkan textures are checked against the driver's limits for their format and usage (extent, mip levels, layers, samples, total size) and
    refused with `GpuUnsupportedException` before `vkCreateImage`.
  - A disposed buffer, texture, bind group or pipeline, and any call on a disposed device, throw `ObjectDisposedException` instead of reaching
    freed objects or ending the process.
  - A buffer, texture, bind group, pipeline or command encoder from another `GpuDevice` throws `ArgumentException`.
  - `Dispose` after a device loss (including `SimulateLoss`) no longer destroys objects a still-running submission uses: it waits for the
    submission for up to the no-progress limit and otherwise leaves the destruction to a background thread that waits first. On Vulkan the
    device now destroys every object the caller never disposed (after the GPU is idle) before it destroys the driver device, so objects are
    never alive at `vkDestroyDevice` and a later `Dispose` of one does nothing. The validation layer therefore no longer lists such objects as
    leaked at device destruction (1.1.0 documented that report).
  - Metal: a buffer above the device's maximum length, Metal source that is not valid UTF-8, and a dispatch beyond the grid limit are refused
    with a typed exception instead of ending the process (`MaxWorkgroupCount` is now 4194303 on Metal, the most that always fits Metal's
    4294967295-thread grid limit). Beginning many encoders that are never submitted throws instead of blocking.
  - `ConvKernels.Scratch`, `ColumnElements`, `AccumulatorElements` and `DescribeVariant` check the shape and throw `GpuKernelShapeException`
    for a hostile one; a divide-by-zero in the convolution planner could escape before.

### Fixed

- A compute pipeline that asks for full subgroups on a shader whose workgroup size is not a whole number of subgroups is refused with
  `GpuUnsupportedException` (`Capability` is `FullSubgroups`) on Vulkan and Metal instead of reaching the driver.
- `CopyBuffer` with a size of 0 records nothing (a zero-sized copy region is invalid for Vulkan).
- Metal: `TryReadTimestamps` returns false for a timed pass that was recorded but never submitted.

## [1.1.0] - 2026-11-30

### Added

- Device loss is reported instead of waited on forever. `GpuDevice.IsLost`, `GpuDevice.LostError` and the `GpuDevice.Lost` event (raised
  once, on the thread that found the loss; late subscribers are called at once), `GpuDeviceLostEventArgs`, `GpuDeviceLostReason` and
  `GpuDeviceLostException.Reason`. After a loss every call that needs the GPU throws `GpuDeviceLostException` at once, and `Dispose` never
  waits for the GPU (changed in 1.1.1: see above).
- Vulkan: every wait for submitted work (`Submit` throttle, `WaitIdle`, reads, asynchronous readback, `Dispose`) is a loop of bounded timeline
  waits. The device is lost on `VK_ERROR_DEVICE_LOST` from any call, or when no submission finishes for `GpuDeviceOptions.LostTimeout`
  (default 10 s on hardware adapters, none on software adapters; `ONEGPU_DEVICE_LOST_TIMEOUT`; `Timeout.InfiniteTimeSpan` for the old unbounded wait).
- WebGPU: `GPUDevice.lost` raises the event (`Destroyed` or `Reported`); reads aborted by a loss throw `GpuDeviceLostException`.
- Metal: command buffers that fail with `deviceRemoved` or `accessRevoked` lose the device.
- `GpuDevice.SimulateLoss()` marks a device lost through the same path as a real loss, for testing how an application handles it.
- `docs/compute.md`: Device loss, with every wait per backend.

## [1.0.0] - 2026-11-12

First stable release. Everything below is new in 1.0; the public API of every package is recorded in its `PublicAPI.Shipped.txt`, and
names (package ids, namespaces, `ONEGPU_*` variables, the `onegpu` JavaScript module) are listed in [`docs/environment.md`](docs/environment.md).

### Device layer

- `RecursiveAI.OneGpu`: `GpuDevice`, adapters and `GpuCapabilities` as data (subgroup sizes and operations, float16, bfloat16, int8 and
  integer dot product, cooperative-matrix shapes, device limits), typed `GpuBuffer<T>`, uploads, non-blocking `ReadAsync` readback,
  compute pipelines checked against the shader's reflection, command encoders with dispatch, indirect dispatch, pass timestamps and
  `ComputePassCount` / `DispatchCount`, memory statistics, typed errors that name the capability, what was expected and what the device has.
  Surfaces, textures, graphics pipelines and render passes for renderers.
- Backends: Vulkan 1.3 (own memory allocator, timeline-semaphore readback, validation routing per device), Metal on Apple silicon (typed
  `objc_msgSend`, shared compute encoders), WebGPU in the browser (`[JSImport]`, several devices per page). `GpuBackends` picks one;
  `ONEGPU_BACKEND` overrides.
- No native binaries of ours. The core and the kernels have no interop. All packages are trimmable and Native AOT compatible.

### Kernels

- GEMM in float32, float16, bfloat16 (cooperative-matrix variants on Vulkan and Metal where the device has them) and int8, with fused
  bias and activation epilogues; fused attention with masks, causal rule, grouped heads and Apple simdgroup variants; Conv, ConvTranspose,
  ConvInteger, pooling and resize; RNN, GRU and LSTM; broadcasting element-wise, integer and bool operations; reductions, softmax, layer and
  RMS normalisation; gather, scatter, slice, concat, expand and transpose; quantize, dequantize and dynamic quantize.
- Float32 sums accumulate in blocks, so their error against a double-precision sum is roughly ten times lower than a single chain's.
- `GpuKernelMode.Deterministic` for GEMM, reductions, softmax and attention: a fixed order, no float atomics, bit-identical runs on one
  GPU and driver. Tolerances per operation and dtype are in [`docs/kernels.md`](docs/kernels.md).
- Shaders are HLSL compiled at build time for SPIR-V, Metal Shading Language and WGSL, so a layout mismatch is a build error.

### Tooling

- Tests run with the Khronos validation layer required and clean on Vulkan, with API and shader validation fatal on Metal, and in headless
  Chrome (SwiftShader and a hardware adapter) on WebGPU. `tools/ci` holds the scripts.
- `PublicAPI.Shipped.txt` per package makes any public change a build error until the file changes in the same diff.

[1.0.0]: https://github.com/recursive-ai-oss/onegpu-csharp/releases/tag/v1.0.0
