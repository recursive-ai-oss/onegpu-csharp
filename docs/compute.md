# Compute surface

What `RecursiveAI.OneGpu` offers for compute, how each backend fills it in, and the rules that hold on every backend.

## Capabilities

`GpuDevice.Capabilities.Compute` is a `GpuComputeCapabilities`. Every value comes from the graphics API's own query on the adapter,
never from the vendor name or the API version. Zero means the API did not report the value.

| Value | Vulkan | Metal | WebGPU |
|---|---|---|---|
| Subgroup size, min, max | `VkPhysicalDeviceSubgroupProperties`, `SubgroupSizeControlProperties` | `threadExecutionWidth` of a compiled probe pipeline | `GPUAdapterInfo.subgroupMinSize/MaxSize` with the `subgroups` feature; size itself is not reported |
| Subgroup operations | `supportedOperations`, when the compute stage is listed | one probe kernel per operation class must compile | all but clustered, when the `subgroups` feature is on |
| Shader features (`DeviceFeatures`) | core 1.1/1.2 feature structs, `shaderInt16/64`, `shaderFloat64` | half, 16-bit and 64-bit integers are available on every Apple GPU | `shader-f16` |
| 8-bit integers | `shaderInt8` and `storageBuffer8BitAccess` | yes | no |
| Packed int8 dot product | `shaderIntegerDotProduct` | no (Metal has no packed dot instruction) | WGSL language feature `packed_4x8_integer_dot_product` |
| bfloat16 | `VK_KHR_shader_bfloat16` | a `bfloat` kernel compiles (Metal Shading Language 3.1) | no |
| Cooperative matrices | `VK_KHR_cooperative_matrix` properties, subgroup scope | `simdgroup_matrix` 8×8×8 combinations whose probe kernel compiles | none |
| Full subgroups (`FullSubgroups`) | Vulkan 1.3 `computeFullSubgroups` | yes (a threadgroup that is a multiple of the SIMD-group width runs whole SIMD groups) | no |
| Selectable subgroup size (`SubgroupSizeControl`) | Vulkan 1.3 `subgroupSizeControl` and the compute stage in `requiredSubgroupSizeStages` | no (fixed at 32 on Apple GPUs) | no |
| Workgroup size, invocations, count, memory | `VkPhysicalDeviceLimits` | `maxThreadsPerThreadgroup`, `maxTotalThreadsPerThreadgroup` of the probe, `maxThreadgroupMemoryLength` | `maxCompute*` limits of the device |
| Buffer limits | `maxStorageBufferRange`, `maxMemoryAllocationSize` | `maxBufferLength` | `maxStorageBufferBindingSize`, `maxBufferSize` |

Metal has no feature list for its shader language, so a feature counts when a kernel that uses it compiles on the device. The probes run
once, the first time `Capabilities` is read.

Vulkan devices enable the features they report when they are created (16-bit and 8-bit storage, `shaderFloat16`, `shaderInt8`, integer dot
product, subgroup size control, cooperative matrix, bfloat16), so a kernel that was checked against the capabilities can use them.
A WebGPU device requests `shader-f16` and `subgroups` when the adapter has them.

## Kernels

`GpuDevice.CreateComputeKernel(in ShaderSource, label)` builds the shader, the pipeline layout and the pipeline from the entry point's
reflection. Before it creates anything it checks the kernel against the device and throws `GpuUnsupportedException` naming the missing
capability (`Capability`, `Expected`, `Actual`): the workgroup size against the per-axis and total limits, the required scalar types
against `ShaderFeatures`, the subgroup operations against `SubgroupOperations`. The bindings and push-constant block come from the
reflection, so the host cannot declare a layout that differs from the shader's.

**Workgroup memory a pipeline uses.** `GpuComputePipeline.ReportedWorkgroupMemoryBytes` is what the compiled pipeline reports (Metal's
`staticThreadgroupMemoryLength`; 0 on backends that do not report it). Metal enforces its limit against that figure, which is larger than the declared size
while shader validation is on (it doubles it) and when a three-component vector takes 16 bytes, so a kernel with several shapes picks one from this number
after compiling (the float32 GEMM does).

**Subgroup requirements.** `ComputePipelineDesc.RequireFullSubgroups` makes every subgroup of every workgroup full (the workgroup size must
be a multiple of the subgroup size) and `RequiredSubgroupSize` pins the width. Cooperative-matrix kernels need the first below SPIR-V 1.6,
so the shader compiler lists `FullSubgroups` in the reflection of every entry point that uses them and `CreateComputeKernel` sets it for any kernel whose reflection lists that feature (devices report it in `ShaderFeatures` when `GpuComputeCapabilities.FullSubgroups` is true), and takes an optional `requiredSubgroupSize` for
kernels written for one width. Vulkan passes `VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT` and chains
`VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` (Vulkan 1.3 core, `VK_EXT_subgroup_size_control`). A request the device cannot meet
throws `GpuUnsupportedException` whose `Capability` is `FullSubgroups` or `RequiredSubgroupSize`, before anything is created, on every
backend: a device with one fixed subgroup size accepts that size and no other; Metal accepts full subgroups (its SIMD groups are whole when the
threadgroup is a multiple of the SIMD width, which `CreateComputeKernel` checks against the workgroup size of a cooperative-matrix kernel); WebGPU has no control over either and
rejects full subgroups and any pinned size unless the adapter reports a single size. A pipeline that asks for full subgroups on a shader whose
workgroup is not whole subgroups is refused the same way (`Capability` is `FullSubgroups`): on Vulkan the workgroup's X size must be a multiple of the pinned size (or of the
device's subgroup size when none is pinned), on Metal its thread count must be a multiple of the SIMD width (Vulkan 1.3 VUID-VkPipelineShaderStageCreateInfo-flags-02758 and -02759).

**Shader admission (Vulkan).** `CreateShader` (and so `CreateComputeKernel`) checks a SPIR-V module in managed code before the driver sees it, because
a driver may crash on a module the specification calls invalid. The check follows the SPIR-V specification: the header (magic, a version Vulkan 1.3
consumes, schema 0, an id bound within 4194303 and in proportion to the module), every instruction's length, its operands against the core grammar
(counts, kinds, enumerant values and the operands and capabilities each value needs), ids in range, defined once and defined before use where the
specification requires it, the order of the sections, function and block structure, a Vulkan memory model, and entry points with the execution
mode they need. It does not type-check instruction semantics: a module that passes can still be rejected by a driver for a type error, which the
Khronos validation layer reports in development. A malformed module throws `ArgumentException` naming the word offset and the rule; an entry point name
the module does not declare for the stage also throws `ArgumentException`. Every `OpCapability` and `OpExtension` must be one the device enabled, as the "SPIR-V Environment"
appendix of the Vulkan specification defines (cooperative matrix and bfloat16 only where the device lists them; 16-bit, 8-bit, int64 and float64 types
only with the matching feature; subgroup capabilities from `SubgroupOperations`; capabilities for features this library never switches on, such as geometry and tessellation, never); otherwise
`GpuUnsupportedException` names the capability or extension in `Capability`. The check is linear in the module's size and runs once per shader.

Push constants work on every backend. On WebGPU they are a uniform buffer in the shader's highest bind group, written into a ring and
bound with a dynamic offset; a bind group that the application makes for that group carries the binding.

## Buffers and readback

**Argument checks.** Every call that takes a size, offset, count or object checks it in safe C# before anything reaches the driver, on every backend,
with unsigned arithmetic that cannot wrap (an offset near 2^64 is refused, not wrapped into range):

- Reads, writes and copies (`WriteBuffer`, `ReadBuffer`, `ReadBufferAsync`, `CopyBuffer`, buffer/texture copies): a range outside the buffer throws
  `ArgumentOutOfRangeException`. A zero-length copy does nothing.
- Allocation: a buffer or texture larger than `GpuComputeCapabilities.MaxBufferBytes` (the driver's largest allocation, capped by the biggest
  device-local memory heap) throws `GpuUnsupportedException` for buffers and `GpuOutOfMemoryException` for a texture or buffer whose memory
  requirement exceeds its heap; nothing is left allocated.
- Textures: `CreateTexture` refuses `GpuFormat.Undefined`, an undefined format value and `TextureUsage.None` (`ArgumentOutOfRangeException`/
  `ArgumentException`), a sample count that is not 1, 2, 4 or 8 (`ArgumentOutOfRangeException`), and `TextureUsage.Storage` with an sRGB,
  `Rg11B10Float` or depth format (`GpuUnsupportedException` on every backend, because no backend lets a shader write them). On Vulkan a sample count
  the device does not list for the texture's uses (`framebuffer*`, `sampledImage*` and `storageImage` sample-count limits; software devices list 1
  and 4 but not 2) throws `GpuUnsupportedException`.
- Buffer/texture copies (`CopyBufferToTexture`, `CopyTextureToBuffer`): the buffer needs `CopySource` (into a texture) or `CopyDestination` (out of
  one), the texture `CopyDestination` or `CopySource`; the mip and layer must exist; the buffer offset must be a multiple of the texel size; the
  whole level must fit in the buffer after the offset. Each failure throws `ArgumentException` (or `ArgumentOutOfRangeException`). The browser copies
  through rows of its own padding (WebGPU needs 256-byte rows), so any width works there too.
- `GpuFormat.Depth32FloatStencil8`: the platforms copy depth and stencil as separate aspects, so `WriteTexture` and `ReadTexture` copy each through
  staging and interleave them into 8 bytes per texel (depth as a little-endian float in bytes 0-3, stencil in byte 4, bytes 5-7 zero on read and
  ignored on write). `CopyBufferToTexture` and `CopyTextureToBuffer` throw `GpuUnsupportedException` for this format on every backend. In a
  browser `WriteTexture` throws it too (WebGPU 13.5 has no copy into the depth aspect); `ReadTexture` works there.
- Bind groups: an entry's `Offset` must be a multiple of `StorageBufferOffsetAlignment` (of the uniform alignment for a constant buffer) and
  `Offset + Size` must lie inside the buffer (`Size` 0 binds to the end, which must not be empty), else `ArgumentException`. A dynamic offset given to
  `SetBindGroup` moves the binding's range; the moved range must still lie inside the buffer, else `ArgumentException`.
- Dispatch: a direct `Dispatch` whose count on any axis is above `GpuComputeCapabilities.MaxWorkgroupCount` throws `GpuUnsupportedException`
  and is not recorded. A count of zero records nothing. `DispatchIndirect` cannot be checked on the host, because the counts are in GPU memory
  that earlier passes may still be writing: its offset and the buffer are checked, and the device's own limits apply to the values it finds
  (a count above the limit is undefined behaviour in Vulkan, so write indirect arguments from a shader that clamps them to `MaxWorkgroupCount`).
- Lifetimes: using a disposed buffer, texture, bind group or pipeline throws `ObjectDisposedException`; any call on a disposed device does the
  same (`Dispose` itself may be called again). The library defers the release of a disposed object until the GPU has finished with it. On Vulkan an
  object disposed while command encoders are open (begun and not yet submitted) is released only after every one of those encoders has been
  submitted and has run, whatever order they are submitted in, so a command that already recorded the object stays valid. An encoder that is
  begun and never submitted therefore holds back the release of objects disposed meanwhile until the device is disposed.
- Buffers: `BufferUsage.None` throws `ArgumentException` (a buffer needs at least one use). `CreateBuffer<T>(data, usage)` without
  `BufferUsage.CopyDestination` throws `ArgumentException` before anything is created.
- Objects of another device (a buffer, texture, bind group, pipeline, timestamp set or command encoder made by a different `GpuDevice`) throw
  `ArgumentException`.

`GpuBuffer<T>` wraps a `GpuBuffer` of `T` elements (`T` unmanaged; its layout must match the shader's). `Write` queues an upload that runs
before the next submission. `Read` waits for the device. `ReadAsync` (and `GpuDevice.ReadBufferAsync` for bytes) records a copy into a
host-visible buffer behind the work submitted so far, and a helper thread waits for that submission alone; the calling thread and the
device keep working, later submissions are not delayed, and the returned `ValueTask` completes when the bytes are in the destination. On
WebGPU the browser's own asynchronous map does the same. Completions arrive in submission order. Disposing the device finishes every
pending readback first.

## Timestamps

`Capabilities.Timestamps` says whether passes can be timed. `BeginPassTiming` names a `GpuTimestampSet` and the next passes write their
start and end into consecutive slots; `TryReadTimestamps` returns nanoseconds once the submission has finished.

- **Vulkan** writes a timestamp query at each end of the pass; the resolution is the device's `timestampPeriod`.
- **Metal** samples the GPU clock at the boundaries of a compute pass or render pass (counter sampling at stage boundaries, which Apple
  GPUs support; they cannot sample between draws or dispatches, so one pass is the finest unit). The samples are ticks of the GPU clock;
  the device converts them to nanoseconds with the rate it measures between the CPU and GPU clocks. On an Apple M2 one tick is 1 ns, and
  the compute pass times of a test run add up to within 2 % of the wall time of the run that held them. Metal skips the sample of a
  stage that did no work, so a render pass without draws or a compute pass without dispatches reads as zero length at the time of the pass
  before it.
- **WebGPU** does not report timestamps (`Capabilities.Timestamps` is false), so `CreateTimestampSet` throws `GpuUnsupportedException` with `Capability` `Timestamps`, as it does on any device without them.

## Passes and ordering

Compute passes recorded one after another in one `GpuCommandEncoder` run in that order: a pass sees every write of the passes before it, and a later write
to a buffer wins. Copies recorded between passes are ordered the same way.

- **Vulkan** records every pass into the same command buffer and separates passes with memory barriers; a pass costs nothing beyond its commands.
- **Metal** keeps one compute encoder open across consecutive passes. An encoder created by `computeCommandEncoder` is serial (`MTLDispatchTypeSerial`):
  each dispatch runs to completion, with its writes visible, before the next starts, which is the ordering above. A copy, a render pass or the end of the
  recording closes the encoder. A pass that is timed gets an encoder of its own, because counter samples are taken at encoder boundaries; timing a chain of
  tiny passes therefore costs about 20 µs per pass on an Apple M2 (the sample buffers), where the same chain untimed costs 3 µs per dependent dispatch. Time whole
  recordings, or the few passes you care about, rather than every pass of a long chain.
- **WebGPU** ends and begins a compute pass in the browser's own encoder; the browser inserts the barriers.

`DispatchChainTests` records chains of dependent passes (transposes of a matrix back and forth, repeated full writes to one buffer, copies between passes)
and checks every element.

### Counting passes

`GpuCommandEncoder.ComputePassCount` and `DispatchCount` say how many compute passes were begun and how many `Dispatch` and `DispatchIndirect`
calls were recorded since `BeginCommands` handed the encoder out (read them before `Submit`). The encoder counts as it records, so they need
no timestamps and cost nothing, and they count what the caller recorded on every backend: Metal's shared compute encoders do not change them. An
empty grid (a zero dimension) is counted although it runs nothing. `PassCountTests` checks the counts on every backend.

## Errors

| Exception | Raised when | Extra data |
|---|---|---|
| `GpuUnsupportedException` | a capability is missing or a limit is exceeded | `Capability`, `Expected`, `Actual` |
| `GpuOutOfMemoryException` | the device or host has no memory left | `RequestedBytes` |
| `GpuDeviceLostException` | the driver reset or the GPU was removed, no submission finished in time, or the loss was simulated | `Operation`, the API call that saw it; `Reason` (see [Device loss](#device-loss)) |

## Device loss

A GPU can reset or disappear while work is queued (a driver fault, a watchdog, a removed adapter, a crashed browser GPU process). onegpu
reports that; it never waits forever for a GPU that is not coming back.

- `GpuDevice.IsLost` is true once the device is lost and stays true. `LostError` is the `GpuDeviceLostException` that describes it.
- `GpuDevice.Lost` is raised once, with `GpuDeviceLostEventArgs.Error`, on the thread that found the loss: the thread inside the failing
  call, the readback thread (for a pending `ReadAsync`), or the browser's main thread. `IsLost` is already true in the handler. A handler
  added after the loss is called at once. An exception thrown by a handler is swallowed and never replaces the exception the failing call
  throws. A handler may call `Dispose` on the device.
- After the loss every call that needs the GPU throws the same `GpuDeviceLostException` at once: `BeginCommands`, `Submit`, `WaitIdle`,
  reads, writes, `Create*`, swapchain `TryAcquire`, `Present` and `Resize`. A pending `ReadAsync` faults its task with it. Plain
  properties still work: `Backend`, `Adapter`, `Capabilities`, `IsLost`, `LostError`, `MemoryStats` and `TakeValidationMessages`.
- `Dispose` on a lost device (and on resources made from it) does not throw because of the loss, and never blocks for longer than the
  no-progress limit. Make a new device to continue; onegpu does not recreate one. Objects the GPU may still be using are never destroyed:
  see below.
- `Reason`: `Reported` (the API said so: Vulkan `VK_ERROR_DEVICE_LOST`, a Metal device-removed or access-revoked command-buffer error, WebGPU's
  `unknown`), `NoProgress` (Vulkan: see below), `Destroyed` (WebGPU `device.lost` with reason `destroyed`, for example `GPUDevice.destroy()`),
  `Simulated` (`GpuDevice.SimulateLoss()`, for testing a consumer's handling; on WebGPU it calls `GPUDevice.destroy()` and the resulting
  `device.lost` is not raised a second time).

### Every wait on the GPU, per backend

**Vulkan.** Each wait for submitted work is a loop of `vkWaitSemaphores` calls on the device's timeline semaphore with a finite timeout of at
most 100 ms, re-reading `vkGetSemaphoreCounterValue` between them (Vulkan 1.3, timeline semaphores). The loop ends in one of three ways:
the value is reached; the call (or any other call) returns `VK_ERROR_DEVICE_LOST`, which makes the device lost with `Reason = Reported` (Vulkan
"Lost Device"); or the counter has not advanced for `GpuDeviceOptions.LostTimeout`, which makes it lost with `Reason = NoProgress` and a
message that names the wait, the last completed and awaited values and the timeout. The limit is time without a finished submission, not
total waiting time: a long queue of short submissions does not trip it. The default is 10 seconds on a hardware adapter and no limit on a software one (lavapipe, SwiftShader: no driver reset can happen there, so a long silence is slow work and a false loss would be permanent; `VK_ERROR_DEVICE_LOST` and `SimulateLoss` still apply), `ONEGPU_DEVICE_LOST_TIMEOUT` (seconds;
`0` or `inf` for no limit) changes the default and `LostTimeout` overrides it per device (`Timeout.InfiniteTimeSpan` restores the old
behaviour of waiting without a limit). Another thread's loss (or `SimulateLoss`) ends a wait in progress within the 100 ms slice.

| Where | What waits | Bounded by |
|---|---|---|
| `Submit` throttle (more than `MaxFramesInFlight` submissions running) | timeline wait | the loop above |
| `WaitIdle`, `ReadBuffer`, `ReadTexture`, staging reuse when the staging budget is full | timeline wait | the loop above |
| `ReadAsync` (readback thread) | timeline wait on the thread that finishes readbacks | the loop above |
| `Dispose` of a device that is not lost | timeline wait for the last submission | the loop above |
| `Dispose` of a lost device whose last submission may still be running (`SimulateLoss`, or a hang given up on) | timeline wait for that submission, without declaring anything new | the limit above, 10 s when there is none; after that the destruction is left to a background thread that waits for the submission |
| `Dispose` of a lost device that the driver reports gone (`VK_ERROR_DEVICE_LOST`) or whose work has finished | one timeline query (the queue is idle or dead, so nothing is in use) | does not wait |
| `WaitIdle`, `ReadBuffer`/`ReadTexture` with a window system or validation layer | `vkQueueWaitIdle`, only after the timeline wait has shown the GPU alive; it ends when presentation work ends | no timeout of its own |
| swapchain `TryAcquire` | `vkAcquireNextImageKHR` | `GpuSwapchain.AcquireTimeout` (default 2 s, at most 60 s); a timeout skips the frame |
| swapchain `Present` | `vkQueuePresentKHR`, which has no timeout parameter | `VK_ERROR_DEVICE_LOST` makes the device lost, `VK_ERROR_SURFACE_LOST_KHR` raises `GpuSurfaceLostException`; a hang inside the driver's present is outside onegpu's control |

A device given up on with `NoProgress`, or flagged lost by `SimulateLoss`, may still have a queue that is running work, and destroying a buffer,
pipeline or descriptor set that work uses is undefined (VUID-vkDestroyBuffer-buffer-00922 and its kin). So `Dispose` first looks at the timeline
semaphore: when the last submission has finished, or the driver answers with an error (the device is gone and runs nothing), it tears down at once.
Otherwise it waits for that submission for at most the no-progress limit (10 s when the limit is off), and if it is still running it returns and leaves
the destruction to a background thread that waits for the submission and then destroys the objects and, last, the device; if the GPU never comes back that thread never
ends and the objects are leaked rather than freed in use. A device that was `NoProgress`-lost skips the foreground wait, since that limit has already passed.

**Metal.** A command buffer that finishes with `MTLCommandBufferError` `deviceRemoved` (11) or `accessRevoked` (4) makes the device lost
(`Reported`); every other error (timeout, page fault, internal, out of memory, invalid resource) is a `GpuCommandFailedException` for that
buffer and the device carries on. Waits are `waitUntilCompleted` on command buffers; Metal offers no timeout on them, but the system's own
watchdog ends a hung buffer with an error, so there is no progress timer and `LostTimeout` does not apply. `Dispose` of a lost device does
not wait. `MTLDevice` has no property that says it was removed, so removal is seen only through command-buffer errors.

**WebGPU.** A browser cannot block on the GPU. `GPUDevice.lost` resolves with reason `destroyed` (`Destroyed`) or `unknown` (`Reported`) and
raises `Lost` on the main thread with the browser's message. A read whose `mapAsync` was aborted by the loss ends with
`GpuDeviceLostException`, never with the script's `AbortError`. There is no progress timer. Closing or crashing the browser's GPU process
loses every device on the page.

## Memory statistics

`GpuDevice.MemoryStats` covers compute buffers like any other buffer. Vulkan reports the blocks held from the driver, the bytes live
resources occupy and the staging memory (`StagingBytes`, at most `GpuDevice.StagingBudgetBytes` except for one upload larger than the budget:
a write that would pass the budget waits for the GPU to finish earlier uploads instead of growing the pool); resources that were disposed count until the GPU has finished with them. Metal reports the
device's allocated size as reserved and the live buffers (count and bytes) as used; textures are not itemised. WebGPU keeps no tally and
reports zeros.

Vulkan's memory blocks start at 4 MB and double up to 64 MB per memory type, and upload staging is made one 4 MB chunk at a time, so a
small app does not start with a 64 MB host-visible block the driver keeps resident. Empty blocks and idle staging are normally given back
as work is submitted, which an idle app never does: `GpuDevice.TrimMemory()` gives them back at once. It frees only what nothing is using
(memory that submitted work still reads goes on a later call), never waits for the GPU, and later allocations grow the pools again; on
Metal and in a browser the system owns the memory and it does nothing. Call it from an idle path, and again after a one-off large
readback. `SwapchainDesc.ImageCount` = 2 saves one window-sized image where the surface allows it.

## Devices and instances

The Vulkan backend shares one instance per process (one more when validation is requested) and keeps it for the life of the process; each
device is its own logical device on it. Some drivers refuse new instances after a few dozen create and destroy pairs in one process
(NVIDIA 595 stopped after about 80), and a long-running tool or test run must not hit that.

## Adapter order

The Vulkan backend keeps adapters in one total order, whatever order the drivers are enumerated in: kind (discrete, integrated, virtual,
software, other), then PCI vendor id, device id, name, API version (newest first) and the driver's pipeline-cache UUID. The default is the
first adapter in that order, and `GpuDeviceOptions.Adapter` or `ONEGPU_ADAPTER` (a name substring or a kind) picks the first match in it,
so a multi-GPU machine chooses the same adapter every run.

## Validation messages

`GpuDevice.TakeValidationMessages` returns what the layer said about this device. Devices share one instance and one message callback, so
the Vulkan backend records which device created each object and sends a message to the owner of the first object it names; messages raised
while a `VkDevice` is created or destroyed go to that device. Two devices alive at once never see each other's messages. A message that
names no object any device owns goes to every live device, because dropping it would hide a real problem.

Call `TakeValidationMessages` again after `Dispose` to see what was reported while the device was destroyed. `Dispose` first destroys every
buffer, texture, sampler, shader, pipeline layout, bind group, pipeline and timestamp set the caller never disposed (once the GPU is idle), then the
device, so the layer has no leaked objects to list and the memory comes back; disposing one of those objects later does nothing. With validation
on, the Vulkan device lists each such object itself, one line per object starting `leak:` and naming its kind and label, so leak checks keep working.
On Metal each buffer still alive is listed the same way (kind, label, size) (no total line); other Metal objects are not tracked. A device that was lost lists nothing: its undisposed objects are destroyed silently.
The test fixtures read the messages after `Dispose` so every suite checks the layer stayed quiet. A command encoder that was begun and never submitted does not leak: the device
destroys every encoder it made. On Metal an encoder makes its command buffer when it first records something, and the queue blocks the caller at
about 64 buffers that were made and not committed, so the backend allows 48 such recordings at once and throws `GpuUnsupportedException`
(`Capability` `OpenEncoders`) for the next; begun-but-empty encoders do not count.

## Browser

`RecursiveAI.OneGpu.WebGpu` ships `onegpu.js` as a static web asset. An app that references the package publishes it at
`_content/RecursiveAI.OneGpu.WebGpu/onegpu.js`, and `WebGpu.CreateDeviceAsync` loads it and registers it as the module `onegpu`; nothing is
copied by hand. A page that registers its own copy (`setModuleImports('onegpu', ...)`) after importing it keeps working: the script marks the
page, and the library then does not import a second one. The script cannot see the page register it, so the mark is set when the script is imported; a page registers it straight after.

The browser reports an invalid size, buffer range or layout only later and asynchronously, so the library refuses them first, as the native backends do: a buffer above `MaxBufferBytes` (`GpuUnsupportedException`), a bind range that is misaligned for the binding kind or leaves its buffer, a dynamic offset that moves a range past the end of its buffer, and layout entries that give one `(set, binding)` two different kinds, counts or dynamic settings (`ArgumentException`; identical entries merge). A swapchain on a canvas the page does not have throws `GpuUnsupportedException`. A swapchain's `Format` is the one the browser prefers for canvases on the device (`navigator.gpu.getPreferredCanvasFormat()`: `Rgba8Unorm` or `Bgra8Unorm`, with the `Srgb` variant when asked), so showing the canvas needs no extra copy; read it from `Format` rather than assuming one. A bind group set before the pipeline stays bound when the pipeline's layout declares the same entries for that set, even if the layout is another object (Vulkan's set compatibility).

Known browser limitation: on Chrome's software adapter (SwiftShader, headless), once a page has configured a canvas and called `getCurrentTexture()` on it, every `GPUBuffer.mapAsync` rejects with "A valid external Instance reference no longer exists". It reproduces with the raw WebGPU API and no library code, so reads (`ReadBufferAsync`, `ReadTextureAsync`) in a page that also presents to a canvas fail there; hardware adapters are not affected. Read results back before the page starts presenting, or test on a hardware adapter.

`tools/ci/test-web-package.sh` checks the whole package path with
`tests/RecursiveAI.OneGpu.WebConsumer`, an app that restores the packed libraries from a scratch feed.

Several devices can share a page: each `CreateDeviceAsync` makes a context of its own in `onegpu.js` (its WebGPU device, handle table, push-constant ring and pass state), and every call from a device names its context. Buffers and bind groups belong to the device that made them, as in WebGPU.

Disposing a bind group, buffer-backed or not, while a command encoder that recorded it has not been submitted is safe on every backend. On the browser backend an
encoder pins each bind group it records and a group disposed meanwhile is destroyed in the stream right after that encoder's commands, because WebGPU forbids destroying an object queued commands still name.
An encoder that is never submitted keeps its groups alive.

## Known environment issue

With the NVIDIA Vulkan driver of the 595 series on Linux, loading the validation layer first leaves too little static thread-local storage
for the driver, and instance creation fails with "cannot allocate memory in static TLS block". Setting
`GLIBC_TUNABLES=glibc.rtld.optional_static_tls=4096` for the process fixes it; `tools/ci/env.sh` does.

With the RADV driver on a Ryzen 7000 integrated GPU (Mesa 26.0.3, kernel 7.0.0-42), a dispatch that starts after the GPU has idled for a few
milliseconds sometimes writes one wrong value: about 3% of dispatches of a 1536-workgroup shared-memory reduction, none while another process
keeps the GPU at its high clock. A plain Vulkan program (no library code) reproduces it with every barrier in place, and the same GPU model passes on an
older Mesa, kernel and firmware, so it is not a synchronisation fault in this library. `tools/gpu-idle-repro` holds the program and the
numbers. Results from that GPU on that stack are not trusted until it is updated.
