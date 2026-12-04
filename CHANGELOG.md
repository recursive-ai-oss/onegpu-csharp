# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Security

- Vulkan: a SPIR-V module is checked before it reaches the driver. `CreateShader` and `CreateComputeKernel` now refuse a malformed module (a truncated
  or header-only blob, a bad id bound, an unknown opcode or enumerant, a missing or wrong operand, an id used but never defined, instructions out of
  order, an unclosed function) with `ArgumentException`, and a module that declares a capability or extension the device did not enable (such as
  `CooperativeMatrixKHR` on a device without cooperative matrices) with `GpuUnsupportedException` whose `Capability` names it. Before, such
  modules went to `vkCreateShaderModule`, where some drivers crash. The entry point named in the call must exist in the module for the stage.
  Found by the onegpu-kit conformance kit.

### Fixed

- A compute pipeline that asks for full subgroups on a shader whose workgroup size is not a whole number of subgroups is refused with
  `GpuUnsupportedException` (`Capability` is `FullSubgroups`) on Vulkan and Metal instead of reaching the driver.

## [1.1.0] - 2026-11-30

### Added

- Device loss is reported instead of waited on forever. `GpuDevice.IsLost`, `GpuDevice.LostError` and the `GpuDevice.Lost` event (raised
  once, on the thread that found the loss; late subscribers are called at once), `GpuDeviceLostEventArgs`, `GpuDeviceLostReason` and
  `GpuDeviceLostException.Reason`. After a loss every call that needs the GPU throws `GpuDeviceLostException` at once, and `Dispose` never
  waits for the GPU.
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
