# Browser

Reference `RecursiveAI.OneGpu.Backends` (or `.WebGpu`) from a .NET WebAssembly browser app. The package publishes `onegpu.js` beside the
app. Create the device with `await GpuBackends.CreateDeviceAsync()` and read results with `ReadAsync`, because the browser cannot block.
The browser records each submission as one byte stream and runs it in a single call into the script. Float16 and bfloat16 data work
without the `shader-f16` feature (the kernels read them as packed 32-bit words). The kernel families' bind-group caches (`maxCachedBindGroups`)
must cover everything one command buffer binds, because the browser keeps those groups alive until the submission runs. Fused attention
has browser-specific variants; see [`docs/attention.md`](attention.md).

Environment variables, the JavaScript module's surface and how the public API is frozen are in [`docs/environment.md`](environment.md).

How the script is published and loaded, the checks made before the browser sees a call, several devices on one page, and a known limitation of Chrome's software adapter are in [compute.md](compute.md#browser).
