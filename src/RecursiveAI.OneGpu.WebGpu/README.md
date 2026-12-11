# RecursiveAI.OneGpu.WebGpu

WebGPU backend for OneGpu, GPU compute for .NET in pure C#, in the browser (.NET WebAssembly).

The WebGPU backend for .NET apps running in a browser. The managed side records work into one byte stream; the package's
`onegpu.js` (published at `_content/RecursiveAI.OneGpu.WebGpu/onegpu.js`) runs it against the browser's WebGPU API through `[JSImport]`.
Create the device with `await WebGpu.CreateDeviceAsync()` (or `GpuBackends.CreateDeviceAsync()`) and use asynchronous readback; the browser
cannot block.

## Install

```sh
dotnet add package RecursiveAI.OneGpu.WebGpu
```

Or `RecursiveAI.OneGpu.Backends` for all three backends, chosen for the platform at run time.

The [README](https://github.com/recursive-ai-oss/onegpu-csharp#readme) has a complete example, the speed against ONNX Runtime and the documentation. `MIT OR Apache-2.0`, © Recursive AI, LLC.
