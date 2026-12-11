# RecursiveAI.OneGpu.Backends

GPU compute for .NET in pure C#, on Vulkan, Metal and browser WebGPU: brings all three OneGpu backends and picks Metal on Apple, WebGPU in a browser and Vulkan elsewhere. No native binaries.

`GpuBackends` creates a `GpuDevice` on the backend that fits the platform and brings all three backend packages with it. Set
`ONEGPU_BACKEND` to `vulkan` or `metal` to override, and `ONEGPU_ADAPTER` to pick an adapter by name or kind.

```csharp
using var device = GpuBackends.CreateDevice();
```

## Install

```sh
dotnet add package RecursiveAI.OneGpu.Backends
dotnet add package RecursiveAI.OneGpu.Kernels
```

The [README](https://github.com/recursive-ai-oss/onegpu-csharp#readme) has a complete example, the speed against ONNX Runtime and the documentation. `MIT OR Apache-2.0`, © Recursive AI, LLC.
