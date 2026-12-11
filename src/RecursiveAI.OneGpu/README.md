# RecursiveAI.OneGpu

GPU compute for .NET in pure C#, on Vulkan, Metal and browser WebGPU: devices, typed buffers, async readback, compute pipelines and command encoders, with no native binaries. Add RecursiveAI.OneGpu.Backends for the backends and RecursiveAI.OneGpu.Kernels for GEMM, attention, convolution and more.

The backend-independent core: `GpuDevice`, adapters and `GpuCapabilities` (subgroup sizes, float16, int8 dot product,
cooperative-matrix shapes, limits), typed `GpuBuffer<T>` over blittable types, uploads and non-blocking readback, compute pipelines built
from shaders compiled by `RecursiveAI.OneShader.Build`, command encoders with dispatch, indirect dispatch, pass timestamps and pass counts,
memory statistics, and the surfaces, textures and graphics pipelines a renderer needs. BCL only; it contains no interop. Add a backend
package (or `RecursiveAI.OneGpu.Backends`) to get a device.

```csharp
using var device = GpuBackends.CreateDevice();     // from RecursiveAI.OneGpu.Backends
using var buffer = device.CreateBuffer<float>(new float[1024]);
```

## Install

```sh
dotnet add package RecursiveAI.OneGpu.Backends
dotnet add package RecursiveAI.OneGpu.Kernels
```

The [README](https://github.com/recursive-ai-oss/onegpu-csharp#readme) has a complete example, the speed against ONNX Runtime and the documentation. `MIT OR Apache-2.0`, © Recursive AI, LLC.
