# OneGpu

[Website](https://recursiveai.org/onegpu/) · [Docs](https://recursiveai.org/onegpu/docs/) · [Cookbook](https://recursiveai.org/onegpu/cookbook/)

**GPU compute for .NET in pure C#, on Vulkan, Metal and browser WebGPU, with
the kernels machine-learning inference needs: GEMM, attention, convolution and
more.** One API runs on NVIDIA, AMD and Intel GPUs under Windows and Linux, on
Apple silicon, and in Chrome. There are no native binaries to ship and no CUDA
install: the backends talk to the GPU API already on the machine (the Vulkan
loader, Metal through the Objective-C runtime, the browser's WebGPU).

[![NuGet](https://img.shields.io/nuget/v/RecursiveAI.OneGpu)](https://www.nuget.org/packages/RecursiveAI.OneGpu)
[![.NET 10](https://img.shields.io/badge/.NET-10.0-512BD4)](#install)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](#license)

## Install

```sh
dotnet add package RecursiveAI.OneGpu.Backends
dotnet add package RecursiveAI.OneGpu.Kernels
```

`Backends` brings Vulkan, Metal and WebGPU and picks the one that fits the
platform; reference `RecursiveAI.OneGpu` and a single backend package to stay
smaller. Target framework `net10.0`; every package is trimmable and NativeAOT
compatible (NativeAOT is not tested on Windows).

## Quick start

A matrix product on the GPU:

```csharp
using RecursiveAI.OneGpu;
using RecursiveAI.OneGpu.Kernels;

using var device = GpuBackends.CreateDevice();            // Metal on Apple silicon, Vulkan elsewhere
Console.WriteLine(device.Adapter.Name);

const int M = 4, N = 3, K = 2;
float[] a = [1, 2, 3, 4, 5, 6, 7, 8];     // 4 x 2, row-major
float[] b = [1, 0, 2, 0, 1, 3];           // 2 x 3, row-major
using var bufferA = device.CreateBuffer<float>(a);
using var bufferB = device.CreateBuffer<float>(b);
using var bufferC = device.CreateBuffer<float>(M * N);

using var gemm = new Gemm(device, GemmElementType.F32);   // GpuKernelMode.Deterministic for bit-repeatable sums
var encoder = device.BeginCommands();
gemm.Encode(encoder, new GemmProblem(M, N, K), bufferA, bufferB, bufferC);
device.Submit(encoder);

var c = new float[M * N];
await bufferC.ReadAsync(c);                               // completes when the GPU is done, without blocking a thread
Console.WriteLine(string.Join(", ", c));                  // 1, 2, 8, 3, 4, 18, 5, 6, 28, 7, 8, 38
```

A kernel family such as `Gemm` is created once, chooses its variant from the
device's capabilities, and records into the encoder you pass. Your own HLSL
shaders compile at build time with
[OneShader](https://github.com/recursive-ai-oss/oneshader-csharp) and run the
same way through `GpuDevice.CreateComputeKernel`
([compute surface](docs/compute.md)). In a browser, create the device with
`await GpuBackends.CreateDeviceAsync()` ([browser](docs/browser.md)).

## Why OneGpu

- **One API from desktop to browser.** Vulkan 1.3 on Windows and Linux, Metal
  on Apple silicon, WebGPU in Chrome, picked for you or chosen by name. Each
  capability (subgroups, float16, int8 dot products, cooperative matrices) is
  queried, never assumed, and every variant that uses one has a portable
  fallback.
- **Inference kernels included.** Matrix products in float32, float16,
  bfloat16 and int8 (on tensor cores where the device has them), fused
  attention, convolution, pooling, resize, RNN/GRU/LSTM, reductions, softmax,
  normalisation, gather and scatter, quantization and element-wise ops, written
  in HLSL and compiled for all three backends
  ([every operation](docs/kernels.md)). To run whole ONNX models on them, use
  [OneModel](https://www.nuget.org/packages/RecursiveAI.OneModel.Gpu)'s
  `RecursiveAI.OneModel.Gpu`.
- **Checked against a reference.** Every kernel family is tested against a
  plain C# reference in double precision: integer, bool and int8 GEMM results
  are bit-exact, float32 GEMM, reductions and softmax are within 1e-5 of the
  reference. `GpuKernelMode.Deterministic` gives bit-identical GEMM,
  reductions, softmax and attention from run to run on one GPU and driver
  ([determinism and tolerances](docs/determinism.md)).
- **Errors before the driver.** A wrong shape, stride, size or offset throws
  `GpuKernelShapeException` naming the operation and argument, and a missing
  capability throws `GpuUnsupportedException` with what was expected and what
  the device has, instead of a driver crash or a silent wrong answer.
- **Competitive with ONNX Runtime on the GPU.** Running real
  models on an RTX 4070, it is faster than ONNX Runtime's WebGPU provider on 10
  of 14 rows, and the rows where it is slower are listed (below).

## Speed

Seven models (MiniLM-L6, BERT-base, ResNet-50, MobileNetV3, DBNet, CRNN,
Whisper-small) run through `RecursiveAI.OneModel.Gpu` on these kernels,
against ONNX Runtime's GPU providers on the same machine and model file,
measured with OneGpu 1.0.0. On Linux with an RTX 4070, OneGpu on Vulkan
against ONNX Runtime 1.31.1's WebGPU provider (running on the same GPU), it
is faster on 10 of the 14 float32 and float16 rows and slower on 4. Time per
inference, lower is better; a selection of the float32 rows, every loss
included:

| Model | OneGpu | ONNX Runtime |
|---|--:|--:|
| MiniLM-L6, batch 1 | 1.69 ms | 4.31 ms |
| BERT-base, batch 1 | 6.49 ms | 7.47 ms |
| BERT-base, batch 8 | **31.19 ms** (slower) | 23.19 ms |
| ResNet-50, batch 1 | 3.18 ms | 3.73 ms |
| ResNet-50, batch 8 | **16.44 ms** (slower) | 11.77 ms |
| MobileNetV3, batch 1 | 1.45 ms | 1.90 ms |
| DBNet, batch 1 | 2.48 ms | 3.60 ms |
| Whisper-small encoder | **57.4 ms** (slower) | 52.1 ms |
| Whisper-small decoder | **14.37 ms** (slower) | 13.55 ms |

On an Apple M2 (Metal) OneGpu is faster than ONNX Runtime's WebGPU provider on
most rows, but Core ML on the GPU runs float32 ResNet-50 about 2.2 times
faster. In Chrome every float32 row is within 1.54 times of onnxruntime-web.
On an Intel Iris Xe, which has no cooperative-matrix support, several float32
and float16 rows are 1.5 to 2.9 times slower than DirectML.
[Every row, the losses and the method](docs/speed.md).

## Platforms

- **Windows and Linux:** a Vulkan 1.3 driver (NVIDIA, AMD, Intel; Mesa's
  software driver works too) and the Vulkan loader. Tested on NVIDIA, AMD and
  llvmpipe; Intel has had one indicative run.
- **macOS:** Apple silicon. Tested on an M2.
- **Browser:** Chrome with WebGPU, from a .NET WebAssembly app.
- Not supported: OpenGL, CUDA, mobile.

## Packages

| Package | What it is |
|---|---|
| `RecursiveAI.OneGpu` | Devices, capabilities, typed buffers, async readback, compute pipelines, command encoders, timestamps, plus the textures, surfaces and graphics pipelines a renderer needs. No interop. |
| `RecursiveAI.OneGpu.Vulkan` | Vulkan 1.3 backend (Windows, Linux). |
| `RecursiveAI.OneGpu.Metal` | Metal backend (macOS, Apple silicon). |
| `RecursiveAI.OneGpu.WebGpu` | WebGPU backend for .NET in the browser. |
| `RecursiveAI.OneGpu.Backends` | All three backends and `GpuBackends`, which picks one for the platform. |
| `RecursiveAI.OneGpu.Kernels` | The HLSL compute kernels with their C# bindings. |

## Where to go

- **Using it:** [compute surface](docs/compute.md) (capabilities, buffers and
  readback, timestamps, device loss, memory statistics),
  [browser](docs/browser.md),
  [environment variables and frozen names](docs/environment.md).
- **Kernels:** [every operation](docs/kernels.md), [GEMM](docs/gemm.md),
  [attention](docs/attention.md), [convolution](docs/conv.md),
  [recurrent layers](docs/recurrent.md),
  [determinism and tolerances](docs/determinism.md).
- **Evidence:** [speed against ONNX Runtime](docs/speed.md).
- **What changed:** [CHANGELOG.md](CHANGELOG.md).
- **Building from source:** [docs/building.md](docs/building.md).

## License

Licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE)
at your option. Third-party notices are in
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

Copyright (c) Recursive AI, LLC.
