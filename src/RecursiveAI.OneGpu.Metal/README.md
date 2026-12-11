# RecursiveAI.OneGpu.Metal

Metal backend for OneGpu, GPU compute for .NET in pure C#, on macOS (Apple silicon), with no native binaries.

The Metal backend. It reaches Metal through the Objective-C runtime with typed `objc_msgSend` calls, so there is no native
library to ship. Apple silicon only. `MetalGpu.CreateDevice()` creates a device directly; `RecursiveAI.OneGpu.Backends` chooses a backend for
the platform.

Run with `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` to make API misuse fatal while testing.

## Install

```sh
dotnet add package RecursiveAI.OneGpu.Metal
```

Or `RecursiveAI.OneGpu.Backends` for all three backends, chosen for the platform at run time.

The [README](https://github.com/recursive-ai-oss/onegpu-csharp#readme) has a complete example, the speed against ONNX Runtime and the documentation. `MIT OR Apache-2.0`, © Recursive AI, LLC.
