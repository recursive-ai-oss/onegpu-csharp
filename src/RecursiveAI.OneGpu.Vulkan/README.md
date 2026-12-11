# RecursiveAI.OneGpu.Vulkan

Vulkan 1.3 backend for OneGpu, GPU compute for .NET in pure C#, on Windows and Linux, with no native binaries.

The Vulkan backend. It loads the system's Vulkan loader (`libvulkan.so.1` or `vulkan-1.dll`) at run time and has its own memory
allocator, synchronisation tracking and validation-message routing. Needs a Vulkan 1.3 driver. `VulkanGpu.CreateDevice()` creates a
device directly; `RecursiveAI.OneGpu.Backends` chooses a backend for the platform.

Set `ONEGPU_VALIDATION=1` to turn on the Khronos validation layer when it is installed.

## Install

```sh
dotnet add package RecursiveAI.OneGpu.Vulkan
```

Or `RecursiveAI.OneGpu.Backends` for all three backends, chosen for the platform at run time.

The [README](https://github.com/recursive-ai-oss/onegpu-csharp#readme) has a complete example, the speed against ONNX Runtime and the documentation. `MIT OR Apache-2.0`, © Recursive AI, LLC.
