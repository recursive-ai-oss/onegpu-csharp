using System.Runtime.InteropServices;
using System.Text;
using RecursiveAI.OneGpu.AndroidProbe.Shaders;

namespace RecursiveAI.OneGpu.AndroidProbe;

/// <summary>The checks themselves: nothing Android-specific.</summary>
static class Checks
{
    const int Size = 64;

    public static void Run(GpuDevice device, StringBuilder report)
    {
        var a = device.Adapter;
        var caps = device.Capabilities;
        var c = caps.Compute;
        report.AppendLine($"backend {device.Backend}: {a.Name} ({a.Kind}, vendor 0x{a.VendorId:x4}, device 0x{a.DeviceId:x}), Vulkan {a.ApiVersion}");
        report.AppendLine($"timestamps {caps.Timestamps}, push constants {caps.PushConstants}, max samples {caps.MaxSampleCount}, max 2D {caps.MaxTextureSize}, max layers {caps.MaxArrayLayers}, depth clamp {caps.DepthClamp}");
        report.AppendLine($"subgroup {c.SubgroupSize} ({c.SubgroupMinSize}..{c.SubgroupMaxSize}), shader features {c.ShaderFeatures}");
        report.AppendLine($"max buffer {c.MaxBufferBytes}, max storage binding {c.MaxStorageBufferBindingBytes}, max workgroup {c.MaxWorkgroupInvocations}");
        Step("compute", () => Compute(device), report);
        Step("triangle", () => Triangle(device), report);
        var messages = device.TakeValidationMessages();
        report.AppendLine($"validation messages: {messages.Length}");
        foreach (var message in messages)
        {
            report.AppendLine(message);
        }
    }

    public static void Step(string name, Func<string> step, StringBuilder report)
    {
        try
        {
            report.AppendLine($"{name}: {step()}");
        }
        catch (Exception e)
        {
            report.AppendLine($"{name}: FAILED {e.GetType().Name}: {e.Message}");
        }
    }

    static string Compute(GpuDevice device)
    {
        const int Count = 4096;
        using var kernel = device.CreateComputeKernel(new ShaderSource(ShaderStage.Compute, Probe.CSMain.EntryPoint) { SpirV = Probe.CSMain.SpirV, Layout = Probe.CSMain.Layout });
        using var buffer = device.CreateBuffer<uint>(Count);
        using var group = kernel.CreateBindGroup(device, 0, [BindGroupEntry.ForBuffer(0, buffer.Buffer)]);
        var commands = device.BeginCommands();
        var pass = commands.BeginComputePass();
        pass.SetPipeline(kernel.Pipeline);
        pass.SetBindGroup(0, group);
        var (x, y, z) = kernel.GroupsFor(Count);
        pass.Dispatch(x, y, z);
        pass.EndPass();
        device.Submit(commands);
        var result = new uint[Count];
        buffer.ReadAsync(result).AsTask().GetAwaiter().GetResult();
        for (var i = 0; i < Count; i++)
        {
            if (result[i] != (uint)(i * 3 + 1))
            {
                return $"FAILED element {i} is {result[i]}";
            }
        }

        return $"ok ({Count} elements)";
    }

    /// <summary>Records the triangle on a white background into <paramref name="target"/>.</summary>
    public static void Draw(GpuDevice device, GpuTexture target)
    {
        using var vertex = device.CreateShader(new ShaderSource(ShaderStage.Vertex, Probe.VSMain.EntryPoint) { SpirV = Probe.VSMain.SpirV, Layout = Probe.VSMain.Layout });
        using var pixel = device.CreateShader(new ShaderSource(ShaderStage.Pixel, Probe.PSMain.EntryPoint) { SpirV = Probe.PSMain.SpirV, Layout = Probe.PSMain.Layout });
        using var layout = device.CreatePipelineLayout([]);
        using var pipeline = device.CreateGraphicsPipeline(new GraphicsPipelineDesc
        {
            Layout = layout,
            Vertex = vertex,
            Pixel = pixel,
            ColorTargets = [new ColorTargetState(target.Format)],
        });
        var commands = device.BeginCommands();
        var pass = commands.BeginRenderPass(ColorAttachment.Clear(target, 1, 1, 1, 1));
        pass.SetPipeline(pipeline);
        pass.Draw(3);
        pass.EndPass();
        device.Submit(commands);
    }

    static string Triangle(GpuDevice device)
    {
        using var target = device.CreateTexture(new TextureDesc(Size, Size, GpuFormat.Rgba8Unorm, TextureUsage.RenderTarget | TextureUsage.CopySource));
        Draw(device, target);
        var pixels = new byte[Size * Size * 4];
        device.ReadTextureAsync(target, 0, 0, pixels).AsTask().GetAwaiter().GetResult();

        string At(int x, int y) => Convert.ToHexString(pixels, (y * Size + x) * 4, 4);
        bool Mostly(int x, int y, int channel)
        {
            var at = (y * Size + x) * 4;
            return Enumerable.Range(0, 3).All(other => other == channel || pixels[at + channel] > pixels[at + other]);
        }

        // Clip space is +Y up, so the blue corner is at the top of the picture.
        var ok = At(1, 1) == "FFFFFFFF" && Mostly(32, 10, 2) && Mostly(10, 55, 0) && Mostly(54, 55, 1);
        return $"{(ok ? "ok" : "FAILED")} corner {At(1, 1)}, top {At(32, 10)}, left {At(10, 55)}, right {At(54, 55)}";
    }
}
