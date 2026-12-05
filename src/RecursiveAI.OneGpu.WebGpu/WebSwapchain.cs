namespace RecursiveAI.OneGpu.WebGpu;

internal sealed class WebSwapchain : GpuSwapchain
{
    private readonly WebGpuDevice _device;
    private readonly string _canvas;
    private readonly bool _srgb;
    private readonly bool _bgra;
    private readonly int _id;
    private uint _width;
    private uint _height;
    private WebTexture? _current;

    public WebSwapchain(WebGpuDevice device, string canvasId, in SwapchainDesc desc)
    {
        _device = device;
        _canvas = canvasId;
        _srgb = desc.Srgb;
        _id = device.NextId();

        // The script answers "<width>x<height>:<format>" where the format is the one the browser prefers for a canvas on this device
        // (WebGPU spec, GPU.getPreferredCanvasFormat), or "missing" when the page has no usable canvas of that id.
        var answer = Js.ConfigureCanvas(device.Context, canvasId, (int)Math.Max(desc.Width, 1), (int)Math.Max(desc.Height, 1));
        if (answer == "missing")
        {
            throw new GpuUnsupportedException($"the page has no canvas element with the id '{canvasId}' that can show WebGPU output", "SurfaceSource", "a canvas of the page", canvasId);
        }

        var colon = answer.IndexOf(':', StringComparison.Ordinal);
        var size = answer[..colon].Split('x');
        _bgra = answer[(colon + 1)..] == "bgra8unorm";
        _width = uint.Parse(size[0], System.Globalization.CultureInfo.InvariantCulture);
        _height = uint.Parse(size[1], System.Globalization.CultureInfo.InvariantCulture);
    }

    public override uint Width => _width;

    public override uint Height => _height;

    public override GpuFormat Format => _bgra
        ? (_srgb ? GpuFormat.Bgra8UnormSrgb : GpuFormat.Bgra8Unorm)
        : (_srgb ? GpuFormat.Rgba8UnormSrgb : GpuFormat.Rgba8Unorm);

    public override int ImageCount => 2;

    public override void Resize(uint width, uint height)
    {
        width = Math.Max(width, 1);
        height = Math.Max(height, 1);
        if (width == _width && height == _height)
        {
            return;
        }

        _device.Flush();
        Js.SetCanvasSize(_canvas, (int)width, (int)height);
        _width = width;
        _height = height;
    }

    public override AcquireStatus TryAcquire(out GpuTexture backbuffer)
    {
        // The browser hands out the canvas image for the current frame; ask the script to fetch it.
        _device.Stream.U(Op.SetBackbuffer).U(_id).Str(_canvas).U(_srgb ? 1u : 0u);
        _current ??= new WebTexture(_id, _width, _height, Format);
        if (_current.Width != _width || _current.Height != _height)
        {
            _current = new WebTexture(_id, _width, _height, Format);
        }

        backbuffer = _current;
        return AcquireStatus.Ready;
    }

    // The browser shows the canvas when the current task ends.
    public override void Present() => _device.Flush();

    public override void Dispose()
    {
    }
}
