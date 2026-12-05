namespace RecursiveAI.OneGpu.Vulkan.Tests;

/// <summary>
/// Texture descriptions and buffer/texture copies that no backend can honour are refused with a typed exception before any driver call, so the
/// validation layer (which these tests run under) has nothing to report.
/// </summary>
public sealed class TextureArgumentTests
{
    const TextureUsage Copies = TextureUsage.Sampled | TextureUsage.CopySource | TextureUsage.CopyDestination;
    const BufferUsage BothWays = BufferUsage.CopySource | BufferUsage.CopyDestination;

    [Fact]
    public void ADescriptionNoBackendCanCreateIsRefused()
    {
        using var gpu = new GpuFixture();
        var d = gpu.Device;

        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => d.CreateTexture(new TextureDesc(4, 4, GpuFormat.Undefined, Copies))));
        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => d.CreateTexture(new TextureDesc(4, 4, (GpuFormat)999, Copies))));
        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => d.CreateTexture(new TextureDesc(4, 4, GpuFormat.Rgba8Unorm, TextureUsage.None))));

        // Storage needs a format a shader can write on every backend.
        foreach (var format in new[] { GpuFormat.Rg11B10Float, GpuFormat.Rgba8UnormSrgb, GpuFormat.Bgra8UnormSrgb, GpuFormat.Depth32Float })
        {
            Assert.IsType<GpuUnsupportedException>(Record.Exception(() => d.CreateTexture(new TextureDesc(4, 4, format, TextureUsage.Sampled | TextureUsage.Storage))));
        }

        foreach (var samples in new[] { 3u, 5u, 6u, 7u, 16u })
        {
            Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => d.CreateTexture(new TextureDesc(16, 16, GpuFormat.Rgba8Unorm, TextureUsage.RenderTarget) { SampleCount = samples })));
        }

        using var storage = d.CreateTexture(new TextureDesc(4, 4, GpuFormat.Rgba8Unorm, TextureUsage.Storage | TextureUsage.CopySource));
    }

    [Fact]
    public void ASampleCountTheDeviceDoesNotListIsRefusedNotPassedOn()
    {
        using var gpu = new GpuFixture();
        var d = gpu.Device;

        // Counts need not be contiguous (a software device lists 1 and 4 but not 2): each is either created or refused with a typed error.
        foreach (var samples in new[] { 2u, 4u, 8u })
        {
            var e = Record.Exception(() =>
            {
                using var t = d.CreateTexture(new TextureDesc(16, 16, GpuFormat.Rgba8Unorm, TextureUsage.RenderTarget) { SampleCount = samples });
            });
            Assert.True(e is null or GpuUnsupportedException, $"{samples} samples: {e}");
        }
    }

    [Fact]
    public void CopiesBetweenBuffersAndTexturesAreCheckedBeforeTheDriver()
    {
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        using var texture = d.CreateTexture(new TextureDesc(4, 4, GpuFormat.Rgba8Unorm, Copies));
        using var noSource = d.CreateTexture(new TextureDesc(4, 4, GpuFormat.Rgba8Unorm, TextureUsage.Sampled | TextureUsage.CopyDestination));
        using var noDestination = d.CreateTexture(new TextureDesc(4, 4, GpuFormat.Rgba8Unorm, TextureUsage.Sampled | TextureUsage.CopySource));
        using var buffer = d.CreateBuffer(new BufferDesc(128, BothWays));
        using var small = d.CreateBuffer(new BufferDesc(60, BothWays));
        using var storageOnly = d.CreateBuffer(new BufferDesc(64, BufferUsage.Storage));

        var enc = d.BeginCommands();
        // Alignment to the texel size, then the buffer's size.
        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => enc.CopyBufferToTexture(buffer, 3, texture, 0, 0)));
        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => enc.CopyTextureToBuffer(texture, 0, 0, buffer, 2)));
        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => enc.CopyBufferToTexture(buffer, 68, texture, 0, 0)));
        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => enc.CopyBufferToTexture(small, 0, texture, 0, 0)));
        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => enc.CopyTextureToBuffer(texture, 0, 0, small, 0)));
        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => enc.CopyBufferToTexture(buffer, ulong.MaxValue - 3, texture, 0, 0)));

        // A mip or layer the texture does not have.
        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => enc.CopyTextureToBuffer(texture, 0, 1, buffer, 0)));
        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => enc.CopyBufferToTexture(buffer, 0, texture, 1, 0)));

        // Usages of both objects.
        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => enc.CopyBufferToTexture(storageOnly, 0, texture, 0, 0)));
        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => enc.CopyTextureToBuffer(texture, 0, 0, storageOnly, 0)));
        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => enc.CopyBufferToTexture(buffer, 0, noDestination, 0, 0)));
        Assert.IsAssignableFrom<ArgumentException>(Record.Exception(() => enc.CopyTextureToBuffer(noSource, 0, 0, buffer, 0)));

        // The copies that are right still work, with the offset at the end of the buffer's room.
        enc.CopyBufferToTexture(buffer, 64, texture, 0, 0);
        enc.CopyTextureToBuffer(texture, 0, 0, buffer, 64);
        d.Submit(enc);
        d.WaitIdle();
    }

    [Fact]
    public void ADepthStencilTextureRoundTripsDepthAndStencil()
    {
        using var gpu = new GpuFixture();
        var d = gpu.Device;
        const uint w = 7, h = 5;
        using var texture = d.CreateTexture(new TextureDesc(w, h, GpuFormat.Depth32FloatStencil8, TextureUsage.Sampled | TextureUsage.CopySource | TextureUsage.CopyDestination));
        var size = (int)GpuDevice.LevelByteSize(GpuFormat.Depth32FloatStencil8, w, h, 0);
        Assert.Equal(8 * w * h, (uint)size);

        // 8 bytes per texel: float depth, stencil byte, three bytes of padding (zero on read).
        var written = new byte[size];
        for (var i = 0; i < w * h; i++)
        {
            BitConverter.TryWriteBytes(written.AsSpan(i * 8, 4), i / 64f);
            written[i * 8 + 4] = (byte)(i * 7 + 1);
        }

        d.WriteTexture(texture, 0, 0, written);
        var read = new byte[size];
        d.ReadTexture(texture, 0, 0, read);
        Assert.Equal(written, read);

        // Buffer copies would need one aspect each, so they are refused.
        using var buffer = d.CreateBuffer(new BufferDesc((ulong)size, BothWays));
        var enc = d.BeginCommands();
        Assert.IsType<GpuUnsupportedException>(Record.Exception(() => enc.CopyBufferToTexture(buffer, 0, texture, 0, 0)));
        Assert.IsType<GpuUnsupportedException>(Record.Exception(() => enc.CopyTextureToBuffer(texture, 0, 0, buffer, 0)));
        d.Submit(enc);
    }
}
