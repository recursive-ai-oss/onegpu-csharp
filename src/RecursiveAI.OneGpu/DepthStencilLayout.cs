namespace RecursiveAI.OneGpu;

/// <summary>
/// The byte layout <see cref="GpuFormat.Depth32FloatStencil8"/> has in <see cref="GpuDevice.WriteTexture(GpuTexture, uint, uint, ReadOnlySpan{byte})"/>
/// and <see cref="GpuDevice.ReadTexture"/>: 8 bytes per texel, the 32-bit float depth in bytes 0-3 (little endian), the 8-bit stencil in byte 4,
/// and bytes 5-7 zero (padding; ignored on write). The platforms copy the two aspects separately (one aspect per copy), so each backend moves
/// planar depth and stencil data through staging and converts to and from this layout here.
/// </summary>
internal static class DepthStencilLayout
{
    /// <summary>Bytes of depth data for <paramref name="texels"/> texels.</summary>
    internal static ulong DepthBytes(ulong texels) => texels * 4;

    /// <summary>Splits interleaved 8-byte texels into <c>texels * 4</c> depth bytes followed by <c>texels</c> stencil bytes in <paramref name="planar"/>.</summary>
    internal static void Split(ReadOnlySpan<byte> interleaved, Span<byte> planar)
    {
        var n = interleaved.Length / 8;
        var stencil = planar[(4 * n)..];
        for (var i = 0; i < n; i++)
        {
            var t = interleaved.Slice(i * 8, 8);
            planar[4 * i] = t[0];
            planar[4 * i + 1] = t[1];
            planar[4 * i + 2] = t[2];
            planar[4 * i + 3] = t[3];
            stencil[i] = t[4];
        }
    }

    /// <summary>Joins <c>texels * 4</c> depth bytes followed by <c>texels</c> stencil bytes in <paramref name="planar"/> into 8-byte texels.</summary>
    internal static void Join(ReadOnlySpan<byte> planar, Span<byte> interleaved)
    {
        var n = interleaved.Length / 8;
        var stencil = planar[(4 * n)..];
        for (var i = 0; i < n; i++)
        {
            var t = interleaved.Slice(i * 8, 8);
            t[0] = planar[4 * i];
            t[1] = planar[4 * i + 1];
            t[2] = planar[4 * i + 2];
            t[3] = planar[4 * i + 3];
            t[4] = stencil[i];
            t[5] = 0;
            t[6] = 0;
            t[7] = 0;
        }
    }
}
