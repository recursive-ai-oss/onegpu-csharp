namespace RecursiveAI.OneGpu;

/// <summary>
/// Argument checks every backend runs before it hands anything to the platform's API. They live here so Vulkan, Metal and WebGPU refuse the
/// same inputs with the same exceptions, and all arithmetic on sizes and offsets is unsigned and cannot wrap.
/// </summary>
internal static class GpuChecks
{
    /// <summary>Checks that a source rectangle and the same-sized rectangle at the destination both lie inside the texture's first mip level.</summary>
    internal static void RegionInside(GpuTexture t, GpuRect source, uint destinationX, uint destinationY)
    {
        if ((ulong)source.X + source.Width > t.Width || (ulong)source.Y + source.Height > t.Height)
        {
            throw new ArgumentOutOfRangeException(nameof(source), "the source rectangle reaches outside the texture");
        }

        if ((ulong)destinationX + source.Width > t.Width || (ulong)destinationY + source.Height > t.Height)
        {
            throw new ArgumentOutOfRangeException(nameof(destinationX), "the destination rectangle reaches outside the texture");
        }
    }

    /// <summary>Checks a requested swapchain image count: 0 (backend's choice), 2 or 3.</summary>
    /// <exception cref="ArgumentOutOfRangeException">Any other value.</exception>
    internal static void SwapchainImageCount(int count)
    {
        if (count is not (0 or 2 or 3))
        {
            throw new ArgumentOutOfRangeException(nameof(count), count, "SwapchainDesc.ImageCount must be 0 (default), 2 or 3");
        }
    }

    /// <summary>
    /// Checks that <c>[offset, offset + length)</c> lies inside <paramref name="size"/> bytes without computing <c>offset + length</c>, which
    /// can wrap past 2^64 for hostile values.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The range is not inside the buffer.</exception>
    internal static void Range(ulong size, ulong offset, ulong length, string parameter, string what)
    {
        if (offset > size || length > size - offset)
        {
            throw new ArgumentOutOfRangeException(parameter, $"{what}: bytes {offset} + {length} lie outside the buffer of {size} bytes");
        }
    }

    /// <summary>
    /// Refuses a null object, one that was disposed, and one made by another device. A resource is only valid on the device that made it;
    /// the platform APIs treat a foreign handle as undefined behaviour.
    /// </summary>
    /// <exception cref="ArgumentNullException">The object is null.</exception>
    /// <exception cref="ObjectDisposedException">The object was disposed.</exception>
    /// <exception cref="ArgumentException">The object belongs to another device, or to another backend.</exception>
    internal static T Use<T>(GpuDevice device, T? item, string parameter)
        where T : GpuObject
    {
        ArgumentNullException.ThrowIfNull(item, parameter);
        if (item.IsDisposed)
        {
            throw new ObjectDisposedException(item.GetType().Name, $"{parameter} was disposed");
        }

        if (item.OwnerDevice is { } owner && !ReferenceEquals(owner, device))
        {
            throw new ArgumentException($"{parameter} was made by another device", parameter);
        }

        return item;
    }

    /// <summary>
    /// Checks a direct dispatch against the device's per-axis workgroup count limit, as the Vulkan specification requires before
    /// <c>vkCmdDispatch</c>. A limit of 0 means the backend reports none.
    /// </summary>
    /// <exception cref="GpuUnsupportedException">A count exceeds the limit.</exception>
    internal static void DispatchCounts(GpuDevice device, uint x, uint y, uint z)
    {
        // Every Vulkan and WebGPU device guarantees at least 65535 per axis, so the common case needs no query of the capabilities.
        if ((x | y | z) <= 65535)
        {
            return;
        }

        var limit = device.Capabilities.Compute.MaxWorkgroupCount;
        if (limit != 0 && (x > limit || y > limit || z > limit))
        {
            throw new GpuUnsupportedException($"a dispatch of {x}x{y}x{z} workgroups is more than {device.Adapter.Name} allows per axis", nameof(GpuComputeCapabilities.MaxWorkgroupCount), $"at most {limit} per axis", $"{x}x{y}x{z}");
        }
    }

    /// <summary>
    /// Checks a buffer binding: the offset is a multiple of the alignment the binding kind needs and the range lies inside the buffer.
    /// A size of 0 binds from the offset to the end of the buffer.
    /// </summary>
    /// <exception cref="ArgumentException">The offset is misaligned or the range leaves the buffer.</exception>
    internal static void BindRange(GpuBuffer buffer, ulong offset, ulong size, uint alignment, uint binding, string parameter)
    {
        if (alignment > 1 && offset % alignment != 0)
        {
            throw new ArgumentException($"the offset {offset} of binding {binding} is not a multiple of {alignment}, the offset alignment of this device", parameter);
        }

        if (offset > buffer.Size || (size != 0 && size > buffer.Size - offset) || (size == 0 && offset == buffer.Size))
        {
            throw new ArgumentException($"binding {binding} covers bytes {offset} + {(size == 0 ? "to the end" : size.ToString(System.Globalization.CultureInfo.InvariantCulture))} of a buffer of {buffer.Size} bytes", parameter);
        }
    }

    /// <summary>
    /// Checks a texture description for what no backend can create: no format, no use, a storage use the format cannot have, and a sample count
    /// that is not 1, 2, 4 or 8 (the Vulkan and WebGPU specifications list only those; Metal's validation aborts the process on others).
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The format is not a defined one, or the sample count is not 1, 2, 4 or 8.</exception>
    /// <exception cref="ArgumentException">The usage is empty.</exception>
    /// <exception cref="GpuUnsupportedException">The format cannot be a storage texture.</exception>
    internal static void TextureFormatAndUsage(in TextureDesc desc)
    {
        if (desc.Format == GpuFormat.Undefined || !Enum.IsDefined(desc.Format))
        {
            throw new ArgumentOutOfRangeException(nameof(desc), $"texture format {desc.Format} is not a usable format");
        }

        if (desc.Usage == TextureUsage.None)
        {
            throw new ArgumentException("a texture needs at least one usage (TextureUsage.None creates something nothing can use)", nameof(desc));
        }

        if (desc.SampleCount is not (1 or 2 or 4 or 8) && desc.SampleCount != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(desc), $"sample count {desc.SampleCount} is not 1, 2, 4 or 8");
        }

        if ((desc.Usage & TextureUsage.Storage) != 0 && !CanBeStorage(desc.Format))
        {
            throw new GpuUnsupportedException($"{desc.Format} cannot be a storage texture", "TextureStorage", "a format that shaders can write through a storage binding", desc.Format.ToString());
        }
    }

    /// <summary>Whether shaders can write a format through a storage binding on every backend; sRGB, packed 11/11/10 float and depth formats cannot.</summary>
    internal static bool CanBeStorage(GpuFormat format) => format is not
        (GpuFormat.Rgba8UnormSrgb or GpuFormat.Bgra8UnormSrgb or GpuFormat.Rg11B10Float
        or GpuFormat.Depth32Float or GpuFormat.Depth32FloatStencil8 or GpuFormat.Depth16Unorm or GpuFormat.Depth24UnormStencil8
        or GpuFormat.Stencil8 or GpuFormat.R5G6B5Unorm or GpuFormat.Rgba4Unorm or GpuFormat.Rgb5A1Unorm or GpuFormat.Rgb9E5Float);

    /// <summary>Checks that a box lies inside one mip level and layer of a texture. An empty box is allowed.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The level or layer does not exist, or the box reaches outside it.</exception>
    internal static void Box(GpuTexture t, in TextureRegion r, string parameter)
    {
        if (r.MipLevel >= t.MipLevels || r.Layer >= t.ArrayLayers
            || (ulong)r.X + r.Width > Math.Max(t.Width >> (int)r.MipLevel, 1u)
            || (ulong)r.Y + r.Height > Math.Max(t.Height >> (int)r.MipLevel, 1u)
            || (ulong)r.Z + r.Depth > Math.Max(t.Depth >> (int)r.MipLevel, 1u))
        {
            throw new ArgumentOutOfRangeException(parameter, $"the box lies outside mip {r.MipLevel}, layer {r.Layer} of the {t.Width}x{t.Height}x{t.Depth} texture");
        }
    }

    /// <summary>Whether two boxes of one texture share a texel.</summary>
    internal static bool Overlap(in TextureRegion a, in TextureRegion b) =>
        a.MipLevel == b.MipLevel && a.Layer == b.Layer
        && a.X < (ulong)b.X + b.Width && b.X < (ulong)a.X + a.Width
        && a.Y < (ulong)b.Y + b.Height && b.Y < (ulong)a.Y + a.Height
        && a.Z < (ulong)b.Z + b.Depth && b.Z < (ulong)a.Z + a.Depth;

    /// <summary>
    /// Checks the buffer side of a region copy and returns the row distance in texels (0 for tight rows). The last row only needs the
    /// texels of the box, not the whole row distance.
    /// </summary>
    internal static uint BufferRows(GpuBuffer buffer, ulong offset, uint bytesPerRow, GpuFormat format, in TextureRegion r)
    {
        var texel = GpuDevice.BytesPerTexel(format);
        var align = FormatTraits.HasDepth(format) || FormatTraits.HasStencil(format) ? Math.Max(texel, 4u) : texel;
        if (offset % align != 0)
        {
            throw new ArgumentException($"the buffer offset {offset} is not a multiple of {align}", nameof(offset));
        }

        var tight = (ulong)r.Width * texel;
        if (bytesPerRow != 0 && (bytesPerRow % texel != 0 || bytesPerRow < tight))
        {
            throw new ArgumentException($"bytesPerRow {bytesPerRow} must be a multiple of {texel} and hold {tight} bytes", nameof(bytesPerRow));
        }

        if (r.Width != 0 && r.Height != 0 && r.Depth != 0)
        {
            var stride = bytesPerRow == 0 ? tight : bytesPerRow;
            var bytes = checked(((ulong)r.Height * r.Depth - 1) * stride + tight);
            Range(buffer.Size, offset, bytes, nameof(offset), "the rows do not fit in the buffer");
        }

        return bytesPerRow / texel;
    }

    /// <summary>
    /// Checks a copy between a buffer and one mip level and layer of a texture, the same way on every backend and before any driver call: usages
    /// of both objects, the mip and layer exist, the buffer offset is a multiple of the texel size (Vulkan VUID-vkCmdCopyBufferToImage-dstImage-07975,
    /// WebGPU 13.5, Metal's blit validation) and the level's bytes lie inside the buffer.
    /// </summary>
    /// <exception cref="ArgumentException">A usage is missing or the offset is misaligned.</exception>
    /// <exception cref="ArgumentOutOfRangeException">The mip or layer does not exist, or the level does not fit in the buffer after the offset.</exception>
    /// <exception cref="GpuUnsupportedException">The texture is Depth32FloatStencil8.</exception>
    internal static void BufferTextureCopy(GpuBuffer buffer, ulong offset, GpuTexture texture, uint mip, uint layer, bool intoTexture)
    {
        var bufferUsage = intoTexture ? BufferUsage.CopySource : BufferUsage.CopyDestination;
        var textureUsage = intoTexture ? TextureUsage.CopyDestination : TextureUsage.CopySource;
        if ((buffer.Usage & bufferUsage) == 0)
        {
            throw new ArgumentException($"the buffer needs BufferUsage.{bufferUsage} for this copy", nameof(buffer));
        }

        if ((texture.Usage & textureUsage) == 0)
        {
            throw new ArgumentException($"the texture needs TextureUsage.{textureUsage} for this copy", nameof(texture));
        }

        if (mip >= texture.MipLevels || layer >= texture.ArrayLayers)
        {
            throw new ArgumentOutOfRangeException(nameof(mip), "mip level or layer out of range");
        }

        if (FormatTraits.HasDepthAndStencil(texture.Format))
        {
            // The two aspects are separate copies on every platform and a buffer holds one layout, so these go through WriteTexture and ReadTexture.
            throw new GpuUnsupportedException($"buffer copies of a {texture.Format} texture are not provided (depth and stencil copy as separate aspects); use WriteTexture and ReadTexture", "TextureCopy", "a buffer copy of one aspect", texture.Format.ToString());
        }

        var texel = GpuDevice.BytesPerTexel(texture.Format);
        if (offset % texel != 0)
        {
            throw new ArgumentException($"the buffer offset {offset} is not a multiple of the texel size of {texture.Format} ({texel} bytes)", nameof(offset));
        }

        Range(buffer.Size, offset, GpuDevice.LevelByteSize(texture.Format, texture.Width, texture.Height, texture.Depth, mip), nameof(offset), "the texture level does not fit in the buffer");
    }
}
