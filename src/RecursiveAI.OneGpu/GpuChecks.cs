namespace RecursiveAI.OneGpu;

/// <summary>
/// Argument checks every backend runs before it hands anything to the platform's API. They live here so Vulkan, Metal and WebGPU refuse the
/// same inputs with the same exceptions, and all arithmetic on sizes and offsets is unsigned and cannot wrap.
/// </summary>
internal static class GpuChecks
{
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
}
