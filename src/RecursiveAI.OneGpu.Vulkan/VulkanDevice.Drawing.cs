using RecursiveAI.OneGpu.Vulkan.Interop;

namespace RecursiveAI.OneGpu.Vulkan;

/// <summary>Format queries, occlusion queries and region reads.</summary>
internal sealed unsafe partial class VulkanDevice
{
    bool _robustRequested;
    readonly Dictionary<GpuFormat, GpuFormatCapabilities> _formatCapabilities = [];

    public override GpuFormatCapabilities GetFormatCapabilities(GpuFormat format)
    {
        if (format == GpuFormat.Undefined || !Enum.IsDefined(format))
        {
            throw new ArgumentOutOfRangeException(nameof(format), $"{format} is not a texture format");
        }

        if (_formatCapabilities.TryGetValue(format, out var cached))
        {
            return cached;
        }

        VkFormatProperties p;
        InstanceFns.vkGetPhysicalDeviceFormatProperties(_physical, VkMap.Format(format), &p);
        var f = p.optimalTilingFeatures;
        var depth = VkMap.IsDepth(format);
        var renderable = (f & (depth ? VkFormatFeatureFlagBits.DepthStencilAttachment : VkFormatFeatureFlagBits.ColorAttachment)) != 0;
        var samples = 0u;
        if (renderable)
        {
            VkImageFormatProperties image;
            var usage = depth ? VkImageUsageFlagBits.DepthStencilAttachment : VkImageUsageFlagBits.ColorAttachment;
            if (InstanceFns.vkGetPhysicalDeviceImageFormatProperties(_physical, VkMap.Format(format), VkImageType._2D, VkImageTiling.Optimal, usage, 0, &image) == VkResult.Success)
            {
                samples = (uint)(image.sampleCounts & (depth ? _depthTargetCounts : _colorTargetCounts)) & 0xF;
            }
        }

        var result = new GpuFormatCapabilities(
            (f & VkFormatFeatureFlagBits.SampledImage) != 0,
            (f & VkFormatFeatureFlagBits.SampledImageFilterLinear) != 0,
            renderable,
            (f & VkFormatFeatureFlagBits.ColorAttachmentBlend) != 0,
            (f & VkFormatFeatureFlagBits.StorageImage) != 0 && GpuChecks.CanBeStorage(format),
            (f & VkFormatFeatureFlagBits.BlitSrc) != 0,
            (f & VkFormatFeatureFlagBits.BlitDst) != 0,
            samples);
        _formatCapabilities.Add(format, result);
        return result;
    }

    public override bool SupportsVertexFormat(VertexFormat format)
    {
        if (!Enum.IsDefined(format))
        {
            return false;
        }

        VkFormatProperties p;
        InstanceFns.vkGetPhysicalDeviceFormatProperties(_physical, VkMap.Vertex(format), &p);
        return (p.bufferFeatures & VkFormatFeatureFlagBits.VertexBuffer) != 0;
    }

    void CheckBlend(GpuFormat target, in BlendState blend)
    {
        if (FormatTraits.IsInteger(target))
        {
            throw new ArgumentException($"integer targets such as {target} cannot blend");
        }

        if (!GetFormatCapabilities(target).Blendable)
        {
            throw new GpuUnsupportedException($"{Adapter.Name} cannot blend into {target}", "Blendable", $"blending into {target}", "not offered");
        }

        if (!_caps.BlendConstantAlpha && (IsConstantAlpha(blend.Color.Source) || IsConstantAlpha(blend.Color.Destination)))
        {
            throw new GpuUnsupportedException($"{Adapter.Name} cannot use the constant alpha as a color factor", nameof(GpuCapabilities.BlendConstantAlpha), "constant alpha color factors");
        }

        static bool IsConstantAlpha(BlendFactor f) => f is BlendFactor.ConstantAlpha or BlendFactor.OneMinusConstantAlpha;
    }

    // ---- depth and stencil staging ----

    /// <summary>Staging a readback needs: a combined depth and stencil format is read as two planes, 5 bytes per texel.</summary>
    static ulong ReadStagingBytes(GpuFormat format, ulong bytes) =>
        FormatTraits.HasDepthAndStencil(format) ? Math.Max(bytes, bytes / BytesPerTexel(format) * 5) : bytes;

    static void SplitDepthStencil(GpuFormat format, ReadOnlySpan<byte> interleaved, Span<byte> planar)
    {
        if (format == GpuFormat.Depth24UnormStencil8)
        {
            DepthStencilLayout.Split24(interleaved, planar);
        }
        else
        {
            DepthStencilLayout.Split(interleaved, planar);
        }
    }

    static void JoinDepthStencil(GpuFormat format, ReadOnlySpan<byte> planar, Span<byte> interleaved)
    {
        if (format == GpuFormat.Depth24UnormStencil8)
        {
            DepthStencilLayout.Join24(planar, interleaved);
        }
        else
        {
            DepthStencilLayout.Join(planar, interleaved);
        }
    }

    public override void ReadTexture(GpuTexture texture, in TextureRegion region, Span<byte> destination)
    {
        ThrowIfLost();
        var t = (VulkanTexture)GpuChecks.Use(this, texture, nameof(texture));
        if ((t.Usage & TextureUsage.CopySource) == 0 || t.SampleCount != 1)
        {
            throw new ArgumentException("reading needs a single-sample texture created with TextureUsage.CopySource", nameof(texture));
        }

        GpuChecks.Box(t, region, nameof(region));
        var expected = checked((ulong)region.Width * region.Height * region.Depth * BytesPerTexel(t.Format));
        if ((ulong)destination.Length != expected)
        {
            throw new ArgumentException($"expected a destination of {expected} bytes, got {destination.Length}", nameof(destination));
        }

        if (expected == 0)
        {
            return;
        }

        var st = AcquireStaging(ReadStagingBytes(t.Format, expected), true);
        var enc = (VulkanEncoder)BeginCommands();
        enc.CopyTextureToRaw(t, region, st.Buffer);
        FinishReadback(enc, st, destination, t.Format);
    }

    // ---- occlusion queries ----

    public override GpuOcclusionQuerySet CreateOcclusionQuerySet(uint count)
    {
        ThrowIfLost();
        if (!_caps.OcclusionQueries)
        {
            throw new GpuUnsupportedException($"{Adapter.Name} has no occlusion queries", nameof(GpuCapabilities.OcclusionQueries), "occlusion queries");
        }

        if (count == 0 || count > 8192)
        {
            throw new ArgumentOutOfRangeException(nameof(count), "a query set holds 1 to 8192 queries");
        }

        var ci = new VkQueryPoolCreateInfo { queryType = VkQueryType.Occlusion, queryCount = count };
        VkQueryPool pool;
        Check(Fns.vkCreateQueryPool(Handle, &ci, null, &pool), "vkCreateQueryPool");
        Own(VkObjectType.QueryPool, (ulong)pool.Value);
        Fns.vkResetQueryPool(Handle, pool, 0, count);
        return Track(new VulkanOcclusionQuerySet(this, pool, count));
    }

    public override bool TryReadOcclusionQueries(GpuOcclusionQuerySet queries, uint first, Span<ulong> results)
    {
        ThrowIfLost();
        var s = (VulkanOcclusionQuerySet)GpuChecks.Use(this, queries, nameof(queries));
        if ((ulong)first + (ulong)results.Length > s.Count)
        {
            throw new ArgumentOutOfRangeException(nameof(results), "read extends past the end of the query set");
        }

        if (results.IsEmpty)
        {
            return true;
        }

        // A query that was recorded again still holds its old answer until the GPU gets to the reset, so the submission decides.
        Poll();
        for (var i = 0; i < results.Length; i++)
        {
            var serial = s.Serials[first + i];
            if (serial == 0 || serial > CompletedSerial)
            {
                return false;
            }
        }

        fixed (ulong* data = results)
        {
            var r = Fns.vkGetQueryPoolResults(Handle, s.Handle, first, (uint)results.Length, (nuint)(results.Length * 8), data, 8, VkQueryResultFlagBits._64 | VkQueryResultFlagBits.Wait);
            Check(r, "vkGetQueryPoolResults");
        }

        return true;
    }
}

internal sealed unsafe class VulkanOcclusionQuerySet : GpuOcclusionQuerySet, IRetirable
{
    readonly VulkanDevice _dev;

    internal override GpuDevice? OwnerDevice => _dev;
    public readonly VkQueryPool Handle;

    /// <summary>Per query, the submission that last wrote it: 0 never, <see cref="ulong.MaxValue"/> recorded and not yet submitted.</summary>
    public readonly ulong[] Serials;

    public VulkanOcclusionQuerySet(VulkanDevice dev, VkQueryPool handle, uint count)
    {
        _dev = dev;
        Handle = handle;
        Count = count;
        Serials = new ulong[count];
    }

    public override void Dispose()
    {
        if (!IsDisposed)
        {
            MarkDisposed();
            _dev.Retire(this);
        }
    }

    public void DestroyNow() => _dev.Fns.vkDestroyQueryPool(_dev.Handle, Handle, null);
}
