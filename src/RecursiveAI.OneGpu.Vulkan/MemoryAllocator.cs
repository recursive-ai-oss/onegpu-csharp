using RecursiveAI.OneGpu.Vulkan.Interop;

namespace RecursiveAI.OneGpu.Vulkan;

/// <summary>A sub-range of a device memory block.</summary>
internal unsafe struct MemoryAllocation
{
    public VkDeviceMemory Memory;
    public ulong Offset;
    public ulong Size;
    public byte* Mapped;
    public int Block;
    public int Pool;
}

internal enum MemoryKind
{
    /// <summary>Fast GPU-only memory.</summary>
    DeviceLocal,

    /// <summary>CPU-writable memory for uploads.</summary>
    Upload,

    /// <summary>CPU-readable memory (cached when available) for readback.</summary>
    Readback,
}

/// <summary>
/// First-fit sub-allocator over large memory blocks, one set of blocks per Vulkan memory type.
/// Vulkan limits the number of allocations (maxMemoryAllocationCount), so resources share blocks.
/// </summary>
internal sealed unsafe class MemoryAllocator
{
    // Shared blocks start small and double with each one a memory type needs, up to MaxBlockSize: a small app that only ever stages a few
    // megabytes of uploads holds a few megabytes, not a 64 MB block per memory type (the driver keeps host-visible blocks resident).
    const ulong FirstBlockSize = 4UL << 20;
    const ulong MaxBlockSize = 64UL << 20;
    const ulong DedicatedThreshold = 16UL << 20;

    sealed class Block
    {
        public VkDeviceMemory Memory;
        public ulong Size;
        public byte* Mapped;
        public List<(ulong Offset, ulong Size)> Free = [];
        public bool InUse;

        /// <summary>Made for many resources (as opposed to one large resource), so it stays for reuse.</summary>
        public bool Shared;
        public int EmptyChecks;
    }

    readonly VulkanDevice _device;
    readonly List<Block>[] _pools;
    readonly VkPhysicalDeviceMemoryProperties _props;
    readonly ulong _granularity;

    /// <summary>Bytes of device memory held from the driver, all memory types.</summary>
    public ulong ReservedBytes { get; private set; }

    /// <summary>Bytes handed out to live resources (alignment padding included).</summary>
    public ulong UsedBytes { get; private set; }

    /// <summary>Number of live sub-allocations.</summary>
    public int Allocations { get; private set; }

    /// <summary>
    /// The largest single allocation the device can ever grant: the driver's own limit, further capped by the biggest device-local memory
    /// heap, because a request above its heap is invalid however much is free (VUID-vkAllocateMemory-pAllocateInfo-01713).
    /// </summary>
    public ulong LargestAllocation { get; }

    public MemoryAllocator(VulkanDevice device, in VkPhysicalDeviceMemoryProperties props, ulong bufferImageGranularity, ulong driverMaxAllocation)
    {
        _device = device;
        _props = props;
        ulong local = 0, any = 0;
        for (var i = 0; i < props.memoryTypeCount; i++)
        {
            var heap = props.memoryHeaps[(int)props.memoryTypes[i].heapIndex].size;
            any = Math.Max(any, heap);
            if ((props.memoryTypes[i].propertyFlags & VkMemoryPropertyFlagBits.DeviceLocal) != 0)
            {
                local = Math.Max(local, heap);
            }
        }

        var limit = local != 0 ? local : any;
        LargestAllocation = driverMaxAllocation != 0 ? Math.Min(driverMaxAllocation, limit) : limit;
        _granularity = Math.Max(bufferImageGranularity, 1);
        _pools = new List<Block>[props.memoryTypeCount];
        for (var i = 0; i < _pools.Length; i++)
        {
            _pools[i] = [];
        }
    }

    VkMemoryPropertyFlagBits Flags(uint i) => _props.memoryTypes[(int)i].propertyFlags;

    uint PickType(uint typeBits, MemoryKind kind)
    {
        // Preference lists, most to least wanted. Upload and readback memory must be host-visible and coherent so no flushes are needed.
        var coherent = VkMemoryPropertyFlagBits.HostVisible | VkMemoryPropertyFlagBits.HostCoherent;
        VkMemoryPropertyFlagBits[] wants = kind switch
        {
            MemoryKind.DeviceLocal => [VkMemoryPropertyFlagBits.DeviceLocal, 0],
            MemoryKind.Upload => [coherent, coherent | VkMemoryPropertyFlagBits.DeviceLocal],
            _ => [coherent | VkMemoryPropertyFlagBits.HostCached, coherent],
        };
        foreach (var want in wants)
        {
            for (uint i = 0; i < _props.memoryTypeCount; i++)
            {
                if ((typeBits & (1u << (int)i)) != 0 && (Flags(i) & want) == want)
                {
                    return i;
                }
            }
        }

        throw new GpuUnsupportedException("no suitable memory type for the requested resource");
    }

    static ulong AlignUp(ulong v, ulong a) => (v + a - 1) / a * a;

    public MemoryAllocation Allocate(in VkMemoryRequirements req, MemoryKind kind)
    {
        var type = PickType(req.memoryTypeBits, kind);
        var heapSize = _props.memoryHeaps[(int)_props.memoryTypes[(int)type].heapIndex].size;
        if (req.size > heapSize || (req.size > LargestAllocation && kind == MemoryKind.DeviceLocal))
        {
            // Refused here, before the driver: a request above its heap is invalid no matter how much memory is free, and the alignment
            // arithmetic below would wrap for sizes near 2^64.
            throw new GpuOutOfMemoryException($"a resource of {req.size} bytes is larger than the memory heap it needs ({heapSize} bytes)", req.size);
        }

        var pool = _pools[type];
        var align = Math.Max(req.alignment, _granularity);
        var size = AlignUp(req.size, align);
        var host = (Flags(type) & VkMemoryPropertyFlagBits.HostVisible) != 0;

        if (size < DedicatedThreshold)
        {
            for (var b = 0; b < pool.Count; b++)
            {
                if (pool[b].InUse && TryCarve(pool[b], size, align, out var off))
                {
                    UsedBytes += size;
                    Allocations++;
                    return Make(pool[b], b, (int)type, off, size);
                }
            }
        }

        var shared = size < DedicatedThreshold;
        var blk = NewBlock(type, shared ? Math.Max(NextBlockSize(pool), size) : size, host, shared);
        var slot = pool.FindIndex(b => !b.InUse);
        if (slot < 0)
        {
            pool.Add(blk);
            slot = pool.Count - 1;
        }
        else
        {
            pool[slot] = blk;
        }

        TryCarve(blk, size, align, out var offset);
        UsedBytes += size;
        Allocations++;
        return Make(blk, slot, (int)type, offset, size);
    }

    static MemoryAllocation Make(Block blk, int index, int pool, ulong offset, ulong size) => new()
    {
        Memory = blk.Memory,
        Offset = offset,
        Size = size,
        Mapped = blk.Mapped == null ? null : blk.Mapped + offset,
        Block = index,
        Pool = pool,
    };

    static bool TryCarve(Block blk, ulong size, ulong align, out ulong offset)
    {
        for (var i = 0; i < blk.Free.Count; i++)
        {
            var (fo, fs) = blk.Free[i];
            var start = AlignUp(fo, align);
            var pad = start - fo;
            if (fs < pad + size)
            {
                continue;
            }

            var tail = fs - pad - size;
            if (pad > 0 && tail > 0)
            {
                blk.Free[i] = (fo, pad);
                blk.Free.Insert(i + 1, (start + size, tail));
            }
            else if (pad > 0)
            {
                blk.Free[i] = (fo, pad);
            }
            else if (tail > 0)
            {
                blk.Free[i] = (start + size, tail);
            }
            else
            {
                blk.Free.RemoveAt(i);
            }

            offset = start;
            return true;
        }

        offset = 0;
        return false;
    }

    static ulong NextBlockSize(List<Block> pool)
    {
        var live = 0;
        foreach (var b in pool)
        {
            live += b.InUse && b.Shared ? 1 : 0;
        }

        return live >= 5 ? MaxBlockSize : Math.Min(FirstBlockSize << live, MaxBlockSize);
    }

    Block NewBlock(uint type, ulong size, bool host, bool shared)
    {
        var info = new VkMemoryAllocateInfo { allocationSize = size, memoryTypeIndex = type };
        VkDeviceMemory mem;
        var r = _device.Fns.vkAllocateMemory(_device.Handle, &info, null, &mem);
        if (r is VkResult.ErrorOutOfDeviceMemory or VkResult.ErrorOutOfHostMemory)
        {
            throw new GpuOutOfMemoryException($"device memory allocation of {size} bytes failed", size);
        }

        _device.Check(r, "vkAllocateMemory");
        _device.Own(VkObjectType.DeviceMemory, (ulong)mem.Value);
        byte* mapped = null;
        if (host)
        {
            void* p;
            _device.Check(_device.Fns.vkMapMemory(_device.Handle, mem, 0, ulong.MaxValue, 0, &p), "vkMapMemory");
            mapped = (byte*)p;
        }

        ReservedBytes += size;
        var blk = new Block { Memory = mem, Size = size, Mapped = mapped, InUse = true, Shared = shared };
        blk.Free.Add((0, size));
        return blk;
    }

    public void Free(in MemoryAllocation a)
    {
        var blk = _pools[a.Pool][a.Block];
        UsedBytes -= a.Size;
        Allocations--;
        var list = blk.Free;
        var i = 0;
        while (i < list.Count && list[i].Offset < a.Offset)
        {
            i++;
        }

        list.Insert(i, (a.Offset, a.Size));
        if (i + 1 < list.Count && list[i].Offset + list[i].Size == list[i + 1].Offset)
        {
            list[i] = (list[i].Offset, list[i].Size + list[i + 1].Size);
            list.RemoveAt(i + 1);
        }

        if (i > 0 && list[i - 1].Offset + list[i - 1].Size == list[i].Offset)
        {
            list[i - 1] = (list[i - 1].Offset, list[i - 1].Size + list[i].Size);
            list.RemoveAt(i);
        }

        // A block made just for one large resource goes back to the driver when it empties; shared blocks stay for reuse.
        if (!blk.Shared && list.Count == 1 && list[0].Size == blk.Size)
        {
            _device.Fns.vkFreeMemory(_device.Handle, blk.Memory, null);
            ReservedBytes -= blk.Size;
            blk.InUse = false;
            blk.Free.Clear();
        }
    }

    /// <summary>
    /// Returns shared blocks that have been completely free across two calls to the driver, keeping one block per memory type. A burst of
    /// uploads or a level unload empties blocks; without this they would stay reserved for the life of the device.
    /// </summary>
    public void TrimEmptyBlocks()
    {
        foreach (var pool in _pools)
        {
            var live = 0;
            foreach (var b in pool)
            {
                live += b.InUse ? 1 : 0;
            }

            foreach (var b in pool)
            {
                if (!b.InUse || !b.Shared)
                {
                    continue;
                }

                var empty = b.Free.Count == 1 && b.Free[0].Size == b.Size;
                if (!empty || live <= 1)
                {
                    b.EmptyChecks = 0;
                    continue;
                }

                if (++b.EmptyChecks >= 2)
                {
                    _device.Fns.vkFreeMemory(_device.Handle, b.Memory, null);
                    ReservedBytes -= b.Size;
                    b.InUse = false;
                    b.Free.Clear();
                    live--;
                }
            }
        }
    }

    /// <summary>Returns every shared block that has nothing carved from it, at once, and reports how many bytes went back.</summary>
    public ulong TrimAllEmpty()
    {
        ulong freed = 0;
        foreach (var pool in _pools)
        {
            foreach (var b in pool)
            {
                if (b.InUse && b.Shared && b.Free.Count == 1 && b.Free[0].Size == b.Size)
                {
                    _device.Fns.vkFreeMemory(_device.Handle, b.Memory, null);
                    ReservedBytes -= b.Size;
                    freed += b.Size;
                    b.InUse = false;
                    b.Free.Clear();
                }
            }
        }

        return freed;
    }

    public void Destroy()
    {
        foreach (var pool in _pools)
        {
            foreach (var b in pool)
            {
                if (b.InUse)
                {
                    _device.Fns.vkFreeMemory(_device.Handle, b.Memory, null);
                }
            }

            pool.Clear();
        }
    }
}
