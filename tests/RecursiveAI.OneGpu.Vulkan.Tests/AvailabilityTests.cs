using RecursiveAI.OneGpu.Metal;
using RecursiveAI.OneGpu.Vulkan;

namespace RecursiveAI.OneGpu.Vulkan.Tests;

/// <summary>
/// <c>IsAvailable</c> says what <c>CreateDevice</c> then does. None of these skip: a machine with a loader and no driver is where
/// the two used to differ.
/// </summary>
public sealed class AvailabilityTests
{
    [Fact]
    public void TheSelectedBackendIsAvailableExactlyWhenADeviceCanBeMade()
    {
        var available = GpuBackends.IsAvailable;
        var reason = GpuBackends.UnavailableReason;
        Assert.Equal(CanCreate(() => GpuBackends.CreateDevice()), available);
        Assert.Equal(available, reason.Length == 0);

        // A device made or refused in between changes nothing.
        Assert.Equal(available, GpuBackends.IsAvailable);
        Assert.Equal(reason, GpuBackends.UnavailableReason);
    }

    [Fact]
    public void EachNativeBackendAgreesWithItsOwnCreateDevice()
    {
        var vulkan = VulkanGpu.IsAvailable;
        Assert.Equal(CanCreate(() => VulkanGpu.CreateDevice()), vulkan);

        var metal = MetalGpu.IsAvailable;
        Assert.Equal(CanCreate(() => MetalGpu.CreateDevice()), metal);
    }

    [Fact]
    public async Task EveryThreadGetsTheSameAnswerWhileDevicesAreMade()
    {
        var expected = GpuBackends.IsAvailable;
        var answers = await Task.WhenAll(Enumerable.Range(0, 8).Select(i => Task.Run(() =>
        {
            var all = true;
            for (var n = 0; n < 50; n++)
            {
                all &= GpuBackends.IsAvailable == expected;
            }

            return all && (i > 1 || CanCreate(() => GpuBackends.CreateDevice()) == expected);
        })));
        Assert.All(answers, Assert.True);
    }

    static bool CanCreate(Func<GpuDevice> create)
    {
        try
        {
            create().Dispose();
            return true;
        }
        catch (GpuUnsupportedException)
        {
            return false;
        }
    }
}
