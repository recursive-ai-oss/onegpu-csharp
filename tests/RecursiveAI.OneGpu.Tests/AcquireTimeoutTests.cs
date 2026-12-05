namespace RecursiveAI.OneGpu.Tests;

public sealed class AcquireTimeoutTests
{
    sealed class FakeSwapchain : GpuSwapchain
    {
        public override uint Width => 1;

        public override uint Height => 1;

        public override GpuFormat Format => GpuFormat.Rgba8Unorm;

        public override int ImageCount => 2;

        public override void Resize(uint width, uint height)
        {
        }

        public override AcquireStatus TryAcquire(out GpuTexture backbuffer)
        {
            backbuffer = null!;
            return AcquireStatus.Skipped;
        }

        public override void Present()
        {
        }

        public override void Dispose()
        {
        }
    }

    [Fact]
    public void TheTimeoutIsAtMostSixtySecondsAndReadsBackWhatIsUsed()
    {
        var sc = new FakeSwapchain();
        Assert.Equal(TimeSpan.FromSeconds(2), sc.AcquireTimeout);
        sc.AcquireTimeout = TimeSpan.FromMilliseconds(750);
        Assert.Equal(TimeSpan.FromMilliseconds(750), sc.AcquireTimeout);
        sc.AcquireTimeout = TimeSpan.FromSeconds(120);
        Assert.Equal(TimeSpan.FromSeconds(60), sc.AcquireTimeout);
    }
}
