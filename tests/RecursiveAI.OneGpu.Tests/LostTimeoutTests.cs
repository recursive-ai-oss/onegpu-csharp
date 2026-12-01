namespace RecursiveAI.OneGpu.Tests;

/// <summary>How the no-progress limit is chosen: the option, else ONEGPU_DEVICE_LOST_TIMEOUT, else ten seconds.</summary>
[Collection("environment")]
public sealed class LostTimeoutTests
{
    static TimeSpan Resolve(string? variable, TimeSpan? option = null, AdapterKind kind = AdapterKind.Other)
    {
        var old = Environment.GetEnvironmentVariable("ONEGPU_DEVICE_LOST_TIMEOUT");
        Environment.SetEnvironmentVariable("ONEGPU_DEVICE_LOST_TIMEOUT", variable);
        try
        {
            return GpuDevice.ResolveLostTimeout(option, kind);
        }
        finally
        {
            Environment.SetEnvironmentVariable("ONEGPU_DEVICE_LOST_TIMEOUT", old);
        }
    }

    [Fact]
    public void WithNothingSetTheLimitIsTenSeconds() => Assert.Equal(TimeSpan.FromSeconds(10), Resolve(null));

    [Theory]
    [InlineData(AdapterKind.Discrete)]
    [InlineData(AdapterKind.Integrated)]
    [InlineData(AdapterKind.Virtual)]
    [InlineData(AdapterKind.Other)]
    public void HardwareDefaultsToTenSeconds(AdapterKind kind) => Assert.Equal(TimeSpan.FromSeconds(10), Resolve(null, null, kind));

    [Fact]
    public void SoftwareDefaultsToNoLimit() => Assert.Equal(Timeout.InfiniteTimeSpan, Resolve(null, null, AdapterKind.Software));

    [Fact]
    public void OptionAndVariableOverrideTheSoftwareDefault()
    {
        Assert.Equal(TimeSpan.FromSeconds(2), Resolve(null, TimeSpan.FromSeconds(2), AdapterKind.Software));
        Assert.Equal(TimeSpan.FromSeconds(7), Resolve("7", null, AdapterKind.Software));
    }

    [Theory]
    [InlineData("3", 3000)]
    [InlineData("0.5", 500)]
    [InlineData(" 25 ", 25000)]
    public void TheVariableIsInSeconds(string text, int milliseconds) => Assert.Equal(TimeSpan.FromMilliseconds(milliseconds), Resolve(text));

    [Theory]
    [InlineData("0")]
    [InlineData("inf")]
    [InlineData("INF")]
    public void ZeroOrInfMeansNoLimit(string text) => Assert.Equal(Timeout.InfiniteTimeSpan, Resolve(text));

    [Fact]
    public void TheOptionWinsOverTheVariable() => Assert.Equal(TimeSpan.FromSeconds(2), Resolve("30", TimeSpan.FromSeconds(2)));

    [Fact]
    public void ANonNumberIsRejectedByName()
    {
        var e = Assert.Throws<GpuUnsupportedException>(() => Resolve("soon"));
        Assert.Contains("ONEGPU_DEVICE_LOST_TIMEOUT", e.Message);
    }
}
