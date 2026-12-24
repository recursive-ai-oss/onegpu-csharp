using RecursiveAI.OneGpu.Vulkan.Interop;

namespace RecursiveAI.OneGpu.Vulkan.Tests;

public class BackendChoiceTests
{
    [Theory]
    // On Apple's platforms: Metal, unless only Vulkan works.
    [InlineData(null, true, true, true, GpuBackend.Metal)]
    [InlineData(null, true, true, false, GpuBackend.Metal)]
    [InlineData(null, true, false, true, GpuBackend.Vulkan)]
    [InlineData("auto", true, false, true, GpuBackend.Vulkan)]
    [InlineData("", true, false, true, GpuBackend.Vulkan)]
    [InlineData(null, true, false, false, GpuBackend.Metal)]
    // Elsewhere: Vulkan, working or not.
    [InlineData(null, false, false, true, GpuBackend.Vulkan)]
    [InlineData(null, false, false, false, GpuBackend.Vulkan)]
    [InlineData("auto", false, false, false, GpuBackend.Vulkan)]
    // A backend that is named is never replaced.
    [InlineData("metal", true, false, true, GpuBackend.Metal)]
    [InlineData("Metal", false, false, true, GpuBackend.Metal)]
    [InlineData("vulkan", true, true, false, GpuBackend.Vulkan)]
    [InlineData("VULKAN", false, false, false, GpuBackend.Vulkan)]
    public void AutomaticChoiceLandsOnABackendThatWorks(string? setting, bool apple, bool metal, bool vulkan, GpuBackend expected) =>
        Assert.Equal(expected, GpuBackends.Choose(setting, browser: false, apple, () => metal, () => vulkan));

    [Fact]
    public void ABrowserAlwaysUsesWebGpu() =>
        Assert.Equal(GpuBackend.WebGpu, GpuBackends.Choose("vulkan", browser: true, apple: false, () => false, () => false));

    [Fact]
    public void ALibraryThatIsNotAVulkanLoaderIsPassedOver()
    {
        var library = OperatingSystem.IsWindows() ? Path.Combine(Environment.SystemDirectory, "version.dll")
            : OperatingSystem.IsMacOS() ? "/usr/lib/libSystem.B.dylib" : "libc.so.6";
        VulkanLoader.Candidate[] candidates = [new(library, OperatingSystem.IsWindows() ? System.Runtime.InteropServices.DllImportSearchPath.System32 : null)];
        Assert.False(VulkanLoader.TryLoadFirst(candidates, out _));
    }
}
