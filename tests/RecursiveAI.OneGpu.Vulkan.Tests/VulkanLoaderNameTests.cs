using System.Runtime.InteropServices;
using RecursiveAI.OneGpu.Vulkan.Interop;

namespace RecursiveAI.OneGpu.Vulkan.Tests;

public class VulkanLoaderNameTests
{
    const string System32 = @"C:\Windows\system32";

    static string[] Windows(string? custom) =>
        [.. VulkanLoader.Candidates(custom, windows: true, macOS: false, System32).Select(c => c.Library)];

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData(@".\vulkan-1.dll")]
    [InlineData(@"..\vulkan-1.dll")]
    [InlineData(@"sdk\vulkan-1.dll")]
    [InlineData("sdk/vulkan-1.dll")]
    [InlineData(@"C:vulkan-1.dll")]
    [InlineData(@"\sdk\vulkan-1.dll")]
    [InlineData("/sdk/vulkan-1.dll")]
    public void WindowsNeverLoadsARelativePath(string? custom) =>
        Assert.Equal([System32 + @"\vulkan-1.dll"], Windows(custom));

    [Fact]
    public void WindowsLooksForABareNameInTheSystemDirectoryOnly() =>
        Assert.Equal([System32 + @"\other.dll", System32 + @"\vulkan-1.dll"], Windows("other.dll"));

    [Theory]
    [InlineData(@"D:\sdk\vulkan-1.dll", @"D:\sdk\vulkan-1.dll")]
    [InlineData("d:/sdk/vulkan-1.dll", @"d:\sdk\vulkan-1.dll")]
    [InlineData(@"\\server\share\vulkan-1.dll", @"\\server\share\vulkan-1.dll")]
    public void WindowsLoadsAFullPathBeforeTheSystemLoader(string custom, string loaded) =>
        Assert.Equal([loaded, System32 + @"\vulkan-1.dll"], Windows(custom));

    [Fact]
    public void WindowsTakesDependenciesFromTheLoadersFolderAndTheSystemDirectoryOnly() =>
        Assert.Equal(
            [DllImportSearchPath.UseDllDirectoryForDependencies | DllImportSearchPath.System32, DllImportSearchPath.System32],
            VulkanLoader.Candidates(@"D:\sdk\vulkan-1.dll", windows: true, macOS: false, System32).Select(c => c.Search!.Value));

    [Fact]
    public void OtherSystemsKeepTheNameAsGiven()
    {
        Assert.Equal(["sdk/loader.so", "libvulkan.so.1", "libvulkan.so"],
            VulkanLoader.Candidates("sdk/loader.so", windows: false, macOS: false, "").Select(c => c.Library));
        Assert.Equal(["libvulkan.1.dylib", "libMoltenVK.dylib"],
            VulkanLoader.Candidates(null, windows: false, macOS: true, "").Select(c => c.Library));
    }
}
