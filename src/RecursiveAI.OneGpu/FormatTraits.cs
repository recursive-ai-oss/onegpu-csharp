namespace RecursiveAI.OneGpu;

/// <summary>What kind of values a format holds.</summary>
internal static class FormatTraits
{
    internal static bool HasDepth(GpuFormat f) => f is GpuFormat.Depth32Float or GpuFormat.Depth32FloatStencil8 or GpuFormat.Depth16Unorm or GpuFormat.Depth24UnormStencil8;

    internal static bool HasStencil(GpuFormat f) => f is GpuFormat.Depth32FloatStencil8 or GpuFormat.Depth24UnormStencil8 or GpuFormat.Stencil8;

    internal static bool HasDepthAndStencil(GpuFormat f) => HasDepth(f) && HasStencil(f);

    internal static bool IsUnsignedInteger(GpuFormat f) => f is GpuFormat.R8Uint or GpuFormat.Rg8Uint or GpuFormat.Rgba8Uint or GpuFormat.R16Uint or GpuFormat.Rg16Uint
        or GpuFormat.Rgba16Uint or GpuFormat.R32Uint or GpuFormat.Rg32Uint or GpuFormat.Rgba32Uint or GpuFormat.Rgb10A2Uint;

    internal static bool IsSignedInteger(GpuFormat f) => f is GpuFormat.R8Sint or GpuFormat.Rg8Sint or GpuFormat.Rgba8Sint or GpuFormat.R16Sint or GpuFormat.Rg16Sint
        or GpuFormat.Rgba16Sint or GpuFormat.R32Sint or GpuFormat.Rg32Sint or GpuFormat.Rgba32Sint;

    internal static bool IsInteger(GpuFormat f) => IsUnsignedInteger(f) || IsSignedInteger(f);
}
