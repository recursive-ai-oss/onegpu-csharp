namespace RecursiveAI.OneGpu;

/// <summary>What a stencil test does to the stored stencil value.</summary>
public enum StencilOperation
{
    /// <summary>Leave the value.</summary>
    Keep,
    /// <summary>Set it to 0.</summary>
    Zero,
    /// <summary>Set it to the reference value (<see cref="GpuRenderPass.SetStencilReference"/>).</summary>
    Replace,
    /// <summary>Add 1, stopping at the largest value.</summary>
    IncrementClamp,
    /// <summary>Subtract 1, stopping at 0.</summary>
    DecrementClamp,
    /// <summary>Flip every bit.</summary>
    Invert,
    /// <summary>Add 1, wrapping to 0.</summary>
    IncrementWrap,
    /// <summary>Subtract 1, wrapping to the largest value.</summary>
    DecrementWrap,
}

/// <summary>The stencil test of one face. A fragment passes when <c>(reference &amp; ReadMask) op (stored &amp; ReadMask)</c> is true.</summary>
public readonly record struct StencilFaceState
{
    /// <summary>Creates a face that always passes, keeps the stored value and uses all eight bits.</summary>
    public StencilFaceState()
    {
        Compare = CompareFunction.Always;
        ReadMask = 0xFF;
        WriteMask = 0xFF;
    }

    /// <summary>The comparison of the reference value with the stored value.</summary>
    public CompareFunction Compare { get; init; }

    /// <summary>Applied when the stencil test fails.</summary>
    public StencilOperation FailOperation { get; init; }

    /// <summary>Applied when the stencil test passes and the depth test fails.</summary>
    public StencilOperation DepthFailOperation { get; init; }

    /// <summary>Applied when both tests pass.</summary>
    public StencilOperation PassOperation { get; init; }

    /// <summary>Bits of the reference and stored values that are compared.</summary>
    public byte ReadMask { get; init; }

    /// <summary>Bits of the stored value that operations may change.</summary>
    public byte WriteMask { get; init; }
}

/// <summary>Stencil testing of a graphics pipeline.</summary>
public readonly record struct StencilState
{
    /// <summary>Creates a state whose two faces always pass and change nothing.</summary>
    public StencilState()
    {
        Front = new StencilFaceState();
        Back = new StencilFaceState();
    }

    /// <summary>The test for front-facing triangles, and for points and lines.</summary>
    public StencilFaceState Front { get; init; }

    /// <summary>The test for back-facing triangles.</summary>
    public StencilFaceState Back { get; init; }
}

/// <summary>Where one channel of a sampled texture view takes its value from.</summary>
public enum ComponentSource
{
    /// <summary>The same channel of the texture.</summary>
    Identity,
    /// <summary>The constant 0.</summary>
    Zero,
    /// <summary>The constant 1.</summary>
    One,
    /// <summary>The texture's red channel.</summary>
    Red,
    /// <summary>The texture's green channel.</summary>
    Green,
    /// <summary>The texture's blue channel.</summary>
    Blue,
    /// <summary>The texture's alpha channel.</summary>
    Alpha,
}

/// <summary>
/// Rearranges the channels a shader reads from a texture. The default is the identity. A luminance texture, for example, is an
/// <c>R8Unorm</c> texture seen as <c>(Red, Red, Red, One)</c>. Applies to sampled bindings only.
/// </summary>
/// <param name="R">Source of the red channel.</param>
/// <param name="G">Source of the green channel.</param>
/// <param name="B">Source of the blue channel.</param>
/// <param name="A">Source of the alpha channel.</param>
public readonly record struct TextureSwizzle(ComponentSource R, ComponentSource G, ComponentSource B, ComponentSource A);

/// <summary>A clear value for an integer color target, one 32-bit pattern per channel (two's complement for signed formats).</summary>
/// <param name="R">Red.</param>
/// <param name="G">Green.</param>
/// <param name="B">Blue.</param>
/// <param name="A">Alpha.</param>
public readonly record struct GpuClearInteger(uint R, uint G, uint B, uint A);

/// <summary>What a device can do with a texture format. All false and no sample counts when the device cannot create such a texture.</summary>
/// <param name="Sampled">Shaders can read it through a texture binding.</param>
/// <param name="Filterable">It can be sampled with linear filtering, and <see cref="GpuCommandEncoder.GenerateMips(GpuTexture)"/> and linear blits can read it.</param>
/// <param name="Renderable">It can be a color, depth or stencil attachment.</param>
/// <param name="Blendable">Pipelines can blend into it.</param>
/// <param name="Storage">Shaders can write it through a storage binding.</param>
/// <param name="BlitSource">A blit can read it.</param>
/// <param name="BlitDestination">A blit can write it.</param>
/// <param name="SampleCounts">The sample counts a render target of this format can have, as a bit set of the counts themselves (1 | 2 | 4 | 8).</param>
public readonly record struct GpuFormatCapabilities(
    bool Sampled,
    bool Filterable,
    bool Renderable,
    bool Blendable,
    bool Storage,
    bool BlitSource,
    bool BlitDestination,
    uint SampleCounts);

/// <summary>One texel position in a texture: the corner where a copy lands.</summary>
/// <param name="MipLevel">Mip level.</param>
/// <param name="Layer">Array layer (cube face index for cube textures); 0 for 3D textures.</param>
/// <param name="X">Left edge in texels.</param>
/// <param name="Y">Top edge in texels.</param>
/// <param name="Z">Front slice of a 3D texture; 0 otherwise.</param>
public readonly record struct TextureLocation(uint MipLevel, uint Layer, uint X, uint Y, uint Z = 0);

/// <summary>A set of occlusion queries. Each answers whether any sample passed the depth and stencil tests between its begin and end.</summary>
public abstract class GpuOcclusionQuerySet : GpuObject
{
    /// <summary>Number of queries.</summary>
    public uint Count { get; protected init; }
}
