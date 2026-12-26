// Small shaders for the fixed-function tests: a triangle over the whole target, with color and depth from push constants or vertices.

struct PushData
{
    float4 Color;
    float4 Params; // x: depth
};

[[vk::push_constant]] ConstantBuffer<PushData> Push;

[[vk::binding(0, 0)]] Texture2D Tex;
[[vk::binding(1, 0)]] SamplerState Smp;

struct VsOut
{
    float4 Pos : SV_Position;
    [[vk::location(0)]] float4 Color : TEXCOORD0;
};

float4 Cover(uint id)
{
    float2 p = float2((id << 1) & 2, id & 2);
    return float4(p * 2.0 - 1.0, Push.Params.x, 1.0);
}

[shader("vertex")]
float4 VSCover(uint id : SV_VertexID) : SV_Position
{
    return Cover(id);
}

[shader("vertex")]
float4 VSPosition([[vk::location(0)]] float2 pos : POSITION) : SV_Position
{
    return float4(pos, 0.0, 1.0);
}

[shader("vertex")]
VsOut VSFloat(uint id : SV_VertexID, [[vk::location(0)]] float4 value : TEXCOORD0)
{
    VsOut o;
    o.Pos = Cover(id);
    o.Color = value * Push.Color;
    return o;
}

[shader("vertex")]
VsOut VSSigned(uint id : SV_VertexID, [[vk::location(0)]] int4 value : TEXCOORD0)
{
    VsOut o;
    o.Pos = Cover(id);
    o.Color = float4(value) * Push.Color;
    return o;
}

[shader("vertex")]
VsOut VSUnsigned(uint id : SV_VertexID, [[vk::location(0)]] uint4 value : TEXCOORD0)
{
    VsOut o;
    o.Pos = Cover(id);
    o.Color = float4(value) * Push.Color;
    return o;
}

[shader("pixel")]
float4 PSColor() : SV_Target
{
    return Push.Color;
}

[shader("pixel")]
float4 PSVarying(VsOut i) : SV_Target
{
    return i.Color;
}

[shader("pixel")]
float4 PSSample() : SV_Target
{
    return Tex.Sample(Smp, float2(0.5, 0.5));
}
