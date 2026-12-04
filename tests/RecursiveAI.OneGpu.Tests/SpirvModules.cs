using System.Runtime.InteropServices;
using System.Text;

namespace RecursiveAI.OneGpu.Tests;

/// <summary>Builds small SPIR-V modules by hand for the module checker and shader-creation tests.</summary>
internal sealed class SpirvModules
{
    readonly List<uint> _words = [];

    public const int OpName = 5;
    public const int OpMemoryModel = 14;
    public const int OpEntryPoint = 15;
    public const int OpExecutionMode = 16;
    public const int OpCapability = 17;
    public const int OpExtension = 10;
    public const int OpTypeVoid = 19;
    public const int OpTypeFunction = 33;
    public const int OpFunction = 54;
    public const int OpFunctionEnd = 56;
    public const int OpLabel = 248;
    public const int OpReturn = 253;

    public static uint Inst(int op, params uint[] operands) => ((uint)(operands.Length + 1) << 16) | (uint)op;

    public static uint[] Str(string s)
    {
        var bytes = Encoding.UTF8.GetBytes(s);
        var words = new uint[(bytes.Length / 4) + 1];
        MemoryMarshal.AsBytes(words.AsSpan())[..bytes.Length].Clear();
        bytes.CopyTo(MemoryMarshal.AsBytes(words.AsSpan()));
        return words;
    }

    public SpirvModules Add(int op, params uint[] operands)
    {
        _words.Add(Inst(op, operands));
        _words.AddRange(operands);
        return this;
    }

    public SpirvModules Raw(params uint[] words)
    {
        _words.AddRange(words);
        return this;
    }

    /// <summary>The module as bytes with the given header fields.</summary>
    public byte[] ToBytes(uint bound, uint version = 0x00010500, uint schema = 0, uint magic = 0x07230203)
    {
        var all = new uint[5 + _words.Count];
        all[0] = magic;
        all[1] = version;
        all[2] = 0;
        all[3] = bound;
        all[4] = schema;
        _words.CopyTo(all, 5);
        return MemoryMarshal.AsBytes(all.AsSpan()).ToArray();
    }

    /// <summary>
    /// A compute module with one entry point: ids 1 (function), 2 (void), 3 (function type), 4 (label). <paramref name="capabilities"/> are
    /// declared after Shader; <paramref name="localSizeX"/> is the workgroup size in X.
    /// </summary>
    public static byte[] Compute(string entry = "main", uint localSizeX = 64, uint[]? capabilities = null, string[]? extensions = null, uint model = 5, uint memoryModel = 1)
    {
        var m = new SpirvModules().Add(OpCapability, 1);
        foreach (var c in capabilities ?? [])
        {
            m.Add(OpCapability, c);
        }

        foreach (var e in extensions ?? [])
        {
            m.Add(OpExtension, Str(e));
        }

        m.Add(OpMemoryModel, 0, memoryModel)
            .Add(OpEntryPoint, [model, 1, .. Str(entry)])
            .Add(OpExecutionMode, 1, 17, localSizeX, 1, 1)
            .Add(OpTypeVoid, 2)
            .Add(OpTypeFunction, 3, 2)
            .Add(OpFunction, 2, 1, 0, 3)
            .Add(OpLabel, 4)
            .Add(OpReturn)
            .Add(OpFunctionEnd);
        return m.ToBytes(5);
    }

    /// <summary>
    /// A compute module that declares one cooperative matrix type of 32-bit floats, <paramref name="rows"/> by <paramref name="columns"/>, of
    /// the given <paramref name="use"/> (0 A, 1 B, 2 accumulator) and subgroup scope. Ids: 1 function, 2 void, 3 function type, 4 label,
    /// 5 float, 6 uint, 7 scope, 8 rows, 9 columns, 10 use, 11 the matrix type.
    /// </summary>
    public static byte[] CooperativeMatrix(uint rows, uint columns, uint use)
    {
        var m = new SpirvModules().Add(OpCapability, 1).Add(OpCapability, 6022).Add(OpCapability, 5345)
            .Add(OpExtension, Str("SPV_KHR_cooperative_matrix")).Add(OpExtension, Str("SPV_KHR_vulkan_memory_model"))
            .Add(OpMemoryModel, 0, 3)
            .Add(OpEntryPoint, [5u, 1, .. Str("main")]).Add(OpExecutionMode, 1, 17, 32, 1, 1)
            .Add(OpTypeVoid, 2).Add(OpTypeFunction, 3, 2).Add(22, 5, 32).Add(21, 6, 32, 0)
            .Add(43, 6, 7, 3).Add(43, 6, 8, rows).Add(43, 6, 9, columns).Add(43, 6, 10, use)
            .Add(4456, 11, 5, 7, 8, 9, 10)
            .Add(OpFunction, 2, 1, 0, 3).Add(OpLabel, 4).Add(OpReturn).Add(OpFunctionEnd);
        return m.ToBytes(12);
    }
}
