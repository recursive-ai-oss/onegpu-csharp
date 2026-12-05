using RecursiveAI.OneGpu.Spirv;
using static RecursiveAI.OneGpu.Tests.SpirvModules;

namespace RecursiveAI.OneGpu.Tests;

/// <summary>
/// The SPIR-V module checker that stands between callers and the driver: a well-formed module passes and reports what it declares,
/// and each kind of malformed one is refused with a typed error before any driver could read it.
/// </summary>
public sealed class SpirvValidatorTests
{
    static ArgumentException Refused(byte[] module) => Assert.ThrowsAny<ArgumentException>(() => SpirvValidator.Validate(module));

    [Fact]
    public void AWellFormedComputeModulePassesAndReportsItsEntryPoint()
    {
        var info = SpirvValidator.Validate(Compute("run", 48, [5], ["SPV_KHR_16bit_storage"]));
        var entry = Assert.Single(info.EntryPoints);
        Assert.Equal("run", entry.Name);
        Assert.Equal(5u, entry.ExecutionModel);
        Assert.Equal(48u, entry.LocalSizeX);
        Assert.Equal([1u, 5u], info.Capabilities);
        Assert.Equal(["SPV_KHR_16bit_storage"], info.Extensions);
    }

    [Fact]
    public void ADecoratedWorkgroupSizeConstantGivesTheLocalSize()
    {
        var m = new SpirvModules().Add(OpCapability, 1).Add(OpMemoryModel, 0, 1).Add(OpEntryPoint, [5u, 1, .. Str("main")])
            .Add(71, 10, 11, 25)
            .Add(OpTypeVoid, 2).Add(OpTypeFunction, 3, 2)
            .Add(21, 5, 32, 0).Add(23, 11, 5, 3).Add(43, 5, 7, 16).Add(43, 5, 8, 2).Add(43, 5, 9, 1).Add(44, 11, 10, 7, 8, 9)
            .Add(OpFunction, 2, 1, 0, 3).Add(OpLabel, 4).Add(OpReturn).Add(OpFunctionEnd);
        var info = SpirvValidator.Validate(m.ToBytes(13));
        Assert.Equal((16u, 2u, 1u), (info.EntryPoints[0].LocalSizeX, info.EntryPoints[0].LocalSizeY, info.EntryPoints[0].LocalSizeZ));
    }

    [Fact]
    public void CooperativeMatrixTypesAreReportedWithTheirConstantsResolved()
    {
        var info = SpirvValidator.Validate(CooperativeMatrix(3, 7, 1));
        var m = Assert.Single(info.CooperativeMatrices);
        Assert.Equal(new SpirvCooperativeMatrixType(true, 32, false, -1, 3, 3, 7, 1), m);
    }

    [Fact]
    public void AModuleThatIsOnlyTheHeaderIsRefused()
    {
        var e = Refused(new SpirvModules().ToBytes(1));
        Assert.Contains("OpMemoryModel", e.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void EveryTruncationOfAValidModuleIsRefusedWithoutAnyOtherError()
    {
        var good = Compute();
        for (var cut = 0; cut < good.Length; cut++)
        {
            Assert.True(Throws(good.AsSpan(0, cut).ToArray()), $"a module cut to {cut} bytes was accepted");
        }

        SpirvValidator.Validate(good);
    }

    static bool Throws(byte[] bytes)
    {
        try
        {
            SpirvValidator.Validate(bytes);
            return false;
        }
        catch (ArgumentException)
        {
            return true;
        }
    }

    [Fact]
    public void HeaderFieldsOutsideTheSpecificationAreRefused()
    {
        Assert.Contains("magic", Refused(Compute().AsSpan().ToArray().Select((b, i) => i == 0 ? (byte)0 : b).ToArray()).Message, StringComparison.Ordinal);
        Assert.Contains("version", Refused(PatchHeader(1, 0xFFFFFFFF)).Message, StringComparison.Ordinal);
        Assert.Contains("version", Refused(PatchHeader(1, 0x00020000)).Message, StringComparison.Ordinal);
        Assert.Contains("bound", Refused(PatchHeader(3, 0)).Message, StringComparison.Ordinal);
        Assert.Contains("bound", Refused(PatchHeader(3, uint.MaxValue)).Message, StringComparison.Ordinal);
        Assert.Contains("bound", Refused(PatchHeader(3, SpirvValidator.MaxIdBound)).Message, StringComparison.Ordinal);
        Assert.Contains("schema", Refused(PatchHeader(4, 1)).Message, StringComparison.Ordinal);
    }

    static byte[] PatchHeader(int word, uint value)
    {
        var bytes = Compute();
        System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(bytes.AsSpan())[word] = value;
        return bytes;
    }

    [Fact]
    public void AnIdBoundBelowTheIdsUsedIsRefused() => Assert.Contains("bound", Refused(PatchHeader(3, 3)).Message, StringComparison.Ordinal);

    public static TheoryData<string, byte[], string> Malformed()
    {
        static byte[] Body(Action<SpirvModules> body, uint bound = 8)
        {
            var m = new SpirvModules();
            body(m);
            return m.ToBytes(bound);
        }

        // The sections before the types; `debug` adds instructions that belong between the execution modes and the types.
        static void Prologue(SpirvModules m, Action<SpirvModules>? debug = null)
        {
            m.Add(OpCapability, 1).Add(OpMemoryModel, 0, 1).Add(OpEntryPoint, [5u, 1, .. Str("main")]).Add(OpExecutionMode, 1, 17, 64, 1, 1);
            debug?.Invoke(m);
            m.Add(OpTypeVoid, 2).Add(OpTypeFunction, 3, 2);
        }

        static void Function(SpirvModules m) => m.Add(OpFunction, 2, 1, 0, 3).Add(OpLabel, 4).Add(OpReturn).Add(OpFunctionEnd);

        return new TheoryData<string, byte[], string>
        {
            { "zero word count", Body(m => m.Raw(0)), "word count of 0" },
            { "instruction past the end", Body(m => m.Raw(Inst(OpCapability, 1) + (50u << 16))), "claims" },
            { "unknown opcode", Body(m => m.Raw(Inst(193))), "not defined" },
            { "id defined twice", Body(m => { Prologue(m); m.Add(OpTypeVoid, 2); Function(m); }), "more than once" },
            { "result id past the bound", Body(m => { Prologue(m); m.Add(OpTypeVoid, 40); Function(m); }), "bound" },
            { "result type id 0", Body(m => { Prologue(m); m.Add(43, 0, 5, 1); Function(m); }), "nonzero" },
            { "result type used before defined", Body(m => { Prologue(m); m.Add(43, 6, 5, 1); m.Add(21, 6, 32, 0); Function(m); }), "before it is defined" },
            { "id used but never defined", Body(m => { Prologue(m, d => d.Add(OpName, [7u, .. Str("x")])); Function(m); }), "never defined" },
            { "id used before it is defined", Body(m => { Prologue(m); m.Add(21, 5, 32, 0); m.Add(28, 7, 6, 5); Function(m); }), "before" },
            { "operand missing", Body(m => m.Add(OpCapability)), "missing" },
            { "extra operand", Body(m => m.Add(OpCapability, 1, 1)), "more than its grammar" },
            { "unknown enumerant", Body(m => m.Add(OpCapability, 1).Add(OpMemoryModel, 0, 1).Add(OpEntryPoint, [196u, 1, .. Str("main")])), "not a value" },
            { "unknown capability", Body(m => m.Add(OpCapability, 9999)), "not a value" },
            { "opcode needs a capability that is not declared", Body(m => { Prologue(m); m.Add(35, 6); Function(m); }), "capability" },
            { "unterminated string", Body(m => m.Add(OpCapability, 1).Add(OpMemoryModel, 0, 1).Add(OpEntryPoint, 5, 1, 0x41414141)), "not terminated" },
            { "section order", Body(m => { m.Add(OpCapability, 1).Add(OpMemoryModel, 0, 1).Add(OpCapability, 1); }), "out of order" },
            { "no memory model", Body(m => m.Add(OpCapability, 1)), "OpMemoryModel" },
            { "two memory models", Body(m => m.Add(OpCapability, 1).Add(OpMemoryModel, 0, 1).Add(OpMemoryModel, 0, 1)), "more than one" },
            { "OpenCL memory model needs Kernel", Body(m => m.Add(OpCapability, 1).Add(OpMemoryModel, 0, 2)), "capability" },
            { "function not closed", Body(m => { Prologue(m); m.Add(OpFunction, 2, 1, 0, 3).Add(OpLabel, 4).Add(OpReturn); }), "OpFunctionEnd" },
            { "block without terminator", Body(m => { Prologue(m); m.Add(OpFunction, 2, 1, 0, 3).Add(OpLabel, 4).Add(OpFunctionEnd); }), "terminator" },
            { "instruction outside a function", Body(m => { Prologue(m); m.Add(OpReturn); }), "outside a function" },
            { "instruction after the function section started", Body(m => { Prologue(m); Function(m); m.Add(OpTypeVoid, 5); }), "out of order" },
            { "entry names something that is not a function", Body(m => m.Add(OpCapability, 1).Add(OpMemoryModel, 0, 1).Add(OpEntryPoint, [5u, 2, .. Str("main")]).Add(OpTypeVoid, 2)), "not a function" },
            { "compute entry without a workgroup size", Body(m => m.Add(OpCapability, 1).Add(OpMemoryModel, 0, 1).Add(OpEntryPoint, [5u, 1, .. Str("main")]).Add(OpTypeVoid, 2).Add(OpTypeFunction, 3, 2).Add(OpFunction, 2, 1, 0, 3).Add(OpLabel, 4).Add(OpReturn).Add(OpFunctionEnd)), "workgroup size" },
            { "execution mode on a non entry point", Body(m => { Prologue(m, d => d.Add(OpExecutionMode, 2, 17, 1, 1, 1)); Function(m); }), "not an entry point" },
            { "vector of five", Body(m => { Prologue(m); m.Add(21, 5, 32, 0).Add(23, 6, 5, 5); Function(m); }), "components" },
            { "integer of 7 bits", Body(m => { Prologue(m); m.Add(21, 5, 7, 0); Function(m); }), "OpTypeInt" },
            { "constant of a non-numeric type", Body(m => { Prologue(m); m.Add(43, 2, 5, 1); Function(m); }), "numeric" },
        };
    }

    [Theory]
    [MemberData(nameof(Malformed))]
    public void AMalformedModuleIsRefusedAndTheMessageNamesTheRule(string name, byte[] module, string expected)
    {
        var e = Refused(module);
        Assert.True(e.Message.Contains(expected, StringComparison.Ordinal), $"{name}: expected '{expected}' in '{e.Message}'");
    }

    [Fact]
    public void GlslStd450InstructionsAreCheckedForNumberAndOperandCount()
    {
        static byte[] With(uint number, params uint[] operands)
        {
            var m = new SpirvModules().Add(OpCapability, 1).Add(11, [7u, .. Str("GLSL.std.450")]).Add(OpMemoryModel, 0, 1)
                .Add(OpEntryPoint, [5u, 1, .. Str("main")]).Add(OpExecutionMode, 1, 17, 1, 1, 1)
                .Add(OpTypeVoid, 2).Add(OpTypeFunction, 3, 2).Add(22, 5, 32).Add(43, 5, 6, 0x3F800000)
                .Add(OpFunction, 2, 1, 0, 3).Add(OpLabel, 4).Add(12, [5u, 8, 7, number, .. operands]).Add(OpReturn).Add(OpFunctionEnd);
            return m.ToBytes(9);
        }

        SpirvValidator.Validate(With(31, 6));
        Assert.Contains("takes 1 operands", Refused(With(31)).Message, StringComparison.Ordinal);
        Assert.Contains("takes 1 operands", Refused(With(31, 6, 6)).Message, StringComparison.Ordinal);
        Assert.Contains("no instruction", Refused(With(500, 6)).Message, StringComparison.Ordinal);
    }

    [Fact]
    public void MutatingAValidModuleNeverEscapesAsAnythingButAnArgumentException()
    {
        // Seeded: a mutant is either accepted or refused with ArgumentException; no index error, overflow or hang.
        var seeds = new[] { Compute(), Compute("other", 8, [5, 61], ["SPV_KHR_16bit_storage", "SPV_KHR_storage_buffer_storage_class"]) };
        var rnd = new Random(20261204);
        var refused = 0;
        for (var i = 0; i < 20000; i++)
        {
            var bytes = (byte[])seeds[i % seeds.Length].Clone();
            var words = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(bytes.AsSpan());
            for (var k = rnd.Next(1, 4); k > 0; k--)
            {
                var at = rnd.Next(words.Length);
                switch (rnd.Next(4))
                {
                    case 0: words[at] = (uint)rnd.Next(); break;
                    case 1: words[at] ^= 1u << rnd.Next(32); break;
                    case 2: words[at] = (words[at] & 0xFFFF) | ((uint)rnd.Next(0, 12) << 16); break;
                    default: words[at] += (uint)rnd.Next(-3, 4); break;
                }
            }

            try
            {
                SpirvValidator.Validate(bytes);
            }
            catch (ArgumentException)
            {
                refused++;
            }
        }

        Assert.True(refused > 5000, "most random mutations are malformed");
    }

    [Fact]
    public void AHugeIdBoundOnATinyModuleIsRefusedWithoutAllocatingForIt()
    {
        var before = GC.GetAllocatedBytesForCurrentThread();
        Refused(PatchHeader(3, SpirvValidator.MaxIdBound - 1));
        Assert.True(GC.GetAllocatedBytesForCurrentThread() - before < 1_000_000);
    }

    [Fact]
    public void AMillionInstructionsAreCheckedInLinearTime()
    {
        var m = new SpirvModules().Add(OpCapability, 1).Add(OpMemoryModel, 0, 1).Add(OpEntryPoint, [5u, 1, .. Str("main")]).Add(OpExecutionMode, 1, 17, 1, 1, 1)
            .Add(OpTypeVoid, 2).Add(OpTypeFunction, 3, 2).Add(OpFunction, 2, 1, 0, 3).Add(OpLabel, 4);
        var nop = new uint[1_000_000];
        Array.Fill(nop, Inst(0));
        m.Raw(nop).Add(OpReturn).Add(OpFunctionEnd);
        var watch = System.Diagnostics.Stopwatch.StartNew();
        SpirvValidator.Validate(m.ToBytes(5));
        // Quadratic work on a million instructions would take hours; the bound only has to separate that from linear, however busy the host is.
        Assert.True(watch.Elapsed < TimeSpan.FromSeconds(30), $"took {watch.Elapsed}");
    }
}
