using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;

namespace RecursiveAI.OneGpu.Spirv;

/// <summary>An entry point declared by a SPIR-V module.</summary>
/// <param name="Name">The entry point's name.</param>
/// <param name="ExecutionModel">The SPIR-V execution model value (0 vertex, 4 fragment, 5 compute).</param>
/// <param name="LocalSizeX">Workgroup size in X of a compute entry point, 0 when the module does not fix it.</param>
/// <param name="LocalSizeY">Workgroup size in Y, 0 when unknown.</param>
/// <param name="LocalSizeZ">Workgroup size in Z, 0 when unknown.</param>
internal readonly record struct SpirvEntryPoint(string Name, uint ExecutionModel, uint LocalSizeX, uint LocalSizeY, uint LocalSizeZ);

/// <summary>A cooperative matrix type a module declares (<c>OpTypeCooperativeMatrixKHR</c>), with its constants resolved; 0 means the value is not a plain constant.</summary>
/// <param name="IsFloat">The component type is floating point (else integer).</param>
/// <param name="Width">Component bit width.</param>
/// <param name="Signed">An integer component is signed.</param>
/// <param name="FpEncoding">The floating-point encoding operand of <c>OpTypeFloat</c> (0 BFloat16, 4214 and 4215 the 8-bit formats), or -1 for the default IEEE encoding.</param>
/// <param name="Scope">The SPIR-V scope value (3 is subgroup).</param>
/// <param name="Rows">Row count.</param>
/// <param name="Columns">Column count.</param>
/// <param name="Use">0 matrix A, 1 matrix B, 2 accumulator.</param>
internal readonly record struct SpirvCooperativeMatrixType(bool IsFloat, uint Width, bool Signed, int FpEncoding, uint Scope, uint Rows, uint Columns, uint Use);

/// <summary>What a checked SPIR-V module declares: the facts a device must satisfy before a driver sees the module.</summary>
internal sealed class SpirvModuleInfo
{
    /// <summary>The SPIR-V version word (<c>0x00MMmm00</c>).</summary>
    public uint Version { get; init; }

    /// <summary>The capabilities named by <c>OpCapability</c>, in declaration order (implied ones are not added).</summary>
    public required uint[] Capabilities { get; init; }

    /// <summary>The extensions named by <c>OpExtension</c>.</summary>
    public required string[] Extensions { get; init; }

    /// <summary>The module's entry points.</summary>
    public required SpirvEntryPoint[] EntryPoints { get; init; }

    /// <summary>The cooperative matrix types the module declares.</summary>
    public required SpirvCooperativeMatrixType[] CooperativeMatrices { get; init; }
}

/// <summary>
/// Checks that a byte stream is a well-formed SPIR-V module before any driver reads it. The rules are those of the SPIR-V specification
/// (physical layout 2.3, logical layout 2.4, the operand grammar of section 3 and the validation rules of 2.16 that decide whether a
/// module is well-formed): header, instruction lengths, operand counts and kinds per opcode, enumerant values and the capabilities they
/// need, id definition and range, section order, function and block structure, memory model, entry points and their execution modes.
/// It does not type-check instruction semantics. Time and memory are linear in the module's size; nothing recurses on module contents.
/// </summary>
internal static class SpirvValidator
{
    /// <summary>The largest id bound accepted (the limit the specification's tools document).</summary>
    public const uint MaxIdBound = 4194303;

    const uint Magic = 0x07230203u;

    // Opcodes the checker treats specially.
    const int OpSource = 3;
    const int OpExtension = 10;
    const int OpExtInstImport = 11;
    const int OpExtInst = 12;
    const int OpMemoryModel = 14;
    const int OpEntryPoint = 15;
    const int OpExecutionMode = 16;
    const int OpCapability = 17;
    const int OpTypeInt = 21;
    const int OpTypeFloat = 22;
    const int OpTypeCooperativeMatrix = 4456;
    const int OpConstant = 43;
    const int OpConstantComposite = 44;
    const int OpSpecConstant = 50;
    const int OpSpecConstantComposite = 51;
    const int OpFunction = 54;
    const int OpFunctionParameter = 55;
    const int OpFunctionEnd = 56;
    const int OpVariable = 59;
    const int OpDecorate = 71;
    const int OpLabel = 248;
    const int OpSwitch = 251;
    const int OpExecutionModeId = 331;

    const int KindResultType = 0;
    const int KindResult = 1;
    const int KindId = 2;
    const int KindLiteral = 3;
    const int KindString = 4;
    const int KindNumber = 5;
    const int KindSpecOp = 6;
    const int KindPairIdLiteral = 7;
    const int KindPairLiteralId = 8;
    const int KindPairIdId = 9;
    const int KindEnum = 16;

    const uint ExecutionModelVertex = 0;
    const uint ExecutionModelFragment = 4;
    const uint ExecutionModelGLCompute = 5;
    const uint ModeLocalSize = 17;
    const uint ModeOriginUpperLeft = 7;
    const uint ModeLocalSizeId = 38;
    const uint DecorationBuiltIn = 11;
    const uint BuiltInWorkgroupSize = 25;

    /// <summary>Checks <paramref name="bytes"/> and returns what the module declares.</summary>
    /// <param name="bytes">The module, little-endian 32-bit words.</param>
    /// <exception cref="ArgumentException">The bytes are not a well-formed module; the message names the instruction (by word offset) and the rule.</exception>
    public static SpirvModuleInfo Validate(ReadOnlySpan<byte> bytes)
    {
        if (bytes.Length % 4 != 0 || bytes.Length < 20)
        {
            throw Invalid("a module is a whole number of 4-byte words with a 5-word header", 0);
        }

        var words = new uint[bytes.Length / 4];
        MemoryMarshal.Cast<byte, uint>(bytes).CopyTo(words);
        if (!BitConverter.IsLittleEndian)
        {
            for (var i = 0; i < words.Length; i++)
            {
                words[i] = BinaryPrimitives.ReverseEndianness(words[i]);
            }
        }

        return new Checker(words).Run();
    }

    static ArgumentException Invalid(string rule, int word) => new($"invalid SPIR-V at word {word}: {rule}");

    sealed class Checker
    {
        enum Scope
        {
            Module,
            FunctionHeader,
            InBlock,
            BetweenBlocks,
        }

        readonly uint[] _wa;
        readonly uint _bound;

        // Per id: the opcode that defines it (0 = not yet), its result type id, and one word of extra data
        // (bit width of a scalar type, low word of a constant, instruction offset of a composite, 1 for the GLSL.std.450 import).
        readonly ushort[] _defOp;
        readonly uint[] _type;
        readonly uint[] _aux;
        readonly List<uint> _uses = [];
        readonly List<uint> _capabilities = [];
        readonly List<string> _extensions = [];
        readonly List<EntryRecord> _entries = [];
        readonly List<(uint Target, int Word)> _modeTargets = [];
        readonly ulong[] _declared = new ulong[(MaxCapability + 64) / 64];
        readonly List<(uint Id, int Word)> _resultTypeUses = [];
        readonly List<SpirvCooperativeMatrixType> _matrices = [];
        readonly List<(uint Target, uint Word0, uint Word1, uint Word2, bool ById)> _localSizes = [];
        readonly HashSet<uint> _forward = [];
        bool _strict;
        bool _capabilitiesClosed;
        bool _memoryModel;
        uint _workgroupSizeId;
        int _rank;
        Scope _scope;
        int _instructionStart;

        const int MaxCapability = 8191;

        record struct EntryRecord(uint Model, uint Function, string Name, int Word);

        ReadOnlySpan<uint> _w => _wa;

        public Checker(uint[] words)
        {
            _wa = words;
            if (words[0] != Magic)
            {
                throw Invalid("the module does not start with the SPIR-V magic number 0x07230203", 0);
            }

            var version = words[1];
            if ((version & 0xFF0000FFu) != 0 || (version >> 16 & 0xFF) != 1 || (version >> 8 & 0xFF) > 6)
            {
                throw Invalid($"unknown SPIR-V version word 0x{version:X8}: Vulkan consumes 1.0 to 1.6", 1);
            }

            _bound = words[3];
            if (_bound == 0 || _bound > MaxIdBound)
            {
                throw Invalid($"the id bound {_bound} is outside 1 to {MaxIdBound}", 3);
            }

            // The tables are as big as the bound; a module that reserves far more ids than it has words for is refused rather than
            // allocating for it (drivers size their own tables by the bound too).
            if (_bound > 2L * words.Length + 65536)
            {
                throw Invalid($"the id bound {_bound} is far beyond what a module of {words.Length} words can define", 3);
            }

            if (words[4] != 0)
            {
                throw Invalid("the instruction schema word is reserved and must be 0", 4);
            }

            _defOp = new ushort[_bound];
            _type = new uint[_bound];
            _aux = new uint[_bound];
        }

        public SpirvModuleInfo Run()
        {
            var w = _w;
            var pos = 5;
            while (pos < w.Length)
            {
                var first = w[pos];
                var count = (int)(first >> 16);
                var op = (int)(first & 0xFFFF);
                if (count == 0)
                {
                    throw Invalid("an instruction has a word count of 0", pos);
                }

                if (count > w.Length - pos)
                {
                    throw Invalid($"instruction {op} claims {count} words but only {w.Length - pos} remain", pos);
                }

                var index = FindOp(op);
                if (index < 0)
                {
                    throw Invalid($"opcode {op} is not defined by SPIR-V", pos);
                }

                _instructionStart = pos;
                CheckPlacement(op, index, pos);
                CheckOperands(op, index, pos, pos + count);
                Remember(op, pos, count);
                pos += count;
            }

            if (_scope != Scope.Module)
            {
                throw Invalid("a function is not closed by OpFunctionEnd", pos);
            }

            if (!_memoryModel)
            {
                throw Invalid("the module has no OpMemoryModel", pos);
            }

            if (_entries.Count == 0)
            {
                throw Invalid("the module has no OpEntryPoint (a Vulkan shader module without one can run nothing)", pos);
            }

            return Finish(pos);
        }

        static int FindOp(int op)
        {
            var codes = SpirvGrammar.OpCodes;
            var lo = 0;
            var hi = codes.Length - 1;
            while (lo <= hi)
            {
                var mid = (lo + hi) >>> 1;
                int v = codes[mid];
                if (v == op)
                {
                    return mid;
                }

                if (v < op)
                {
                    lo = mid + 1;
                }
                else
                {
                    hi = mid - 1;
                }
            }

            return -1;
        }

        // ---- sections, functions and blocks (SPIR-V 2.4) ----

        void CheckPlacement(int op, int index, int pos)
        {
            PlaceInstruction(op, index, pos);
            _strict = (_scope != Scope.Module || _rank >= 9) && op is not (39 or 245 or 246 or 247 or 249 or 250 or 251 or 57 or OpFunction or OpFunctionEnd);
        }

        void PlaceInstruction(int op, int index, int pos)
        {
            int rank = SpirvGrammar.OpRank[index];
            if (op == OpVariable && _scope != Scope.Module)
            {
                rank = 11;
            }

            if (op == OpLabel)
            {
                if (_scope is not (Scope.FunctionHeader or Scope.BetweenBlocks))
                {
                    throw Invalid(_scope == Scope.InBlock ? "OpLabel starts a block while the previous one has no terminator" : "OpLabel outside a function", pos);
                }

                _scope = Scope.InBlock;
                return;
            }

            if (rank == 0)
            {
                return;
            }

            if (rank == 10)
            {
                switch (op)
                {
                    case OpFunction:
                        if (_scope != Scope.Module)
                        {
                            throw Invalid("OpFunction inside a function", pos);
                        }

                        _rank = 10;
                        _scope = Scope.FunctionHeader;
                        break;
                    case OpFunctionParameter:
                        if (_scope != Scope.FunctionHeader)
                        {
                            throw Invalid("OpFunctionParameter is only valid directly after OpFunction", pos);
                        }

                        break;
                    default:
                        if (_scope is Scope.Module)
                        {
                            throw Invalid("OpFunctionEnd outside a function", pos);
                        }

                        if (_scope == Scope.InBlock)
                        {
                            throw Invalid("OpFunctionEnd while a block has no terminator", pos);
                        }

                        _scope = Scope.Module;
                        break;
                }

                return;
            }

            if (rank == 11)
            {
                if (_scope != Scope.InBlock)
                {
                    throw Invalid(_scope == Scope.Module ? $"instruction {op} outside a function" : $"instruction {op} outside a basic block", pos);
                }

                if (IsTerminator(op))
                {
                    _scope = Scope.BetweenBlocks;
                }

                return;
            }

            if (_scope != Scope.Module)
            {
                throw Invalid($"module-level instruction {op} inside a function", pos);
            }

            if (rank < _rank)
            {
                throw Invalid($"instruction {op} is out of order: its section comes before the one already started", pos);
            }

            _rank = rank;
        }

        static bool IsTerminator(int op) => op is 249 or 250 or 251 or 252 or 253 or 254 or 255 or 4416 or 4448 or 4449;

        // ---- operands ----

        void CheckOperands(int op, int index, int start, int end)
        {
            var caps = SpirvGrammar.OpCapCount[index];
            if (caps != 0 && op != OpCapability)
            {
                CloseCapabilities(start);
                RequireCapability(SpirvGrammar.OpCapStart[index], caps, $"instruction {op}", start);
            }
            else if (op != OpCapability)
            {
                CloseCapabilities(start);
            }

            var cursor = start + 1;
            var pattern = SpirvGrammar.OpPatternStart[index];
            var length = SpirvGrammar.OpPatternLength[index];
            var resultType = 0u;
            Walk(op, pattern, length, ref cursor, end, ref resultType, 0);
            if (cursor != end)
            {
                throw Invalid($"instruction {op} has {end - cursor} operand words more than its grammar allows", start);
            }
        }

        void Walk(int op, int pattern, int length, ref int cursor, int end, ref uint resultType, int depth)
        {
            var table = SpirvGrammar.Patterns;
            for (var i = 0; i < length; i++)
            {
                var at = (pattern + i) * 3;
                int kind = table[at];
                int arg = table[at + 1];
                int quant = table[at + 2];
                if (quant == 0)
                {
                    if (cursor >= end)
                    {
                        throw Invalid($"instruction {op} is missing an operand", _instructionStart);
                    }

                    One(op, kind, arg, ref cursor, end, ref resultType, depth);
                }
                else if (quant == 1)
                {
                    if (cursor < end)
                    {
                        One(op, kind, arg, ref cursor, end, ref resultType, depth);
                    }
                }
                else
                {
                    // Any number of operands: the rest of the instruction. A pattern with an any-number operand is always last in the grammar.
                    while (cursor < end)
                    {
                        One(op, kind, arg, ref cursor, end, ref resultType, depth);
                    }
                }
            }
        }

        void One(int op, int kind, int arg, ref int cursor, int end, ref uint resultType, int depth)
        {
            var w = _w;
            switch (kind)
            {
                case KindResultType:
                {
                    var id = UseId(w[cursor], cursor);
                    if (_defOp[id] == 0)
                    {
                        throw Invalid($"result type id {id} is used before it is defined", cursor);
                    }

                    resultType = id;
                    _resultTypeUses.Add((id, cursor));
                    cursor++;
                    break;
                }

                case KindResult:
                {
                    var id = w[cursor];
                    if (id == 0 || id >= _bound)
                    {
                        throw Invalid($"result id {id} must be nonzero and below the id bound {_bound}", cursor);
                    }

                    if (_defOp[id] != 0)
                    {
                        throw Invalid($"id {id} is defined more than once", cursor);
                    }

                    _defOp[id] = (ushort)op;
                    _type[id] = resultType;
                    cursor++;
                    break;
                }

                case KindId:
                    Use(w[cursor], cursor);
                    cursor++;
                    break;
                case KindLiteral:
                    cursor++;
                    break;
                case KindString:
                    cursor = SkipString(cursor, end);
                    break;
                case KindNumber:
                    cursor += NumberWords(resultType, cursor, end);
                    break;
                case KindSpecOp:
                {
                    // OpSpecConstantOp: an opcode, then that opcode's id operands.
                    var inner = (int)w[cursor];
                    if (FindOp(inner) < 0)
                    {
                        throw Invalid($"OpSpecConstantOp names opcode {inner}, which is not defined", cursor);
                    }

                    cursor++;
                    while (cursor < end)
                    {
                        Use(w[cursor], cursor);
                        cursor++;
                    }

                    break;
                }

                case KindPairIdLiteral:
                    Use(w[cursor], cursor);
                    cursor++;
                    if (cursor >= end)
                    {
                        throw Invalid($"instruction {op} ends inside an (id, literal) pair", cursor);
                    }

                    cursor++;
                    break;
                case KindPairLiteralId:
                {
                    var literalWords = op == OpSwitch ? SwitchLiteralWords(cursor) : 1;
                    if (cursor + literalWords >= end)
                    {
                        throw Invalid($"instruction {op} ends inside a (literal, id) pair", cursor);
                    }

                    cursor += literalWords;
                    Use(w[cursor], cursor);
                    cursor++;
                    break;
                }

                case KindPairIdId:
                    Use(w[cursor], cursor);
                    cursor++;
                    if (cursor >= end)
                    {
                        throw Invalid($"instruction {op} ends inside an (id, id) pair", cursor);
                    }

                    Use(w[cursor], cursor);
                    cursor++;
                    break;
                case >= KindEnum and < 255:
                    EnumOperand(op, arg, ref cursor, end, ref resultType, depth);
                    break;
                default:
                    throw Invalid($"instruction {op} has an operand kind this checker does not know", _instructionStart);
            }
        }

        uint UseId(uint id, int at)
        {
            if (id == 0 || id >= _bound)
            {
                throw Invalid($"id {id} must be nonzero and below the id bound {_bound}", at);
            }

            return id;
        }

        void Use(uint id, int at)
        {
            UseId(id, at);
            // Types, constants, global variables and the instructions of function bodies use only ids defined earlier (SPIR-V 2.4: forward
            // references are for debug, annotation and entry point instructions, labels, phis and calls).
            if (_strict && _defOp[id] == 0 && !_forward.Contains(id))
            {
                throw Invalid($"id {id} is used before it is defined", at);
            }

            _uses.Add(id);
        }

        int SkipString(int cursor, int end)
        {
            // A literal string is UTF-8 bytes, a terminating zero byte, then zero padding to a word boundary: it ends in the first word holding a zero byte.
            for (var c = cursor; c < end; c++)
            {
                var v = _w[c];
                if ((v & 0xFF) == 0 || (v & 0xFF00) == 0 || (v & 0xFF0000) == 0 || (v & 0xFF000000) == 0)
                {
                    return c + 1;
                }
            }

            throw Invalid("a literal string is not terminated before the end of its instruction", cursor);
        }

        string ReadString(int cursor, int end)
        {
            var next = SkipString(cursor, end);
            var bytes = MemoryMarshal.AsBytes(_w.Slice(cursor, next - cursor));
            var n = bytes.IndexOf((byte)0);
            return Encoding.UTF8.GetString(bytes[..n]);
        }

        int NumberWords(uint resultType, int cursor, int end)
        {
            var def = _defOp[resultType];
            if (def is not (OpTypeInt or OpTypeFloat))
            {
                throw Invalid("a numeric literal needs an integer or floating-point result type", cursor);
            }

            var width = _aux[resultType] & 0xFFFF;
            if (width is 0 or > 64)
            {
                throw Invalid($"a numeric literal of {width} bits is not supported", cursor);
            }

            var words = (int)((width + 31) / 32);
            if (cursor + words > end)
            {
                throw Invalid($"a {width}-bit literal needs {words} word(s)", cursor);
            }

            return words;
        }

        int SwitchLiteralWords(int cursor)
        {
            // OpSwitch literals are as wide as the selector's type; the selector is the first operand.
            var selector = _w[_instructionStart + 1];
            if (selector == 0 || selector >= _bound)
            {
                return 1;
            }

            var type = _type[selector];
            if (type == 0 || _defOp[type] != OpTypeInt)
            {
                throw Invalid("the selector of OpSwitch must be an integer", cursor);
            }

            return (_aux[type] & 0xFFFF) > 32 ? 2 : 1;
        }

        void EnumOperand(int op, int enumKind, ref int cursor, int end, ref uint resultType, int depth)
        {
            var value = _w[cursor];
            var offsets = SpirvGrammar.EnumOffsets;
            var first = offsets[enumKind];
            var last = offsets[enumKind + 1];
            var values = SpirvGrammar.EnumValues;
            var bitMask = SpirvGrammar.EnumIsBitMask[enumKind] != 0;
            var at = cursor;
            cursor++;
            if (depth > 4)
            {
                throw Invalid("operand grammar nests deeper than any SPIR-V instruction", at);
            }

            if (!bitMask)
            {
                var found = IndexOfValue(values, first, last, value);
                if (found < 0)
                {
                    throw Invalid($"{value} is not a value of the {KindName(enumKind)} operand of instruction {op}", at);
                }

                EnumEntry(op, found, ref cursor, end, ref resultType, depth, at);
                if (enumKind == SpirvGrammar.CapabilityKind && op == OpCapability)
                {
                    if (value > MaxCapability)
                    {
                        throw Invalid($"capability {value} is beyond the capabilities this checker tracks", at);
                    }

                    if (_capabilitiesClosed)
                    {
                        throw Invalid("OpCapability after the capability section", at);
                    }

                    _declared[value >> 6] |= 1UL << (int)(value & 63);
                    _capabilities.Add(value);
                }

                return;
            }

            // A bit mask: every set bit must be a known one, and the operands of the set bits follow in ascending bit order.
            var rest = value;
            for (var i = first; i < last; i++)
            {
                var bit = values[i];
                if (bit != 0 && (value & bit) == bit)
                {
                    rest &= ~bit;
                    EnumEntry(op, i, ref cursor, end, ref resultType, depth, at);
                }
            }

            if (rest != 0)
            {
                throw Invalid($"{value:X} has bits that are not defined for the {KindName(enumKind)} operand of instruction {op}", at);
            }
        }

        static int IndexOfValue(ReadOnlySpan<uint> values, int first, int last, uint value)
        {
            var lo = first;
            var hi = last - 1;
            while (lo <= hi)
            {
                var mid = (lo + hi) >>> 1;
                var v = values[mid];
                if (v == value)
                {
                    return mid;
                }

                if (v < value)
                {
                    lo = mid + 1;
                }
                else
                {
                    hi = mid - 1;
                }
            }

            return -1;
        }

        static string KindName(int enumKind) => $"enumerated kind #{enumKind}";

        void EnumEntry(int op, int entry, ref int cursor, int end, ref uint resultType, int depth, int at)
        {
            var caps = SpirvGrammar.EnumCapCount[entry];
            if (caps != 0 && !(op == OpCapability && depth == 0))
            {
                CloseCapabilities(at);
                RequireCapability(SpirvGrammar.EnumCapStart[entry], caps, $"value {SpirvGrammar.EnumValues[entry]} of instruction {op}", at);
            }

            var length = SpirvGrammar.EnumPatternLength[entry];
            if (length != 0)
            {
                Walk(op, SpirvGrammar.EnumPatternStart[entry], length, ref cursor, end, ref resultType, depth + 1);
            }
        }

        // ---- capabilities ----

        void CloseCapabilities(int at)
        {
            if (_capabilitiesClosed)
            {
                return;
            }

            _capabilitiesClosed = true;
            var implied = SpirvGrammar.ImpliedCapability;
            var start = SpirvGrammar.ImpliedStart;
            var count = SpirvGrammar.ImpliedCount;
            var lists = SpirvGrammar.CapLists;
            var changed = true;
            while (changed)
            {
                changed = false;
                for (var i = 0; i < implied.Length; i++)
                {
                    if (!Has(implied[i]))
                    {
                        continue;
                    }

                    for (var j = 0; j < count[i]; j++)
                    {
                        uint c = lists[start[i] + j];
                        if (c <= MaxCapability && !Has(c))
                        {
                            _declared[c >> 6] |= 1UL << (int)(c & 63);
                            changed = true;
                        }
                    }
                }
            }
        }

        bool Has(uint capability) => capability <= MaxCapability && (_declared[capability >> 6] >> (int)(capability & 63) & 1) != 0;

        void RequireCapability(int listStart, int listCount, string what, int at)
        {
            var lists = SpirvGrammar.CapLists;
            for (var i = 0; i < listCount; i++)
            {
                if (Has(lists[listStart + i]))
                {
                    return;
                }
            }

            throw Invalid($"{what} needs a capability the module does not declare (one of {CapabilityNames(listStart, listCount)})", at);
        }

        static string CapabilityNames(int start, int count)
        {
            var sb = new StringBuilder();
            for (var i = 0; i < count; i++)
            {
                sb.Append(i > 0 ? ", " : "").Append(SpirvCapabilityNames.Name(SpirvGrammar.CapLists[start + i]));
            }

            return sb.ToString();
        }

        // ---- facts the checker keeps ----

        void Remember(int op, int pos, int count)
        {
            var w = _w;
            var end = pos + count;
            switch (op)
            {
                case 39:
                    _forward.Add(w[pos + 1]);
                    break;
                case OpExtension:
                    _extensions.Add(ReadString(pos + 1, end));
                    break;
                case OpExtInstImport:
                    _aux[w[pos + 1]] = ReadString(pos + 2, end) == "GLSL.std.450" ? 1u : 0u;
                    break;
                case OpExtInst:
                    CheckExtInst(pos, end);
                    break;
                case OpMemoryModel:
                    if (_memoryModel)
                    {
                        throw Invalid("more than one OpMemoryModel", pos);
                    }

                    _memoryModel = true;
                    // Vulkan: logical addressing (or physical storage buffers) with the GLSL450 or Vulkan memory model.
                    if (w[pos + 1] is not (0u or 5348u) || w[pos + 2] is not (0u or 1u or 3u))
                    {
                        throw Invalid("Vulkan modules use Logical (or PhysicalStorageBuffer64) addressing and the Simple, GLSL450 or Vulkan memory model", pos);
                    }

                    break;
                case OpEntryPoint:
                {
                    var name = ReadString(pos + 3, end);
                    _entries.Add(new EntryRecord(w[pos + 1], w[pos + 2], name, pos));
                    break;
                }

                case OpExecutionMode:
                case OpExecutionModeId:
                {
                    var target = w[pos + 1];
                    _modeTargets.Add((target, pos));
                    if (op == OpExecutionMode && w[pos + 2] == ModeLocalSize)
                    {
                        _localSizes.Add((target, w[pos + 3], w[pos + 4], w[pos + 5], false));
                    }
                    else if (op == OpExecutionModeId && w[pos + 2] == ModeLocalSizeId)
                    {
                        _localSizes.Add((target, w[pos + 3], w[pos + 4], w[pos + 5], true));
                    }

                    break;
                }

                case OpTypeInt:
                    if (w[pos + 2] is not (8 or 16 or 32 or 64) || w[pos + 3] > 1)
                    {
                        throw Invalid($"OpTypeInt of {w[pos + 2]} bits with signedness {w[pos + 3]} is not a Vulkan integer type", pos);
                    }

                    _aux[w[pos + 1]] = w[pos + 2] | (w[pos + 3] << 16);
                    break;
                case OpTypeFloat:
                    if (w[pos + 2] is not (8 or 16 or 32 or 64))
                    {
                        throw Invalid($"OpTypeFloat of {w[pos + 2]} bits is not a Vulkan floating-point type", pos);
                    }

                    // Bits 16 and up: the floating-point encoding operand plus one (0 = none given).
                    _aux[w[pos + 1]] = w[pos + 2] | (count > 3 ? (w[pos + 3] + 1) << 16 : 0);
                    break;
                case OpTypeCooperativeMatrix:
                    AddMatrix(pos);
                    break;
                case 23 when w[pos + 3] is < 2 or > 4:
                    throw Invalid($"OpTypeVector with {w[pos + 3]} components: Vulkan vectors have 2, 3 or 4", pos);
                case 24 when w[pos + 3] is < 2 or > 4:
                    throw Invalid($"OpTypeMatrix with {w[pos + 3]} columns: matrices have 2, 3 or 4", pos);
                case OpConstant:
                case OpSpecConstant:
                    _aux[w[pos + 2]] = w[pos + 3];
                    break;
                case OpConstantComposite:
                case OpSpecConstantComposite:
                    _aux[w[pos + 2]] = (uint)pos;
                    break;
                case OpDecorate:
                    if (w[pos + 2] == DecorationBuiltIn && w[pos + 3] == BuiltInWorkgroupSize)
                    {
                        _workgroupSizeId = w[pos + 1];
                    }

                    break;
            }
        }

        void AddMatrix(int pos)
        {
            // OpTypeCooperativeMatrixKHR: result id, component type, scope, rows, columns, use (the last four are ids of constants).
            var w = _w;
            var component = w[pos + 2];
            var kind = _defOp[component];
            if (kind is not (OpTypeInt or OpTypeFloat))
            {
                throw Invalid("the component type of a cooperative matrix must be an integer or floating-point type", pos + 2);
            }

            var packed = _aux[component];
            _matrices.Add(new SpirvCooperativeMatrixType(
                kind == OpTypeFloat,
                packed & 0xFFFF,
                kind == OpTypeInt && (packed >> 16) != 0,
                kind == OpTypeFloat && (packed >> 16) != 0 ? (int)((packed >> 16) - 1) : -1,
                ConstantValue(w[pos + 3]),
                ConstantValue(w[pos + 4]),
                ConstantValue(w[pos + 5]),
                ConstantValue(w[pos + 6])));
        }

        void CheckExtInst(int pos, int end)
        {
            var w = _w;
            var set = w[pos + 3];
            UseId(set, pos + 3);
            if (_defOp[set] != OpExtInstImport)
            {
                throw Invalid($"OpExtInst names id {set}, which is not an OpExtInstImport", pos + 3);
            }

            if (_aux[set] == 1)
            {
                var number = w[pos + 4];
                if (number >= SpirvGrammar.GlslValid.Length || SpirvGrammar.GlslValid[(int)number] == 0)
                {
                    throw Invalid($"GLSL.std.450 has no instruction {number}", pos + 4);
                }

                var operands = end - (pos + 5);
                if (operands != SpirvGrammar.GlslOperandCount[(int)number])
                {
                    throw Invalid($"GLSL.std.450 instruction {number} takes {SpirvGrammar.GlslOperandCount[(int)number]} operands, not {operands}", pos);
                }
            }
        }

        // ---- the end of the module ----

        SpirvModuleInfo Finish(int endWord)
        {
            foreach (var id in _uses)
            {
                if (_defOp[id] == 0)
                {
                    throw Invalid($"id {id} is used but never defined", endWord);
                }
            }

            foreach (var (id, at) in _resultTypeUses)
            {
                if (SpirvGrammar.OpIsType[FindOp(_defOp[id])] == 0)
                {
                    throw Invalid($"id {id} is used as a result type but is not a type", at);
                }
            }

            foreach (var e in _entries)
            {
                if (_defOp[e.Function] != OpFunction)
                {
                    throw Invalid($"entry point {e.Name} names id {e.Function}, which is not a function", e.Word);
                }
            }

            foreach (var (target, at) in _modeTargets)
            {
                var found = false;
                foreach (var e in _entries)
                {
                    if (e.Function == target)
                    {
                        found = true;
                        break;
                    }
                }

                if (!found)
                {
                    throw Invalid($"an execution mode names id {target}, which is not an entry point", at);
                }
            }

            var entries = new SpirvEntryPoint[_entries.Count];
            for (var i = 0; i < entries.Length; i++)
            {
                var e = _entries[i];
                var (x, y, z) = LocalSizeOf(e.Function);
                if (e.Model == ExecutionModelGLCompute && x == 0 && !HasLocalSize(e.Function))
                {
                    throw Invalid($"compute entry point {e.Name} sets no workgroup size (LocalSize, LocalSizeId or a WorkgroupSize built-in)", e.Word);
                }

                if (e.Model == ExecutionModelFragment && !HasMode(e.Function, ModeOriginUpperLeft))
                {
                    throw Invalid($"fragment entry point {e.Name} must use the OriginUpperLeft execution mode in Vulkan", e.Word);
                }

                entries[i] = new SpirvEntryPoint(e.Name, e.Model, x, y, z);
            }

            return new SpirvModuleInfo
            {
                Version = _w[1],
                Capabilities = [.. _capabilities],
                Extensions = [.. _extensions],
                EntryPoints = entries,
                CooperativeMatrices = [.. _matrices],
            };
        }

        bool HasMode(uint function, uint mode)
        {
            for (var i = 0; i < _modeTargets.Count; i++)
            {
                if (_modeTargets[i].Target == function && _w[_modeTargets[i].Word + 2] == mode)
                {
                    return true;
                }
            }

            return false;
        }

        bool HasLocalSize(uint function)
        {
            foreach (var l in _localSizes)
            {
                if (l.Target == function)
                {
                    return true;
                }
            }

            return _workgroupSizeId != 0 && _workgroupSizeId < _bound && _defOp[_workgroupSizeId] is OpConstantComposite or OpSpecConstantComposite;
        }

        (uint X, uint Y, uint Z) LocalSizeOf(uint function)
        {
            foreach (var l in _localSizes)
            {
                if (l.Target != function)
                {
                    continue;
                }

                return l.ById ? (ConstantValue(l.Word0), ConstantValue(l.Word1), ConstantValue(l.Word2)) : (l.Word0, l.Word1, l.Word2);
            }

            if (_workgroupSizeId != 0 && _workgroupSizeId < _bound && _defOp[_workgroupSizeId] is OpConstantComposite or OpSpecConstantComposite)
            {
                var at = (int)_aux[_workgroupSizeId];
                var count = (int)(_w[at] >> 16);
                if (count == 6)
                {
                    return (ConstantValue(_w[at + 3]), ConstantValue(_w[at + 4]), ConstantValue(_w[at + 5]));
                }
            }

            return (0, 0, 0);
        }

        uint ConstantValue(uint id) => id < _bound && _defOp[id] is OpConstant or OpSpecConstant ? _aux[id] : 0;
    }
}
