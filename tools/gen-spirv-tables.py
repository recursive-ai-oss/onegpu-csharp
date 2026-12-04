#!/usr/bin/env python3
"""Generates src/RecursiveAI.OneGpu/Spirv/SpirvGrammar.g.cs from the SPIR-V machine-readable grammar.

    tools/gen-spirv-tables.py spirv.core.grammar.json extinst.glsl.std.450.grammar.json > src/RecursiveAI.OneGpu/Spirv/SpirvGrammar.g.cs

Both inputs come from the Khronos SPIRV-Headers registry (include/spirv/unified1, MIT licence). The output holds only data: for every
opcode its operand pattern, section and required capabilities; for every enumerated operand kind its values, the operands each value
brings and the capabilities each value needs; the capability implication graph; and the GLSL.std.450 operand counts.
"""
import json
import sys

core = json.load(open(sys.argv[1]))
glsl = json.load(open(sys.argv[2]))

# Operand kind codes (byte 0 of a pattern entry). Enumerated kinds use ENUM with the kind's index in byte 1.
K = {'IdResultType': 0, 'IdResult': 1, 'IdRef': 2, 'IdScope': 2, 'IdMemorySemantics': 2, 'LiteralInteger': 3, 'LiteralExtInstInteger': 3, 'LiteralFloat': 3,
     'LiteralString': 4, 'LiteralContextDependentNumber': 5, 'LiteralSpecConstantOpInteger': 6, 'PairIdRefLiteralInteger': 7,
     'PairLiteralIntegerIdRef': 8, 'PairIdRefIdRef': 9}
ENUM = 16
Q = {None: 0, '?': 1, '*': 2}

kinds = {k['kind']: k for k in core['operand_kinds']}
enum_kinds = [k['kind'] for k in core['operand_kinds'] if k['category'] in ('ValueEnum', 'BitEnum')]
enum_index = {n: i for i, n in enumerate(enum_kinds)}
unsupported = set()


def operand_bytes(op):
    kind = op['kind']
    q = Q[op.get('quantifier')]
    if kind in K:
        return [K[kind], 0, q]
    if kind in enum_index:
        return [ENUM, enum_index[kind], q]
    # Composite kinds and the tensor/ray kinds the grammar lists as BitEnum without a mapping fall here.
    unsupported.add(kind)
    return [255, 0, q]


pattern = []  # flat list of bytes, 3 per operand
pattern_cache = {}


def pattern_of(ops):
    key = tuple(tuple(operand_bytes(o)) for o in ops)
    if key in pattern_cache:
        return pattern_cache[key]
    start = len(pattern) // 3
    for b in key:
        pattern.extend(b)
    pattern_cache[key] = (start, len(key))
    return pattern_cache[key]


cap_values = {e['enumerant']: int(e['value']) for e in kinds['Capability']['enumerants']}
for e in kinds['Capability']['enumerants']:
    for a in e.get('aliases', []):
        cap_values[a] = int(e['value'])

cap_lists = []
cap_cache = {}


def caps_of(names):
    vals = tuple(sorted({cap_values[n] for n in names}))
    if not vals:
        return (0, 0)
    if vals in cap_cache:
        return cap_cache[vals]
    start = len(cap_lists)
    cap_lists.extend(vals)
    cap_cache[vals] = (start, len(vals))
    return cap_cache[vals]


# ---- section ranks ----
# 1 capabilities 2 extensions 3 ext inst imports 4 memory model 5 entry points 6 execution modes 7 debug 8 annotations
# 9 types, constants, global variables 10 function (declarations and definitions) 11 inside a function body
# 0 allowed anywhere (OpNop, OpLine, OpNoLine, OpExtInst, OpUndef)
RANK = {17: 1, 10: 2, 11: 3, 14: 4, 15: 5, 16: 6, 331: 6,
        7: 7, 4: 7, 3: 7, 2: 7, 5: 7, 6: 7, 330: 7,
        71: 8, 72: 8, 73: 8, 74: 8, 75: 8, 332: 8, 5632: 8, 5633: 8,
        0: 0, 8: 0, 317: 0, 12: 0, 1: 0, 39: 9, 59: 9, 52: 9,
        54: 10, 55: 10, 56: 10}

ops = []
is_type = []
for ins in sorted(core['instructions'], key=lambda i: i['opcode']):
    code = ins['opcode']
    if ops and ops[-1][0] == code:
        continue  # an alias spelled as its own entry
    rank = RANK.get(code)
    if rank is None:
        rank = 9 if ins['class'] in ('Type-Declaration', 'Constant-Creation') else 11
    p = pattern_of(ins.get('operands', []))
    c = caps_of(ins.get('capabilities', []))
    ops.append((code, p, c, rank))
    is_type.append(1 if ins['class'] == 'Type-Declaration' and code != 39 else 0)

# ---- enumerants ----
enum_entries = []  # per kind: list of (value, pattern, caps)
enum_bits = []
for name in enum_kinds:
    k = kinds[name]
    byvalue = {}
    for e in k['enumerants']:
        v = int(e['value'], 0) if isinstance(e['value'], str) else e['value']
        params = e.get('parameters', [])
        caps = e.get('capabilities', [])
        if v in byvalue:
            # An alias listed as its own enumerant: keep the first parameters, merge capabilities.
            byvalue[v] = (byvalue[v][0], byvalue[v][1] + caps)
        else:
            byvalue[v] = (params, caps)
    ents = []
    for v in sorted(byvalue):
        params, caps = byvalue[v]
        ents.append((v, pattern_of(params), caps_of(caps)))
    enum_entries.append(ents)
    enum_bits.append(k['category'] == 'BitEnum')

enum_offsets = []
flat = []
for ents in enum_entries:
    enum_offsets.append(len(flat))
    flat.extend(ents)
enum_offsets.append(len(flat))

# Capability implication: values of the Capability kind carry the capabilities they imply.
cap_kind = enum_index['Capability']
implied = []  # (capability, implied list start, count)
for e in kinds['Capability']['enumerants']:
    impl = e.get('capabilities', [])
    if impl:
        s, n = caps_of(impl)
        implied.append((int(e['value']), s, n))
implied = sorted(set(implied))

# GLSL.std.450 operand counts, index = instruction number.
glsl_counts = [0] * (max(i['opcode'] for i in glsl['instructions']) + 1)
glsl_valid = [0] * len(glsl_counts)
for i in glsl['instructions']:
    glsl_counts[i['opcode']] = len(i.get('operands', []))
    glsl_valid[i['opcode']] = 1


def arr(name, typ, values, per_line=24):
    out = [f"    internal static ReadOnlySpan<{typ}> {name} => ["]
    for i in range(0, len(values), per_line):
        out.append("        " + ", ".join(str(v) for v in values[i:i + per_line]) + ",")
    out.append("    ];")
    return "\n".join(out)


o = []
o.append("// <auto-generated>")
o.append("// Generated by tools/gen-spirv-tables.py from the SPIR-V grammar published by the Khronos Group (SPIRV-Headers, MIT licence).")
o.append("// </auto-generated>")
o.append("namespace RecursiveAI.OneGpu.Spirv;")
o.append("")
o.append("/// <summary>The SPIR-V core grammar as data: operand patterns, sections, capabilities and enumerants.</summary>")
o.append("internal static class SpirvGrammar")
o.append("{")
o.append(f"    internal const int EnumKindCount = {len(enum_kinds)};")
o.append(f"    internal const int CapabilityKind = {cap_kind};")
for n in ('ExecutionModel', 'AddressingModel', 'MemoryModel', 'ExecutionMode', 'StorageClass', 'Decoration', 'BuiltIn'):
    o.append(f"    internal const int {n}Kind = {enum_index[n]};")
o.append("")
o.append("    // Opcode table, sorted by opcode: opcode, pattern start (in operands), pattern length, capability list start, capability count, section rank.")
o.append(arr("OpCodes", "ushort", [x[0] for x in ops]))
o.append(arr("OpPatternStart", "ushort", [x[1][0] for x in ops]))
o.append(arr("OpPatternLength", "byte", [x[1][1] for x in ops]))
o.append(arr("OpCapStart", "ushort", [x[2][0] for x in ops]))
o.append(arr("OpCapCount", "byte", [x[2][1] for x in ops]))
o.append(arr("OpRank", "byte", [x[3] for x in ops]))
o.append(arr("OpIsType", "byte", is_type))
o.append("")
o.append("    // Operand patterns, three bytes per operand: kind code, enumerated kind index, quantifier (0 once, 1 optional, 2 any number).")
o.append(arr("Patterns", "byte", pattern, 30))
o.append("")
o.append("    // Capability values listed by opcodes, enumerants and the implication table.")
o.append(arr("CapLists", "ushort", cap_lists))
o.append("")
o.append("    // Enumerated kinds: first entry of each kind (EnumKindCount + 1 offsets) and whether it is a bit mask.")
o.append(arr("EnumOffsets", "ushort", enum_offsets))
o.append(arr("EnumIsBitMask", "byte", [1 if b else 0 for b in enum_bits]))
o.append("    // Enumerants, sorted by value within a kind: value, the operands the value brings, the capabilities it needs.")
o.append(arr("EnumValues", "uint", [x[0] for x in flat]))
o.append(arr("EnumPatternStart", "ushort", [x[1][0] for x in flat]))
o.append(arr("EnumPatternLength", "byte", [x[1][1] for x in flat]))
o.append(arr("EnumCapStart", "ushort", [x[2][0] for x in flat]))
o.append(arr("EnumCapCount", "byte", [x[2][1] for x in flat]))
o.append("")
o.append("    // Capability implication: capability, start and count of the capabilities it implies in CapLists.")
o.append(arr("ImpliedCapability", "ushort", [x[0] for x in implied]))
o.append(arr("ImpliedStart", "ushort", [x[1] for x in implied]))
o.append(arr("ImpliedCount", "byte", [x[2] for x in implied]))
o.append("")
o.append("    // GLSL.std.450: whether an instruction number exists and how many operands it takes.")
o.append(arr("GlslValid", "byte", glsl_valid))
o.append(arr("GlslOperandCount", "byte", glsl_counts))
names = {}
for e in kinds['Capability']['enumerants']:
    names.setdefault(int(e['value']), e['enumerant'])
o.append("")
o.append("    // Capability names for messages: values sorted, names joined by commas in the same order.")
o.append(arr("CapabilityValues", "ushort", sorted(names)))
o.append('    internal const string CapabilityNameList = "' + ",".join(names[v] for v in sorted(names)) + '";')
o.append("}")
print("\n".join(o))
if unsupported:
    sys.stderr.write("operand kinds without a code: " + ", ".join(sorted(unsupported)) + "\n")
