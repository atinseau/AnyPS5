#include "prx/libSceAgcDriver/Graphics/include/AddressStoreBounds.hpp"
#include "RdnaDecoder/RdnaInstructionDecoder.hpp"
#include "RdnaDecoder/RdnaOpcode.hpp"
#include <spirv/unified1/spirv.hpp>
#include <algorithm>
#include <array>
#include <cstddef>
#include <exception>
#include <limits>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace AgcDriver::Graphics {

namespace {

using RdnaInstruction = ShaderRecompiler::RdnaInstruction;
using RdnaInstructionFamily = ShaderRecompiler::RdnaInstructionFamily;
using RdnaOpcode = ShaderRecompiler::RdnaOpcode;
using RdnaOperand = ShaderRecompiler::RdnaOperand;
using RdnaOperandKind = ShaderRecompiler::RdnaOperandKind;

constexpr std::array<std::string_view, 3> WriteLookups{"get_bda_write_pointer", "probe_bda_write_pointer", "get_bda_atomic_pointer"};
constexpr std::size_t LookupPcArgument = 2;
constexpr int MaxDepth = 12;
constexpr std::uint64_t WordMax = 0xffffffffu;
constexpr std::uint64_t StoreBytesBound = 64;
constexpr std::uint32_t DwordSelect = 6;
constexpr std::uint32_t VccLoRegister = 106;
constexpr std::uint32_t M0Register = 124;
constexpr std::uint32_t ExecLoRegister = 126;
constexpr int EntryDefinition = -1;

struct Range {
    std::uint64_t low = 0;
    std::uint64_t high = WordMax;
};

constexpr Range FullRange{};

Range exact(std::uint32_t value) {
    return {value, value};
}

bool constant(const Range& range) {
    return range.low == range.high;
}

bool full(const Range& range) {
    return range.low == 0 && range.high == WordMax;
}

Range join(const Range& left, const Range& right) {
    return {std::min(left.low, right.low), std::max(left.high, right.high)};
}

std::uint64_t median(std::uint64_t a, std::uint64_t b, std::uint64_t c) {
    return std::max(std::min(a, b), std::min(std::max(a, b), c));
}

Range medianRange(const Range& a, const Range& b, const Range& c) {
    return {median(a.low, b.low, c.low), median(a.high, b.high, c.high)};
}

Range minimumRange(const Range& left, const Range& right) {
    return {std::min(left.low, right.low), std::min(left.high, right.high)};
}

Range maximumRange(const Range& left, const Range& right) {
    return {std::max(left.low, right.low), std::max(left.high, right.high)};
}

Range andRange(const Range& left, const Range& right) {
    if (constant(left) && constant(right)) return {left.low & right.low, left.low & right.low};
    return {0, std::min(left.high, right.high)};
}

std::uint64_t onesCovering(std::uint64_t value) {
    std::uint64_t ones = 0;
    while (ones < value) ones = ones * 2u + 1u;
    return ones;
}

Range orRange(const Range& left, const Range& right) {
    if (constant(left) && constant(right)) return {left.low | right.low, left.low | right.low};
    return {std::max(left.low, right.low), onesCovering(std::max(left.high, right.high))};
}

std::uint32_t reverseBits(std::uint32_t value) {
    std::uint32_t reversed = 0;
    for (std::uint32_t bit = 0; bit < 32u; ++bit) reversed |= ((value >> bit) & 1u) << (31u - bit);
    return reversed;
}

std::optional<std::uint32_t> scalarRegisterOf(const RdnaOperand& operand) {
    switch (operand.kind) {
    case RdnaOperandKind::ScalarRegister: return operand.reg;
    case RdnaOperandKind::VccLo: return VccLoRegister;
    case RdnaOperandKind::VccHi: return VccLoRegister + 1u;
    case RdnaOperandKind::M0: return M0Register;
    case RdnaOperandKind::ExecLo: return ExecLoRegister;
    case RdnaOperandKind::ExecHi: return ExecLoRegister + 1u;
    default: return std::nullopt;
    }
}

bool scalarAlu(RdnaInstructionFamily family) {
    return family == RdnaInstructionFamily::SOP1 || family == RdnaInstructionFamily::SOP2 || family == RdnaInstructionFamily::SOPK;
}

bool vectorAlu(RdnaInstructionFamily family) {
    return family == RdnaInstructionFamily::VOP1 || family == RdnaInstructionFamily::VOP2 || family == RdnaInstructionFamily::VOP3 || family == RdnaInstructionFamily::VOP3P || family == RdnaInstructionFamily::VOPC || family == RdnaInstructionFamily::VINTRP;
}

bool vectorMemory(RdnaInstructionFamily family) {
    return family == RdnaInstructionFamily::FLAT || family == RdnaInstructionFamily::MUBUF || family == RdnaInstructionFamily::MTBUF || family == RdnaInstructionFamily::DS || family == RdnaInstructionFamily::MIMG;
}

bool endsProgram(RdnaOpcode op) {
    return op == RdnaOpcode::SEndpgm || op == RdnaOpcode::SCodeEnd;
}

bool indirectFlow(RdnaOpcode op) {
    return op == RdnaOpcode::SSetpcB64 || op == RdnaOpcode::SSwappcB64 || op == RdnaOpcode::SCallB64 || op == RdnaOpcode::SRfeB64 || op == RdnaOpcode::SCbranchCdbg;
}

bool directBranch(RdnaOpcode op) {
    return op == RdnaOpcode::SBranch || op == RdnaOpcode::SCbranchScc0 || op == RdnaOpcode::SCbranchScc1 || op == RdnaOpcode::SCbranchVccz || op == RdnaOpcode::SCbranchVccnz || op == RdnaOpcode::SCbranchExecz || op == RdnaOpcode::SCbranchExecnz || op == RdnaOpcode::SSubvectorLoopBegin || op == RdnaOpcode::SSubvectorLoopEnd;
}

struct ScalarWrite {
    std::uint32_t first = 0;
    std::uint32_t count = 0;
    bool conditional = false;
};

std::vector<ScalarWrite> scalarWrites(const RdnaInstruction& instruction) {
    std::vector<ScalarWrite> writes;
    const auto add = [&](const RdnaOperand& operand, std::uint32_t count, bool conditional) {
        if (const auto first = scalarRegisterOf(operand)) writes.push_back({*first, count, conditional});
    };
    if (scalarAlu(instruction.family) || instruction.family == RdnaInstructionFamily::SMEM) {
        const bool conditional = instruction.op == RdnaOpcode::SCmovB32 || instruction.op == RdnaOpcode::SCmovB64 || instruction.op == RdnaOpcode::SCmovkI32;
        add(instruction.destination, std::max<std::uint32_t>(instruction.dataDwordCount, 1u), conditional);
    }
    if (vectorAlu(instruction.family)) {
        add(instruction.destination, 2u, false);
        add(instruction.destination2, 2u, false);
        writes.push_back({VccLoRegister, 2u, false});
    }
    return writes;
}

bool writesVector(const RdnaInstruction& instruction, std::uint32_t reg) {
    const auto covers = [&](const RdnaOperand& operand, std::uint32_t count) {
        return operand.kind == RdnaOperandKind::VectorRegister && reg >= operand.reg && reg < operand.reg + count;
    };
    if (vectorAlu(instruction.family)) return covers(instruction.destination, 2u) || covers(instruction.destination2, 2u);
    if (vectorMemory(instruction.family)) return covers(instruction.destination, std::max<std::uint32_t>(instruction.dataDwordCount, 1u) + 1u);
    return false;
}

bool keepsLanes(const RdnaInstruction& instruction) {
    switch (instruction.family) {
    case RdnaInstructionFamily::VOP1:
    case RdnaInstructionFamily::VOP2:
    case RdnaInstructionFamily::VOP3P:
    case RdnaInstructionFamily::VINTRP:
    case RdnaInstructionFamily::SMEM:
    case RdnaInstructionFamily::SOPP:
    case RdnaInstructionFamily::SOPC:
        return true;
    case RdnaInstructionFamily::VOP3:
        return instruction.destination.kind == RdnaOperandKind::VectorRegister;
    default:
        return vectorMemory(instruction.family);
    }
}

struct Graph {
    std::vector<std::size_t> blockOf;
    std::vector<std::size_t> starts;
    std::vector<std::size_t> ends;
    std::vector<std::vector<std::size_t>> predecessors;
};

std::optional<Graph> buildGraph(const std::vector<RdnaInstruction>& instructions, const std::unordered_map<std::uint32_t, std::size_t>& indexOf) {
    const auto count = instructions.size();
    const auto fallsThrough = [&](std::size_t index) {
        return index + 1 < count && instructions[index + 1].programCounter == instructions[index].programCounter + instructions[index].wordCount * 4u;
    };
    std::vector<bool> leader(count, false);
    if (count != 0) leader[0] = true;
    for (std::size_t index = 0; index < count; ++index) {
        const auto& instruction = instructions[index];
        const bool branch = directBranch(instruction.op);
        if (branch) {
            const auto target = indexOf.find(instruction.branchTarget);
            if (target == indexOf.end()) return std::nullopt;
            leader[target->second] = true;
        }
        if ((branch || endsProgram(instruction.op) || !fallsThrough(index)) && index + 1 < count) leader[index + 1] = true;
    }
    Graph graph;
    graph.blockOf.resize(count);
    for (std::size_t index = 0; index < count; ++index) {
        if (leader[index]) {
            if (!graph.starts.empty()) graph.ends.push_back(index);
            graph.starts.push_back(index);
        }
        graph.blockOf[index] = graph.starts.size() - 1;
    }
    if (count != 0) graph.ends.push_back(count);
    graph.predecessors.resize(graph.starts.size());
    for (std::size_t block = 0; block < graph.starts.size(); ++block) {
        const auto last = graph.ends[block] - 1;
        const auto& instruction = instructions[last];
        if (directBranch(instruction.op)) graph.predecessors[graph.blockOf[indexOf.at(instruction.branchTarget)]].push_back(block);
        if (instruction.op != RdnaOpcode::SBranch && !endsProgram(instruction.op) && fallsThrough(last)) graph.predecessors[block + 1].push_back(block);
    }
    return graph;
}

class Analysis {
public:
    Analysis(const std::vector<RdnaInstruction>& decoded, Graph flow) : instructions(decoded), graph(std::move(flow)) {
        writes.reserve(decoded.size());
        for (const auto& instruction : decoded) writes.push_back(scalarWrites(instruction));
    }

    Range scalar(std::uint32_t reg, std::size_t at, int depth) const {
        if (depth > MaxDepth) return FullRange;
        const auto definitions = reaching(reg, at);
        if (definitions.empty()) return FullRange;
        std::optional<Range> range;
        for (const auto definition : definitions) {
            const auto value = definition == EntryDefinition ? FullRange : scalarDefinition(static_cast<std::size_t>(definition), reg, depth + 1);
            range = range.has_value() ? join(*range, value) : value;
            if (full(*range)) break;
        }
        return *range;
    }

    Range vector(std::uint32_t reg, std::size_t at, int depth) const {
        if (depth > MaxDepth) return FullRange;
        const auto start = graph.starts[graph.blockOf[at]];
        for (auto index = at; index > start;) {
            --index;
            if (writesVector(instructions[index], reg)) return vectorDefinition(index, reg, depth + 1);
            if (!keepsLanes(instructions[index])) return FullRange;
        }
        return FullRange;
    }

private:
    Range operand(const RdnaOperand& value, std::size_t at, int depth) const {
        if (value.negate || value.absolute || value.opSel || value.dpp || value.dpp8 || value.sdwaSel != DwordSelect) return FullRange;
        if (value.kind == RdnaOperandKind::IntegerInlineConstant || value.kind == RdnaOperandKind::LiteralConstant) return exact(value.value);
        if (value.kind == RdnaOperandKind::VectorRegister) return vector(value.reg, at, depth);
        if (const auto reg = scalarRegisterOf(value)) return scalar(*reg, at, depth);
        return FullRange;
    }

    Range scalarDefinition(std::size_t index, std::uint32_t reg, int depth) const {
        const auto& instruction = instructions[index];
        if (!scalarAlu(instruction.family) || scalarRegisterOf(instruction.destination) != reg || instruction.dataDwordCount != 1u) return FullRange;
        const auto source = [&](const RdnaOperand& value) { return operand(value, index, depth); };
        switch (instruction.op) {
        case RdnaOpcode::SMovB32:
        case RdnaOpcode::SMovkI32:
        case RdnaOpcode::SCmovB32:
        case RdnaOpcode::SCmovkI32:
            return source(instruction.source0);
        case RdnaOpcode::SBrevB32: {
            const auto value = source(instruction.source0);
            return constant(value) ? exact(reverseBits(static_cast<std::uint32_t>(value.low))) : FullRange;
        }
        case RdnaOpcode::SAndB32: return andRange(source(instruction.source0), source(instruction.source1));
        case RdnaOpcode::SOrB32: return orRange(source(instruction.source0), source(instruction.source1));
        case RdnaOpcode::SMinU32: return minimumRange(source(instruction.source0), source(instruction.source1));
        case RdnaOpcode::SMaxU32: return maximumRange(source(instruction.source0), source(instruction.source1));
        default: return FullRange;
        }
    }

    Range vectorDefinition(std::size_t index, std::uint32_t reg, int depth) const {
        const auto& instruction = instructions[index];
        const auto& destination = instruction.destination;
        if (destination.kind != RdnaOperandKind::VectorRegister || destination.reg != reg || instruction.clampResult || destination.clamp || destination.omod != 0u || destination.sdwaSel != DwordSelect || destination.explicitSdwaDst) return FullRange;
        const auto source = [&](const RdnaOperand& value) { return operand(value, index, depth); };
        switch (instruction.op) {
        case RdnaOpcode::VMovB32: return source(instruction.source0);
        case RdnaOpcode::VMed3U32: return medianRange(source(instruction.source0), source(instruction.source1), source(instruction.source2));
        case RdnaOpcode::VMinU32: return minimumRange(source(instruction.source0), source(instruction.source1));
        case RdnaOpcode::VMaxU32: return maximumRange(source(instruction.source0), source(instruction.source1));
        case RdnaOpcode::VAndB32: return andRange(source(instruction.source0), source(instruction.source1));
        case RdnaOpcode::VOrB32: return orRange(source(instruction.source0), source(instruction.source1));
        case RdnaOpcode::VCndmaskB32: return join(source(instruction.source0), source(instruction.source1));
        case RdnaOpcode::VLshrrevB32: {
            const auto shift = source(instruction.source0);
            if (!constant(shift)) return FullRange;
            const auto value = source(instruction.source1);
            const auto bits = shift.low & 31u;
            return {value.low >> bits, value.high >> bits};
        }
        default: return FullRange;
        }
    }

    void apply(std::size_t index, std::uint32_t reg, std::set<int>& definitions) const {
        for (const auto& write : writes[index]) {
            if (reg < write.first || reg >= write.first + write.count) continue;
            if (!write.conditional) definitions.clear();
            definitions.insert(static_cast<int>(index));
        }
    }

    std::set<int> blockInput(std::size_t block, const std::vector<std::set<int>>& outputs) const {
        std::set<int> definitions;
        if (block == 0) definitions.insert(EntryDefinition);
        for (const auto predecessor : graph.predecessors[block]) definitions.insert(outputs[predecessor].begin(), outputs[predecessor].end());
        return definitions;
    }

    std::set<int> reaching(std::uint32_t reg, std::size_t at) const {
        const auto blocks = graph.starts.size();
        std::vector<std::set<int>> outputs(blocks);
        std::vector<bool> visited(blocks, false);
        for (bool changed = true; changed;) {
            changed = false;
            for (std::size_t block = 0; block < blocks; ++block) {
                auto definitions = blockInput(block, outputs);
                for (auto index = graph.starts[block]; index < graph.ends[block]; ++index) apply(index, reg, definitions);
                if (!visited[block] || definitions != outputs[block]) {
                    outputs[block] = std::move(definitions);
                    visited[block] = true;
                    changed = true;
                }
            }
        }
        const auto block = graph.blockOf[at];
        auto definitions = blockInput(block, outputs);
        for (auto index = graph.starts[block]; index < at; ++index) apply(index, reg, definitions);
        return definitions;
    }

    const std::vector<RdnaInstruction>& instructions;
    Graph graph;
    std::vector<std::vector<ScalarWrite>> writes;
};

AddressStoreRefusal siteRefusal(const Analysis& analysis, const RdnaInstruction& site, std::size_t index, std::uint64_t limit) {
    if (site.family != RdnaInstructionFamily::FLAT || (site.memorySegment != 0u && site.memorySegment != 2u)) return AddressStoreRefusal::Instruction;
    const auto offset = site.memorySegment == 0u ? static_cast<std::int64_t>(site.memoryOffset) : static_cast<std::int64_t>(static_cast<std::int32_t>(site.memoryOffset));
    Range high;
    std::uint64_t lowSpan = WordMax;
    if (site.source1.kind == RdnaOperandKind::VectorRegister) {
        high = analysis.vector(site.source1.reg, index, 0);
    } else if (site.source1.kind == RdnaOperandKind::ScalarRegister) {
        high = analysis.scalar(site.source1.reg + 1u, index, 0);
        lowSpan += WordMax;
    } else {
        return AddressStoreRefusal::Instruction;
    }
    const auto base = high.low << 32u;
    const auto below = offset < 0 ? static_cast<std::uint64_t>(-offset) : 0u;
    if (base < below || base - below < limit) return AddressStoreRefusal::Bound;
    const auto beyond = lowSpan + static_cast<std::uint64_t>(std::max<std::int64_t>(offset, 0)) + StoreBytesBound;
    if ((high.high << 32u) > std::numeric_limits<std::uint64_t>::max() - beyond) return AddressStoreRefusal::Bound;
    return AddressStoreRefusal::None;
}

std::string spirvString(std::span<const std::uint32_t> words) {
    std::string text;
    for (const auto word : words) {
        for (std::uint32_t byte = 0; byte < 4u; ++byte) {
            const auto character = static_cast<char>((word >> (byte * 8u)) & 0xffu);
            if (character == '\0') return text;
            text.push_back(character);
        }
    }
    return text;
}

struct SpirvSites {
    std::unordered_map<std::uint32_t, std::uint32_t> constants;
    std::unordered_map<std::uint32_t, std::pair<std::uint32_t, std::size_t>> parameters;
    std::unordered_map<std::uint32_t, std::vector<std::span<const std::uint32_t>>> callArguments;
    std::set<std::uint32_t> found;
};

bool collectSites(SpirvSites& sites, std::uint32_t value, int depth) {
    if (const auto constantValue = sites.constants.find(value); constantValue != sites.constants.end()) {
        sites.found.insert(constantValue->second);
        return true;
    }
    const auto parameter = sites.parameters.find(value);
    if (parameter == sites.parameters.end() || depth >= MaxDepth) return false;
    const auto [function, position] = parameter->second;
    const auto calls = sites.callArguments.find(function);
    if (calls == sites.callArguments.end()) return true;
    for (const auto arguments : calls->second) {
        if (position >= arguments.size() || !collectSites(sites, arguments[position], depth + 1)) return false;
    }
    return true;
}

}

std::optional<std::vector<std::uint32_t>> SpirvAddressStoreSites(std::span<const std::uint32_t> words) {
    if (words.size() < 5u || words[0] != spv::MagicNumber) return std::nullopt;
    SpirvSites sites;
    std::set<std::uint32_t> lookups;
    std::vector<std::pair<std::uint32_t, std::span<const std::uint32_t>>> calls;
    std::uint32_t function = 0;
    std::size_t parameterIndex = 0;
    for (std::size_t cursor = 5; cursor < words.size();) {
        const auto count = words[cursor] >> 16u;
        const auto opcode = static_cast<spv::Op>(words[cursor] & 0xffffu);
        if (count == 0u || count > words.size() - cursor) return std::nullopt;
        const auto instruction = words.subspan(cursor, count);
        if (opcode == spv::OpName && count >= 3u && std::find(WriteLookups.begin(), WriteLookups.end(), spirvString(instruction.subspan(2))) != WriteLookups.end()) lookups.insert(instruction[1]);
        if (opcode == spv::OpConstant && count == 4u) sites.constants[instruction[2]] = instruction[3];
        if (opcode == spv::OpFunction && count >= 3u) {
            function = instruction[2];
            parameterIndex = 0;
        }
        if (opcode == spv::OpFunctionParameter && count >= 3u) sites.parameters[instruction[2]] = {function, parameterIndex++};
        if (opcode == spv::OpFunctionCall && count >= 4u) {
            sites.callArguments[instruction[3]].push_back(instruction.subspan(4));
            calls.emplace_back(instruction[3], instruction.subspan(4));
        }
        cursor += count;
    }
    if (lookups.empty()) return std::nullopt;
    for (const auto& [callee, arguments] : calls) {
        if (!lookups.contains(callee)) continue;
        if (arguments.size() <= LookupPcArgument || !collectSites(sites, arguments[LookupPcArgument], 0)) return std::nullopt;
    }
    return std::vector<std::uint32_t>(sites.found.begin(), sites.found.end());
}

AddressStoreRefusal ProveAddressStoresAbove(std::span<const std::uint32_t> code, std::span<const std::uint32_t> sites, std::uint64_t limit) {
    if (sites.empty()) return AddressStoreRefusal::Sites;
    try {
        const auto program = ShaderRecompiler::RdnaInstructionDecoder{}.Decode(code);
        std::unordered_map<std::uint32_t, std::size_t> indexOf;
        for (std::size_t index = 0; index < program.instructions.size(); ++index) {
            if (indirectFlow(program.instructions[index].op)) return AddressStoreRefusal::IndirectBranch;
            indexOf.emplace(program.instructions[index].programCounter, index);
        }
        auto graph = buildGraph(program.instructions, indexOf);
        if (!graph.has_value()) return AddressStoreRefusal::Decode;
        const Analysis analysis(program.instructions, std::move(*graph));
        for (const auto pc : sites) {
            const auto found = indexOf.find(pc);
            if (found == indexOf.end()) return AddressStoreRefusal::Instruction;
            const auto refusal = siteRefusal(analysis, program.instructions[found->second], found->second, limit);
            if (refusal != AddressStoreRefusal::None) return refusal;
        }
        return AddressStoreRefusal::None;
    } catch (const std::exception&) {
        return AddressStoreRefusal::Decode;
    }
}

const char* AddressStoreRefusalName(AddressStoreRefusal refusal) {
    switch (refusal) {
    case AddressStoreRefusal::None: return "proven";
    case AddressStoreRefusal::Sites: return "sites";
    case AddressStoreRefusal::Decode: return "decode";
    case AddressStoreRefusal::IndirectBranch: return "indirect-branch";
    case AddressStoreRefusal::Instruction: return "instruction";
    case AddressStoreRefusal::Bound: return "unbounded";
    default: return "unknown";
    }
}

}
