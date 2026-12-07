#include "prx/libSceAgcDriver/Graphics/include/AddressStoreBounds.hpp"
#include "BdaAbi.hpp"
#include "RdnaDecoder/RdnaInstructionDecoder.hpp"
#include <spirv/unified1/spirv.hpp>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using AgcDriver::Graphics::AddressStoreRefusal;
using AgcDriver::Graphics::AddressStoreRefusalName;
using AgcDriver::Graphics::ProveAddressStoresAbove;
using AgcDriver::Graphics::SpirvAddressStoreSites;

constexpr std::uint64_t Limit = ShaderRecompiler::BdaAbi::WrittenAddressLimit;
constexpr std::uint32_t BrevS27One = 0xbe9b0b81u;
constexpr std::uint32_t MovkS6 = 0xb006ffc0u;
constexpr std::uint32_t LshlrevV54 = 0x346c0082u;
constexpr std::uint32_t LshlOrV17 = 0xd76f0011u;
constexpr std::uint32_t LshlOrV17Sources = 0x04d92006u;
constexpr std::uint32_t MovV5V17 = 0x7e0a0311u;
constexpr std::uint32_t Med3V6 = 0xd5590006u;
constexpr std::uint32_t Med3V6Sources = 0x0445fe1bu;
constexpr std::uint32_t PrivateHigh = 0x70000000u;
constexpr std::uint32_t FlatStore = 0xdc700000u;
constexpr std::uint32_t FlatStoreOperands = 0x007d0405u;
constexpr std::uint32_t Nop = 0xbf800000u;
constexpr std::uint32_t MovExecS29 = 0xbefe031du;
constexpr std::uint32_t MovS27Zero = 0xbe9b0380u;
constexpr std::uint32_t BranchToNinthWord = 0xbf840009u;
constexpr std::uint32_t BranchBackSevenWords = 0xbf84fff9u;
constexpr std::uint32_t SetpcS0 = 0xbe802000u;
constexpr std::uint32_t MovS3Literal = 0xbe8303ffu;
constexpr std::uint32_t MovV1Zero = 0x7e020280u;
constexpr std::uint32_t GlobalStore = 0xdc708000u;
constexpr std::uint32_t GlobalStoreOperands = 0x00020401u;
constexpr std::uint32_t Endpgm = 0xbf810000u;

void Require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

std::vector<std::uint32_t> Words(std::initializer_list<std::initializer_list<std::uint32_t>> parts) {
    std::vector<std::uint32_t> words;
    for (const auto& part : parts) words.insert(words.end(), part.begin(), part.end());
    return words;
}

std::uint32_t ProgramCounterOf(const std::vector<std::uint32_t>& code, std::uint32_t word) {
    for (std::size_t index = 0; index < code.size(); ++index) {
        if (code[index] == word) return static_cast<std::uint32_t>(index * 4u);
    }
    throw std::runtime_error("the word is not in the code");
}

void Expect(const char* what, const std::vector<std::uint32_t>& code, std::uint32_t site, std::uint64_t limit, AddressStoreRefusal expected) {
    const std::vector<std::uint32_t> sites{site};
    const auto refusal = ProveAddressStoresAbove(code, sites, limit);
    Require(refusal == expected, std::string(what) + ": " + AddressStoreRefusalName(refusal) + " instead of " + AddressStoreRefusalName(expected));
}

void proofTests() {
    const std::initializer_list<std::uint32_t> setup{BrevS27One, MovkS6, LshlrevV54, LshlOrV17, LshlOrV17Sources, MovV5V17};
    const std::initializer_list<std::uint32_t> median{Med3V6, Med3V6Sources, PrivateHigh};
    const std::initializer_list<std::uint32_t> store{FlatStore, FlatStoreOperands};
    const auto proven = Words({setup, median, store, {Endpgm}});
    Expect("aperture clamp", proven, ProgramCounterOf(proven, FlatStore), Limit, AddressStoreRefusal::None);
    Expect("limit above the private aperture", proven, ProgramCounterOf(proven, FlatStore), 0x7000000000000001ull, AddressStoreRefusal::Bound);
    Expect("site on the median", proven, ProgramCounterOf(proven, Med3V6), Limit, AddressStoreRefusal::Instruction);
    Expect("site outside the code", proven, 0x400u, Limit, AddressStoreRefusal::Instruction);
    Require(ProveAddressStoresAbove(proven, std::vector<std::uint32_t>{}, Limit) == AddressStoreRefusal::Sites, "a module without sites was proven");
    const auto unknownScalar = Words({{Nop, MovkS6, LshlrevV54, LshlOrV17, LshlOrV17Sources, MovV5V17}, median, store, {Endpgm}});
    Expect("median bound by an unwritten scalar", unknownScalar, ProgramCounterOf(unknownScalar, FlatStore), Limit, AddressStoreRefusal::Bound);
    const auto execChanged = Words({setup, median, {MovExecS29}, store, {Endpgm}});
    Expect("EXEC written between the median and the store", execChanged, ProgramCounterOf(execChanged, FlatStore), Limit, AddressStoreRefusal::Bound);
    const auto branchedIn = Words({{BranchToNinthWord}, setup, median, store, {Endpgm}});
    Require(ProgramCounterOf(branchedIn, FlatStore) == 40u, "the branch fixture does not target the store");
    Expect("store reached by a branch past the median", branchedIn, 40u, Limit, AddressStoreRefusal::Bound);
    const auto redefinedAfter = Words({setup, median, store, {MovS27Zero, Endpgm}});
    Expect("scalar written again after the store", redefinedAfter, ProgramCounterOf(redefinedAfter, FlatStore), Limit, AddressStoreRefusal::None);
    const auto loop = Words({setup, median, store, {MovS27Zero, BranchBackSevenWords, Endpgm}});
    Require(ProgramCounterOf(loop, BranchBackSevenWords) == 48u && ProgramCounterOf(loop, Med3V6) == 24u, "the loop fixture does not branch back to the median");
    Expect("scalar written again on a back edge", loop, ProgramCounterOf(loop, FlatStore), Limit, AddressStoreRefusal::Bound);
    const auto indirect = Words({setup, median, store, {SetpcS0, Endpgm}});
    Expect("indirect branch", indirect, ProgramCounterOf(indirect, FlatStore), Limit, AddressStoreRefusal::IndirectBranch);
    const auto global = Words({{MovS3Literal, 0x80000000u, MovV1Zero, GlobalStore, GlobalStoreOperands, Endpgm}});
    Expect("global store above the limit", global, ProgramCounterOf(global, GlobalStore), Limit, AddressStoreRefusal::None);
    const auto lowGlobal = Words({{MovS3Literal, 0x00001000u, MovV1Zero, GlobalStore, GlobalStoreOperands, Endpgm}});
    Expect("global store under the limit", lowGlobal, ProgramCounterOf(lowGlobal, GlobalStore), Limit, AddressStoreRefusal::Bound);
}

void Emit(std::vector<std::uint32_t>& words, spv::Op op, std::initializer_list<std::uint32_t> operands) {
    words.push_back((static_cast<std::uint32_t>(operands.size() + 1u) << 16u) | static_cast<std::uint32_t>(op));
    words.insert(words.end(), operands.begin(), operands.end());
}

void Name(std::vector<std::uint32_t>& words, std::uint32_t id, std::string_view text) {
    std::vector<std::uint32_t> operands{id};
    for (std::size_t at = 0; at <= text.size(); at += 4u) {
        std::uint32_t word = 0;
        for (std::size_t byte = 0; byte < 4u && at + byte < text.size(); ++byte) word |= static_cast<std::uint32_t>(static_cast<unsigned char>(text[at + byte])) << (byte * 8u);
        operands.push_back(word);
    }
    words.push_back((static_cast<std::uint32_t>(operands.size() + 1u) << 16u) | static_cast<std::uint32_t>(spv::OpName));
    words.insert(words.end(), operands.begin(), operands.end());
}

std::vector<std::uint32_t> Module(std::string_view lookup, std::uint32_t mainSite) {
    std::vector<std::uint32_t> words{spv::MagicNumber, 0x00010300u, 0u, 64u, 0u};
    Name(words, 10u, lookup);
    Name(words, 20u, "store_helper");
    Emit(words, spv::OpTypeInt, {1u, 32u, 0u});
    Emit(words, spv::OpTypeInt, {2u, 64u, 0u});
    Emit(words, spv::OpConstant, {1u, 3u, 0x24u});
    Emit(words, spv::OpConstant, {1u, 4u, 0x40u});
    Emit(words, spv::OpConstant, {1u, 5u, 4u});
    Emit(words, spv::OpConstant, {2u, 6u, 0u, 0u});
    Emit(words, spv::OpFunction, {2u, 10u, 0x2u, 7u});
    Emit(words, spv::OpFunctionParameter, {2u, 11u});
    Emit(words, spv::OpFunctionParameter, {1u, 12u});
    Emit(words, spv::OpFunctionParameter, {1u, 13u});
    Emit(words, spv::OpFunctionEnd, {});
    Emit(words, spv::OpFunction, {8u, 20u, 0u, 9u});
    Emit(words, spv::OpFunctionParameter, {1u, 21u});
    Emit(words, spv::OpFunctionCall, {2u, 22u, 10u, 6u, 5u, 21u});
    Emit(words, spv::OpFunctionEnd, {});
    Emit(words, spv::OpFunction, {8u, 40u, 0u, 9u});
    Emit(words, spv::OpFunctionParameter, {1u, 41u});
    Emit(words, spv::OpFunctionCall, {2u, 42u, 10u, 6u, 5u, 41u});
    Emit(words, spv::OpFunctionEnd, {});
    Emit(words, spv::OpFunction, {8u, 30u, 0u, 9u});
    Emit(words, spv::OpFunctionCall, {2u, 31u, 10u, 6u, 5u, mainSite});
    Emit(words, spv::OpFunctionCall, {8u, 33u, 20u, 4u});
    Emit(words, spv::OpFunctionEnd, {});
    return words;
}

void siteTests() {
    const auto sites = SpirvAddressStoreSites(Module("get_bda_write_pointer", 3u));
    Require(sites.has_value() && *sites == std::vector<std::uint32_t>{0x24u, 0x40u}, "the write sites were not the constant and the helper argument");
    Require(!SpirvAddressStoreSites(Module("get_bda_write_pointer", 32u)).has_value(), "a write site without a constant program counter was accepted");
    Require(!SpirvAddressStoreSites(Module("get_bda_pointer", 3u)).has_value(), "a module without write lookups gave sites");
    Require(!SpirvAddressStoreSites(std::vector<std::uint32_t>{0u, 1u, 2u}).has_value(), "words that are not a module gave sites");
}

}

int main() {
    try {
        ShaderRecompiler::SetGcnGuestShaders(false);
        proofTests();
        siteTests();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAILED: %s\n", error.what());
        return 1;
    }
    std::printf("address store bound tests passed\n");
    return 0;
}
