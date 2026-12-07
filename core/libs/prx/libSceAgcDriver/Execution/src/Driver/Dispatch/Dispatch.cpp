#include "prx/libSceAgcDriver/Execution/include/ProfileOutput.hpp"
#include "prx/libSceAgcDriver/Graphics/include/WriteWatch.hpp"
#include "SplitStateAbi.hpp"
#include "prx/libSceAgcDriver/Execution/include/PerformanceTimer.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Draw/DrawPipeline.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Memory/DrawWriteRanges.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Diagnostics.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Memory/BufferCopy.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Memory/DwordPatternFill.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Shaders/ShaderRegistry.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Synchronization/DeferredLabels.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/Pm4.hpp"
#include "prx/libSceAgcDriver/Graphics/include/DepthSurface.hpp"
#include "prx/libSceAgcDriver/Graphics/include/MultisampleTarget.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/RuntimeSwitches.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ShaderResources.hpp"
#include "prx/libSceAgcDriver/Graphics/include/State.hpp"
#include "Optimization/ResourceProgram.hpp"
#include <algorithm>
#include <set>
#include <vector>
#include <string>
#include <list>
#include <chrono>
#include <array>
#include <atomic>
#include <bitset>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace AgcDriver::DriverDetail {

namespace {

constexpr std::size_t GiantSpirvWords = 500000;

template <typename Words>
void KeepGiantSpirv(std::uint64_t specialization, const Words& words) {
    static const std::size_t limit = [] {
        const char* text = std::getenv("APS5_KEEP_DISPATCH_SPIRV_MIB");
        return static_cast<std::size_t>(text != nullptr ? std::strtoull(text, nullptr, 10) : 1536ull) << 20u;
    }();
    if (limit == 0 || specialization == 0 || words.size() < GiantSpirvWords) return;
    struct Kept {
        std::uint64_t specialization;
        Words words;
        std::size_t bytes;
    };
    static std::mutex mutex;
    static std::list<Kept> kept;
    static std::size_t keptBytes = 0;
    std::lock_guard lock(mutex);
    const auto found = std::find_if(kept.begin(), kept.end(), [&](const Kept& entry) { return entry.specialization == specialization; });
    if (found != kept.end()) {
        kept.splice(kept.begin(), kept, found);
        return;
    }
    const auto bytes = words.size() * sizeof(std::uint32_t);
    kept.push_front({specialization, words, bytes});
    keptBytes += bytes;
    while (keptBytes > limit && kept.size() > 1) {
        keptBytes -= kept.back().bytes;
        kept.pop_back();
    }
}

enum GiantColumnField : std::size_t { GiantColumnCount, GiantBase, GiantSize, GiantRecords, GiantKeys, GiantFault, GiantFlags, GiantLayout, GiantPointers, GiantPointerCount, GiantCodes, GiantRecordWords, GiantRecordCount, GiantRecordShape, GiantTBaseAddress, GiantTMetadataAddress, GiantReadRanges, GiantResourceViews, GiantAddresses, GiantColumnFields };

struct GiantTableFields {
    static constexpr std::array<const char*, GiantColumnFields> ColumnNames{"column count", "base", "size", "records", "keys", "fault", "flags", "layout", "pointers", "pointer count", "codes", "record words", "record count", "record shape", "T# base address", "T# metadata address", "read ranges", "resource views", "addresses"};
    static constexpr std::array<const char*, 2> GroupNames{"table", "nested"};
    static constexpr std::size_t RecordDwords = 8;
    static constexpr std::size_t RecordCounts = 9;
    static constexpr std::size_t GroupFields = GiantColumnFields + RecordDwords * RecordCounts;
    static constexpr std::size_t Ranges = GroupNames.size() * GroupFields;
    static constexpr std::size_t Shader = Ranges + 1;
    static constexpr std::size_t Count = Shader + 1;

    static constexpr std::size_t Column(std::size_t group, std::size_t field) { return group * GroupFields + field; }
    static constexpr std::size_t RecordDword(std::size_t group, std::size_t dword, std::uint32_t dwordCount) { return group * GroupFields + GiantColumnFields + dword * RecordCounts + std::min<std::size_t>(dwordCount, RecordCounts - 1u); }
    static std::string Name(std::size_t field) {
        if (field == Ranges) return "ranges";
        if (field == Shader) return "shader";
        const std::string group = GroupNames[field / GroupFields];
        const auto local = field % GroupFields;
        if (local < GiantColumnFields) return group + " " + ColumnNames[local];
        const auto record = local - GiantColumnFields;
        return group + " record dword " + std::to_string(record / RecordCounts) + " of " + std::to_string(record % RecordCounts);
    }
};

using GiantTableDiff = std::bitset<GiantTableFields::Count>;

struct GiantSnapshotDiff {
    static constexpr std::size_t Classes = 14;
    static constexpr std::array<const char*, Classes> Names{"image address", "image other", "sampler", "buffer address", "buffer size", "buffer other", "user data values", "user data size", "flattened SRT values", "flattened SRT size", "uniform fill", "registered views", "image tables", "poison/generation"};
    std::mutex mutex;
    std::map<std::pair<std::uint64_t, std::size_t>, ShaderRecompiler::ResourceSnapshot> previous;
    std::array<std::uint64_t, Classes> counts{};
    std::uint64_t compared = 0;
    std::uint64_t identical = 0;
    std::vector<std::string> examples;
    std::uint64_t patchable = 0;
    std::uint64_t tablesOnly = 0;
    std::uint64_t tablesAddressOnly = 0;
    std::map<std::string, std::uint64_t> blockers;
    std::array<std::uint64_t, GiantTableFields::Count> tableFields{};
    std::vector<std::string> tableExamples;
    std::chrono::steady_clock::duration diffTime{};
    std::chrono::steady_clock::time_point printed = std::chrono::steady_clock::now();
};

template <typename T>
bool SameBlock(const ShaderRecompiler::SharedValues<T>& left, const ShaderRecompiler::SharedValues<T>& right) {
    return left.Shares(right) || (left.size() == right.size() && left.Hash() == right.Hash() && left == right);
}

GiantTableDiff DiffImageTables(GiantSnapshotDiff& state, std::uint64_t address, std::size_t words, const ShaderRecompiler::ImageTableSnapshot& before, const ShaderRecompiler::ImageTableSnapshot& after) {
    static const bool records = std::getenv("APS5_PROFILE_GIANT_TABLE_RECORDS") != nullptr;
    GiantTableDiff fields;
    const auto note = [&](std::size_t field, std::uint64_t from, std::uint64_t to) {
        if (fields.test(field)) return;
        fields.set(field);
        if (state.tableExamples.size() >= 8) return;
        char line[200];
        std::snprintf(line, sizeof(line), "0x%llx (%zu words) %s: 0x%llx -> 0x%llx", static_cast<unsigned long long>(address), words, GiantTableFields::Name(field).c_str(), static_cast<unsigned long long>(from), static_cast<unsigned long long>(to));
        state.tableExamples.emplace_back(line);
    };
    const auto columns = [&](std::size_t group, const std::vector<ShaderRecompiler::ImageTableColumnSnapshot>& left, const std::vector<ShaderRecompiler::ImageTableColumnSnapshot>& right) {
        const auto field = [&](std::size_t local) { return GiantTableFields::Column(group, local); };
        if (left.size() != right.size()) note(field(GiantColumnCount), left.size(), right.size());
        for (std::size_t column = 0; column < std::min(left.size(), right.size()); ++column) {
            const auto& a = left[column];
            const auto& b = right[column];
            if (a.base != b.base) note(field(GiantBase), a.base, b.base);
            if (a.size != b.size) note(field(GiantSize), a.size, b.size);
            if (a.records != b.records) note(field(GiantRecords), a.records, b.records);
            if (a.keys != b.keys) note(field(GiantKeys), a.keys, b.keys);
            if (a.fault != b.fault) note(field(GiantFault), a.fault, b.fault);
            if (a.outside != b.outside || a.nested != b.nested || a.pointerKeyed != b.pointerKeyed || a.pointer != b.pointer || a.indirect != b.indirect) note(field(GiantFlags), 0, column);
            if (a.addend != b.addend || a.stride != b.stride || a.offset != b.offset || a.dwords != b.dwords) note(field(GiantLayout), a.stride, b.stride);
            if (!SameBlock(a.pointers, b.pointers)) {
                const auto count = std::min(a.pointers.size(), b.pointers.size());
                std::size_t index = 0;
                while (index < count && a.pointers[index] == b.pointers[index]) ++index;
                if (index < count) note(field(GiantPointers), a.pointers[index], b.pointers[index]);
                else note(field(GiantPointerCount), a.pointers.size(), b.pointers.size());
            }
            if (!SameBlock(a.codes, b.codes)) note(field(GiantCodes), a.codes.size(), b.codes.size());
            if (!SameBlock(a.words, b.words)) {
                if (a.words.size() != b.words.size()) note(field(GiantRecordCount), a.words.size(), b.words.size());
                if (!records) note(field(GiantRecordWords), a.words.size(), b.words.size());
                for (std::size_t record = 0; records && record < std::min(a.words.size(), b.words.size()); ++record) {
                    const auto& x = a.words[record];
                    const auto& y = b.words[record];
                    if (x.dwordCount != y.dwordCount || x.availableDwordMask != y.availableDwordMask) note(field(GiantRecordShape), x.dwordCount, y.dwordCount);
                    for (std::size_t dword = 0; dword < x.dwords.size(); ++dword) {
                        if (x.dwords[dword] == y.dwords[dword]) continue;
                        auto kind = GiantTableFields::RecordDword(group, dword, x.dwordCount);
                        if (x.dwordCount == 8u && (dword == 0 || (dword == 1 && ((x.dwords[1] ^ y.dwords[1]) & ~0xffu) == 0))) kind = field(GiantTBaseAddress);
                        else if (x.dwordCount == 8u && dword == 7 && x.dwords[7] != 0u && y.dwords[7] != 0u) kind = field(GiantTMetadataAddress);
                        note(kind, x.dwords[dword], y.dwords[dword]);
                    }
                }
            }
            if (!SameBlock(a.readRanges, b.readRanges)) note(field(GiantReadRanges), a.readRanges.empty() ? 0u : a.readRanges[0].first, b.readRanges.empty() ? 0u : b.readRanges[0].first);
            if (a.resourceViews != b.resourceViews) note(field(GiantResourceViews), a.resourceViews.size(), b.resourceViews.size());
            if (a.addresses != b.addresses) note(field(GiantAddresses), a.addresses.empty() ? 0u : a.addresses[0], b.addresses.empty() ? 0u : b.addresses[0]);
        }
    };
    columns(0, before.tables, after.tables);
    columns(1, before.nested, after.nested);
    if (before.ranges != after.ranges) note(GiantTableFields::Ranges, before.ranges.empty() ? 0u : before.ranges[0].first, after.ranges.empty() ? 0u : after.ranges[0].first);
    if (before.shader != after.shader) note(GiantTableFields::Shader, before.shader, after.shader);
    for (std::size_t field = 0; field < GiantTableFields::Count; ++field) {
        if (fields.test(field)) ++state.tableFields[field];
    }
    return fields;
}

bool DiffGiantSnapshot(std::uint64_t address, std::size_t words, const ShaderRecompiler::ResourceSnapshot& snapshot) {
    static GiantSnapshotDiff state;
    if (words < GiantSpirvWords) return false;
    const auto started = std::chrono::steady_clock::now();
    std::lock_guard lock(state.mutex);
    const auto key = std::make_pair(address, words);
    const auto found = state.previous.find(key);
    if (found != state.previous.end()) {
        const auto& old = found->second;
        std::array<bool, GiantSnapshotDiff::Classes> differs{};
        bool imageBlocking = false;
        bool bufferBlocking = false;
        GiantTableDiff tableFields;
        const auto example = [&](std::size_t kind, std::size_t index, std::uint32_t before, std::uint32_t after) {
            if (differs[kind] || state.examples.size() >= 8) return;
            char text[160];
            std::snprintf(text, sizeof(text), "0x%llx (%zu words) %s [%zu]: 0x%08x -> 0x%08x", static_cast<unsigned long long>(address), words, GiantSnapshotDiff::Names[kind], index, before, after);
            state.examples.emplace_back(text);
        };
        const auto compareDescriptors = [&](const std::vector<ShaderRecompiler::DescriptorValue>& before, const std::vector<ShaderRecompiler::DescriptorValue>& after, bool images) {
            for (std::size_t index = 0; index < std::min(before.size(), after.size()); ++index) {
                const auto& a = before[index];
                const auto& b = after[index];
                for (std::size_t dword = 0; dword < a.dwords.size(); ++dword) {
                    if (a.dwords[dword] == b.dwords[dword]) continue;
                    std::size_t kind = 0;
                    if (images) {
                        kind = dword == 0 || (dword == 1 && ((a.dwords[1] ^ b.dwords[1]) & ~0xffu) == 0) ? 0u : 1u;
                        if (kind == 1u && !(dword == 7 && a.dwords[7] != 0u && b.dwords[7] != 0u)) imageBlocking = true;
                    } else {
                        kind = dword == 0 || (dword == 1 && ((a.dwords[1] ^ b.dwords[1]) & ~0xffffu) == 0) ? 3u : dword == 2 ? 4u : 5u;
                    }
                    example(kind, index * 8 + dword, a.dwords[dword], b.dwords[dword]);
                    differs[kind] = true;
                }
                if (a.dwordCount != b.dwordCount || a.availableDwordMask != b.availableDwordMask) {
                    const std::size_t kind = images ? 1u : 5u;
                    if (images) imageBlocking = true;
                    example(kind, index * 8, a.availableDwordMask, b.availableDwordMask);
                    differs[kind] = true;
                }
            }
            if (before.size() != after.size()) {
                differs[images ? 1u : 5u] = true;
                if (images) imageBlocking = true;
            }
            if (images) {
                const auto firstEqual = [](const std::vector<ShaderRecompiler::DescriptorValue>& values) {
                    std::map<std::tuple<std::array<std::uint32_t, 8>, std::uint32_t, std::uint8_t>, std::size_t> seen;
                    std::vector<std::size_t> first(values.size());
                    for (std::size_t index = 0; index < values.size(); ++index) first[index] = seen.try_emplace(std::tuple(values[index].dwords, values[index].dwordCount, values[index].availableDwordMask), index).first->second;
                    return first;
                };
                const auto firstBefore = firstEqual(before);
                const auto firstAfter = firstEqual(after);
                for (std::size_t index = 0; index < std::min(before.size(), after.size()); ++index) {
                    const auto& a = before[index];
                    const auto& b = after[index];
                    const bool nullA = a.dwords[0] == 0u && (a.dwords[1] & 0xffu) == 0u;
                    const bool nullB = b.dwords[0] == 0u && (b.dwords[1] & 0xffu) == 0u;
                    if (nullA != nullB || firstBefore[index] != firstAfter[index]) imageBlocking = true;
                }
            } else {
                const auto fields = [](const ShaderRecompiler::DescriptorValue& value) {
                    const bool present = value.dwords[2] != 0u && (value.dwords[0] != 0u || (value.dwords[1] & 0xffffu) != 0u);
                    if (!present) return 0u;
                    const auto stride = (value.dwords[1] >> 16u) & 0x3fffu;
                    const auto tail = (stride == 0u ? value.dwords[2] : stride * value.dwords[2]) & 3u;
                    return 4u | (value.dwords[0] & 3u) | (tail != 0u ? 8u : 0u);
                };
                for (std::size_t index = 0; index < std::min(before.size(), after.size()); ++index) {
                    if (fields(before[index]) != fields(after[index])) bufferBlocking = true;
                }
            }
        };
        compareDescriptors(old.images, snapshot.images, true);
        compareDescriptors(old.buffers, snapshot.buffers, false);
        if (old.samplers != snapshot.samplers) differs[2] = true;
        const auto compareWords = [&](const std::vector<std::uint32_t>& before, const std::vector<std::uint32_t>& after, std::size_t values, std::size_t sizes) {
            if (before.size() != after.size()) {
                example(sizes, 0, static_cast<std::uint32_t>(before.size()), static_cast<std::uint32_t>(after.size()));
                differs[sizes] = true;
            }
            for (std::size_t index = 0; index < std::min(before.size(), after.size()); ++index) {
                if (before[index] == after[index]) continue;
                example(values, index, before[index], after[index]);
                differs[values] = true;
            }
        };
        compareWords(old.userData, snapshot.userData, 6, 7);
        compareWords(old.flattenedSrt, snapshot.flattenedSrt, 8, 9);
        if (!(old.uniformFill == snapshot.uniformFill)) differs[10] = true;
        if (old.registeredImages != snapshot.registeredImages) differs[11] = true;
        tableFields = DiffImageTables(state, address, words, old.tables, snapshot.tables);
        differs[12] = tableFields.any();
        if (old.srtPoison.size() != snapshot.srtPoison.size() || old.nullRootReads != snapshot.nullRootReads || old.imageAllocationGeneration != snapshot.imageAllocationGeneration) differs[13] = true;
        ++state.compared;
        bool any = false;
        for (std::size_t kind = 0; kind < differs.size(); ++kind) {
            if (!differs[kind]) continue;
            any = true;
            ++state.counts[kind];
        }
        if (!any) ++state.identical;
        std::vector<std::string> blocking;
        if (imageBlocking) blocking.emplace_back("image other than addresses");
        if (bufferBlocking) blocking.emplace_back("buffer presence, low address bits or size tail");
        for (const std::size_t kind : {2u, 5u, 7u, 9u, 10u, 11u, 12u, 13u}) {
            if (differs[kind]) blocking.emplace_back(GiantSnapshotDiff::Names[kind]);
        }
        if (blocking.empty()) ++state.patchable;
        else if (blocking.size() == 1 && differs[12]) {
            ++state.tablesOnly;
            static const GiantTableDiff addressFields = [] {
                GiantTableDiff fields;
                for (const std::size_t field : {GiantTableFields::Column(0, GiantBase), GiantTableFields::Column(0, GiantTBaseAddress), GiantTableFields::Column(0, GiantTMetadataAddress), GiantTableFields::Ranges, GiantTableFields::Column(0, GiantReadRanges)}) fields.set(field);
                return fields;
            }();
            if ((tableFields & ~addressFields).none()) ++state.tablesAddressOnly;
        }
        for (const auto& name : blocking) ++state.blockers[name];
        found->second = snapshot;
    } else {
        state.previous.emplace(key, snapshot);
    }
    const auto now = std::chrono::steady_clock::now();
    state.diffTime += now - started;
    if (state.compared == 0 || now - state.printed < std::chrono::seconds(10)) return true;
    state.printed = now;
    std::string line = "[giant-snapshot] (10 s) " + std::to_string(state.compared) + " repeats of a giant program compared, " + std::to_string(state.identical) + " identical; differing:";
    for (std::size_t kind = 0; kind < state.counts.size(); ++kind) {
        if (state.counts[kind] != 0) line += " " + std::string(GiantSnapshotDiff::Names[kind]) + " " + std::to_string(state.counts[kind]) + ",";
    }
    char took[64];
    std::snprintf(took, sizeof(took), "; diff %.1f ms", std::chrono::duration<double, std::milli>(state.diffTime).count());
    line += took;
    line += "\n[giant-snapshot] (10 s) repeats patchable by address: " + std::to_string(state.patchable) + ", blocked only by image tables: " + std::to_string(state.tablesOnly) + " (" + std::to_string(state.tablesAddressOnly) + " of them only by table addresses); repeats blocked by:";
    for (const auto& [name, count] : state.blockers) line += " " + name + " " + std::to_string(count) + ",";
    if (std::ranges::any_of(state.tableFields, [](std::uint64_t count) { return count != 0u; })) {
        line += "\n[giant-snapshot] (10 s) image table fields differing:";
        for (std::size_t field = 0; field < state.tableFields.size(); ++field) {
            if (state.tableFields[field] != 0u) line += " " + GiantTableFields::Name(field) + " " + std::to_string(state.tableFields[field]) + ",";
        }
    }
    line += "\n";
    for (const auto& text : state.examples) line += "[giant-snapshot]   " + text + "\n";
    for (const auto& text : state.tableExamples) line += "[giant-snapshot]   table " + text + "\n";
    AgcDriver::ProfilePrint_nid_no_patch("%s", line.c_str());
    state.counts = {};
    state.compared = 0;
    state.identical = 0;
    state.examples.clear();
    state.patchable = 0;
    state.tablesOnly = 0;
    state.tablesAddressOnly = 0;
    state.blockers.clear();
    state.tableFields = {};
    state.tableExamples.clear();
    state.diffTime = {};
    return true;
}

struct PipelineSkips {
    std::mutex mutex;
    std::map<std::uint64_t, std::uint64_t> skipped;
    std::atomic<bool> any{false};
};

PipelineSkips& pipelineSkips() {
    static PipelineSkips skips;
    return skips;
}

void NotePipelineSkip(std::uint64_t address, std::size_t words) {
    auto& skips = pipelineSkips();
    std::lock_guard lock(skips.mutex);
    skips.any.store(true, std::memory_order_relaxed);
    if (skips.skipped[address]++ == 0) std::fprintf(stderr, "[dispatch] skipping the dispatches of compute shader 0x%llx while its pipeline builds (%zu SPIR-V words)\n", static_cast<unsigned long long>(address), words);
}

void NotePipelineReady(std::uint64_t address) {
    auto& skips = pipelineSkips();
    if (!skips.any.load(std::memory_order_relaxed)) return;
    std::lock_guard lock(skips.mutex);
    const auto found = skips.skipped.find(address);
    if (found == skips.skipped.end()) return;
    std::fprintf(stderr, "[dispatch] compute shader 0x%llx: its pipeline is ready after %llu skipped dispatches\n", static_cast<unsigned long long>(address), static_cast<unsigned long long>(found->second));
    skips.skipped.erase(found);
    skips.any.store(!skips.skipped.empty(), std::memory_order_relaxed);
}

bool AwaitPipelineAhead(VulkanDevice& device, const ShaderRecompiler::RecompileResult& shader) {
    auto& budget = ComputePipelineWaitBudget();
    const auto start = std::chrono::steady_clock::now();
    const auto grant = budget.Take(start);
    if (grant.allowed <= std::chrono::steady_clock::duration{}) return false;
    const bool settled = device.AwaitComputePipelineAhead(shader, start + grant.allowed);
    budget.Finish(grant, std::chrono::steady_clock::now());
    return settled;
}

constexpr std::uint32_t computeStartX = 0x204;
constexpr std::uint32_t computeStartY = 0x205;
constexpr std::uint32_t computeStartZ = 0x206;

bool DispatchItemsEnabled() {
    static const bool enabled = [] {
        const char* text = std::getenv("APS5_PIPELINE_DISPATCH");
        return text != nullptr && text[0] != '\0' && text[0] != '0';
    }();
    return enabled;
}

enum class ItemFallback : std::size_t { Miss, Reads, NoRecipe, Writes, Verify, Count };
std::atomic<void (*)(std::span<const Graphics::GuestMemorySnapshot>)> dispatchItemHook{nullptr};

constexpr std::array<const char*, static_cast<std::size_t>(ItemFallback::Count)> ItemFallbackNames{"miss", "reads", "no recipe", "writes", "verify"};
std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(ItemFallback::Count)> itemFallbacks{};
std::atomic<std::uint64_t> itemCommits{0};
std::atomic<std::uint64_t> itemRebuilds{0};
std::atomic<std::uint64_t> itemMisses{0};
std::atomic<std::uint64_t> itemRecipeLess{0};
std::atomic<std::uint64_t> itemNotPlain{0};

bool DispatchMissItemsEnabled() {
    return Graphics::RuntimeSwitches::Set(Graphics::RuntimeSwitch::PipelineDispatchMisses);
}

void NoteItemFallback(ItemFallback reason) {
    itemFallbacks[static_cast<std::size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
}

void ReportDispatchItems(bool profile) {
    static auto lastReport = std::chrono::steady_clock::now();
    if (!profile) return;
    const auto now = std::chrono::steady_clock::now();
    if (now - lastReport < std::chrono::seconds(10)) return;
    lastReport = now;
    std::string drained;
    for (std::size_t i = 0; i < ItemFallbackNames.size(); ++i) {
        char item[48];
        std::snprintf(item, sizeof(item), " %s %llu", ItemFallbackNames[i], static_cast<unsigned long long>(itemFallbacks[i].load(std::memory_order_relaxed)));
        drained += item;
    }
    AgcDriver::ProfilePrint_nid_no_patch("[dispatch-item] %llu commit items (%llu recipes rebuilt on the committer, %llu queued after a cache miss, %llu queued without a recipe, %llu cached ones kept off the queue as not plain); drained instead, cumulative:%s\n", static_cast<unsigned long long>(itemCommits.load(std::memory_order_relaxed)), static_cast<unsigned long long>(itemRebuilds.load(std::memory_order_relaxed)), static_cast<unsigned long long>(itemMisses.load(std::memory_order_relaxed)), static_cast<unsigned long long>(itemRecipeLess.load(std::memory_order_relaxed)), static_cast<unsigned long long>(itemNotPlain.load(std::memory_order_relaxed)), drained.c_str());
}

template <typename... Arguments>
void appendTraceText(std::string& text, const char* format, Arguments... arguments) {
    char piece[192];
    const int length = std::snprintf(piece, sizeof(piece), format, arguments...);
    if (length > 0) text.append(piece, std::min(static_cast<std::size_t>(length), sizeof(piece) - 1));
}

void appendRawGuestWord(std::string& text, std::uint64_t address) {
    if (address == 0 || !GuestMemory::Accessible(reinterpret_cast<const void*>(address), sizeof(std::uint32_t))) {
        text += "--------";
        return;
    }
    std::uint32_t value = 0;
    std::memcpy(&value, reinterpret_cast<const void*>(address), sizeof(value));
    appendTraceText(text, "%08x", value);
}

void appendTraceWords(std::string& text, std::span<const std::uint32_t> words) {
    text += '[';
    for (std::size_t i = 0; i < words.size(); ++i) appendTraceText(text, i == 0 ? "%08x" : " %08x", words[i]);
    text += ']';
}

struct TracedSource {
    std::uint32_t index;
    std::uint64_t address;
    std::uint32_t used;
};

struct TracedDispatch {
    std::uint64_t seq;
    std::uint64_t program;
    std::uint32_t queue;
    std::uint64_t submission;
    std::size_t cursor;
    std::vector<TracedSource> sources;
};

struct DispatchDataHistory {
    static constexpr std::size_t Kept = 64;
    std::mutex mutex;
    std::uint64_t traced = 0;
    std::deque<TracedDispatch> kept;
};

DispatchDataHistory& dispatchDataHistory() {
    static DispatchDataHistory history;
    return history;
}

std::uint64_t traceParsedDispatch(const QueueState& queue, const Submission& submission, std::size_t cursor, std::uint64_t program, std::span<const std::uint32_t> packet, std::uint64_t indirectArguments, std::span<const std::uint32_t> userData) {
    auto& history = dispatchDataHistory();
    std::lock_guard lock(history.mutex);
    const auto seq = ++history.traced;
    const auto* const trace = queue.userDataTrace.provenance.get();
    std::string parsed;
    appendTraceText(parsed, "[dispatch-data] parsed seq=%llu queue=0x%x submission=%llu cursor=%zu program=0x%llx groups=", static_cast<unsigned long long>(seq), submission.queue, static_cast<unsigned long long>(submission.serial), cursor, static_cast<unsigned long long>(program));
    if (indirectArguments != 0) appendTraceText(parsed, "indirect@0x%llx", static_cast<unsigned long long>(indirectArguments));
    else appendTraceText(parsed, "%ux%ux%u", packet[1], packet[2], packet[3]);
    appendTraceText(parsed, " user=%zu", userData.size());
    for (std::size_t i = 0; i < userData.size(); ++i) appendTraceText(parsed, " s%zu=%08x", i, userData[i]);
    std::string provenance;
    appendTraceText(provenance, "[dispatch-data] provenance seq=%llu program=0x%llx", static_cast<unsigned long long>(seq), static_cast<unsigned long long>(program));
    TracedDispatch current{seq, program, submission.queue, submission.serial, cursor, {}};
    for (std::size_t i = 0; i < userData.size(); ++i) {
        appendTraceText(provenance, " s%zu=", i);
        if (trace == nullptr || i >= UserDataProvenance::RegisterCount) {
            provenance += "untracked";
            continue;
        }
        const auto& writer = trace->writers[i];
        if (!writer.written) {
            provenance += "unwritten";
            continue;
        }
        appendTraceText(provenance, "%02x@%llu:%llu", writer.opcode, static_cast<unsigned long long>(writer.submission), static_cast<unsigned long long>(writer.cursor));
        if (writer.value != userData[i]) appendTraceText(provenance, ",value=%08x", writer.value);
        if (writer.source != 0) {
            appendTraceText(provenance, ",src=0x%llx,used=%08x,now=", static_cast<unsigned long long>(writer.source), writer.value);
            appendRawGuestWord(provenance, writer.source);
            current.sources.push_back({static_cast<std::uint32_t>(i), writer.source, writer.value});
        }
        if (Pm4::IndirectRegisterOpcode(writer.opcode)) provenance += writer.listed ? ",list=submission" : ",list=execution";
    }
    std::fprintf(stderr, "%s\n%s\n", parsed.c_str(), provenance.c_str());
    if (userData.size() >= 2) {
        const auto table = static_cast<std::uint64_t>(userData[0]) | (static_cast<std::uint64_t>(userData[1]) << 32u);
        std::string words;
        appendTraceText(words, "[dispatch-data] table seq=%llu program=0x%llx P=0x%llx", static_cast<unsigned long long>(seq), static_cast<unsigned long long>(program), static_cast<unsigned long long>(table));
        for (std::uint64_t offset = 0; offset < 0x100u; offset += sizeof(std::uint32_t)) {
            if (offset % 0x20u == 0) appendTraceText(words, " +%02llx:", static_cast<unsigned long long>(offset));
            words += ' ';
            appendRawGuestWord(words, table == 0 ? 0 : table + offset);
        }
        std::fprintf(stderr, "%s\n", words.c_str());
    }
    for (auto earlier = history.kept.begin(); earlier != history.kept.end();) {
        if (earlier->queue == submission.queue && earlier->submission == submission.serial) {
            ++earlier;
            continue;
        }
        std::string reread;
        appendTraceText(reread, "[dispatch-data] reread seq=%llu of=%llu program=0x%llx queue=0x%x submission=%llu cursor=%zu", static_cast<unsigned long long>(seq), static_cast<unsigned long long>(earlier->seq), static_cast<unsigned long long>(earlier->program), earlier->queue, static_cast<unsigned long long>(earlier->submission), earlier->cursor);
        for (const auto& source : earlier->sources) {
            appendTraceText(reread, " s%u=0x%llx:%08x->", source.index, static_cast<unsigned long long>(source.address), source.used);
            appendRawGuestWord(reread, source.address);
        }
        std::fprintf(stderr, "%s\n", reread.c_str());
        earlier = history.kept.erase(earlier);
    }
    if (!current.sources.empty()) {
        history.kept.push_back(std::move(current));
        if (history.kept.size() > DispatchDataHistory::Kept) history.kept.pop_front();
    }
    return seq;
}

void traceDispatchResult(std::uint64_t seq, std::uint64_t program, const char* path, const ShaderRecompiler::RecompileResult& result) {
    std::string line;
    appendTraceText(line, "[dispatch-data] result seq=%llu program=0x%llx path=%s variant=0x%llx push=", static_cast<unsigned long long>(seq), static_cast<unsigned long long>(program), path, static_cast<unsigned long long>(result.PipelineVariantId()));
    std::array<std::uint32_t, 12> push{};
    const auto pushWords = std::min(push.size(), result.pushConstants.size() / sizeof(std::uint32_t));
    std::memcpy(push.data(), result.pushConstants.data(), pushWords * sizeof(std::uint32_t));
    appendTraceWords(line, std::span(push).first(pushWords));
    for (const auto& binding : result.bindings) {
        const auto words = std::span<const std::uint32_t>(binding.guestDescriptor);
        if (binding.role == ShaderRecompiler::DescriptorRole::ShaderData) {
            appendTraceText(line, " data%u=", binding.binding);
            appendTraceWords(line, words.first(std::min<std::size_t>(words.size(), 12)));
        } else if (binding.role == ShaderRecompiler::DescriptorRole::FlattenedSrt) {
            appendTraceText(line, " srt%u=", binding.binding);
            appendTraceWords(line, words);
        } else if (binding.role == ShaderRecompiler::DescriptorRole::GuestBuffers) {
            appendTraceText(line, " buffers%u=[", binding.binding);
            for (std::size_t element = 0; element * 4u < words.size(); ++element) {
                appendTraceText(line, element == 0 ? "e%zu:" : " e%zu:", element);
                for (std::size_t word = element * 4u; word < std::min(words.size(), element * 4u + 4u); ++word) appendTraceText(line, word == element * 4u ? "%08x" : ".%08x", words[word]);
            }
            line += ']';
        }
    }
    std::fprintf(stderr, "%s\n", line.c_str());
}

enum HeldStep : std::size_t { HeldCaptureCheck, HeldLabels, HeldNoteWriters, HeldDeviceCall, HeldAfterDevice, HeldStepCount };
constexpr std::array<const char*, HeldStepCount> HeldStepNames{"capture check", "labels", "note writers", "device call", "after device"};

struct HeldLifetime {
    std::atomic<std::uint64_t> holds{0};
    std::atomic<std::uint64_t> heldNs{0};
    std::atomic<std::uint64_t> partsNs{0};
};

HeldLifetime& heldLifetime() {
    static HeldLifetime lifetime;
    return lifetime;
}

struct HeldSplit {
    std::array<std::uint64_t, 2> holds{};
    std::array<double, 2> heldMs{};
    std::array<double, 2> maxMs{};
    std::array<double, HeldStepCount> stepMs{};
    std::array<double, VulkanDevice::HeldPhaseCount> deviceMs{};
    double deviceOtherMs = 0;
    std::chrono::steady_clock::time_point lastReport = std::chrono::steady_clock::now();
};

HeldSplit& threadHeldSplit() {
    thread_local HeldSplit split;
    return split;
}

class HeldTiming {
public:
    HeldTiming(bool on, bool indirect, std::uint32_t queue) : on(on), indirect(indirect), queue(queue) {
        if (!on) return;
        static_cast<void>(VulkanDevice::TakeThreadHeldPhases());
        start = std::chrono::steady_clock::now();
        lap = start;
    }
    HeldTiming(const HeldTiming&) = delete;
    HeldTiming& operator=(const HeldTiming&) = delete;
    ~HeldTiming() { End(); }
    void Step(HeldStep step) {
        if (!on) return;
        const auto now = std::chrono::steady_clock::now();
        stepMs[step] += std::chrono::duration<double, std::milli>(now - lap).count();
        lap = now;
    }
    void End() {
        if (!on || ended) return;
        ended = true;
        const auto now = std::chrono::steady_clock::now();
        stepMs[HeldAfterDevice] += std::chrono::duration<double, std::milli>(now - lap).count();
        const auto heldMs = std::chrono::duration<double, std::milli>(now - start).count();
        const auto device = VulkanDevice::TakeThreadHeldPhases();
        double deviceParts = 0;
        for (std::size_t phase = 0; phase < device.size(); ++phase) {
            if (phase != VulkanDevice::HeldHookWaits) deviceParts += device[phase];
        }
        auto& split = threadHeldSplit();
        const std::size_t kind = indirect ? 1 : 0;
        ++split.holds[kind];
        split.heldMs[kind] += heldMs;
        split.maxMs[kind] = std::max(split.maxMs[kind], heldMs);
        double parts = 0;
        for (std::size_t step = 0; step < HeldStepCount; ++step) {
            if (step == HeldDeviceCall) continue;
            split.stepMs[step] += stepMs[step];
            parts += stepMs[step];
        }
        for (std::size_t phase = 0; phase < device.size(); ++phase) split.deviceMs[phase] += device[phase];
        const auto deviceOther = std::max(0.0, stepMs[HeldDeviceCall] - deviceParts);
        split.deviceOtherMs += deviceOther;
        parts += deviceParts + deviceOther;
        auto& lifetime = heldLifetime();
        lifetime.holds.fetch_add(1, std::memory_order_relaxed);
        lifetime.heldNs.fetch_add(static_cast<std::uint64_t>(heldMs * 1e6), std::memory_order_relaxed);
        lifetime.partsNs.fetch_add(static_cast<std::uint64_t>(parts * 1e6), std::memory_order_relaxed);
        if (now - split.lastReport < std::chrono::seconds(10)) return;
        split.lastReport = now;
        std::string report;
        char text[96];
        for (std::size_t step = 0; step < HeldStepCount; ++step) {
            if (step == HeldDeviceCall) {
                for (std::size_t phase = 0; phase < VulkanDevice::HeldHookWaits; ++phase) {
                    std::snprintf(text, sizeof(text), " %s %.1f", VulkanDevice::HeldPhaseName(phase), split.deviceMs[phase]);
                    report += text;
                }
                std::snprintf(text, sizeof(text), " device other %.1f", split.deviceOtherMs);
                report += text;
                continue;
            }
            std::snprintf(text, sizeof(text), " %s %.1f", HeldStepNames[step], split.stepMs[step]);
            report += text;
        }
        AgcDriver::ProfilePrint_nid_no_patch("[lock-held] queue 0x%x (10 s, APS5_SHORT_GPU_LOCK): dispatch %llu holds %.1f ms (max %.1f), indirect %llu holds %.1f ms (max %.1f); held ms by sub-phase:%s; hook waits inside the device call %.1f\n", queue, static_cast<unsigned long long>(split.holds[0]), split.heldMs[0], split.maxMs[0], static_cast<unsigned long long>(split.holds[1]), split.heldMs[1], split.maxMs[1], report.c_str(), split.deviceMs[VulkanDevice::HeldHookWaits]);
        const auto reported = split.lastReport;
        split = {};
        split.lastReport = reported;
    }

private:
    bool on;
    bool indirect;
    std::uint32_t queue;
    bool ended = false;
    std::chrono::steady_clock::time_point start;
    std::chrono::steady_clock::time_point lap;
    std::array<double, HeldStepCount> stepMs{};
};

}

ShortLockHeldTotals ShortLockHeldCounts() {
    const auto& lifetime = heldLifetime();
    return {lifetime.holds.load(std::memory_order_relaxed), static_cast<double>(lifetime.heldNs.load(std::memory_order_relaxed)) / 1e6, static_cast<double>(lifetime.partsNs.load(std::memory_order_relaxed)) / 1e6};
}

bool Driver::capturedCurrent(std::span<const ShaderRecompiler::MemoryRegion> captured, const ShaderSnapshot& code, const PreparedShaderState::UserDataLink* linking) {
    const auto registered = [&](const ShaderRecompiler::MemoryRegion& region) {
        const auto address = region.guestAddress;
        return ((address >= code.codeAddress && address < code.codeAddress + code.code.size() * sizeof(std::uint32_t)) || (!code.header.empty() && address >= code.headerAddress && address < code.headerAddress + code.header.size())) && (linking == nullptr || !linking->Overlaps(address, region.bytes.size()));
    };
    for (const auto& region : captured) {
        const auto address = region.guestAddress;
        const auto bytes = region.bytes.size();
        if (bytes == 0) continue;
        if (registered(region)) continue;
        if (Driver::QueryPendingSpan(address, bytes, {}) != ShaderMemory::PendingWrite::None || !GuestMemory::Accessible(reinterpret_cast<const void*>(address), bytes)) return false;
        GuestMemory::GuardRead(address, bytes);
        GuestMemory::FlushGpuWrites(address, bytes);
    }
    std::vector<VouchedRegions> vouched;
    if (linking != nullptr && vouchedValidation() && !validateLegacy()) linking->VouchRegions(captured, vouched);
    for (std::size_t index = 0, range = 0; index < captured.size(); ++index) {
        while (range < vouched.size() && index >= vouched[range].end) ++range;
        if ((range < vouched.size() && index >= vouched[range].begin) || registered(captured[index])) continue;
        if (GuestMemory::CompareMapped(captured[index].guestAddress, captured[index].bytes) != GuestMemory::Compare::Equal) return false;
    }
    return true;
}

void Driver::SetDispatchItemHook(void (*hook)(std::span<const Graphics::GuestMemorySnapshot>)) {
    dispatchItemHook.store(hook, std::memory_order_release);
}

bool Driver::pipelineDispatch() {
    return DispatchItemsEnabled();
}

void Driver::dispatchSplitTableCall(QueueState& queue, std::span<const std::uint32_t> packet, const Submission& submission, std::uint64_t indirectArguments, SplitTableCallParts& split, const ShaderRecompiler::RecompileRequest& request, std::span<const ShaderRecompiler::MemoryRegion> memory, std::uint64_t address, const ShaderRecompiler::ShaderComputeStageInfo& compute, const std::array<std::uint32_t, 3>& threadGroup, const std::shared_ptr<VulkanDevice>& localDevice) {
    const auto partCount = SplitTableCallPartCount(split);
    const bool continues = SplitTableCallContinues(split);
    std::vector<SplitTableCallPart> parts(partCount);
    std::vector<std::vector<Graphics::GuestMemorySnapshot>> partSnapshots(partCount);
    std::vector<std::shared_ptr<ShaderMemory>> partMemories(partCount);
    const auto fail = [&](const std::string& reason) {
        char where[96];
        std::snprintf(where, sizeof(where), "compute shader 0x%llx split into %zu table call parts: ", static_cast<unsigned long long>(address), partCount);
        return std::runtime_error(where + reason + describeIndirectSource());
    };
    const auto compile = [&](std::span<const std::size_t> which) {
        try {
            std::vector<ShaderMemory*> memoryViews;
            for (const auto part : which) {
                partMemories[part] = std::make_shared<ShaderMemory>(memory, &queryPendingWrite, &observePendingWrite, hookWaitCounter(), &QueryPendingSpan);
                memoryViews.push_back(partMemories[part].get());
            }
            auto compiled = CompileSplitTableCallParts(memoryViews, split, which, request);
            static std::mutex reportedMutex;
            static std::set<std::uint64_t> reported;
            std::lock_guard reportedLock(reportedMutex);
            for (std::size_t index = 0; index < which.size(); ++index) {
                const auto part = which[index];
                const auto& result = *compiled[index].result;
                if (reported.insert(result.variantId).second) std::fprintf(stderr, "[gpu] compute shader 0x%llx: split part %zu of %zu (%s) is variant 0x%llx, %zu SPIR-V words\n", static_cast<unsigned long long>(address), part, partCount, part == 0 ? "entry" : part + 1 == partCount ? "resume" : "callee", static_cast<unsigned long long>(result.variantId), result.spirv.size());
                parts[part] = std::move(compiled[index]);
                for (const auto& region : partMemories[part]->Regions()) partSnapshots[part].push_back({region.guestAddress, region.bytes});
            }
        } catch (const std::exception& error) {
            throw fail(error.what());
        }
        ForEachSplitTableCallPart(which.size(), [&](std::size_t index) {
            try {
                localDevice->PrebuildComputePipeline(*parts[which[index]].result, address);
            } catch (const std::exception&) {
            }
        });
    };
    std::vector<std::size_t> first;
    for (std::size_t part = 0; part < partCount; ++part) {
        if (part == 0 || part + 1u == partCount) first.push_back(part);
    }
    compile(first);
    std::array<std::uint32_t, 3> groups{packet[1], packet[2], packet[3]};
    if (indirectArguments == 0 && (packet[4] & 0x20u) != 0) {
        for (std::uint32_t axis = 0; axis < 3; ++axis) groups[axis] = ThreadDimensionGroups(groups[axis], std::max(readRegister(queue.shader, 0x207 + axis) & 0xffffu, 1u));
    }
    const auto lanesPerGroup = parts.front().result->splitStateLanes;
    for (const auto& part : parts) {
        if (part.result != nullptr && part.result->splitStateLanes != lanesPerGroup) throw fail("its parts disagree on the lanes of a workgroup");
    }
    static const std::uint32_t stateLanes = [] {
        const char* text = std::getenv("APS5_SPLIT_STATE_LANES");
        return text != nullptr ? static_cast<std::uint32_t>(std::strtoul(text, nullptr, 0)) : 1u << 21u;
    }();
    static const std::uint64_t stateBytes = [&] {
        const char* text = std::getenv("APS5_SPLIT_STATE_BYTES");
        return text != nullptr ? std::max<std::uint64_t>(std::strtoull(text, nullptr, 0), 1u) : std::max<std::uint64_t>(localDevice->DeviceLocalBytes() / 6u, 1ull << 28u);
    }();
    static const std::uint64_t indirectSlices = [] {
        const char* text = std::getenv("APS5_SPLIT_SLICES");
        return text != nullptr ? std::max<std::uint64_t>(std::strtoull(text, nullptr, 0), 1u) : 1u;
    }();
    const auto stateSlots = SplitTableCallStateSlots(split);
    const auto groupsInRange = (localDevice->StorageBufferRangeLimit() / sizeof(std::uint32_t) - ShaderRecompiler::SplitStateAbi::HeaderDwords) / (static_cast<std::uint64_t>(stateSlots) * lanesPerGroup);
    const auto groupsInBudget = stateBytes / (static_cast<std::uint64_t>(stateSlots) * lanesPerGroup * sizeof(std::uint32_t));
    const auto groupsPerSlice = std::max<std::uint64_t>(std::min({groupsInRange, groupsInBudget, static_cast<std::uint64_t>(localDevice->WorkGroupCountLimit()[0])}), 1u);
    const std::uint64_t indirectGroups = indirectSlices * std::max(stateLanes / lanesPerGroup, 1u);
    const auto totalGroups = static_cast<std::uint64_t>(groups[0]) * groups[1] * groups[2];
    const auto sliceGroups = static_cast<std::uint32_t>(std::min<std::uint64_t>(std::max<std::uint64_t>(indirectArguments != 0 ? indirectGroups : totalGroups, 1u), groupsPerSlice));
    const auto slices = ((indirectArguments != 0 ? indirectGroups : totalGroups) + sliceGroups - 1u) / sliceGroups;
    if (slices * sliceGroups > std::numeric_limits<std::uint32_t>::max()) throw fail("its slices start past 2^32 workgroups");
    VulkanDevice::SplitSlice base{sliceGroups * lanesPerGroup, 0u, sliceGroups, stateSlots};
    static const bool cpuRounds = std::getenv("APS5_SPLIT_CPU_ROUNDS") != nullptr;
    const std::uint64_t listWords = static_cast<std::uint64_t>(stateSlots) * base.capacity + ShaderRecompiler::SplitStateAbi::HeaderDwords;
    const std::uint64_t rangeWords = localDevice->StorageBufferRangeLimit() / sizeof(std::uint32_t);
    if (!cpuRounds && rangeWords > listWords && (rangeWords - listWords) / sliceGroups > VulkanDevice::SplitSelectMaxTargets) base.listTargets = VulkanDevice::SplitSelectMaxTargets;
    base.lanesPerGroup = lanesPerGroup;
    const std::uint64_t dispatchThreads = indirectArguments != 0 ? 0 : totalGroups * compute.numThreads[0] * compute.numThreads[1] * compute.numThreads[2];
    const auto borderColorTable = Graphics::BorderColorTableBase(queue.userConfig, Graphics::ComputeBorderColorBase);
    using GroupRuns = std::vector<std::pair<std::uint32_t, std::uint32_t>>;
    std::map<std::uint64_t, GroupRuns> targetRuns;
    GroupRuns callingRuns;
    const auto addGroup = [](GroupRuns& runs, std::uint32_t group) {
        if (!runs.empty() && runs.back().first + runs.back().second == group) runs.back().second++;
        else if (runs.empty() || runs.back().first + runs.back().second < group) runs.emplace_back(group, 1u);
    };
    const auto run = [&](std::size_t part, std::uint64_t slice, bool readTargets, const GroupRuns* runs = nullptr, std::int32_t listed = -1, const std::vector<std::uint64_t>* select = nullptr, bool selectBegin = false) {
        const auto& compiled = *parts[part].result;
        const auto* views = &parts[part].capture->snapshot.registeredImages;
        try {
            auto prepared = localDevice->PrepareDispatch(compiled, partSnapshots[part], dispatchThreads, address, std::nullopt, views, borderColorTable);
            GuestMemory::TagGpuLockSite(indirectArguments != 0 ? GuestMemory::GpuLockSite::Indirect : GuestMemory::GpuLockSite::Dispatch);
            std::lock_guard gpuLock(GuestMemory::GpuMutex());
            recordLabelsForPacket(localDevice.get(), submission.queue);
            auto current = base;
            current.groupBase = static_cast<std::uint32_t>(slice * sliceGroups);
            current.readTargets = readTargets;
            current.targetSlot = SplitTableCallTargetSlot(split);
            if (runs != nullptr) current.runs = *runs;
            current.listed = listed;
            if (select != nullptr) current.selectTargets = *select;
            current.selectBegin = selectBegin;
            localDevice->SetSplitSlice(current);
            try {
                if (indirectArguments != 0) {
                    const auto outcome = localDevice->DispatchIndirect(compiled, indirectArguments, partSnapshots[part], address, std::move(prepared), nullptr, threadGroup, views, borderColorTable);
                    countIndirect(outcome.cpuReason, outcome.argumentReadMs);
                } else {
                    localDevice->Dispatch(compiled, groups[0], groups[1], groups[2], partSnapshots[part], address, std::move(prepared), nullptr, std::nullopt, views, borderColorTable);
                }
            } catch (...) {
                localDevice->SetSplitSlice(std::nullopt);
                throw;
            }
            localDevice->SetSplitSlice(std::nullopt);
            if (!readTargets) return std::vector<std::uint64_t>{};
            localDevice->WaitIdle();
            const auto words = localDevice->SplitTargets();
            constexpr auto header = ShaderRecompiler::SplitStateAbi::HeaderDwords;
            constexpr auto counts = ShaderRecompiler::SplitStateAbi::GroupCountDword;
            const auto capacity = base.capacity;
            const std::uint64_t dispatched = static_cast<std::uint64_t>(words[counts]) * words[counts + 1u] * words[counts + 2u];
            const auto groupBase = slice * sliceGroups;
            const auto lanes = dispatched <= groupBase ? 0u : static_cast<std::uint32_t>(std::min<std::uint64_t>((dispatched - groupBase) * lanesPerGroup, capacity));
            targetRuns.clear();
            callingRuns.clear();
            std::uint64_t last = 0;
            GroupRuns* lastRuns = nullptr;
            for (std::uint32_t lane = 0; lane < lanes; ++lane) {
                const auto low = words[header + lane];
                const auto high = words[header + capacity + lane];
                if ((low | high) == 0u) continue;
                const auto target = static_cast<std::uint64_t>(low) | static_cast<std::uint64_t>(high) << 32u;
                if (target != last || lastRuns == nullptr) {
                    last = target;
                    lastRuns = &targetRuns[target];
                }
                const auto group = lane / lanesPerGroup;
                addGroup(*lastRuns, group);
                addGroup(callingRuns, group);
            }
            std::vector<std::uint64_t> targets;
            targets.reserve(targetRuns.size());
            for (const auto& entry : targetRuns) targets.push_back(entry.first);
            return targets;
        } catch (const std::exception& error) {
            throw fail(error.what());
        }
    };
    static const std::uint32_t continuationRounds = [] {
        const char* text = std::getenv("APS5_SPLIT_MAX_ROUNDS");
        const auto rounds = text != nullptr ? std::strtoul(text, nullptr, 0) : 0ul;
        return rounds != 0ul ? static_cast<std::uint32_t>(rounds) : 1u << 12u;
    }();
    for (std::uint64_t slice = 0; slice < slices; ++slice) {
        auto targets = run(0, slice, true);
        std::uint32_t gpuBatch = 4u;
        for (std::uint32_t round = 0; !targets.empty(); ++round) {
            if (round >= continuationRounds) throw fail("its lanes still call after " + std::to_string(continuationRounds) + " rounds");
            std::vector<std::size_t> served;
            for (const auto target : targets) {
                const auto part = SplitTableCallPartOf(split, target);
                if (!part) {
                    char text[96];
                    std::snprintf(text, sizeof(text), "a lane calls 0x%llx, which its call table does not hold", static_cast<unsigned long long>(target));
                    throw fail(text);
                }
                served.push_back(*part);
            }
            std::vector<std::size_t> missing;
            for (const auto part : served) {
                if (parts[part].result == nullptr) missing.push_back(part);
            }
            if (!missing.empty()) compile(missing);
            const auto servedRuns = targetRuns;
            const auto resumeRuns = callingRuns;
            for (std::size_t index = 0; index < targets.size(); ++index) static_cast<void>(run(served[index], slice, false, &servedRuns.at(targets[index])));
            if (!continues) break;
            targets = run(partCount - 1u, slice, true, &resumeRuns);
            const bool selectable = base.listTargets != 0u && !targets.empty() && targets.size() <= base.listTargets && std::ranges::all_of(targets, [&](const auto target) {
                const auto part = SplitTableCallPartOf(split, target);
                return part && parts[*part].result != nullptr;
            });
            if (!selectable || round + 1u >= continuationRounds) continue;
            const auto rounds = std::min(gpuBatch, continuationRounds - round - 1u);
            const auto selected = targets;
            for (std::uint32_t gpuRound = 0; gpuRound < rounds; ++gpuRound) {
                for (std::size_t index = 0; index < selected.size(); ++index) static_cast<void>(run(*SplitTableCallPartOf(split, selected[index]), slice, false, nullptr, static_cast<std::int32_t>(index), index == 0u ? &selected : nullptr, index == 0u && gpuRound == 0u));
                const bool last = gpuRound + 1u == rounds;
                auto read = run(partCount - 1u, slice, last, nullptr, static_cast<std::int32_t>(selected.size()));
                if (last) targets = std::move(read);
            }
            const auto ran = std::min(localDevice->SplitTargets()[ShaderRecompiler::SplitStateAbi::RoundDword], rounds);
            static std::mutex gpuBatchMutex;
            static std::set<std::pair<std::uint32_t, std::uint32_t>> gpuBatchesReported;
            {
                std::lock_guard gpuBatchLock(gpuBatchMutex);
                if (gpuBatchesReported.emplace(rounds, ran).second) std::fprintf(stderr, "[gpu] split table call rounds selected on the GPU: a batch of %u rounds ran %u\n", rounds, ran);
            }
            round += ran;
            gpuBatch = ran == rounds ? std::min(gpuBatch * 2u, 256u) : 4u;
        }
        if (!continues) static_cast<void>(run(partCount - 1u, slice, false));
    }
    if (writeEvidenceEnabled() || traceCapSync()) {
        for (const auto& part : parts) {
            if (part.result != nullptr) noteWrittenBuffers(address, submission.queue, *part.result);
        }
    }
}

void Driver::dispatch(QueueState& queue, std::span<const std::uint32_t> packet, const Submission& submission, std::uint64_t indirectArguments) {
    PerformanceTimer timing("Driver.Dispatch");
    const auto address = (static_cast<std::uint64_t>(readRegister(queue.shader, 0x20c)) << 8u) | (static_cast<std::uint64_t>(readRegister(queue.shader, 0x20d) & 0xffu) << 40u);
    if (SkippedShader(address) || RefusedDispatch(address)) return;
    auto registeredShader = RegisteredProgram(*submission.shaders, address, {0});
    if (!registeredShader) registeredShader = ReadRawShader(address);
    const auto& snapshot = *registeredShader;
    require(snapshot.type == 0, "compute program refers to a non-compute shader");
    const auto userCount = (readRegister(queue.shader, 0x213) >> 1u) & 0x1fu;
    std::vector<std::uint32_t> userData;
    userData.reserve(userCount);
    for (std::uint32_t i = 0; i < userCount; ++i) {
        userData.push_back(readUserData(queue.shader, 0x240 + i));
    }
    auto compute = Graphics::DecodeComputeStageInfo(queue.shader, snapshot.header);
    const bool resolving = resolvingAhead();
    const std::uint64_t dataSeq = !resolving && Pm4::DispatchDataTraced(address) ? traceParsedDispatch(queue, submission, currentPacketOffset(), address, packet, indirectArguments, userData) : 0;
    const std::array<ShaderRecompiler::MemoryRegion, 2> memoryRegions{{{snapshot.codeAddress, std::as_bytes(std::span(snapshot.code))}, {snapshot.headerAddress, snapshot.header}}};
    const auto memory = std::span(memoryRegions).first(snapshot.header.empty() ? 1u : 2u);

    static const bool unlockedDevice = std::getenv("APS5_NO_UNLOCKED_DEVICE") == nullptr;
    std::shared_ptr<VulkanDevice> localDevice = unlockedDevice ? device.Load() : nullptr;
    if (localDevice == nullptr) {
        GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Dispatch);
        std::lock_guard gpuLock(GuestMemory::GpuMutex());
        if (device == nullptr) device = std::make_shared<VulkanDevice>();
        localDevice = device;
    }
    const auto codeOffset = static_cast<std::size_t>((address - snapshot.codeAddress) / sizeof(std::uint32_t));
    std::array<std::uint32_t, 5> resolved{};
    ResolvedDispatch ahead;
    bool fromAhead = false;
    auto& groupStats = groupCaptureStats();
    if (!resolving) {
        auto& parked = resolvedAhead();
        if (const auto found = parked.find(currentPacketOffset()); found != parked.end()) {
            ahead = std::move(found->second);
            parked.erase(found);
            fromAhead = ahead.address == address;
            if (!fromAhead) ++groupStats.addressMismatches;
        }
    }
    if (fromAhead) {
        resolved = ahead.packet;
        packet = resolved;
        indirectArguments = ahead.indirectArguments;
    } else if (indirectArguments != 0 && !resolving && matchesFillKernel(std::span(snapshot.code).subspan(codeOffset), userData, compute)) {
        indirectSource().path = IndirectFillKernel;
        const auto readStart = std::chrono::steady_clock::now();
        resolved = readDispatchArguments(submission.queue, indirectArguments, packet[4]);
        countIndirect(IndirectFillKernel, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - readStart).count());
        packet = resolved;
        indirectArguments = 0;
    }
    std::array<std::uint32_t, 3> partialGroups{};
    if (indirectArguments == 0 && (packet[4] & 0x2u) != 0) {
        partialGroups = Pm4::PartialGroupThreads({packet[1], packet[2], packet[3]}, {readRegister(queue.shader, 0x207), readRegister(queue.shader, 0x208), readRegister(queue.shader, 0x209)});
    }
    const bool pipelineCandidate = !resolving && !fromAhead && DispatchItemsEnabled() && DrawPipeline::Active() && indirectArguments == 0 && deferredLabels().labels.empty() && !matchesCopyKernel(std::span(snapshot.code).subspan(codeOffset), userData, compute) && !MatchesStreamCopyKernel(std::span(snapshot.code).subspan(codeOffset), userData, compute) && !MatchesTableCopyKernel(std::span(snapshot.code).subspan(codeOffset), userData, compute) && !MatchesWideTableCopyKernel(std::span(snapshot.code).subspan(codeOffset), userData, compute) &&!MatchesIndexedCopyKernel(std::span(snapshot.code).subspan(codeOffset), userData, compute);
    const bool partialLastGroup = partialGroups != std::array<std::uint32_t, 3>{};
    std::optional<std::pair<std::uint64_t, std::size_t>> htileClearCompletion;
    Graphics::HtileMaskClear htileMask;
    if (resolving) {
        if (indirectArguments == 0 && Graphics::MatchMultisampledSingleClear(std::span(snapshot.code).subspan(codeOffset), userData, compute.numThreads)) return;
        if (!partialLastGroup && matchesFillKernel(std::span(snapshot.code).subspan(codeOffset), userData, compute)) return;
        if (!partialLastGroup && indirectArguments == 0 && (MatchDwordPatternFill(packet, std::span(snapshot.code).subspan(codeOffset), userData, compute) || MatchConstantDwordFill(packet, std::span(snapshot.code).subspan(codeOffset), userData, compute) || MatchClampedGlobalFill(packet, std::span(snapshot.code).subspan(codeOffset), userData, compute) || MatchMemoryValueBufferFill(packet, std::span(snapshot.code).subspan(codeOffset), userData, compute))) return;
        if (!partialLastGroup && indirectArguments == 0 && (matchesCopyKernel(std::span(snapshot.code).subspan(codeOffset), userData, compute) || MatchesStreamCopyKernel(std::span(snapshot.code).subspan(codeOffset), userData, compute) || MatchesIndexedCopyKernel(std::span(snapshot.code).subspan(codeOffset), userData, compute) || MatchesTableCopyKernel(std::span(snapshot.code).subspan(codeOffset), userData, compute) || MatchesWideTableCopyKernel(std::span(snapshot.code).subspan(codeOffset), userData, compute))) return;
    } else {
        if (indirectArguments == 0 && Graphics::MatchMultisampledSingleClear(std::span(snapshot.code).subspan(codeOffset), userData, compute.numThreads)) {
            if (DrawPipeline::Active()) DrawPipeline::Queue0().Drain(DrawPipeline::DrainReason::Packet, 0x15, "msaa_clear");
            if (Graphics::TakeMultisampledSingleClear(std::span(snapshot.code).subspan(codeOffset), userData, compute.numThreads)) {
                pendingDispatchPhases().outcome = DispatchOutcome::FillHle;
                if (resolvedAhead().empty()) gateOpened() = true;
                return;
            }
        }
        const bool filled = [&] {
            std::optional<Graphics::WriteWatch::OriginScope> fillOrigin;
            if (Graphics::WriteWatch::Tracking()) fillOrigin.emplace(Graphics::WriteWatch::Origin{"fill HLE of dispatch", address, 0});
            return !partialLastGroup && fillBuffer(queue, submission.queue, packet, std::span(snapshot.code).subspan(codeOffset), userData, compute, localDevice);
        }();
        if (filled) {
            pendingDispatchPhases().outcome = DispatchOutcome::FillHle;
            if (resolvedAhead().empty()) gateOpened() = true;
            return;
        }
        if (!partialLastGroup) {
            if (const auto patch = Graphics::MatchHtileClearedHiZPatch(std::span(snapshot.code).subspan(codeOffset), userData, compute, packet, indirectArguments)) {
                if (DrawPipeline::Active()) DrawPipeline::Queue0().Drain(DrawPipeline::DrainReason::Packet, 0x15, "htile_patch");
                if (Graphics::SkipNoOpHtileHiZPatch(*patch)) {
                    pendingDispatchPhases().outcome = DispatchOutcome::FillHle;
                    if (resolvedAhead().empty()) gateOpened() = true;
                    return;
                }
            }
        }
        if (DrawPipeline::Active() && !pipelineCandidate) DrawPipeline::Queue0().Drain(DrawPipeline::DrainReason::Packet, 0x15, "not_candidate");
        if (indirectArguments == 0 && (packet[4] & 0x20u) == 0) {
            if (const auto fill = Graphics::MatchMemoryValueFill(std::span(snapshot.code).subspan(codeOffset), userData, compute.numThreads, {packet[1], packet[2], packet[3]})) {
                if (DrawPipeline::Active()) DrawPipeline::Queue0().Drain(DrawPipeline::DrainReason::Packet, 0x15, "memory_value_fill");
                Graphics::NoteMemoryValueFill(*fill);
            }
        }
        if (const auto htile = Graphics::HtileDepthClearAddress(std::span(snapshot.code).subspan(codeOffset), userData, compute.numThreads); htile != 0) {
            const auto threads = (packet[4] & 0x20u) != 0 ? static_cast<std::uint64_t>(packet[1]) : static_cast<std::uint64_t>(packet[1]) * compute.numThreads[0];
            const auto nativeBytes = Graphics::HtileDepthClearBytes_nid_no_patch(std::span(snapshot.code).subspan(codeOffset), userData, compute, packet, indirectArguments);
            const auto bytes = static_cast<std::size_t>(threads * 16u);
            if (Graphics::NoteHtileDepthClear(htile, bytes, nativeBytes)) htileClearCompletion = std::pair{htile, bytes};
            if (nativeBytes != 0u) htileMask = {htile, nativeBytes, userData[5], userData[4]};
        } else if (const auto buffered = Graphics::MatchHtileBufferMaskClear(std::span(snapshot.code).subspan(codeOffset), userData, compute, packet, indirectArguments)) {
            if (Graphics::NoteHtileDepthClear(buffered->address, buffered->bytes, buffered->bytes)) htileClearCompletion = std::pair{buffered->address, buffered->bytes};
            htileMask = *buffered;
        }
        if (!partialLastGroup && indirectArguments == 0 && copyBuffer(queue, submission.queue, packet, std::span(snapshot.code).subspan(codeOffset), userData, compute, localDevice, address)) {
            pendingDispatchPhases().outcome = DispatchOutcome::CopyHle;
            if (resolvedAhead().empty()) gateOpened() = true;
            return;
        }
    }
    if (indirectArguments == 0 && (packet[4] & 0x20u) != 0) {
        const std::array<std::uint32_t, 3> threads{packet[1], packet[2], packet[3]};
        for (std::uint32_t axis = 0; axis < 3; ++axis) {
            if (threads[axis] % compute.numThreads[axis] != 0) compute.partialThreads = threads;
        }
    }
    if (partialLastGroup) compute.partialThreads = partialGroups;
    std::array<std::uint32_t, 3> threadGroup{};
    if (indirectArguments != 0 && (packet[4] & 0x20u) != 0) {
        for (std::uint32_t axis = 0; axis < 3; ++axis) threadGroup[axis] = std::max(readRegister(queue.shader, 0x207 + axis) & 0xffffu, 1u);
        compute.partialThreads = {~0u, ~0u, ~0u};
    }
    ShaderRecompiler::RecompileRequest request{
        {ShaderRecompiler::ShaderStage::Compute, address, std::span(snapshot.code).subspan(codeOffset), snapshot.headerAddress, snapshot.header},
        {(packet[4] & 0x8000u) != 0 ? 32u : 64u, 0, userData, compute, std::nullopt, std::nullopt, memory, DispatchFloatMode(snapshot, queue.shader)},
        localDevice->ComputeTarget((packet[4] & 0x8000u) != 0 ? 32u : 64u),
        {0, 0, 0, threadGroup != std::array<std::uint32_t, 3>{} ? 0u : 128u}
    };
    if (const auto rsrc1 = queue.shader.find(0x212); !fromAhead && rsrc1 != queue.shader.end()) {
        const auto vectorGranule = request.context.waveSize == 32u ? 8u : 4u;
        if (const auto split = SplitTableCallPartsFor(request, ((rsrc1->second & 0x3fu) + 1u) * vectorGranule)) {
            if (resolving) return;
            dispatchSplitTableCall(queue, packet, submission, indirectArguments, *split, request, memory, address, compute, threadGroup, localDevice);
            return;
        }
    }
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    static std::atomic<double> captureMs{0}, keyMs{0}, recompileMs{0}, deviceMs{0};
    static std::atomic<std::uint64_t> cacheHits{0};
    static std::atomic<std::uint64_t> dispatches{0};
    auto lap = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    std::array<double, DriverPhaseCount> phaseMs{};
    auto phaseLap = lap;
    DispatchPhaseTiming phaseTiming{profile, lap, phaseMs, phaseLap};
    if (profile && packetStartedAt() != std::chrono::steady_clock::time_point{}) phaseMs[PhasePrologue] = std::chrono::duration<double, std::milli>(lap - packetStartedAt()).count();

    static const bool noDispatchCacheEnv = std::getenv("APS5_NO_DISPATCH_CACHE") != nullptr;

    static const std::pair<std::uint64_t, std::uint64_t> probeDispatch = [] {
        const char* text = std::getenv("APS5_PROBE_DISPATCH");
        if (text == nullptr) return std::pair<std::uint64_t, std::uint64_t>{0, 0};
        char* end = nullptr;
        const auto probeAddress = std::strtoull(text, &end, 16);
        const auto index = end != nullptr && *end == ':' ? std::strtoull(end + 1, nullptr, 10) : 0ull;
        return std::pair<std::uint64_t, std::uint64_t>{probeAddress, index};
    }();
    bool probeThis = false;

    if (probeDispatch.first != 0 && (address & 0xfffffffffull) == (probeDispatch.first & 0xfffffffffull)) {
        static std::atomic<std::uint64_t> dispatchesSeen{0};
        probeThis = dispatchesSeen.fetch_add(1) == probeDispatch.second;
        if (probeThis) std::fprintf(stderr, "[gpu] probing dispatch %llu of 0x%llx\n", static_cast<unsigned long long>(probeDispatch.second), static_cast<unsigned long long>(address));
    }

    struct ProbeScope {
        bool active;
        explicit ProbeScope(bool active) : active(active) { if (active) ShaderRecompiler::SetDebugProbeActive(true); }
        ~ProbeScope() { if (active) ShaderRecompiler::SetDebugProbeActive(false); }
    } probeScope{probeThis};
    const bool noDispatchCache = noDispatchCacheEnv || probeThis;
    std::uint64_t key = 0xcbf29ce484222325ull;
    std::uint64_t identity = 0xcbf29ce484222325ull;
    const auto mix = [&](std::uint64_t value) {
        key ^= value;
        key *= 0x100000001b3ull;
        identity ^= value;
        identity *= 0x100000001b3ull;
    };
    const auto mixUser = [&](std::uint64_t value) {
        key ^= value;
        key *= 0x100000001b3ull;
    };
    mix(address);
    mix(packet[4] & 0x8000u);
    for (const auto threads : compute.partialThreads) mix(threads);
    for (const auto word : userData) mixUser(word);

    static const bool keyHygiene = std::getenv("APS5_NO_DISPATCH_KEY_HYGIENE") == nullptr;
    if (keyHygiene) {
        for (const auto offset : {0x207u, 0x208u, 0x209u, 0x212u, 0x213u, 0x228u}) {
            const auto found = queue.shader.find(offset);

            mix(found == queue.shader.end() ? (1ull << 32u) : found->second);
        }
    } else {
        for (const auto& [offset, value] : queue.shader) {
            mix(offset);
            mix(value);
        }
    }
    std::shared_ptr<const ShaderRecompiler::RecompileResult> compiledResult;

    std::shared_ptr<DispatchVariant> keepVariant;

    std::shared_ptr<DispatchVariant> attachVariant;

    std::shared_ptr<ShaderMemory> shaderMemory;
    std::shared_ptr<const PreparedShaderState::UserDataLink> linking;
    std::vector<ShaderRecompiler::MemoryRegion> captured;

    std::vector<std::uint32_t> liveWords;
    bool dataHit = false;
    bool cached = false;
    bool validated = false;

    std::shared_ptr<DispatchEntry> missedEntry;
    bool missedDiffering = false;
    std::shared_ptr<const ShaderRecompiler::ResourceCapture> capture;

    static const bool traceCache = std::getenv("APS5_TRACE_DISPATCH_CACHE") != nullptr;
    if (traceCache) {
        std::lock_guard traceLock(dispatchCacheMutex);
        struct Last { std::vector<std::uint32_t> userData; std::map<std::uint32_t, std::uint32_t> shader; std::uint64_t key; };
        static std::map<std::uint64_t, Last> last;
        static int reports = 0;
        auto& previous = last[address];
        if (previous.key != 0 && previous.key != key && reports < 200) {
            std::string what;
            for (std::size_t i = 0; i < userData.size(); ++i) {
                if (i >= previous.userData.size() || previous.userData[i] != userData[i]) {
                    char text[48];
                    std::snprintf(text, sizeof(text), " user[%zu] %08x->%08x", i, i < previous.userData.size() ? previous.userData[i] : 0u, userData[i]);
                    what += text;
                }
            }
            for (const auto& [offset, value] : queue.shader) {
                const auto old = previous.shader.find(offset);
                if (old == previous.shader.end() || old->second != value) {
                    char text[48];
                    std::snprintf(text, sizeof(text), " sh[%x] %08x->%08x", offset, old == previous.shader.end() ? 0u : old->second, value);
                    what += text;
                }
            }
            ++reports;
            std::fprintf(stderr, "[dispatch-cache] 0x%llx key changed:%s\n", static_cast<unsigned long long>(address), what.c_str());
        }
        previous.userData = userData;
        previous.shader = std::map<std::uint32_t, std::uint32_t>(queue.shader.begin(), queue.shader.end());
        previous.key = key;
    }

    mix(reinterpret_cast<std::uintptr_t>(registeredShader.get()));
    const bool relocating = !noDispatchCache && !stampValidate() && dispatchRelocationEnabled();
    if (relocating && !fromAhead) relocateDispatchEntry(identity, key, userData);
    if (fromAhead && key != ahead.key) {
        fromAhead = false;
        ++groupStats.keyMismatches;
    }
    if (fromAhead) {
        if (const auto hook = aheadAdoptHook.load(std::memory_order_acquire)) hook();
        const auto* aheadViews = ahead.capture != nullptr ? &ahead.capture->snapshot.registeredImages : ahead.keepVariant != nullptr && ahead.keepVariant->registeredViews != nullptr ? ahead.keepVariant->registeredViews.get() : nullptr;
        const auto* aheadLinking = ahead.linking != nullptr ? ahead.linking.get() : ahead.keepVariant != nullptr ? ahead.keepVariant->linking.get() : nullptr;
        if (!capturedCurrent(ahead.captured, snapshot, aheadLinking) || (aheadViews != nullptr && !CaptureRegisteredViewsCurrent(*aheadViews))) {
            fromAhead = false;
            ++dispatchesRejectedAhead;
            ++groupStats.memoryMismatches;
        }
    }
    phaseTiming.Phase(PhaseKey);
    timing.Mark("decode_key_device_setup");
    bool readsClear = false;
    const bool queueMisses = pipelineCandidate && DispatchMissItemsEnabled() && !noDispatchCache && !stampValidate() && !verifyDataHits();
    bool lateItem = false;
    bool recipeLess = false;
    const char* drainSite = "cache_miss";
    if (pipelineCandidate) {
        std::vector<ShaderRecompiler::MemoryRegion> reads;
        bool entryFound = false;
        {
            std::lock_guard cacheLock(dispatchCacheMutex);
            if (const auto found = dispatchCache.find(key); found != dispatchCache.end()) {
                entryFound = true;
                for (const auto& variant : found->second->variants) appendEntryRegions(*variant, reads);
            }
        }
        if (!entryFound && queueMisses) {
            lateItem = true;
        } else if (!entryFound || noDispatchCache || stampValidate()) {
            NoteItemFallback(ItemFallback::Miss);
            if (entryFound) drainSite = "cache_unchecked";
        } else if (verifyDataHits()) {
            NoteItemFallback(ItemFallback::Verify);
            drainSite = "verify_data";
        } else {
            readsClear = std::none_of(reads.begin(), reads.end(), [](const auto& region) { return DrawPipeline::Queue0().Overlaps(region.guestAddress, region.bytes.size()); });
            if (!readsClear) NoteItemFallback(ItemFallback::Reads);
            drainSite = "reads_queued";
        }
        if (!readsClear && !lateItem && DrawPipeline::Queue0().Busy()) DrawPipeline::Queue0().Drain(DrawPipeline::DrainReason::Packet, 0x15, drainSite);
    }
    if (fromAhead) {
        compiledResult = std::move(ahead.compiledResult);
        keepVariant = std::move(ahead.keepVariant);
        attachVariant = std::move(ahead.attachVariant);
        shaderMemory = std::move(ahead.shaderMemory);
        linking = std::move(ahead.linking);
        captured = std::move(ahead.captured);
        liveWords = std::move(ahead.liveWords);
        capture = std::move(ahead.capture);
        dataHit = ahead.dataHit;
        cached = ahead.cached;
        validated = ahead.validated;
        ++groupStats.adopted;
        ++dispatchesAdoptedAhead;
        const auto age = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ahead.resolvedAt).count();
        groupStats.ageMs += age;
        groupStats.ageMaxMs = std::max(groupStats.ageMaxMs, age);
        phaseTiming.Phase(PhaseLookup);
    } else {
        lookupDispatch(address, submission, key, noDispatchCache, traceCache, profile, memory, phaseTiming, phaseMs, compiledResult, keepVariant, captured, liveWords, dataHit, cached, validated, missedEntry, missedDiffering);
    }
    timing.Mark("lookup_cache");
    std::vector<DrawPipeline::Range> itemWrites;
    bool pipelined = false;
    if (readsClear) {
        if (cached && keepVariant != nullptr && keepVariant->recipe.load(std::memory_order_acquire) != nullptr) {
            bool bounded = false;
            itemWrites = DispatchWriteRanges(*compiledResult, bounded);
            pipelined = bounded;
            if (!bounded) NoteItemFallback(ItemFallback::Writes);
            drainSite = "writes_unbounded";
        } else if (queueMisses && cached && keepVariant != nullptr) {
            recipeLess = true;
        } else if (queueMisses && !cached) {
            lateItem = true;
        } else {
            NoteItemFallback(ItemFallback::NoRecipe);
            drainSite = "no_recipe";
        }
        if (!pipelined && !recipeLess && !lateItem && DrawPipeline::Queue0().Busy()) DrawPipeline::Queue0().Drain(DrawPipeline::DrainReason::Packet, 0x15, drainSite);
    }
    std::uint64_t forgetAtCapture = 0;
    if (cached) {
        require(keepVariant != nullptr && keepVariant->shader == registeredShader, "dispatch cache belongs to another registered shader");
        if (profile) captureMs.fetch_add(phaseTiming.Elapsed(), std::memory_order_relaxed);
    } else if (!fromAhead) {
        shaderMemory = std::make_shared<ShaderMemory>(memory, &queryPendingWrite, &observePendingWrite, hookWaitCounter(), &QueryPendingSpan);

        static const bool dumpShaders = std::getenv("APS5_DUMP_SHADERS") != nullptr;
        try {
            const BackgroundWaitScope backgroundWait;
            auto invocation = InvocationFor(snapshot, codeOffset, request, AsyncDrawCompile(), &linking);
            timing.Mark("prepared_invocation");

            const auto waitedBefore = traceCapSync() ? Graphics::Recorder::ThreadWaitedMs() : 0.0;
            forgetAtCapture = GuestMemory::ForgetSerial();
            capture = [&] {
                const SampledReadScope sampling(evidenceReads);
                return CaptureInvocation(*shaderMemory, snapshot, codeOffset, request, invocation, &linking);
            }();
            captured = shaderMemory->Regions();
            request.context.memory = captured;
            if (traceCapSync()) traceCapture("dispatch-capture", address, submission.queue, captured, Graphics::Recorder::ThreadWaitedMs() - waitedBefore);
            if (profile) captureMs.fetch_add(phaseTiming.Elapsed(), std::memory_order_relaxed);
            phaseTiming.Phase(PhaseCapture);
            if (dumpShaders) static_cast<void>(dumpRequest(address, request));
            const auto started = std::chrono::steady_clock::now();


            timing.Mark("capture_resources");
            compiledResult = MaterializeInBackground(invocation, capture, request.context.memory, address);
            Graphics::NoteAddressStoreCode(*compiledResult, invocation.Request().shader.code);
            timing.Mark("materialize");
            if (AsyncDrawCompile()) NoteDispatchRecorded(address);
            if (profile && compiledResult->cacheHit) cacheHits.fetch_add(1, std::memory_order_relaxed);
            const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
            static std::atomic<double> totalMs{0};
            if (profile) {
                const auto total = totalMs.fetch_add(elapsed, std::memory_order_relaxed) + elapsed;
                if (elapsed > 200) AgcDriver::ProfilePrint_nid_no_patch("[gpu] compute shader 0x%llx recompile took %.0f ms (%zu SPIR-V words, %zu captured regions, total %.1f s)\n", static_cast<unsigned long long>(address), elapsed, compiledResult->spirv.size(), captured.size(), total / 1000);
            }
            KeepGiantSpirv(compiledResult->specializationId, compiledResult->spirv);
            if (const auto limit = MaxComputeSpirvWords(); limit != 0 && compiledResult->spirv.size() > limit)
                throw std::runtime_error(std::to_string(compiledResult->spirv.size()) + " SPIR-V words, above APS5_MAX_COMPUTE_SPIRV_WORDS (" + std::to_string(limit) + ")");
        } catch (const DrawCompilePending&) {
            NoteDispatchDropped(address);
            return;
        } catch (const std::exception& error) {
            std::string dump;
            if (dumpShaders) {
                const auto regions = shaderMemory->Regions();
                auto failed = request;
                failed.context.memory = regions;
                dump = dumpRequest(address, failed, "_failed");
            }

            std::string reason = error.what();
            if (const auto newline = reason.find('\n'); newline != std::string::npos) reason.resize(newline);
            if (SkipRefusedDispatches()) {
                ReportRefusedDispatch(address, reason);
                return;
            }
            char where[96];
            if (dump.empty()) std::snprintf(where, sizeof(where), "compute shader 0x%llx: ", static_cast<unsigned long long>(address));
            else std::snprintf(where, sizeof(where), "compute shader 0x%llx (%s): ", static_cast<unsigned long long>(address), dump.c_str());
            throw std::runtime_error(where + reason);
        }
        if (profile) recompileMs.fetch_add(phaseTiming.Elapsed(), std::memory_order_relaxed);
        phaseTiming.Phase(PhaseRecompile);
        if (profile && capture != nullptr && DiffGiantSnapshot(address, compiledResult->spirv.size(), capture->snapshot)) phaseLap = lap = std::chrono::steady_clock::now();
        if (!resolving) insertDispatch(address, key, noDispatchCache || !CacheableResult(*compiledResult), profile, registeredShader, forgetAtCapture, memory, shaderMemory, captured, capture, compiledResult, missedEntry, missedDiffering, attachVariant, phaseTiming, linking, relocating ? identity : 0, userData);
        if (linking != nullptr) linking->AppendRegions(captured);
    }
    const auto* registeredViews = capture != nullptr ? &capture->snapshot.registeredImages : keepVariant != nullptr && keepVariant->registeredViews != nullptr ? keepVariant->registeredViews.get() : nullptr;
    const auto* captureLinking = linking != nullptr ? linking.get() : keepVariant != nullptr ? keepVariant->linking.get() : nullptr;
    if (resolving) {
        auto& parked = resolvedAhead()[currentPacketOffset()];
        parked = ResolvedDispatch{};
        parked.address = address;
        parked.key = key;
        parked.identity = relocating ? identity : 0;
        parked.userData = userData;
        parked.indirectArguments = indirectArguments;
        parked.forgetAtCapture = forgetAtCapture;
        std::copy_n(packet.begin(), std::min(packet.size(), parked.packet.size()), parked.packet.begin());
        parked.registeredShader = registeredShader;
        parked.compiledResult = compiledResult;
        parked.keepVariant = keepVariant;
        parked.attachVariant = attachVariant;
        parked.missedEntry = missedEntry;
        parked.shaderMemory = shaderMemory;
        parked.linking = linking;
        parked.captured = std::move(captured);
        parked.liveWords = std::move(liveWords);
        parked.capture = capture;
        parked.dataHit = dataHit;
        parked.cached = cached;
        parked.validated = validated;
        parked.missedDiffering = missedDiffering;
        parked.noDispatchCache = noDispatchCache || (compiledResult != nullptr && !CacheableResult(*compiledResult));
        parked.resolvedAt = std::chrono::steady_clock::now();
        ++groupStats.resolved;
        if (cached) ++groupStats.resolvedHits;
        if (!cached && indirectArguments == 0 && compiledResult != nullptr && !localDevice->HasComputePipeline(*compiledResult)) {
            SubmitComputePrebuild([localDevice, compiledResult, address] {
                try { localDevice->PrebuildComputePipeline(*compiledResult, address); } catch (const std::exception&) {}
            });
        }
        return;
    }
    if (dataSeq != 0 && compiledResult != nullptr) traceDispatchResult(dataSeq, address, fromAhead ? "ahead" : !cached ? "capture" : dataHit ? "data-hit" : "cache-hit", *compiledResult);
    if (verifyDataHits() && dataHit) verifyDataHit(snapshot, codeOffset, request, memory, address, *keepVariant, liveWords, *compiledResult);
    if (indirectArguments != 0 && compiledResult != nullptr && localDevice != nullptr && !localDevice->HasReadyComputePipeline(*compiledResult)) {
        if (recordQueuedLabelsAfterCapture(submission.queue, captured)) {
            dispatch(queue, packet, submission, indirectArguments);
            return;
        }
        recordQueuedLabelsBeforeRead(submission.queue);
        std::array<std::uint32_t, 3> counts{};
        if (localDevice->CheckColdIndirectArguments(indirectArguments, counts) == VulkanDevice::ColdIndirectResult::Empty) {
            noteColdIndirectSkip(address, compiledResult->spirv.size(), indirectArguments, counts);
            try { prebuildSkippedDispatch(localDevice, compiledResult, address); } catch (const std::exception&) {}
            auto& resolved = resolvedAhead();
            resolved.erase(currentPacketOffset());
            if (resolved.empty()) gateOpened() = true;
            if ((packet[4] & 0x2u) != 0) {
                Pm4::PartialGroupThreads(counts, {readRegister(queue.shader, 0x207), readRegister(queue.shader, 0x208), readRegister(queue.shader, 0x209)});
            }
            return;
        }
    }
    if (AsyncDrawCompile() && compiledResult != nullptr && localDevice != nullptr && compiledResult->spirv.size() >= AsyncComputePipelineWords()) {
        const auto ahead = localDevice->ComputePipelineAhead(*compiledResult);
        if (ahead == VulkanDevice::PipelineAhead::Start) {
            try {
                SubmitComputePrebuild([localDevice, compiledResult, address] {
                    try { localDevice->PrebuildComputePipeline(*compiledResult, address); } catch (...) {}
                });
            } catch (...) {
                localDevice->AbandonComputePipelineAhead(*compiledResult);
                throw;
            }
        }
        if ((ahead == VulkanDevice::PipelineAhead::Start || ahead == VulkanDevice::PipelineAhead::Building) && !AwaitPipelineAhead(*localDevice, *compiledResult)) {
            NotePipelineSkip(address, compiledResult->spirv.size());
            return;
        }
        NotePipelineReady(address);
    }

    if (recordQueuedLabelsAfterCapture(submission.queue, captured)) {
        dispatch(queue, packet, submission, indirectArguments);
        return;
    }
    phaseTiming.Phase(PhaseQueuedLabels);
    const auto& compiled = *compiledResult;
    std::vector<Graphics::GuestMemorySnapshot> snapshots;
    snapshots.reserve(captured.size());
    for (const auto& region : captured) snapshots.push_back({region.guestAddress, region.bytes});
    std::array<std::uint32_t, 3> groups{packet[1], packet[2], packet[3]};
    if (indirectArguments == 0 && (packet[4] & 0x20u) != 0) {

        for (std::uint32_t axis = 0; axis < 3; ++axis) {
            const auto threads = std::max(readRegister(queue.shader, 0x207 + axis) & 0xffffu, 1u);
            groups[axis] = ThreadDimensionGroups(groups[axis], threads);
        }
    }
    const auto borderColorTable = Graphics::BorderColorTableBase(queue.userConfig, Graphics::ComputeBorderColorBase);
    const std::uint64_t dispatchThreads = indirectArguments != 0 ? 0 : std::uint64_t{groups[0]} * groups[1] * groups[2] * compute.numThreads[0] * compute.numThreads[1] * compute.numThreads[2];
    std::optional<ShaderRecompiler::ImageOverwriteDispatch> overwriteDispatch;
    if (indirectArguments == 0 && readUserData(queue.shader, computeStartX) == 0 && readUserData(queue.shader, computeStartY) == 0 && readUserData(queue.shader, computeStartZ) == 0) {
        overwriteDispatch.emplace();
        overwriteDispatch->groups = groups;
        overwriteDispatch->partialThreads = compute.partialThreads;
        for (std::size_t index = 0; index < userData.size() && index < overwriteDispatch->userData.size(); ++index) overwriteDispatch->userData[index] = userData[index];
        overwriteDispatch->userCount = static_cast<std::uint32_t>(std::min<std::size_t>(userData.size(), overwriteDispatch->userData.size()));
    }
    const Graphics::OverwriteDispatchScope overwriteScope(overwriteDispatch ? &*overwriteDispatch : nullptr);
    static const bool traceIo = std::getenv("APS5_TRACE_DISPATCH_IO") != nullptr;
    if (traceIo) {

        std::string words;
        if (std::getenv("APS5_TRACE_DISPATCH_IO")[0] == '2') {
            for (const auto word : userData) {
                char text[12];
                std::snprintf(text, sizeof(text), " %08x", word);
                words += text;
            }
        }
        std::fprintf(stderr, "[dispatch-io] queue=0x%x submission=%llu shader 0x%llx%s\n", submission.queue, static_cast<unsigned long long>(submission.serial), static_cast<unsigned long long>(address), words.c_str());
    }

    const auto rethrow = [&](const std::exception& error) {
        if (fromAhead) {
            ++groupStats.deviceRejects;
            dispatch(queue, packet, submission, indirectArguments);
            return true;
        }
        char where[64];
        std::snprintf(where, sizeof(where), "compute shader 0x%llx: ", static_cast<unsigned long long>(address));
        throw std::runtime_error(where + std::string(error.what()) + describeIndirectSource());
    };
    phaseTiming.Phase(PhaseSnapshots);

    bool plain = false;
    if ((pipelined && DispatchMissItemsEnabled()) || lateItem || recipeLess) {
        plain = compiledResult != nullptr && !htileClearCompletion.has_value() && htileMask.bytes == 0u;
        if (plain && !partialLastGroup && MatchSgprPatternFill(packet, std::span(snapshot.code).subspan(codeOffset), userData, compute)) plain = false;
        if (plain && !partialLastGroup) {
            if (const auto clear = Graphics::MatchStorageImageClear(std::span(snapshot.code).subspan(codeOffset), userData, compute, groups)) {
                const auto clearAddress = Graphics::StorageImageClearAddress(*clear);
                if (clearAddress != 0 && Graphics::DepthSurfaceAt(clearAddress)) plain = false;
            }
        }
    }
    if (pipelined && DispatchMissItemsEnabled() && !plain) {
        pipelined = false;
        itemWrites.clear();
        itemNotPlain.fetch_add(1, std::memory_order_relaxed);
        if (DrawPipeline::Queue0().Busy()) DrawPipeline::Queue0().Drain(DrawPipeline::DrainReason::Packet, 0x15, "not_plain");
    }
    if (lateItem || recipeLess) {
        bool queued = plain;
        drainSite = "item_not_plain";
        if (queued && lateItem) {
            queued = std::none_of(captured.begin(), captured.end(), [](const auto& region) { return DrawPipeline::Queue0().Overlaps(region.guestAddress, region.bytes.size()); });
            if (!queued) NoteItemFallback(ItemFallback::Reads);
            if (!queued) drainSite = "item_reads_queued";
        } else if (!plain) {
            NoteItemFallback(lateItem ? ItemFallback::Miss : ItemFallback::NoRecipe);
        }
        if (queued) {
            bool bounded = false;
            itemWrites = DispatchWriteRanges(*compiledResult, bounded);
            pipelined = bounded;
            if (!bounded) NoteItemFallback(ItemFallback::Writes);
            drainSite = "item_writes_unbounded";
        }
        if (pipelined) (lateItem ? itemMisses : itemRecipeLess).fetch_add(1, std::memory_order_relaxed);
        else if (DrawPipeline::Queue0().Busy()) DrawPipeline::Queue0().Drain(DrawPipeline::DrainReason::Packet, 0x15, drainSite);
    }
    if (pipelined) {
        runCaptureCheckHook();
        if (capturedMemoryChanged(captured, {}, captureLinking)) {
            const RecaptureScope recapture;
            dispatch(queue, packet, submission, indirectArguments);
            return;
        }
        const auto recipe = keepVariant != nullptr ? keepVariant->recipe.load(std::memory_order_acquire) : nullptr;
        const auto attach = stampValidate() ? nullptr : keepVariant != nullptr ? keepVariant : attachVariant;
        const std::uint64_t prepareThreads = lateItem || recipeLess ? dispatchThreads : 0;
        const auto epoch = DrawPipeline::EpochToken().load(std::memory_order_relaxed);
        const auto queueId = submission.queue;
        itemCommits.fetch_add(1, std::memory_order_relaxed);
        DrawPipeline::Queue0().Enqueue(DrawPipeline::CommitKind::Dispatch, [this, localDevice = std::move(localDevice), result = compiledResult, capture, registeredViews, borderColorTable, snapshots = std::move(snapshots), liveWords = std::move(liveWords), groups, address, queueId, recipe, keepVariant, attach, prepareThreads, dataHit, epoch, htileClearCompletion, htileMask, shaderMemory, registeredShader] {
            DrawPipeline::FollowEpoch(epoch);
            GuestMemory::SetCurrentPacket(0x15, queueId);
            if (const auto hook = dispatchItemHook.load(std::memory_order_acquire)) hook(snapshots);
            const auto& compiledCommit = *result;
            const bool noteWrites = writeEvidenceEnabled() || traceCapSync();
            try {
                std::shared_ptr<RecipeHit> recipeHit = htileClearCompletion.has_value() ? nullptr : localDevice->PrepareRecipe(recipe, false);
                std::shared_ptr<const Recipe> builtRecipe;
                bool writersNoted = false;
                for (;;) {
                    std::shared_ptr<PreparedDispatch> prepared;
                    if (recipeHit == nullptr || VulkanDevice::VerifyRecipes() || htileClearCompletion.has_value()) prepared = localDevice->PrepareDispatch(compiledCommit, snapshots, prepareThreads, address, htileClearCompletion, registeredViews, borderColorTable);
                    GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Dispatch);
                    std::lock_guard gpuLock(GuestMemory::GpuMutex());
                    recordLabelsForPacket(localDevice.get(), queueId);
                    if (noteWrites && writerKeyedEvidence() && !writersNoted) {
                        noteWrittenBuffers(address, queueId, compiledCommit);
                        writersNoted = true;
                    }
                    if (recipeHit != nullptr) {
                        VulkanDevice::IndirectOutcome outcome{0, 0};
                        const auto recipeResult = localDevice->DispatchRecipe(compiledCommit, groups[0], groups[1], groups[2], 0, address, recipeHit, outcome, VulkanDevice::VerifyRecipes() ? prepared : nullptr, dataHit);
                        if (recipeResult == RecipeOutcome::Rebuild) {
                            recipeHit = nullptr;
                            VulkanDevice::NoteRecipe(VulkanDevice::RecipeEvent::Restart, false);
                            itemRebuilds.fetch_add(1, std::memory_order_relaxed);
                            continue;
                        }
                    } else {
                        localDevice->Dispatch(compiledCommit, groups[0], groups[1], groups[2], snapshots, address, std::move(prepared), htileClearCompletion.has_value() || attach == nullptr ? nullptr : &builtRecipe, htileClearCompletion, registeredViews, borderColorTable);
                    }
                    if (htileMask.bytes != 0u) localDevice->NoteHtileMask(htileMask);
                    break;
                }
                if (noteWrites && !writerKeyedEvidence()) noteWrittenBuffers(address, queueId, compiledCommit);
                if (builtRecipe != nullptr) {
                    if (dataHit) {
                        auto own = std::make_shared<Recipe>(*builtRecipe);
                        own->dataWordsHash = Graphics::ShaderResources::DataWordsHash({ShaderRecompiler::ShaderStage::Compute, keepVariant->compiled.get(), 0});
                        builtRecipe = std::move(own);
                    }
                    attach->recipe.store(std::move(builtRecipe), std::memory_order_release);
                    VulkanDevice::NoteRecipe(VulkanDevice::RecipeEvent::Attach, false);
                }
            } catch (const std::exception& error) {
                char where[64];
                std::snprintf(where, sizeof(where), "compute shader 0x%llx: ", static_cast<unsigned long long>(address));
                throw std::runtime_error(where + std::string(error.what()));
            }
        }, std::move(itemWrites));
        ReportDispatchItems(profile);
        return;
    }

    std::shared_ptr<RecipeHit> recipeHit;
    if (cached && keepVariant != nullptr && !stampValidate()) {
        recipeHit = htileClearCompletion.has_value() ? nullptr : localDevice->PrepareRecipe(keepVariant->recipe.load(std::memory_order_acquire), indirectArguments != 0);
        phaseTiming.Phase(PhaseRecipePrecheck);
    }

    std::shared_ptr<const Recipe> builtRecipe;
    auto* const attachTo = stampValidate() ? nullptr : keepVariant != nullptr ? keepVariant.get() : attachVariant.get();
    bool writersNoted = false;
    const bool noteWrites = writeEvidenceEnabled() || traceCapSync();
    const auto keysFill = indirectArguments == 0 && !partialLastGroup ? MatchSgprPatternFill(packet, std::span(snapshot.code).subspan(codeOffset), userData, compute) : std::nullopt;
    const auto filledKeys = keysFill ? KeysFillMemo(keysFill->pattern, false, true) : std::nullopt;
    if (keysFill) Graphics::RetireMultisampleColorTargetsOnFmaskWrite(keysFill->base, keysFill->bytes);

    std::optional<Graphics::DepthPlaneClear> depthPlaneClear;
    if (indirectArguments == 0 && !partialLastGroup) {
        if (const auto clear = Graphics::MatchStorageImageClear(std::span(snapshot.code).subspan(codeOffset), userData, compute, groups)) {
            const auto clearAddress = Graphics::StorageImageClearAddress(*clear);
            if (clearAddress != 0 && Graphics::DepthSurfaceAt(clearAddress)) {
                GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::Dispatch);
                std::lock_guard clearLock(GuestMemory::GpuMutex());
                recordLabelsForPacket(localDevice.get(), submission.queue);
                depthPlaneClear.emplace(*clear);
            }
        }
    }
    static const bool groupAheadKeepsCommitting = std::getenv("APS5_GROUP_AHEAD_KEEP_COMMITTING") != nullptr;
    bool captureChecked = fromAhead && !groupAheadKeepsCommitting;

    for (;;) {

        std::shared_ptr<PreparedDispatch> prepared;
        if (recipeHit == nullptr || VulkanDevice::VerifyRecipes()) {
            try {
                prepared = localDevice->PrepareDispatch(compiled, snapshots, dispatchThreads, address, htileClearCompletion, registeredViews, borderColorTable);
            } catch (const std::exception& error) {
                if (rethrow(error)) return;
            }
            if (profile) {
                const auto now = std::chrono::steady_clock::now();
                const auto prepareMs = std::chrono::duration<double, std::milli>(now - phaseLap).count();
                phaseLap = now;
                double parts = 0;
                if (prepared != nullptr) {
                    const auto phases = VulkanDevice::PreparePhaseMs(*prepared);
                    phaseMs[PhasePrepareKey] += phases[0];
                    phaseMs[PhasePrepareFind] += phases[1];
                    phaseMs[PhasePreparePrecollect] += phases[2];
                    phaseMs[PhasePreparePresync] += phases[3];
                    phaseMs[PhasePrepareStageA] += phases[4];
                    for (const auto part : phases) parts += part;
                }
                phaseMs[PhasePrepareOther] += std::max(0.0, prepareMs - parts);
            }
        }
        GuestMemory::TagGpuLockSite(indirectArguments != 0 ? GuestMemory::GpuLockSite::Indirect : GuestMemory::GpuLockSite::Dispatch);
        std::unique_lock gpuLock(GuestMemory::GpuMutex());
        phaseTiming.Phase(PhaseLockWait);
        HeldTiming held(profile && Graphics::RuntimeSwitches::Set(Graphics::RuntimeSwitch::ShortGpuLock), indirectArguments != 0, submission.queue);
        if (!captureChecked) {
            captureChecked = true;
            runCaptureCheckHook();
            if (capturedMemoryChanged(captured, snapshots, captureLinking)) {
                held.End();
                gpuLock.unlock();
                const RecaptureScope recapture;
                dispatch(queue, packet, submission, indirectArguments);
                return;
            }
        }
        held.Step(HeldCaptureCheck);

        recordLabelsForPacket(localDevice.get(), submission.queue);
        phaseTiming.Phase(PhaseLabels);
        held.Step(HeldLabels);
        if (noteWrites && writerKeyedEvidence() && !writersNoted) {
            noteWrittenBuffers(address, submission.queue, compiled);
            writersNoted = true;
        }
        phaseTiming.Phase(PhaseNoteWriters);
        held.Step(HeldNoteWriters);
        auto* const keysRecorder = filledKeys ? Graphics::Recorder::Active() : nullptr;
        const auto keysNoteBefore = keysRecorder != nullptr ? keysRecorder->LastWriteNote(keysFill->base, keysFill->bytes) : 0;
        try {
            if (recipeHit != nullptr) {
                VulkanDevice::IndirectOutcome outcome{0, 0};
                const auto result = localDevice->DispatchRecipe(compiled, groups[0], groups[1], groups[2], indirectArguments, address, recipeHit, outcome, VulkanDevice::VerifyRecipes() ? prepared : nullptr, dataHit, threadGroup);
                if (result == RecipeOutcome::Rebuild) {

                    recipeHit = nullptr;
                    VulkanDevice::NoteRecipe(VulkanDevice::RecipeEvent::Restart, indirectArguments != 0);
                    continue;
                }
                if (indirectArguments != 0) countIndirect(outcome.cpuReason, outcome.argumentReadMs);
            } else if (indirectArguments != 0) {
                const auto outcome = localDevice->DispatchIndirect(compiled, indirectArguments, snapshots, address, std::move(prepared), attachTo != nullptr ? &builtRecipe : nullptr, threadGroup, registeredViews, borderColorTable);
                countIndirect(outcome.cpuReason, outcome.argumentReadMs);
            } else {
                localDevice->Dispatch(compiled, groups[0], groups[1], groups[2], snapshots, address, std::move(prepared), htileClearCompletion.has_value() ? nullptr : (attachTo != nullptr ? &builtRecipe : nullptr), htileClearCompletion, registeredViews, borderColorTable);
            }
        } catch (const std::exception& error) {
            held.Step(HeldDeviceCall);
            held.End();
            if (rethrow(error)) return;
        }
        held.Step(HeldDeviceCall);
        if (keysRecorder != nullptr && keysRecorder == Graphics::Recorder::Active()) {
            const auto note = keysRecorder->LastWriteNote(keysFill->base, keysFill->bytes);
            if (note != 0 && note != keysNoteBefore) Graphics::NoteKeysFillOnGpu(keysFill->base, keysFill->bytes, *filledKeys);
        }
        if (htileMask.bytes != 0u) localDevice->NoteHtileMask(htileMask);
        if (builtRecipe != nullptr) {
            if (dataHit) {

                auto own = std::make_shared<Recipe>(*builtRecipe);
                own->dataWordsHash = Graphics::ShaderResources::DataWordsHash({ShaderRecompiler::ShaderStage::Compute, keepVariant->compiled.get(), 0});
                builtRecipe = std::move(own);
            }
            attachTo->recipe.store(std::move(builtRecipe), std::memory_order_release);
            VulkanDevice::NoteRecipe(VulkanDevice::RecipeEvent::Attach, indirectArguments != 0);
        }
        break;
    }
    phaseTiming.Phase(PhaseDevice);
    if (noteWrites && !writerKeyedEvidence()) noteWrittenBuffers(address, submission.queue, compiled);
    if (profile) deviceMs.fetch_add(phaseTiming.Elapsed(), std::memory_order_relaxed);
    phaseTiming.Phase(PhaseTail);
    if (profile) {
        auto& pending = pendingDispatchPhases();
        pending.outcome = DispatchOutcome::Real;
        pending.phases = true;
        pending.hit = cached;
        pending.validated = validated;
        pending.ms = phaseMs;
        pending.tailAt = phaseLap;
        pending.gpuMode = {};
        if (capture != nullptr) pending.gpuMode.Note(capture->plan.get());
    }
    if (profile && dispatches.fetch_add(1, std::memory_order_relaxed) % 100 == 99) {
        std::uint64_t hits = 0;
        std::uint64_t evictions = 0;
        {
            std::lock_guard cacheLock(dispatchCacheMutex);
            hits = dispatchCacheHits;
            evictions = dispatchCacheEvictions;
        }
        AgcDriver::ProfilePrint_nid_no_patch( "[gpu] %llu dispatches (%llu dispatch cache hits, %llu evictions, %llu recompile cache hits): capture %.1f s, cache key %.1f s, recompile %.1f s, device %.1f s\n", static_cast<unsigned long long>(dispatches.load(std::memory_order_relaxed)), static_cast<unsigned long long>(hits), static_cast<unsigned long long>(evictions), static_cast<unsigned long long>(cacheHits.load(std::memory_order_relaxed)), captureMs.load(std::memory_order_relaxed) / 1000, keyMs.load(std::memory_order_relaxed) / 1000, recompileMs.load(std::memory_order_relaxed) / 1000, deviceMs.load(std::memory_order_relaxed) / 1000);
    }
}

}
