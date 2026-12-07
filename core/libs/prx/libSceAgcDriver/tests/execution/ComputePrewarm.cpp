#include "prx/libSceAgcDriver/Execution/include/ComputePrewarm.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/ComputePrewarmManifest.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Context.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Pipeline.hpp"
#include "prx/libSceAgcDriver/Graphics/include/PipelineJournal.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Texture.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "prx/libc/include/GuestArena.hpp"
#include "prx/libc/include/GuestWriteWatch.hpp"
#include "../ForeignCacheEntryFixture.hpp"
#include "../NarrowConstantStoreFixture.hpp"
#include "Optimization/ResourceProgram.hpp"
#include "ControlFlow/RequestSerializer.hpp"
#include "Recompiler.hpp"
#include "ShaderDiskCache.hpp"
#include "VulkanTestDevice.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <tlhelp32.h>
#else
#include <sys/mman.h>
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace AgcDriver {

struct VulkanDeviceTestAccess {
    static Graphics::Context ContextOf(const VulkanDevice& device) { return device.graphicsContext(); }
};

}

namespace {

using AgcDriver::Graphics::Require;
namespace Manifest = AgcDriver::Graphics::PrewarmManifest;

constexpr std::size_t BlockBytes = 65536;

class Block {
public:
    explicit Block(std::size_t bytes) : bytes(bytes), watched(AgcDriver::GuestMemory::WriteWatched()) {
#ifdef _WIN32
        if (watched) {
            data = static_cast<std::uint8_t*>(GuestArena::GuestArenaAllocate_nid_postfix(bytes, BlockBytes));
            GuestArena::GuestArenaCommit_nid_postfix(data, bytes, PAGE_READWRITE, bytes);
        } else {
            data = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
        }
#else
        if (watched) {
            void* raw = mmap(nullptr, bytes + BlockBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            Require(raw != MAP_FAILED, "cannot map the guest block");
            const auto begin = reinterpret_cast<std::uintptr_t>(raw);
            const auto aligned = (begin + BlockBytes - 1) & ~(static_cast<std::uintptr_t>(BlockBytes) - 1);
            if (aligned != begin) munmap(raw, aligned - begin);
            if (aligned + bytes != begin + bytes + BlockBytes) munmap(reinterpret_cast<void*>(aligned + bytes), begin + BlockBytes - aligned);
            data = reinterpret_cast<std::uint8_t*>(aligned);
            GuestWriteWatch::GuestWriteWatchRegister_nid_postfix(data, bytes);
        } else {
            data = static_cast<std::uint8_t*>(std::aligned_alloc(BlockBytes, bytes));
        }
#endif
        Require(data != nullptr, "cannot allocate the guest block");
        GuestAllocations::Mutation mutation;
        mutation.Add(data, bytes, true, true, true);
    }

    ~Block() {
        AgcDriver::Graphics::StorageTexture::FlushPending(Address(), bytes, nullptr, "test release");
        {
            GuestAllocations::Mutation mutation;
            mutation.Remove(data);
        }
#ifdef _WIN32
        if (watched) {
            GuestArena::GuestArenaReset_nid_postfix(data, bytes);
            GuestArena::GuestArenaRelease_nid_postfix(data, bytes);
        } else {
            VirtualFree(data, 0, MEM_RELEASE);
        }
#else
        if (watched) {
            munmap(data, bytes);
            GuestWriteWatch::GuestWriteWatchUnregister_nid_postfix(data, bytes);
        } else {
            std::free(data);
        }
#endif
    }

    Block(const Block&) = delete;
    Block& operator=(const Block&) = delete;
    std::uint64_t Address() const { return reinterpret_cast<std::uintptr_t>(data); }
    std::size_t bytes;
    bool watched;
    std::uint8_t* data = nullptr;
};

struct ComputeProgram {
    std::vector<std::uint32_t> code{NarrowConstantStoreFixture::Code.begin(), NarrowConstantStoreFixture::Code.end()};
    std::array<std::uint32_t, 2> userData{};
    std::array<ShaderRecompiler::MemoryRegion, 1> memory{};
    ShaderRecompiler::RecompileRequest request{};

    ComputeProgram(const AgcDriver::VulkanDevice& device, const Block& block) {
        using namespace ShaderRecompiler;
        const auto address = block.Address();
        userData = {static_cast<std::uint32_t>(address), static_cast<std::uint32_t>(address >> 32u)};
        const std::span<const std::uint32_t> words(code);
        memory = {{{reinterpret_cast<std::uintptr_t>(words.data()), std::as_bytes(words)}}};
        const ShaderComputeStageInfo compute{{NarrowConstantStoreFixture::Threads, 1, 1}, 0, {false, false, false}, false, 1, {}};
        request = RecompileRequest{
            {ShaderStage::Compute, reinterpret_cast<std::uintptr_t>(words.data()), words, 0, {}},
            {32u, 0, userData, compute, std::nullopt, std::nullopt, memory},
            device.ComputeTarget(32u), {0, 0, 0, 128}, std::nullopt, true,
        };
    }

    std::uint64_t Address() const { return reinterpret_cast<std::uintptr_t>(code.data()); }
};

void ExpectConstantStore(const Block& block, const char* what) {
    using namespace NarrowConstantStoreFixture;
    for (std::size_t offset = 0; offset < Threads * LaneBytes; ++offset) {
        const auto expected = ExpectedLane[offset % LaneBytes];
        Require(block.data[offset] == expected, std::string(what) + ": byte " + std::to_string(offset) + " is " + std::to_string(block.data[offset]) + ", expected " + std::to_string(expected));
    }
}

void Dispatch(AgcDriver::VulkanDevice& device, const ComputeProgram& program, const ShaderRecompiler::RecompileResult& result, Block& block, const char* what) {
    std::memset(block.data, NarrowConstantStoreFixture::Fill, block.bytes);
    device.Dispatch(result, 1, 1, 1, {}, program.Address());
    device.WaitIdle();
    ExpectConstantStore(block, what);
}

ShaderRecompiler::RecordedSpecialization RecordedOf(const ShaderRecompiler::RecompileResult& result) {
    return {result.moduleSpecialization, ShaderRecompiler::RecordedBindingsOf(result), static_cast<std::uint32_t>(result.pushConstants.size())};
}

std::shared_ptr<const ShaderRecompiler::RecompileResult> Materialize(const ComputeProgram& program, const ShaderRecompiler::SourceHandle& handle, const ShaderRecompiler::RecompileResult& atUse) {
    const auto materialized = ShaderRecompiler::MaterializeRecordedSpecialization(program.request, handle, RecordedOf(atUse));
    Require(materialized.refusal == ShaderRecompiler::RecordedRefusal::None && materialized.result != nullptr, "the dispatch's specialization was refused when materialized from its record");
    Require(AgcDriver::Graphics::DescribedPipelineIdentity(*materialized.result) == AgcDriver::Graphics::DescribedPipelineIdentity(atUse), "the materialized record has another pipeline identity than the dispatch");
    return materialized.result;
}

Manifest::PipelineRecord PipelineRecordOf(const ComputeProgram& program, const ShaderRecompiler::RecompileResult& atUse, std::uint64_t version) {
    Manifest::PipelineRecord record;
    record.sourceVersion = version;
    record.key = AgcDriver::ComputePrewarm::KeyOf(program.request);
    record.sequence = 1u;
    record.spirvWords = atUse.spirv.size();
    record.identity = AgcDriver::Graphics::DescribedPipelineIdentity(atUse);
    record.pushBytes = static_cast<std::uint32_t>(atUse.pushConstants.size());
    record.hostSubgroupSize = atUse.hostSubgroupSize;
    record.flags = atUse.moduleSpecialization != nullptr ? Manifest::PipelineSpecialized : 0u;
    if (atUse.moduleSpecialization != nullptr) {
        record.classes = atUse.moduleSpecialization->classes;
        record.constants = atUse.moduleSpecialization->constants;
    }
    record.bindings = ShaderRecompiler::RecordedBindingsOf(atUse);
    return record;
}

void AdoptionTest() {
    Block compute(BlockBytes);
    const auto device = OpenVulkanTestDevice();
    Require(device != nullptr, "the device could not be opened");
    device->WaitForPipelineJournalReplay();
    ComputeProgram program(*device, compute);
    const auto handle = ShaderRecompiler::PrepareShader(program.request);
    AgcDriver::ComputePrewarm::Offer(program.request, handle);
    const auto atUse = ShaderRecompiler::Recompile(program.request);
    Require(atUse.moduleSpecialization != nullptr, "the dispatch's result does not name the constants its module was specialized with");
    const auto prewarmed = Materialize(program, *handle, atUse);
    AgcDriver::Graphics::FlushPipelineJournal();
    const auto journal = AgcDriver::Graphics::PipelineJournalTotals().recordedCompute;
    Require(device->PrewarmComputePipeline(*prewarmed, program.Address()) == AgcDriver::VulkanDevice::PrewarmOutcome::Built, "the prewarm did not build the pipeline");
    Require(device->ComputePipelinesCreated() == 1u, "the prewarm did not build exactly one pipeline");
    Require(device->PrewarmComputePipeline(*prewarmed, program.Address()) == AgcDriver::VulkanDevice::PrewarmOutcome::Present, "a second prewarm of the same pipeline was not found present");
    AgcDriver::Graphics::FlushPipelineJournal();
    Require(AgcDriver::Graphics::PipelineJournalTotals().recordedCompute == journal, "the prewarm journaled a pipeline no dispatch has used");
    const auto usedBefore = AgcDriver::ComputePrewarm::Totals().used;
    Dispatch(*device, program, atUse, compute, "the dispatch through the prewarmed pipeline");
    Require(device->ComputePipelinesCreated() == 1u, "the dispatch built the pipeline the prewarm had built: " + std::to_string(device->ComputePipelinesCreated()) + " pipelines created");
    AgcDriver::Graphics::FlushPipelineJournal();
    Require(AgcDriver::Graphics::PipelineJournalTotals().recordedCompute == journal + 1u, "the first use of the prewarmed pipeline was not journaled");
    Require(AgcDriver::ComputePrewarm::Totals().used == usedBefore + 1u, "the first use of the prewarmed pipeline was not counted");
    Dispatch(*device, program, atUse, compute, "a second dispatch");
    AgcDriver::ComputePrewarm::Flush();
    const auto key = AgcDriver::ComputePrewarm::KeyOf(program.request);
    const auto contents = Manifest::Read(Manifest::DefaultPath());
    std::size_t pipelines = 0;
    for (const auto& record : contents.pipelines) {
        if (record.key != key || record.sourceVersion != ShaderRecompiler::ShaderDiskCache::SourceVersion()) continue;
        ++pipelines;
        Require(record.Specialized() && record.constants == atUse.moduleSpecialization->constants && record.classes == atUse.moduleSpecialization->classes && record.bindings == ShaderRecompiler::RecordedBindingsOf(atUse) && record.pushBytes == atUse.pushConstants.size() && record.identity == AgcDriver::Graphics::DescribedPipelineIdentity(atUse), "the manifest's pipeline record is not the dispatch's specialization");
    }
    const auto programs = std::ranges::count_if(contents.programs, [&](const Manifest::ProgramRecord& record) { return record.key == key && !record.request.empty(); });
    Require(pipelines == 1u && programs == 1, "the manifest holds " + std::to_string(pipelines) + " pipeline records and " + std::to_string(programs) + " program records for the program, not one of each");
    std::puts("compute prewarm adoption: a prewarmed pipeline is built once, journaled and recorded at its first use only");
}

void RefusedAtUseTest() {
    Block compute(BlockBytes);
    const auto device = OpenVulkanTestDevice();
    Require(device != nullptr, "the device could not be opened");
    device->WaitForPipelineJournalReplay();
    ComputeProgram program(*device, compute);
    const auto handle = ShaderRecompiler::PrepareShader(program.request);
    AgcDriver::ComputePrewarm::Offer(program.request, handle);
    const auto atUse = ShaderRecompiler::Recompile(program.request);
    Require(atUse.scratchPoolSlotDwords == 0u, "the fixture already uses a scratch pool");
    auto changed = *Materialize(program, *handle, atUse);
    changed.scratchPoolSlotDwords = 64u;
    Require(AgcDriver::Graphics::DescribedPipelineIdentity(changed) == AgcDriver::Graphics::DescribedPipelineIdentity(atUse), "the changed prewarm result has another identity");
    Require(device->PrewarmComputePipeline(changed, program.Address()) == AgcDriver::VulkanDevice::PrewarmOutcome::Built && device->ComputePipelinesCreated() == 1u, "the changed prewarm result was not built");
    const auto before = AgcDriver::ComputePrewarm::Totals();
    Dispatch(*device, program, atUse, compute, "the dispatch beside a prewarmed pipeline built from other inputs");
    const auto after = AgcDriver::ComputePrewarm::Totals();
    Require(device->ComputePipelinesCreated() == 2u, "the dispatch took a prewarmed pipeline built over another pipeline layout");
    Require(after.refusedAtUse == before.refusedAtUse + 1u && after.used == before.used, "the refused prewarm was not counted as refused at use");
    std::puts("compute prewarm refused at use: a pipeline whose creation inputs differ from the dispatch's is built again");
}

void AwaitPrewarmingTest() {
    using Ahead = AgcDriver::VulkanDevice::PipelineAhead;
    Block compute(BlockBytes);
    const auto device = OpenVulkanTestDevice();
    Require(device != nullptr, "the device could not be opened");
    device->WaitForPipelineJournalReplay();
    ComputeProgram program(*device, compute);
    const auto handle = ShaderRecompiler::PrepareShader(program.request);
    const auto atUse = ShaderRecompiler::Recompile(program.request);
    const auto prewarmed = Materialize(program, *handle, atUse);
    auto* synchronization = AgcDriver::VulkanDeviceTestAccess::ContextOf(*device).pipelineCacheSynchronization;
    Require(synchronization != nullptr, "the device has no pipeline cache whose creations the test can hold");
    auto held = synchronization->LockForSnapshot();
    auto prewarm = std::async(std::launch::async, [&] { return device->PrewarmComputePipeline(*prewarmed, program.Address()); });
    const auto started = std::chrono::steady_clock::now();
    while (!device->HasComputePipeline(atUse) && std::chrono::steady_clock::now() - started < std::chrono::seconds(10)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const bool warming = device->HasComputePipeline(atUse);
    const auto ahead = warming ? device->ComputePipelineAhead(atUse) : Ahead::Unavailable;
    const bool waited = warming && !device->AwaitComputePipelineAhead(atUse, std::chrono::steady_clock::now() + std::chrono::milliseconds(50));
    held.unlock();
    const bool settled = device->AwaitComputePipelineAhead(atUse, std::chrono::steady_clock::now() + std::chrono::seconds(60));
    const auto outcome = prewarm.get();
    Require(warming, "the prewarm did not start building while the pipeline cache was held");
    Require(ahead == Ahead::Building, "a dispatch ahead of a prewarm in flight was not told that its pipeline is building");
    Require(waited, "the ahead wait returned while the prewarm of its pipeline was still building");
    Require(settled && outcome == AgcDriver::VulkanDevice::PrewarmOutcome::Built && device->ComputePipelinesCreated() == 1u, "the ahead wait did not end when the prewarm built the pipeline");
    Require(device->ComputePipelineAhead(atUse) == Ahead::Built && device->AwaitComputePipelineAhead(atUse, std::chrono::steady_clock::now()), "a prewarmed pipeline was not ready to a dispatch ahead");
    const auto usedBefore = AgcDriver::ComputePrewarm::Totals().used;
    Dispatch(*device, program, atUse, compute, "the dispatch after waiting ahead for the prewarm");
    Require(device->ComputePipelinesCreated() == 1u && AgcDriver::ComputePrewarm::Totals().used == usedBefore + 1u, "the dispatch built the pipeline again after waiting ahead for its prewarm: " + std::to_string(device->ComputePipelinesCreated()) + " pipelines created");
    std::puts("compute prewarm await: the ahead wait waits for a prewarm in flight within its deadline, and the dispatch then takes the prewarmed pipeline");
}

void PrewarmFailureTest() {
    using Ahead = AgcDriver::VulkanDevice::PipelineAhead;
    Block compute(BlockBytes);
    const auto device = OpenVulkanTestDevice();
    Require(device != nullptr, "the device could not be opened");
    ComputeProgram program(*device, compute);
    const auto handle = ShaderRecompiler::PrepareShader(program.request);
    const auto atUse = ShaderRecompiler::Recompile(program.request);
    auto unbuildable = *Materialize(program, *handle, atUse);
    unbuildable.fullSubgroups = true;
    unbuildable.hostSubgroupSize = 16u;
    bool failed = false;
    try {
        static_cast<void>(device->PrewarmComputePipeline(unbuildable, program.Address()));
    } catch (const std::exception&) {
        failed = true;
    }
    Require(failed, "the prewarm of a pipeline that needs full subgroups of 16 lanes did not fail");
    Require(!device->HasComputePipeline(unbuildable), "a failed prewarm left its pipeline found");
    Require(!device->AwaitComputePipelineAhead(unbuildable, std::chrono::steady_clock::now() + std::chrono::milliseconds(50)), "a dispatch ahead whose prewarm failed was told its pipeline is settled, so it would build the pipeline at use on its own thread");
    Require(device->ComputePipelineAhead(unbuildable) == Ahead::Start, "a dispatch ahead after a failed prewarm was not told to start the ahead build");
    device->AbandonComputePipelineAhead(unbuildable);
    Require(device->AwaitComputePipelineAhead(unbuildable, std::chrono::steady_clock::now()), "an ahead build that failed after the prewarm did is not settled");
    std::puts("compute prewarm failure: a dispatch ahead of a prewarm that failed is deferred to an ahead build of its own instead of building at use");
}

void QueuedAtUseTest() {
    using Ahead = AgcDriver::VulkanDevice::PipelineAhead;
    Block compute(BlockBytes);
    const auto device = OpenVulkanTestDevice();
    Require(device != nullptr, "the device could not be opened");
    device->WaitForPipelineJournalReplay();
    ComputeProgram program(*device, compute);
    const auto atUse = ShaderRecompiler::Recompile(program.request);
    Require(device->ComputePipelineAhead(atUse) == Ahead::Start, "the pipeline was not queued for a build ahead");
    Require(device->ComputePipelineAhead(atUse) == Ahead::Building, "a pipeline queued for a build ahead was not reported as building");
    Dispatch(*device, program, atUse, compute, "the first use of a pipeline queued for a build ahead that has not started");
    Require(device->ComputePipelinesCreated() == 1u, "the first use of a pipeline queued for a build ahead created " + std::to_string(device->ComputePipelinesCreated()) + " pipelines, expected 1");
    Require(device->ComputePipelineAhead(atUse) == Ahead::Built, "the pipeline its first use built was not found built while its build ahead was still queued");
    device->PrebuildComputePipeline(atUse, program.Address());
    Require(device->ComputePipelinesCreated() == 1u, "the queued build ahead built the pipeline its first use had built: " + std::to_string(device->ComputePipelinesCreated()) + " pipelines created");
    Require(device->ComputePipelineAhead(atUse) == Ahead::Built && device->AwaitComputePipelineAhead(atUse, std::chrono::steady_clock::now()), "the pipeline was not settled once its queued build ahead ran");
    Dispatch(*device, program, atUse, compute, "a second dispatch after the queued build ahead ran");
    Require(device->ComputePipelinesCreated() == 1u, "a later dispatch built the pipeline again: " + std::to_string(device->ComputePipelinesCreated()) + " pipelines created");
    std::puts("compute prewarm queued at use: the first use of a pipeline whose build ahead is queued but not started builds it once without waiting, and the build ahead then finds it built");
}

std::set<std::uint32_t> ProcessThreads(bool belowNormalOnly) {
    std::set<std::uint32_t> threads;
#ifdef _WIN32
    const HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    Require(snapshot != INVALID_HANDLE_VALUE, "the process's threads cannot be listed");
    THREADENTRY32 entry{};
    entry.dwSize = sizeof(entry);
    for (BOOL more = Thread32First(snapshot, &entry); more; more = Thread32Next(snapshot, &entry)) {
        if (entry.th32OwnerProcessID != GetCurrentProcessId()) continue;
        if (belowNormalOnly) {
            const HANDLE thread = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, entry.th32ThreadID);
            if (thread == nullptr) continue;
            const int priority = GetThreadPriority(thread);
            CloseHandle(thread);
            if (priority == THREAD_PRIORITY_ERROR_RETURN || priority >= THREAD_PRIORITY_NORMAL) continue;
        }
        threads.insert(entry.th32ThreadID);
    }
    CloseHandle(snapshot);
#else
    static_cast<void>(belowNormalOnly);
#endif
    return threads;
}

void PredictTest(bool current) {
    Block compute(BlockBytes);
    const auto device = OpenVulkanTestDevice();
    Require(device != nullptr, "the device could not be opened");
    ComputeProgram program(*device, compute);
    const auto atUse = ShaderRecompiler::Recompile(program.request);
    Require(atUse.moduleSpecialization != nullptr, "the dispatch's result does not name the constants its module was specialized with");
    const auto version = ShaderRecompiler::ShaderDiskCache::SourceVersion();
    const auto earlier = current ? version : version ^ 0x5a5a5a5a5a5a5a5aull;
    const std::vector<Manifest::Record> records{Manifest::Encode(Manifest::VersionRecord{earlier, Manifest::OriginRecorded, 0}), Manifest::Encode(PipelineRecordOf(program, atUse, earlier))};
    Require(Manifest::Append(Manifest::DefaultPath(), records), "the manifest could not be written");
    const auto threadsBefore = ProcessThreads(false);
    device->WaitForPipelineJournalReplay();
    const auto handle = ShaderRecompiler::PrepareShader(program.request);
    AgcDriver::ComputePrewarm::Offer(program.request, handle);
    AgcDriver::ComputePrewarm::WaitIdle();
    const auto prewarmed = AgcDriver::ComputePrewarm::Totals();
    std::size_t lowered = 0;
    for (const auto thread : ProcessThreads(true)) lowered += threadsBefore.contains(thread) ? 0u : 1u;
    if (current) {
        Require(prewarmed.predicted == 0u && prewarmed.built == 0u && device->ComputePipelinesCreated() == 0u, "a pipeline the current version already recorded was predicted");
        Dispatch(*device, program, atUse, compute, "the dispatch without a prediction");
        Require(device->ComputePipelinesCreated() == 1u && AgcDriver::ComputePrewarm::Totals().used == 0u, "the dispatch did not build its pipeline itself");
        std::puts("compute prewarm prediction: a pipeline the current version recorded is left to the journal");
        return;
    }
    Require(prewarmed.predicted == 1u && prewarmed.built == 1u && device->ComputePipelinesCreated() == 1u, "an earlier version's record was not prewarmed when its program was offered: " + std::to_string(prewarmed.predicted) + " predicted, " + std::to_string(prewarmed.built) + " built, " + std::to_string(prewarmed.failed) + " failed, " + std::to_string(prewarmed.refusedIds + prewarmed.refusedShape + prewarmed.refusedPush + prewarmed.refusedClasses) + " refused");
    Require(lowered == 0u, std::to_string(lowered) + " prewarm threads stayed below normal priority after their build, so the next specialization they run would hold a dispatch of the same module behind a starved thread");
    Dispatch(*device, program, atUse, compute, "the dispatch through the predicted pipeline");
    Require(device->ComputePipelinesCreated() == 1u && AgcDriver::ComputePrewarm::Totals().used == 1u, "the dispatch did not use the predicted pipeline");
    std::puts("compute prewarm prediction: an earlier version's record is built in the background, below normal priority only while the driver compiles it, and used by the dispatch");
}

void ReplacementTest() {
    Block compute(BlockBytes);
    auto first = OpenVulkanTestDevice();
    Require(first != nullptr, "the device without a window could not be opened");
    ComputeProgram program(*first, compute);
    const auto atUse = ShaderRecompiler::Recompile(program.request);
    Require(atUse.moduleSpecialization != nullptr, "the dispatch's result does not name the constants its module was specialized with");
    const auto earlier = ShaderRecompiler::ShaderDiskCache::SourceVersion() ^ 0x5a5a5a5a5a5a5a5aull;
    const std::vector<Manifest::Record> records{Manifest::Encode(Manifest::VersionRecord{earlier, Manifest::OriginRecorded, 0}), Manifest::Encode(PipelineRecordOf(program, atUse, earlier))};
    Require(Manifest::Append(Manifest::DefaultPath(), records), "the manifest could not be written");
    first->WaitForPipelineJournalReplay();
    const auto handle = ShaderRecompiler::PrepareShader(program.request);
    AgcDriver::ComputePrewarm::Offer(program.request, handle);
    AgcDriver::ComputePrewarm::WaitIdle();
    Require(AgcDriver::ComputePrewarm::Totals().built == 1u && first->ComputePipelinesCreated() == 1u, "the device that is replaced did not prewarm the predicted pipeline");
    {
        std::lock_guard gpu(AgcDriver::GuestMemory::GpuMutex());
        first->PrepareForReplacement();
    }
    const auto second = OpenVulkanTestDevice();
    Require(second != nullptr, "the replacement device could not be opened");
    second->WaitForPipelineJournalReplay();
    AgcDriver::ComputePrewarm::WaitIdle();
    const auto rebuilt = AgcDriver::ComputePrewarm::Totals();
    Require(rebuilt.built == 2u && second->ComputePipelinesCreated() == 1u, "the pipeline prewarmed on the replaced device was not prewarmed again on its replacement: " + std::to_string(rebuilt.built) + " built, " + std::to_string(second->ComputePipelinesCreated()) + " created on the replacement");
    Dispatch(*second, program, atUse, compute, "the dispatch on the replacement device");
    Require(second->ComputePipelinesCreated() == 1u && AgcDriver::ComputePrewarm::Totals().used == 1u, "the dispatch on the replacement did not use the pipeline prewarmed again");
    std::puts("compute prewarm replacement: a pipeline prewarmed on a device that is replaced is prewarmed again on its replacement");
}

void ImportTest(const std::filesystem::path& directory) {
    Block compute(BlockBytes);
    const auto device = OpenVulkanTestDevice();
    Require(device != nullptr, "the device could not be opened");
    device->WaitForPipelineJournalReplay();
    ComputeProgram program(*device, compute);
    const auto handle = ShaderRecompiler::PrepareShader(program.request);
    AgcDriver::ComputePrewarm::Offer(program.request, handle);
    const auto atUse = ShaderRecompiler::Recompile(program.request);
    Require(atUse.moduleSpecialization != nullptr, "the dispatch's result does not name the constants its module was specialized with");
    Dispatch(*device, program, atUse, compute, "the recorded dispatch");
    ShaderRecompiler::ShaderDiskCache::Flush();
    AgcDriver::Graphics::FlushPipelineJournal();
    AgcDriver::ComputePrewarm::Flush();
    const auto key = AgcDriver::ComputePrewarm::KeyOf(program.request);
    const auto live = Manifest::Read(Manifest::DefaultPath());
    const auto recorded = std::ranges::find_if(live.pipelines, [&](const Manifest::PipelineRecord& record) { return record.key == key; });
    Require(recorded != live.pipelines.end(), "the dispatch was not recorded in the manifest");
    const auto target32 = device->ComputeTarget(32u);
    const auto target64 = device->ComputeTarget(64u);
    const auto manifest = directory / "imported.manifest";
    const auto summary = AgcDriver::ComputePrewarm::ImportVersionFolder(ShaderRecompiler::ShaderDiskCache::EntryDirectory(), manifest, &target32, &target64);
    Require(summary.has_value() && summary->sourceVersion == ShaderRecompiler::ShaderDiskCache::SourceVersion() && summary->journalPipelines == 1u && summary->linkedPipelines == 1u && summary->programRecords >= 1u, "the version folder was not imported: " + (summary.has_value() ? std::to_string(summary->journalPipelines) + " journaled, " + std::to_string(summary->linkedPipelines) + " linked, " + std::to_string(summary->specializedEntries) + " specialized entries, " + std::to_string(summary->variantEntries) + " variant entries, " + std::to_string(summary->programRecords) + " programs, " + std::to_string(summary->programsUnparsed) + " unparsed" : std::string("no journal")));
    Require(!summary->inManifest, "a version whose pipelines the manifest did not hold was reported as held by it");
    const auto imported = Manifest::Read(manifest);
    const auto pipeline = std::ranges::find_if(imported.pipelines, [&](const Manifest::PipelineRecord& record) { return record.key == key; });
    Require(pipeline != imported.pipelines.end(), "the import did not attribute the journaled pipeline to its program");
    Require(pipeline->Specialized() == recorded->Specialized() && pipeline->classes == recorded->classes && pipeline->constants == recorded->constants && pipeline->bindings == recorded->bindings && pipeline->pushBytes == recorded->pushBytes && pipeline->identity == recorded->identity && pipeline->spirvWords == recorded->spirvWords, "the imported pipeline record differs from the one the dispatch recorded");
    const auto rebuiltProgram = std::ranges::find_if(imported.programs, [&](const Manifest::ProgramRecord& record) { return record.key == key; });
    Require(rebuiltProgram != imported.programs.end() && (rebuiltProgram->flags & Manifest::ProgramReconstructed) != 0u && !rebuiltProgram->request.empty(), "the import did not rebuild the program's request");
    auto rebuilt = ShaderRecompiler::RequestSerializer{}.Deserialize(rebuiltProgram->request);
    rebuilt.request.target = target32;
    Require(AgcDriver::ComputePrewarm::KeyOf(rebuilt.request) == key, "the rebuilt request has another program key");
    const auto again = AgcDriver::ComputePrewarm::ImportVersionFolder(ShaderRecompiler::ShaderDiskCache::EntryDirectory(), manifest, &target32, &target64);
    Require(again.has_value() && again->pipelineRecords == 0u && Manifest::Read(manifest).pipelines.size() == imported.pipelines.size(), "a second import of the same folder wrote its records again");
    Require(again->inManifest && again->journalPipelines == 1u, "a second import of the same folder was not reported as a version whose pipelines the manifest already holds");
    const auto liveBytes = Manifest::Read(Manifest::DefaultPath()).validBytes;
    const auto recordedHere = AgcDriver::ComputePrewarm::ImportVersionFolder(ShaderRecompiler::ShaderDiskCache::EntryDirectory(), Manifest::DefaultPath(), &target32, &target64);
    Require(recordedHere.has_value() && recordedHere->inManifest && recordedHere->pipelineRecords == 0u && Manifest::Read(Manifest::DefaultPath()).validBytes == liveBytes, "the folder of a version whose dispatches the manifest recorded was imported, or not reported as held by the manifest");
    const auto version = ShaderRecompiler::ShaderDiskCache::SourceVersion();
    const auto folder = ShaderRecompiler::ShaderDiskCache::EntryDirectory();
    std::error_code error;
    auto stamp = std::filesystem::last_write_time(folder / "last-used", error);
    if (error) stamp = std::filesystem::last_write_time(folder, error);
    Require(!error, "the version folder has no last use time");
    const auto recordedFolder = [&](std::uint64_t recorded, std::filesystem::file_time_type used) {
        char name[17];
        std::snprintf(name, sizeof(name), "%016llx", static_cast<unsigned long long>(recorded));
        const auto path = folder.parent_path() / name;
        std::filesystem::create_directories(path);
        std::ofstream(path / "last-used", std::ios::binary).close();
        std::filesystem::last_write_time(path / "last-used", used);
    };
    const auto newer = version ^ 0x5a5a5a5a5a5a5a5aull;
    const auto older = version ^ 0x3c3c3c3c3c3c3c3cull;
    recordedFolder(newer, stamp + std::chrono::hours(1));
    recordedFolder(older, stamp - std::chrono::hours(1));
    const auto ordered = directory / "ordered.manifest";
    Require(Manifest::Append(ordered, std::vector<Manifest::Record>{Manifest::Encode(PipelineRecordOf(program, atUse, older)), Manifest::Encode(PipelineRecordOf(program, atUse, newer))}), "the manifest with recorded versions could not be written");
    const auto beside = AgcDriver::ComputePrewarm::ImportVersionFolder(folder, ordered, &target32, &target64);
    Require(beside.has_value() && beside->pipelineRecords != 0u && beside->laterVersions == 1u, "the folder was not imported beside the recorded versions, or not exactly the version used after it was kept newer");
    const auto order = Manifest::Read(ordered).versionOrder;
    Require(order == std::vector<std::uint64_t>{newer, version, older}, "an imported folder did not take its place between the recorded versions used after and before it");
    std::puts("compute prewarm import: a version folder's journal and cache entries give the recorded pipeline and its program's request, and the import ranks below versions used after it");
}

std::string ImportDescription(const std::optional<AgcDriver::ComputePrewarm::ImportSummary>& summary) {
    if (!summary.has_value()) return "no journal";
    return std::to_string(summary->journalPipelines) + " journaled, " + std::to_string(summary->linkedPipelines) + " linked, " + std::to_string(summary->specializedEntries) + " specialized entries, " + std::to_string(summary->variantEntries) + " variant entries, " + std::to_string(summary->pipelineRecords) + " pipeline records, " + std::to_string(summary->programRecords) + " programs, " + std::to_string(summary->programsUnparsed) + " unparsed" + (summary->inManifest ? ", already in the manifest" : "");
}

void WriteFormatFolder(const std::filesystem::path& source, const std::filesystem::path& folder, std::uint32_t headerFormat, std::uint32_t keyFormat) {
    namespace Fixture = ForeignCacheEntryFixture;
    std::vector<std::byte> journal;
    Require(ShaderRecompiler::ReadWholeFile(source / "pipelines.journal", journal) && ShaderRecompiler::WriteFileAtomically(folder / "pipelines.journal", journal), "cannot copy the version folder's journal");
    std::size_t variants = 0;
    for (const auto& item : std::filesystem::directory_iterator(source)) {
        const auto& path = item.path();
        if (path.extension() != ".bin" || path.stem().string().size() != 32u) continue;
        std::vector<std::byte> file;
        Require(ShaderRecompiler::ReadWholeFile(path, file), "cannot read a cache entry");
        auto entry = Fixture::Decode(file);
        Require(entry.has_value() && entry->format == ShaderRecompiler::ShaderDiskCache::FormatVersion && Fixture::Encode(*entry) == file, "the hand encoding of the entry header, key, padding and payload is not the writer's");
        if (ShaderRecompiler::ShaderDiskCache::ParseVariantKey(entry->key).has_value()) {
            entry->payload = Fixture::ModuleWithCutTail(entry->payload);
            Require(!entry->payload.empty(), "a variant entry has no artifact tail after its SPIR-V");
            ShaderRecompiler::CompiledVariant decoded;
            Require(ShaderRecompiler::ShaderDiskCache::DecodeEntry(Fixture::Encode(*entry), entry->key, decoded) == ShaderRecompiler::ShaderDiskCache::LoadStatus::Rejected, "an artifact whose tail was cut short decodes");
            ++variants;
        }
        if (Fixture::KeyNamesFormat(entry->key)) Fixture::SetKeyFormat(entry->key, keyFormat);
        entry->format = headerFormat;
        Require(ShaderRecompiler::WriteFileAtomically(folder / path.filename(), Fixture::Encode(*entry)), "cannot write an entry of format " + std::to_string(headerFormat));
    }
    Require(variants != 0u, "the version folder holds no compiled variant entry");
}

void ImportEarlierFormatTest(const std::filesystem::path& directory) {
    namespace DiskCache = ShaderRecompiler::ShaderDiskCache;
    Block compute(BlockBytes);
    const auto device = OpenVulkanTestDevice();
    Require(device != nullptr, "the device could not be opened");
    device->WaitForPipelineJournalReplay();
    ComputeProgram program(*device, compute);
    const auto handle = ShaderRecompiler::PrepareShader(program.request);
    AgcDriver::ComputePrewarm::Offer(program.request, handle);
    const auto atUse = ShaderRecompiler::Recompile(program.request);
    Require(atUse.moduleSpecialization != nullptr, "the dispatch's result does not name the constants its module was specialized with");
    Dispatch(*device, program, atUse, compute, "the recorded dispatch");
    DiskCache::Flush();
    AgcDriver::Graphics::FlushPipelineJournal();
    AgcDriver::ComputePrewarm::Flush();
    const auto key = AgcDriver::ComputePrewarm::KeyOf(program.request);
    const auto live = Manifest::Read(Manifest::DefaultPath());
    const auto recorded = std::ranges::find_if(live.pipelines, [&](const Manifest::PipelineRecord& record) { return record.key == key; });
    Require(recorded != live.pipelines.end(), "the dispatch was not recorded in the manifest");
    const auto version = DiskCache::SourceVersion();
    const auto source = DiskCache::EntryDirectory();
    const auto target32 = device->ComputeTarget(32u);
    const auto target64 = device->ComputeTarget(64u);
    const auto refusedManifest = directory / "refused.manifest";
    for (const auto format : {DiskCache::OldestForeignFormatVersion - 1u, DiskCache::FormatVersion + 1u}) {
        const auto folder = directory / ("format-" + std::to_string(format));
        WriteFormatFolder(source, folder, format, format);
        const auto refused = AgcDriver::ComputePrewarm::ImportVersionFolder(folder, refusedManifest, &target32, &target64);
        Require(refused.has_value() && refused->journalPipelines == 1u && refused->specializedEntries == 0u && refused->variantEntries == 0u && refused->pipelineRecords == 0u && !refused->inManifest, "entries of format " + std::to_string(format) + " were imported: " + ImportDescription(refused));
    }
    const auto mixedFolder = directory / "format-mixed";
    WriteFormatFolder(source, mixedFolder, DiskCache::OldestForeignFormatVersion, DiskCache::FormatVersion);
    const auto mixed = AgcDriver::ComputePrewarm::ImportVersionFolder(mixedFolder, refusedManifest, &target32, &target64);
    Require(mixed.has_value() && mixed->specializedEntries != 0u && mixed->variantEntries == 0u && mixed->pipelineRecords == 0u && !mixed->inManifest, "variant entries whose key names another format than their header were imported: " + ImportDescription(mixed));
    std::error_code error;
    Require(!std::filesystem::exists(refusedManifest, error), "an import that gave no pipeline records wrote to the manifest");
    const auto manifest = directory / "earlier-format.manifest";
    Require(Manifest::Append(manifest, std::vector<Manifest::Record>{Manifest::Encode(Manifest::VersionRecord{version, Manifest::OriginImported, 0})}), "the manifest of an import that found no pipelines could not be written");
    const auto folder = directory / "format-oldest";
    WriteFormatFolder(source, folder, DiskCache::OldestForeignFormatVersion, DiskCache::OldestForeignFormatVersion);
    const auto summary = AgcDriver::ComputePrewarm::ImportVersionFolder(folder, manifest, &target32, &target64);
    Require(summary.has_value() && summary->sourceVersion == version && summary->journalPipelines == 1u && summary->linkedPipelines == 1u && summary->specializedEntries != 0u && summary->variantEntries != 0u && summary->pipelineRecords != 0u && summary->programRecords != 0u && summary->programsUnparsed == 0u && !summary->inManifest, "a version folder of the oldest readable format whose version the manifest records as imported without pipeline records was not imported: " + ImportDescription(summary));
    const auto imported = Manifest::Read(manifest);
    const auto pipeline = std::ranges::find_if(imported.pipelines, [&](const Manifest::PipelineRecord& record) { return record.key == key; });
    Require(pipeline != imported.pipelines.end(), "the import did not attribute the journaled pipeline to its program");
    Require(pipeline->Specialized() == recorded->Specialized() && pipeline->classes == recorded->classes && pipeline->constants == recorded->constants && pipeline->bindings == recorded->bindings && pipeline->pushBytes == recorded->pushBytes && pipeline->identity == recorded->identity && pipeline->spirvWords == recorded->spirvWords, "the pipeline record imported from the earlier format differs from the one the dispatch recorded");
    const auto rebuiltProgram = std::ranges::find_if(imported.programs, [&](const Manifest::ProgramRecord& record) { return record.key == key; });
    Require(rebuiltProgram != imported.programs.end() && (rebuiltProgram->flags & Manifest::ProgramReconstructed) != 0u && !rebuiltProgram->request.empty(), "the import did not rebuild the program's request from the earlier format's key");
    auto rebuilt = ShaderRecompiler::RequestSerializer{}.Deserialize(rebuiltProgram->request);
    rebuilt.request.target = target32;
    Require(AgcDriver::ComputePrewarm::KeyOf(rebuilt.request) == key, "the request rebuilt from the earlier format has another program key");
    const auto again = AgcDriver::ComputePrewarm::ImportVersionFolder(folder, manifest, &target32, &target64);
    Require(again.has_value() && again->pipelineRecords == 0u && Manifest::Read(manifest).validBytes == imported.validBytes, "a version whose pipeline records the manifest holds was imported again");
    Require(again->inManifest, "a version whose pipeline records the manifest holds was not reported as held by it, so it reads like an empty import: " + ImportDescription(again));
    std::puts("compute prewarm import of an earlier format: entries of the oldest readable format whose artifact tails do not decode give the recorded pipeline and its program's request, a version recorded as imported without pipelines is imported again, and other formats and empty imports write nothing");
}

void ImportWithoutComputeTest(const std::filesystem::path& directory) {
    namespace DiskCache = ShaderRecompiler::ShaderDiskCache;
    constexpr std::size_t JournalHeaderBytes = 32u;
    Block compute(BlockBytes);
    const auto device = OpenVulkanTestDevice();
    Require(device != nullptr, "the device could not be opened");
    device->WaitForPipelineJournalReplay();
    ComputeProgram program(*device, compute);
    const auto handle = ShaderRecompiler::PrepareShader(program.request);
    AgcDriver::ComputePrewarm::Offer(program.request, handle);
    const auto atUse = ShaderRecompiler::Recompile(program.request);
    Require(atUse.moduleSpecialization != nullptr, "the dispatch's result does not name the constants its module was specialized with");
    Dispatch(*device, program, atUse, compute, "the recorded dispatch");
    DiskCache::Flush();
    AgcDriver::Graphics::FlushPipelineJournal();
    const auto target32 = device->ComputeTarget(32u);
    const auto target64 = device->ComputeTarget(64u);
    const auto folder = directory / "without-compute";
    WriteFormatFolder(DiskCache::EntryDirectory(), folder, DiskCache::FormatVersion, DiskCache::FormatVersion);
    const auto withCompute = AgcDriver::ComputePrewarm::ImportVersionFolder(folder, directory / "with-compute.manifest", &target32, &target64);
    Require(withCompute.has_value() && withCompute->journalPipelines == 1u && withCompute->specializedEntries != 0u && withCompute->variantEntries != 0u && withCompute->pipelineRecords != 0u && !withCompute->inManifest, "the copied version folder was not imported with its whole journal: " + ImportDescription(withCompute));
    std::vector<std::byte> journal;
    Require(ShaderRecompiler::ReadWholeFile(folder / "pipelines.journal", journal) && journal.size() > JournalHeaderBytes, "the copied journal holds no record");
    journal.resize(JournalHeaderBytes);
    Require(ShaderRecompiler::WriteFileAtomically(folder / "pipelines.journal", journal), "cannot cut the copied journal to its header");
    const auto manifest = directory / "without-compute.manifest";
    const auto summary = AgcDriver::ComputePrewarm::ImportVersionFolder(folder, manifest, &target32, &target64);
    Require(summary.has_value() && summary->sourceVersion == DiskCache::SourceVersion() && summary->journalPipelines == 0u, "a journal cut to its header was not read as a journal without compute pipelines: " + ImportDescription(summary));
    Require(summary->specializedEntries == 0u && summary->variantEntries == 0u && summary->pipelineRecords == 0u && !summary->inManifest, "the cache entries of a version folder that journaled no compute pipeline were read: " + ImportDescription(summary));
    std::error_code error;
    Require(!std::filesystem::exists(manifest, error), "the import of a version folder that journaled no compute pipeline wrote to the manifest");
    std::puts("compute prewarm import without compute pipelines: a version folder whose journal holds no compute pipeline is not scanned and writes nothing");
}

std::filesystem::path PipelineCacheFile() {
    char version[17];
    std::snprintf(version, sizeof(version), "%016llx", static_cast<unsigned long long>(ShaderRecompiler::ShaderDiskCache::SourceVersion()));
    std::error_code error;
    for (std::filesystem::directory_iterator item(ShaderRecompiler::ShaderDiskCache::EntryDirectory(), error), end; !error && item != end; item.increment(error)) {
        const auto name = item->path().filename().string();
        if (name.starts_with("vk-pipelines-") && name.ends_with(".bin")) return item->path();
    }
    return {};
}

void PrecompileTest() {
    Block compute(BlockBytes);
    std::uintmax_t before = 0;
    {
        AgcDriver::VulkanDevice device(AgcDriver::VulkanDevice::Precompile{});
        ComputeProgram program(device, compute);
        const auto atUse = ShaderRecompiler::Recompile(program.request);
        Require(atUse.moduleSpecialization != nullptr, "the dispatch's result does not name the constants its module was specialized with");
        const auto earlier = ShaderRecompiler::ShaderDiskCache::SourceVersion() ^ 0x5a5a5a5a5a5a5a5aull;
        Manifest::ProgramRecord request;
        request.sourceVersion = earlier;
        request.key = AgcDriver::ComputePrewarm::KeyOf(program.request);
        request.waveSize = program.request.context.waveSize;
        request.flags = Manifest::ProgramHasRequest;
        request.request = ShaderRecompiler::RequestSerializer{}.Serialize(program.request);
        const std::vector<Manifest::Record> records{Manifest::Encode(Manifest::VersionRecord{earlier, Manifest::OriginRecorded, 0}), Manifest::Encode(request), Manifest::Encode(PipelineRecordOf(program, atUse, earlier))};
        Require(Manifest::Append(Manifest::DefaultPath(), records), "the manifest could not be written");
        device.SavePipelineCache();
        const auto file = PipelineCacheFile();
        std::error_code error;
        if (!file.empty()) before = std::filesystem::file_size(file, error);
        const auto listed = AgcDriver::ComputePrewarm::Precompile(device, {2u, std::nullopt, true});
        Require(listed.programs == 1u && listed.predictions == 1u, "the precompile list does not name the one recorded program and pipeline");
        const auto summary = AgcDriver::ComputePrewarm::Precompile(device, {2u, std::numeric_limits<std::uint64_t>::max() >> 21u, false});
        Require(summary.programsPrepared == 1u && summary.programsFailed == 0u && summary.programsOtherTarget == 0u, "the recorded program was not prepared from its request");
        Require(summary.counters.built == 1u && summary.counters.failed == 0u && summary.counters.refusedIds + summary.counters.refusedShape + summary.counters.refusedPush + summary.counters.refusedClasses == 0u && device.ComputePipelinesCreated() == 1u, "the precompile did not build the recorded pipeline while it kept more memory free than any machine has, which only the one worker it always admits can: " + std::to_string(summary.counters.built) + " built, " + std::to_string(summary.counters.failed) + " failed");
        AgcDriver::ComputePrewarm::Flush();
        Require(std::ranges::none_of(Manifest::Read(Manifest::DefaultPath()).pipelines, [](const Manifest::PipelineRecord& record) { return record.sourceVersion == ShaderRecompiler::ShaderDiskCache::SourceVersion(); }), "the precompile recorded a pipeline no dispatch used");
    }
    const auto file = PipelineCacheFile();
    std::error_code error;
    Require(!file.empty() && std::filesystem::exists(file, error), "the precompile device did not save the version's pipeline cache");
    constexpr std::uintmax_t EmptyCacheBytes = 24u + 32u;
    if (before > EmptyCacheBytes) Require(std::filesystem::file_size(file, error) > before, "the precompile device did not save the pipeline it built into the version's pipeline cache");
    std::puts("compute prewarm precompile: a recorded program and pipeline are built into the pipeline cache without a dispatch, by the one worker the memory gate always admits");
}

ShaderRecompiler::RecompileResult WithExtraConstant(const ShaderRecompiler::RecompileResult& atUse, std::uint32_t value) {
    auto changed = atUse;
    auto specialization = *atUse.moduleSpecialization;
    specialization.constants.push_back({0x7ffffff0u, value});
    changed.moduleSpecialization = std::make_shared<const ShaderRecompiler::ModuleSpecialization>(std::move(specialization));
    return changed;
}

void MilestoneTest() {
    Block compute(BlockBytes);
    const auto device = OpenVulkanTestDevice();
    Require(device != nullptr, "the device could not be opened");
    ComputeProgram program(*device, compute);
    const auto handle = ShaderRecompiler::PrepareShader(program.request);
    AgcDriver::ComputePrewarm::Offer(program.request, handle);
    const auto atUse = ShaderRecompiler::Recompile(program.request);
    Require(atUse.moduleSpecialization != nullptr, "the dispatch's result does not name the constants its module was specialized with");
    const auto present = [](std::uint64_t count) {
        for (std::uint64_t index = 0; index < count; ++index) AgcDriver::ComputePrewarm::NotePresent();
    };
    AgcDriver::ComputePrewarm::RecordUse(atUse);
    present(1u);
    AgcDriver::ComputePrewarm::RecordUse(WithExtraConstant(atUse, 1u));
    AgcDriver::ComputePrewarm::RecordUse(WithExtraConstant(atUse, 2u));
    present(8u);
    AgcDriver::ComputePrewarm::RecordUse(WithExtraConstant(atUse, 3u));
    present(1u);
    AgcDriver::ComputePrewarm::RecordUse(atUse);
    present(90u);
    AgcDriver::ComputePrewarm::Flush();
    const auto version = ShaderRecompiler::ShaderDiskCache::SourceVersion();
    const auto contents = Manifest::Read(Manifest::DefaultPath());
    std::vector<Manifest::MilestoneRecord> milestones;
    for (const auto& record : contents.milestones) {
        if (record.sourceVersion == version) milestones.push_back(record);
    }
    const std::vector<Manifest::MilestoneRecord> expected{{version, 1u, 1u}, {version, 10u, 4u}, {version, 100u, 4u}};
    Require(milestones == expected, "the manifest does not hold the first-use sequence at presents 1, 10 and 100: " + std::to_string(milestones.size()) + " milestone records");
    std::vector<std::uint64_t> sequences;
    for (const auto& record : contents.pipelines) {
        if (record.sourceVersion == version) sequences.push_back(record.sequence);
    }
    Require(sequences == std::vector<std::uint64_t>{1u, 2u, 3u, 4u}, "the pipelines were not recorded once each in the order of their first use");
    const auto first = Manifest::StopAtPresent(contents.milestones, version, 1u);
    const auto kept = std::ranges::count_if(contents.pipelines, [&](const Manifest::PipelineRecord& record) { return first.Keeps(record); });
    Require(kept == 1, "the stop at the first present does not keep exactly the pipeline used before it");
    std::puts("compute prewarm milestones: the first-use sequence is recorded once at each power-of-ten present");
}

void PrecompileUntilPresentTest() {
    Block compute(BlockBytes);
    AgcDriver::VulkanDevice device(AgcDriver::VulkanDevice::Precompile{});
    ComputeProgram program(device, compute);
    const auto atUse = ShaderRecompiler::Recompile(program.request);
    Require(atUse.moduleSpecialization != nullptr, "the dispatch's result does not name the constants its module was specialized with");
    const auto version = ShaderRecompiler::ShaderDiskCache::SourceVersion();
    const auto newest = version ^ 0x5a5a5a5a5a5a5a5aull;
    const auto older = version ^ 0x3c3c3c3c3c3c3c3cull;
    Manifest::ProgramRecord request;
    request.sourceVersion = newest;
    request.key = AgcDriver::ComputePrewarm::KeyOf(program.request);
    request.waveSize = program.request.context.waveSize;
    request.flags = Manifest::ProgramHasRequest;
    request.request = ShaderRecompiler::RequestSerializer{}.Serialize(program.request);
    auto early = PipelineRecordOf(program, atUse, newest);
    early.sequence = 3u;
    auto late = PipelineRecordOf(program, WithExtraConstant(atUse, 1u), newest);
    late.sequence = 8u;
    auto previous = PipelineRecordOf(program, WithExtraConstant(atUse, 2u), older);
    previous.sequence = 1u;
    const std::vector<Manifest::Record> records{
        Manifest::Encode(Manifest::VersionRecord{older, Manifest::OriginRecorded, 0}), Manifest::Encode(previous),
        Manifest::Encode(Manifest::VersionRecord{newest, Manifest::OriginRecorded, 0}), Manifest::Encode(request), Manifest::Encode(early), Manifest::Encode(late),
        Manifest::Encode(Manifest::MilestoneRecord{newest, 1u, 5u}), Manifest::Encode(Manifest::MilestoneRecord{newest, 10u, 9u}),
    };
    Require(Manifest::Append(Manifest::DefaultPath(), records), "the manifest could not be written");
    AgcDriver::ComputePrewarm::PrecompileOptions options;
    options.workers = 2u;
    options.listOnly = true;
    options.untilPresent = 1u;
    const auto summary = AgcDriver::ComputePrewarm::Precompile(device, options);
    Require(summary.stop.has_value() && summary.stop->sourceVersion == newest && summary.stop->sequence == std::optional<std::uint64_t>(5u), "the stop did not take the newest earlier version's sequence at the first present");
    Require(summary.programs == 1u && summary.predictions == 1u && summary.leftOut == 2u, "the stop at the first present did not keep only the pipeline the newest earlier version used before it: " + std::to_string(summary.predictions) + " kept, " + std::to_string(summary.leftOut) + " left out");
    std::puts("compute prewarm until present: the precompile keeps the pipelines the newest earlier version first used before the chosen present");
}

void PrecompileOrderTest() {
    AgcDriver::VulkanDevice device(AgcDriver::VulkanDevice::Precompile{});
    const auto earlier = ShaderRecompiler::ShaderDiskCache::SourceVersion() ^ 0x5a5a5a5a5a5a5a5aull;
    std::vector<Manifest::Record> records{Manifest::Encode(Manifest::VersionRecord{earlier, Manifest::OriginRecorded, 0})};
    const auto program = [&](std::uint64_t codeHash, std::uint64_t firstUse) {
        const Manifest::ProgramKey key{codeHash, 0x77u, 64u, static_cast<std::uint32_t>(ShaderRecompiler::ShaderStage::Compute)};
        records.push_back(Manifest::Encode(Manifest::ProgramRecord{earlier, key, 64u, Manifest::ProgramHasRequest, "request"}));
        for (const auto sequence : {firstUse + 20u, firstUse}) {
            Manifest::PipelineRecord pipeline;
            pipeline.sourceVersion = earlier;
            pipeline.key = key;
            pipeline.sequence = sequence;
            pipeline.spirvWords = 100u;
            pipeline.flags = Manifest::PipelineSpecialized;
            pipeline.constants = {{1u, static_cast<std::uint32_t>(sequence)}};
            records.push_back(Manifest::Encode(pipeline));
        }
    };
    program(1u, 9u);
    program(2u, 3u);
    program(3u, 6u);
    Require(Manifest::Append(Manifest::DefaultPath(), records), "the manifest could not be written");
    AgcDriver::ComputePrewarm::PrecompileOptions options;
    options.listOnly = true;
    const auto summary = AgcDriver::ComputePrewarm::Precompile(device, options);
    Require(summary.programs == 3u && summary.predictions == 6u, "the precompile does not list the three recorded programs and their six pipelines");
    Require(summary.programFirstUses == std::vector<std::uint64_t>{3u, 6u, 9u}, "the precompile does not prepare the programs in the order the earlier run first used their pipelines, so the pipelines a title needs first are not built first");
    std::puts("compute prewarm precompile order: programs are prepared in the order of their first predicted pipeline's first use");
}

void BusyProcessTest(const std::filesystem::path& directory) {
    using AgcDriver::ComputePrewarm::BusyReason;
    const auto idle = directory / "idle.exe";
    {
        std::ofstream file(idle, std::ios::binary);
        file << "idle";
    }
    const auto absent = directory / "absent.exe";
    const std::vector<std::filesystem::path> none;
    const auto missing = BusyReason(none, std::vector{absent});
    Require(missing.has_value() && missing->find("does not exist") != std::string::npos, "a busy process path that does not exist did not hold the precompile back, so a mistyped path would let it run beside the title");
    Require(BusyReason(std::vector{idle}, none).has_value() && !BusyReason(std::vector{absent}, none).has_value() && !BusyReason(none, none).has_value(), "a busy file that exists was not told apart from one that does not");
#if defined(_WIN32) || defined(__linux__)
#ifdef _WIN32
    std::wstring own(32768, L'\0');
    own.resize(GetModuleFileNameW(nullptr, own.data(), static_cast<DWORD>(own.size())));
    const std::filesystem::path self(own);
#else
    const auto self = std::filesystem::read_symlink("/proc/self/exe");
#endif
    Require(AgcDriver::ComputePrewarm::ProcessRunningFrom(self), "the test's own executable was not found running");
    Require(!AgcDriver::ComputePrewarm::ProcessRunningFrom(idle) && !AgcDriver::ComputePrewarm::ProcessRunningFrom(absent), "a file no process runs from was found running");
    Require(BusyReason(none, std::vector{self}).has_value() && !BusyReason(none, std::vector{idle}).has_value(), "the busy reason did not follow whether a process runs from the named executable");
    std::puts("compute prewarm busy process: a running executable is found, a file no process runs from is not, and a busy process path that does not exist holds the precompile back");
#else
    std::puts("compute prewarm busy process: a busy process path that does not exist holds the precompile back; processes are not listed on this system");
#endif
}

void PrecompileBusyTest() {
    Block compute(BlockBytes);
    AgcDriver::VulkanDevice device(AgcDriver::VulkanDevice::Precompile{});
    ComputeProgram program(device, compute);
    const auto atUse = ShaderRecompiler::Recompile(program.request);
    const auto earlier = ShaderRecompiler::ShaderDiskCache::SourceVersion() ^ 0x5a5a5a5a5a5a5a5aull;
    Manifest::ProgramRecord request;
    request.sourceVersion = earlier;
    request.key = AgcDriver::ComputePrewarm::KeyOf(program.request);
    request.waveSize = program.request.context.waveSize;
    request.flags = Manifest::ProgramHasRequest;
    request.request = ShaderRecompiler::RequestSerializer{}.Serialize(program.request);
    const std::vector<Manifest::Record> records{Manifest::Encode(Manifest::VersionRecord{earlier, Manifest::OriginRecorded, 0}), Manifest::Encode(request), Manifest::Encode(PipelineRecordOf(program, atUse, earlier))};
    Require(Manifest::Append(Manifest::DefaultPath(), records), "the manifest could not be written");
    AgcDriver::ComputePrewarm::PrecompileOptions options;
    options.workers = 2u;
    options.busy = [] { return std::optional<std::string>("the title started"); };
    const auto refused = AgcDriver::ComputePrewarm::Precompile(device, options);
    Require(refused.busy == std::optional<std::string>("the title started") && refused.programsPrepared == 0u && refused.counters.built == 0u, "the precompile started while its busy check said the title runs");
    auto checks = std::make_shared<std::atomic<std::uint32_t>>(0u);
    options.busy = [checks] { return checks->fetch_add(1u) == 0u ? std::nullopt : std::optional<std::string>("the title started"); };
    const auto stopped = AgcDriver::ComputePrewarm::Precompile(device, options);
    Require(checks->load() >= 2u && stopped.busy == std::optional<std::string>("the title started"), "the precompile did not check again whether the title runs after it started");
    Require(stopped.counters.built == 0u && device.ComputePipelinesCreated() == 0u, "the precompile went on building after its busy check said the title runs: " + std::to_string(stopped.counters.built) + " built");
    std::puts("compute prewarm precompile busy: the precompile does not start, and stops before its next program or pipeline, while its busy check says the title runs");
}

void SetEnvironment(const char* name, const std::string& value) {
#ifdef _WIN32
    _putenv_s(name, value.c_str());
#else
    setenv(name, value.c_str(), 1);
#endif
}

}

int main(int argc, char** argv) {
    try {
        const auto directory = std::filesystem::temp_directory_path() / ("aps5-compute-prewarm-test-" + std::to_string(std::random_device{}()));
        std::filesystem::create_directories(directory);
        SetEnvironment("ANYPS5_NO_SHADER_CACHE", "0");
        SetEnvironment("ANYPS5_SHADER_CACHE_DIR", directory.string());
        SetEnvironment("APS5_NO_PIPELINE_JOURNAL", "0");
        SetEnvironment("APS5_PIPELINE_JOURNAL_THREADS", "0");
        SetEnvironment("APS5_NO_PREWARM_MANIFEST", "0");
        SetEnvironment("APS5_PREWARM_THREADS", "2");
        SetEnvironment("APS5_PREWARM_RESERVE_MB", "0");
        SetEnvironment("APS5_PREWARM_SMALL_MB", "1");
        SetEnvironment("APS5_PREWARM_GIANT_MB", "1");
        SetEnvironment("APS5_PIPELINE_BINARY_STORE", "0");
        struct Cleanup {
            std::filesystem::path directory;
            ~Cleanup() {
                std::error_code error;
                std::filesystem::remove_all(directory, error);
            }
        } cleanup{directory};
        {
            const auto device = OpenVulkanTestDevice();
            if (!device) return VulkanTestSkipped;
        }
        const std::string mode = argc >= 2 ? argv[1] : "";
        if (mode == "--refused-at-use") RefusedAtUseTest();
        else if (mode == "--await-prewarming") AwaitPrewarmingTest();
        else if (mode == "--prewarm-failure") PrewarmFailureTest();
        else if (mode == "--queued-at-use") QueuedAtUseTest();
        else if (mode == "--predict") PredictTest(false);
        else if (mode == "--predict-current") PredictTest(true);
        else if (mode == "--import") ImportTest(directory);
        else if (mode == "--import-earlier-format") ImportEarlierFormatTest(directory);
        else if (mode == "--import-without-compute") ImportWithoutComputeTest(directory);
        else if (mode == "--precompile") PrecompileTest();
        else if (mode == "--milestones") MilestoneTest();
        else if (mode == "--precompile-until-present") PrecompileUntilPresentTest();
        else if (mode == "--precompile-order") PrecompileOrderTest();
        else if (mode == "--busy-process") BusyProcessTest(directory);
        else if (mode == "--precompile-busy") PrecompileBusyTest();
        else if (mode == "--replacement") ReplacementTest();
        else AdoptionTest();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
