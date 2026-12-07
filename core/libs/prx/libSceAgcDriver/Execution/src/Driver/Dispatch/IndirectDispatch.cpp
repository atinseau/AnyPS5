#include "prx/libSceAgcDriver/Execution/include/Driver/Driver.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Dispatch/IndirectDispatch.hpp"
#include "prx/libSceAgcDriver/Execution/include/Driver/Shaders/ShaderRegistry.hpp"
#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/Pm4.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestBufferMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/Mutex.hpp"
#include "prx/libSceAgcDriver/Execution/include/ProfileOutput.hpp"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace AgcDriver::DriverDetail {

namespace {

const char* IndirectPathName(int path) {
    switch (path) {
    case IndirectGpu: return "gpu-side";
    case IndirectPendingImage: return "pending image results";
    case IndirectCopiedWrite: return "pending label or copied write";
    case IndirectNotImported: return "not imported";
    case IndirectThreadDimensions: return "thread dimensions";
    case IndirectFillKernel: return "fill kernel";
    case IndirectMisaligned: return "misaligned";
    case IndirectDisabled: return "disabled";
    case IndirectWorkgroupMemory: return "device memory LDS";
    default: return "unknown";
    }
}

bool SkippedDispatchPrebuildEnabled() {
    static const bool enabled = std::getenv("APS5_NO_SKIPPED_DISPATCH_PREBUILD") == nullptr;
    return enabled;
}

constexpr std::size_t SkippedPrebuildItemLimit = 64;
constexpr std::uint64_t SkippedPrebuildByteLimit = 256ull << 20u;
constexpr std::size_t SkippedPrebuildKeysPerProgram = 4;

struct SkippedPrebuilds {
    std::mutex mutex;
    std::unordered_map<std::uint64_t, std::vector<std::uint64_t>> programKeys;
    std::size_t items = 0;
    std::uint64_t bytes = 0;
};

SkippedPrebuilds& SkippedPrebuildState() {
    static auto* state = new SkippedPrebuilds();
    return *state;
}

class SkippedPrebuildTicket {
public:
    explicit SkippedPrebuildTicket(std::uint64_t bytes) : bytes(bytes) {}
    ~SkippedPrebuildTicket() {
        auto& state = SkippedPrebuildState();
        std::lock_guard lock(state.mutex);
        --state.items;
        state.bytes -= bytes;
    }
    SkippedPrebuildTicket(const SkippedPrebuildTicket&) = delete;
    SkippedPrebuildTicket& operator=(const SkippedPrebuildTicket&) = delete;

private:
    std::uint64_t bytes;
};

std::shared_ptr<SkippedPrebuildTicket> AdmitSkippedPrebuild(std::uint64_t address, std::uint64_t key, std::uint64_t bytes) {
    auto& state = SkippedPrebuildState();
    std::unique_lock lock(state.mutex, std::try_to_lock);
    if (!lock.owns_lock() || state.items >= SkippedPrebuildItemLimit || bytes > SkippedPrebuildByteLimit - state.bytes) return nullptr;
    auto& keys = state.programKeys[address];
    if (std::ranges::find(keys, key) == keys.end()) {
        if (keys.size() >= SkippedPrebuildKeysPerProgram) return nullptr;
        keys.push_back(key);
    }
    auto ticket = std::make_shared<SkippedPrebuildTicket>(bytes);
    ++state.items;
    state.bytes += bytes;
    return ticket;
}

}

void Driver::countIndirect(int path, double readMs) {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    if (!profile || path < 0 || path >= IndirectPaths) return;
    static AgcDriver::Mutex countsMutex;
    static std::uint64_t counts[IndirectPaths] = {};
    static double readWaitedMs = 0;
    static auto lastReport = std::chrono::steady_clock::now();
    std::lock_guard lock(countsMutex);
    ++counts[path];
    readWaitedMs += readMs;
    const auto now = std::chrono::steady_clock::now();
    if (now - lastReport < std::chrono::seconds(10)) return;
    lastReport = now;
    std::uint64_t cpu = 0;
    for (int i = 1; i < IndirectPaths; ++i) cpu += counts[i];
    const auto cold = VulkanDevice::ColdIndirectCounts();
    AgcDriver::ProfilePrint_nid_no_patch("[indirect] (cumulative): gpu-side %llu, cpu-side %llu (thread dimensions %llu, fill kernel %llu, pending image results %llu, pending label or copied write %llu, not imported %llu, misaligned %llu, disabled %llu, device memory LDS %llu); CPU argument reads took %.1f s; cold-gpu-checked %llu, cold-gpu-empty-skipped %llu, cold-gpu-nonempty %llu, cold-gpu-unreadable %llu (%.1f ms)\n", static_cast<unsigned long long>(counts[IndirectGpu]), static_cast<unsigned long long>(cpu), static_cast<unsigned long long>(counts[IndirectThreadDimensions]), static_cast<unsigned long long>(counts[IndirectFillKernel]), static_cast<unsigned long long>(counts[IndirectPendingImage]), static_cast<unsigned long long>(counts[IndirectCopiedWrite]), static_cast<unsigned long long>(counts[IndirectNotImported]), static_cast<unsigned long long>(counts[IndirectMisaligned]), static_cast<unsigned long long>(counts[IndirectDisabled]), static_cast<unsigned long long>(counts[IndirectWorkgroupMemory]), readWaitedMs / 1000, static_cast<unsigned long long>(cold.checked), static_cast<unsigned long long>(cold.emptySkipped), static_cast<unsigned long long>(cold.nonEmpty), static_cast<unsigned long long>(cold.unreadable), cold.checkMs);
}

void Driver::noteColdIndirectSkip(std::uint64_t address, std::size_t words, std::uint64_t arguments, const std::array<std::uint32_t, 3>& counts) {
    static const bool profile = std::getenv("APS5_PROFILE_DRAW") != nullptr;
    if (!profile) return;
    static std::atomic<std::uint64_t> logged{0};
    const auto index = logged.fetch_add(1, std::memory_order_relaxed) + 1u;
    if (words >= 100000u || index <= 20u) {
        AgcDriver::ProfilePrint_nid_no_patch("[indirect] skipped cold pipeline for empty GPU indirect dispatch 0x%llx (%zu SPIR-V words, args 0x%llx -> %ux%ux%u, total skipped %llu)\n", static_cast<unsigned long long>(address), words, static_cast<unsigned long long>(arguments), counts[0], counts[1], counts[2], static_cast<unsigned long long>(VulkanDevice::ColdIndirectCounts().emptySkipped));
    }
}

void Driver::prebuildSkippedDispatch(const std::shared_ptr<VulkanDevice>& localDevice, const std::shared_ptr<const ShaderRecompiler::RecompileResult>& compiledResult, std::uint64_t address) {
    if (!SkippedDispatchPrebuildEnabled() || localDevice->ComputePipelineAhead(*compiledResult) != VulkanDevice::PipelineAhead::Start) return;
    bool submitted = false;
    try {
        if (auto ticket = AdmitSkippedPrebuild(address, compiledResult->PipelineVariantId(), compiledResult->spirv.size() * sizeof(std::uint32_t))) {
            submitted = TrySubmitComputePrebuild([ticket = std::move(ticket), localDevice, compiledResult, address] {
                try { localDevice->PrebuildComputePipeline(*compiledResult, address); } catch (...) {}
            });
        }
    } catch (...) {
        localDevice->ReleaseComputePipelineAhead(*compiledResult);
        throw;
    }
    if (!submitted) localDevice->ReleaseComputePipelineAhead(*compiledResult);
}

int Driver::indirectArgumentsPath(std::span<const std::uint32_t> packet, std::uint64_t arguments) {
    static const bool gpuIndirect = std::getenv("APS5_NO_GPU_INDIRECT") == nullptr;
    if (!gpuIndirect) return IndirectDisabled;
    static const bool gpuThreadDimensions = std::getenv("APS5_NO_GPU_THREAD_DIMENSIONS") == nullptr;
    if ((packet.back() & 0x20u) != 0 && !gpuThreadDimensions) return IndirectThreadDimensions;
    if (arguments % 4 != 0) return IndirectMisaligned;
    return IndirectGpu;
}

Driver::IndirectSource& Driver::indirectSource() {
    static thread_local IndirectSource source;
    return source;
}

std::string Driver::describeIndirectSource() {
    const auto& source = indirectSource();
    if (source.arguments == 0) return {};
    const char* ahead = source.ahead == AheadArguments::Matched ? "adopted, its counts matched the re-read" : source.ahead == AheadArguments::Differed ? "dropped, its counts differed from the re-read" : "none";
    char text[256];
    std::snprintf(text, sizeof(text), "; DISPATCH_INDIRECT on queue 0x%x, arguments at 0x%llx, driver path %s, read-ahead %s", source.queue, static_cast<unsigned long long>(source.arguments), IndirectPathName(source.path), ahead);
    return text;
}

std::array<std::uint32_t, 5> Driver::readDispatchArguments(std::uint32_t queue, std::uint64_t arguments, std::uint32_t initiator) {
    recordQueuedLabelsBeforeRead(queue);
    if (!resolvingAhead()) {
        GuestMemory::TagGpuLockSite(GuestMemory::GpuLockSite::IndirectArgs);
        std::lock_guard gpuLock(GuestMemory::GpuMutex());
        Graphics::FinishLeaseWork();
    }
    return Pm4::ReadDispatchArguments(arguments, initiator);
}

void Driver::dispatchIndirect(QueueState& queue, std::span<const std::uint32_t> packet, const Submission& submission) {
    const auto arguments = Pm4::DispatchArgumentAddress(packet, queue);
    const auto initiator = packet.back();
    const int path = indirectArgumentsPath(packet, arguments);
    struct Scope {
        IndirectSource& source;
        IndirectSource previous;
        ~Scope() { source = previous; }
    } scope{indirectSource(), indirectSource()};
    scope.source = IndirectSource{arguments, path, submission.queue, AheadArguments::None};
    if (path != IndirectGpu) {
        const auto readStart = std::chrono::steady_clock::now();
        const auto direct = readDispatchArguments(submission.queue, arguments, initiator);
        countIndirect(path, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - readStart).count());
        if (!resolvingAhead()) {
            auto& resolved = resolvedAhead();
            if (const auto found = resolved.find(currentPacketOffset()); found != resolved.end() && found->second.indirectArguments == 0 && found->second.packet[0] == 0xc0031500u) {
                if (found->second.packet == direct) {
                    scope.source.ahead = AheadArguments::Matched;
                } else {
                    resolved.erase(found);
                    ++groupCaptureStats().argumentMismatches;
                    scope.source.ahead = AheadArguments::Differed;
                }
            }
        }
        dispatch(queue, direct, submission);
        return;
    }

    const std::array<std::uint32_t, 5> unresolved{0xc0031500u, 0, 0, 0, initiator};
    dispatch(queue, unresolved, submission, arguments);
}

}
