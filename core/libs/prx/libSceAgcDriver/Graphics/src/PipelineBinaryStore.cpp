#include "prx/libSceAgcDriver/Graphics/include/PipelineBinaryStore.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Context.hpp"
#include "prx/libc/include/HostThread.hpp"
#include "ShaderCacheDirectory.hpp"
#include "ShaderDiskCache.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace AgcDriver::Graphics::PipelineBinaries {

namespace {

constexpr std::uint64_t DefaultMaxMebibytes = 8192u;
constexpr std::uint64_t ReportedFailures = 4u;

template<typename TFunction>
TFunction resolve(PFN_vkGetDeviceProcAddr deviceProc, VkDevice device, const char* name) {
    const auto function = reinterpret_cast<TFunction>(deviceProc(device, name));
    if (function == nullptr) throw std::runtime_error(std::string("AGC pipeline binaries: missing Vulkan function ") + name);
    return function;
}

double mebibytes(std::uint64_t bytes) {
    return static_cast<double>(bytes) / 1048576.0;
}

bool firstFailures(std::atomic<std::uint64_t>& counter) {
    return counter.fetch_add(1, std::memory_order_relaxed) < ReportedFailures;
}

std::shared_ptr<Pack> openPack(const std::filesystem::path& path, const Key& globalKey, std::optional<OpenSummary>& opened) {
    static auto* mutex = new std::mutex;
    static auto* packs = new std::map<std::pair<std::filesystem::path, Key>, std::shared_ptr<Pack>>;
    std::lock_guard lock(*mutex);
    auto& pack = (*packs)[{path, globalKey}];
    if (pack == nullptr) {
        auto created = std::make_shared<Pack>(path, globalKey, MaxBytes());
        opened = created->Open();
        pack = std::move(created);
    }
    return pack;
}

class BinaryHandles {
public:
    BinaryHandles(VkDevice device, PFN_vkDestroyPipelineBinaryKHR destroy) : device(device), destroy(destroy) {}
    ~BinaryHandles() {
        for (const auto binary : handles) {
            if (binary != VK_NULL_HANDLE) destroy(device, binary, nullptr);
        }
    }
    BinaryHandles(const BinaryHandles&) = delete;
    BinaryHandles& operator=(const BinaryHandles&) = delete;

    std::vector<VkPipelineBinaryKHR> handles;

    [[nodiscard]] bool Complete(std::uint32_t count) const {
        return !handles.empty() && count == handles.size() && std::ranges::none_of(handles, [](VkPipelineBinaryKHR binary) { return binary == VK_NULL_HANDLE; });
    }

private:
    VkDevice device;
    PFN_vkDestroyPipelineBinaryKHR destroy;
};

}

bool Requested() {
    const char* value = std::getenv("APS5_PIPELINE_BINARY_STORE");
    return value != nullptr && *value != '\0' && std::strcmp(value, "0") != 0;
}

std::uint64_t MaxBytes() {
    const char* text = std::getenv("APS5_PIPELINE_BINARY_STORE_MAX_MIB");
    if (text == nullptr || *text == '\0') return DefaultMaxMebibytes << 20u;
    std::uint64_t value = 0;
    const auto* end = text + std::strlen(text);
    const auto parsed = std::from_chars(text, end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || value > (std::numeric_limits<std::uint64_t>::max() >> 20u)) throw std::runtime_error("AGC pipeline binaries: APS5_PIPELINE_BINARY_STORE_MAX_MIB must be a whole number of MiB");
    return value << 20u;
}

std::filesystem::path DefaultPath() {
    if (!ShaderRecompiler::ShaderDiskCache::Enabled()) return {};
    auto directory = ShaderRecompiler::ShaderDiskCache::EntryDirectory();
    if (directory.empty()) return {};
#ifdef _WIN32
    std::error_code error;
    directory = ShaderRecompiler::NativeCachePath_nid_no_patch(directory, error);
    if (error) return {};
#endif
    return directory / FileName;
}

std::string Describe(const Totals& totals) {
    char line[640];
    std::snprintf(line, sizeof(line), "[pipeline-binaries] %llu made from stored binaries, %llu misses (%llu stored for another pipeline key), %llu fallbacks to a build; appended %llu (%.1f MiB), %llu not stored, %llu left to the pipeline cache, %llu write failures; pack %llu pipelines, %.1f MiB; %llu created through the Vulkan cache without compilation",
                  static_cast<unsigned long long>(totals.hits), static_cast<unsigned long long>(totals.misses), static_cast<unsigned long long>(totals.otherKeys), static_cast<unsigned long long>(totals.fallbacks), static_cast<unsigned long long>(totals.appended), mebibytes(totals.appendedBytes), static_cast<unsigned long long>(totals.unstored), static_cast<unsigned long long>(totals.cached), static_cast<unsigned long long>(totals.writeFailures), static_cast<unsigned long long>(totals.records), mebibytes(totals.packBytes), static_cast<unsigned long long>(totals.cacheHits));
    return line;
}

Store::Store(VkDevice device, PFN_vkGetDeviceProcAddr deviceProc, std::filesystem::path path, bool probePipelineCache) : device(device), probePipelineCache(probePipelineCache) {
    functions.createComputePipelines = resolve<PFN_vkCreateComputePipelines>(deviceProc, device, "vkCreateComputePipelines");
    functions.destroyPipeline = resolve<PFN_vkDestroyPipeline>(deviceProc, device, "vkDestroyPipeline");
    functions.getPipelineKey = resolve<PFN_vkGetPipelineKeyKHR>(deviceProc, device, "vkGetPipelineKeyKHR");
    functions.createPipelineBinaries = resolve<PFN_vkCreatePipelineBinariesKHR>(deviceProc, device, "vkCreatePipelineBinariesKHR");
    functions.destroyPipelineBinary = resolve<PFN_vkDestroyPipelineBinaryKHR>(deviceProc, device, "vkDestroyPipelineBinaryKHR");
    functions.getPipelineBinaryData = resolve<PFN_vkGetPipelineBinaryDataKHR>(deviceProc, device, "vkGetPipelineBinaryDataKHR");
    functions.releaseCapturedPipelineData = resolve<PFN_vkReleaseCapturedPipelineDataKHR>(deviceProc, device, "vkReleaseCapturedPipelineDataKHR");
    VkPipelineBinaryKeyKHR global{VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
    Check(functions.getPipelineKey(device, nullptr, &global), "vkGetPipelineKeyKHR (global key)");
    Require(global.keySize != 0u && global.keySize <= VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR, "the driver gave no global pipeline key");
    globalKey = Key::Of(global);
    std::optional<OpenSummary> opened;
    pack = openPack(path, globalKey, opened);
    if (opened.has_value()) {
        std::string notes;
        if (opened->damaged != 0u) notes += ", " + std::to_string(opened->damaged) + " damaged records skipped";
        if (opened->otherKeys != 0u) notes += ", " + std::to_string(opened->otherKeys) + " records of another device or driver left out";
        if (opened->replaced) notes += ", a file of another format replaced";
        else if (opened->cutBytes != 0u) notes += ", " + std::to_string(opened->cutBytes) + " bytes of an unfinished record cut";
        if (!opened->locked) notes += ", read without its lock file";
        std::fprintf(stderr, "[pipeline-binaries] %s: %llu compute pipelines of this device and driver, %.1f MiB, scanned in %.1f ms%s\n", pack->Path().string().c_str(), static_cast<unsigned long long>(opened->records), mebibytes(opened->bytes), opened->scanMs, notes.c_str());
    } else {
        std::fprintf(stderr, "[pipeline-binaries] %s: %llu compute pipelines of this device and driver, %.1f MiB, indexed by an earlier device of this process\n", pack->Path().string().c_str(), static_cast<unsigned long long>(pack->Records()), mebibytes(pack->Bytes()));
    }
    reporter = Libc::StartHostThread([this] { report(); });
}

Store::~Store() {
    {
        std::lock_guard lock(reportMutex);
        stopping = true;
    }
    reportWake.notify_all();
    if (reporter.joinable()) reporter.join();
}

std::optional<VkPipeline> Store::CreateCompute(const VkComputePipelineCreateInfo& info, const Identity& identity, VkPipelineCache cache, PipelineCacheSynchronization* synchronization) {
    VkPipelineCreateInfoKHR keyInfo{VK_STRUCTURE_TYPE_PIPELINE_CREATE_INFO_KHR};
    keyInfo.pNext = const_cast<VkComputePipelineCreateInfo*>(&info);
    VkPipelineBinaryKeyKHR vulkanKey{VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
    const auto keyed = functions.getPipelineKey(device, &keyInfo, &vulkanKey);
    if (keyed != VK_SUCCESS || vulkanKey.keySize == 0u || vulkanKey.keySize > VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR) {
        if (firstFailures(counters.cached)) std::fprintf(stderr, "[pipeline-binaries] the driver gave no pipeline key for a compute pipeline (Vulkan result %d); it goes to the pipeline cache\n", static_cast<int>(keyed));
        return std::nullopt;
    }
    const auto pipelineKey = Key::Of(vulkanKey);
    bool replace = false;
    if (const auto record = pack->Find(identity, pipelineKey)) {
        const auto pipeline = fromBinaries(info, *record);
        if (pipeline != VK_NULL_HANDLE) {
            counters.hits.fetch_add(1, std::memory_order_relaxed);
            return pipeline;
        }
        counters.fallbacks.fetch_add(1, std::memory_order_relaxed);
        pack->Forget(identity, pipelineKey);
        replace = true;
    } else {
        counters.misses.fetch_add(1, std::memory_order_relaxed);
        if (pack->Holds(identity)) counters.otherKeys.fetch_add(1, std::memory_order_relaxed);
    }
    if (!storing()) {
        counters.cached.fetch_add(1, std::memory_order_relaxed);
        return std::nullopt;
    }
    if (probePipelineCache && cache != VK_NULL_HANDLE) {
        auto probe = info;
        probe.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_EXT;
        VkPipeline pipeline = VK_NULL_HANDLE;
        const auto cacheLock = synchronization != nullptr ? synchronization->LockForPipelineUse() : PipelineCacheSynchronization::PipelineUseLock{};
        const auto result = functions.createComputePipelines(device, cache, 1, &probe, nullptr, &pipeline);
        if (result != VK_PIPELINE_COMPILE_REQUIRED_EXT) {
            Check(result, "vkCreateComputePipelines (probe pipeline cache)");
            Require(pipeline != VK_NULL_HANDLE, "the Vulkan pipeline cache returned no compute pipeline");
            counters.cached.fetch_add(1, std::memory_order_relaxed);
            counters.cacheHits.fetch_add(1, std::memory_order_relaxed);
            return pipeline;
        }
    }
    return buildAndStore(info, identity, pipelineKey, replace);
}

bool Store::storing() {
    const bool full = pack->Full();
    const auto failures = counters.writeFailures.load(std::memory_order_relaxed);
    if (!full && failures < ReportedFailures) return true;
    if (!fullReported.exchange(true, std::memory_order_relaxed)) {
        if (full) std::fprintf(stderr, "[pipeline-binaries] %s has no room left under APS5_PIPELINE_BINARY_STORE_MAX_MIB (%.0f MiB); later compute pipelines go to the pipeline cache\n", pack->Path().string().c_str(), mebibytes(MaxBytes()));
        else std::fprintf(stderr, "[pipeline-binaries] %llu appends to %s failed; later compute pipelines go to the pipeline cache\n", static_cast<unsigned long long>(failures), pack->Path().string().c_str());
    }
    return false;
}

VkPipeline Store::fromBinaries(const VkComputePipelineCreateInfo& info, const Record& record) {
    std::vector<VkPipelineBinaryKeyKHR> keys;
    std::vector<VkPipelineBinaryDataKHR> data;
    keys.reserve(record.binaries.size());
    data.reserve(record.binaries.size());
    for (const auto& binary : record.binaries) {
        keys.push_back(binary.key.Vulkan());
        data.push_back({binary.data.size(), const_cast<std::byte*>(binary.data.data())});
    }
    const VkPipelineBinaryKeysAndDataKHR keysAndData{static_cast<std::uint32_t>(keys.size()), keys.data(), data.data()};
    VkPipelineBinaryCreateInfoKHR create{VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR};
    create.pKeysAndDataInfo = &keysAndData;
    BinaryHandles binaries(device, functions.destroyPipelineBinary);
    binaries.handles.assign(keys.size(), VK_NULL_HANDLE);
    VkPipelineBinaryHandlesInfoKHR handles{VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR};
    handles.pipelineBinaryCount = static_cast<std::uint32_t>(binaries.handles.size());
    handles.pPipelineBinaries = binaries.handles.data();
    auto result = functions.createPipelineBinaries(device, &create, nullptr, &handles);
    if (result == VK_SUCCESS && binaries.Complete(handles.pipelineBinaryCount)) {
        VkPipelineBinaryInfoKHR binaryInfo{VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR};
        binaryInfo.pNext = info.pNext;
        binaryInfo.binaryCount = static_cast<std::uint32_t>(binaries.handles.size());
        binaryInfo.pPipelineBinaries = binaries.handles.data();
        auto withBinaries = info;
        withBinaries.pNext = &binaryInfo;
        VkPipeline pipeline = VK_NULL_HANDLE;
        result = functions.createComputePipelines(device, VK_NULL_HANDLE, 1, &withBinaries, nullptr, &pipeline);
        if (result == VK_SUCCESS && pipeline != VK_NULL_HANDLE) return pipeline;
        if (pipeline != VK_NULL_HANDLE) functions.destroyPipeline(device, pipeline, nullptr);
    } else if (result == VK_SUCCESS) {
        result = VK_INCOMPLETE;
    }
    if (counters.fallbacks.load(std::memory_order_relaxed) < ReportedFailures) std::fprintf(stderr, "[pipeline-binaries] a stored compute pipeline could not be made from its %zu binaries (Vulkan result %d); it is built again and stored anew\n", record.binaries.size(), static_cast<int>(result));
    return VK_NULL_HANDLE;
}

std::optional<VkPipeline> Store::buildAndStore(const VkComputePipelineCreateInfo& info, const Identity& identity, const Key& pipelineKey, bool replace) {
    VkPipelineCreateFlags2CreateInfoKHR flags{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR};
    flags.pNext = info.pNext;
    flags.flags = static_cast<VkPipelineCreateFlags2KHR>(info.flags) | VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR;
    auto capturing = info;
    capturing.pNext = &flags;
    VkPipeline pipeline = VK_NULL_HANDLE;
    const auto created = functions.createComputePipelines(device, VK_NULL_HANDLE, 1, &capturing, nullptr, &pipeline);
    if (created != VK_SUCCESS) {
        if (pipeline != VK_NULL_HANDLE) functions.destroyPipeline(device, pipeline, nullptr);
        if (firstFailures(counters.cached)) std::fprintf(stderr, "[pipeline-binaries] a compute pipeline could not be built with its data captured (Vulkan result %d); it goes to the pipeline cache\n", static_cast<int>(created));
        return std::nullopt;
    }
    VkResult failure = VK_SUCCESS;
    std::optional<Record> record;
    try {
        record = capture(pipeline, identity, pipelineKey, failure);
    } catch (const std::bad_alloc&) {
        failure = VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    if (!record.has_value()) {
        if (firstFailures(counters.unstored)) std::fprintf(stderr, "[pipeline-binaries] the binaries of a new compute pipeline could not be read (Vulkan result %d); it is not stored\n", static_cast<int>(failure));
        return pipeline;
    }
    std::uint64_t written = 0;
    auto outcome = AppendOutcome::Failed;
    try {
        outcome = pack->Append(*record, replace, &written);
    } catch (const std::exception&) {
        outcome = AppendOutcome::Failed;
    }
    if (outcome == AppendOutcome::Written) {
        counters.appended.fetch_add(1, std::memory_order_relaxed);
        counters.appendedBytes.fetch_add(written, std::memory_order_relaxed);
    } else if (outcome == AppendOutcome::Full) {
        counters.unstored.fetch_add(1, std::memory_order_relaxed);
        static_cast<void>(storing());
    } else if (outcome == AppendOutcome::Failed && firstFailures(counters.writeFailures)) {
        std::fprintf(stderr, "[pipeline-binaries] cannot append to %s\n", pack->Path().string().c_str());
    }
    return pipeline;
}

std::optional<Record> Store::capture(VkPipeline pipeline, const Identity& identity, const Key& pipelineKey, VkResult& failure) {
    VkPipelineBinaryCreateInfoKHR create{VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR};
    create.pipeline = pipeline;
    VkPipelineBinaryHandlesInfoKHR handles{VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR};
    BinaryHandles binaries(device, functions.destroyPipelineBinary);
    auto result = functions.createPipelineBinaries(device, &create, nullptr, &handles);
    if (result == VK_SUCCESS && handles.pipelineBinaryCount != 0u && handles.pipelineBinaryCount <= MaxBinaries) {
        binaries.handles.assign(handles.pipelineBinaryCount, VK_NULL_HANDLE);
        handles.pPipelineBinaries = binaries.handles.data();
        result = functions.createPipelineBinaries(device, &create, nullptr, &handles);
    } else if (result == VK_SUCCESS) {
        result = VK_INCOMPLETE;
    }
    VkReleaseCapturedPipelineDataInfoKHR release{VK_STRUCTURE_TYPE_RELEASE_CAPTURED_PIPELINE_DATA_INFO_KHR};
    release.pipeline = pipeline;
    static_cast<void>(functions.releaseCapturedPipelineData(device, &release, nullptr));
    if (result != VK_SUCCESS || !binaries.Complete(handles.pipelineBinaryCount)) {
        failure = result == VK_SUCCESS ? VK_INCOMPLETE : result;
        return std::nullopt;
    }
    Record record{identity, pipelineKey, globalKey, {}};
    record.binaries.reserve(binaries.handles.size());
    for (const auto binary : binaries.handles) {
        VkPipelineBinaryDataInfoKHR dataInfo{VK_STRUCTURE_TYPE_PIPELINE_BINARY_DATA_INFO_KHR};
        dataInfo.pipelineBinary = binary;
        VkPipelineBinaryKeyKHR key{VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
        std::size_t size = 0;
        result = functions.getPipelineBinaryData(device, &dataInfo, &key, &size, nullptr);
        if (result != VK_SUCCESS || size == 0u || size > MaxRecordBytes) {
            failure = result == VK_SUCCESS ? VK_INCOMPLETE : result;
            return std::nullopt;
        }
        Binary stored;
        stored.data.resize(size);
        result = functions.getPipelineBinaryData(device, &dataInfo, &key, &size, stored.data.data());
        if (result != VK_SUCCESS || size == 0u || size > stored.data.size() || key.keySize == 0u || key.keySize > VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR) {
            failure = result == VK_SUCCESS ? VK_INCOMPLETE : result;
            return std::nullopt;
        }
        stored.data.resize(size);
        stored.key = Key::Of(key);
        record.binaries.push_back(std::move(stored));
    }
    return record;
}

Totals Store::Snapshot() const {
    Totals totals;
    totals.hits = counters.hits.load(std::memory_order_relaxed);
    totals.misses = counters.misses.load(std::memory_order_relaxed);
    totals.otherKeys = counters.otherKeys.load(std::memory_order_relaxed);
    totals.appended = counters.appended.load(std::memory_order_relaxed);
    totals.appendedBytes = counters.appendedBytes.load(std::memory_order_relaxed);
    totals.fallbacks = counters.fallbacks.load(std::memory_order_relaxed);
    totals.unstored = counters.unstored.load(std::memory_order_relaxed);
    totals.cached = counters.cached.load(std::memory_order_relaxed);
    totals.cacheHits = counters.cacheHits.load(std::memory_order_relaxed);
    totals.writeFailures = counters.writeFailures.load(std::memory_order_relaxed);
    totals.records = pack->Records();
    totals.packBytes = pack->Bytes();
    return totals;
}

void Store::report() {
    Totals last;
    std::unique_lock lock(reportMutex);
    for (;;) {
        const bool stop = reportWake.wait_for(lock, std::chrono::seconds(ReportIntervalSeconds), [&] { return stopping; });
        const auto totals = Snapshot();
        if (totals != last) {
            std::fprintf(stderr, "%s\n", Describe(totals).c_str());
            last = totals;
        }
        if (stop) return;
    }
}

}
