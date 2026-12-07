#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_PIPELINEBINARYSTORE_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_PIPELINEBINARYSTORE_HPP

#include "prx/libSceAgcDriver/Graphics/include/PipelineBinaryPack.hpp"
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

namespace AgcDriver::Graphics {

class PipelineCacheSynchronization;

}

namespace AgcDriver::Graphics::PipelineBinaries {

inline constexpr char FileName[] = "pipeline-binaries.pack";
inline constexpr int ReportIntervalSeconds = 10;

struct Totals {
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t otherKeys = 0;
    std::uint64_t appended = 0;
    std::uint64_t appendedBytes = 0;
    std::uint64_t fallbacks = 0;
    std::uint64_t unstored = 0;
    std::uint64_t cached = 0;
    std::uint64_t cacheHits = 0;
    std::uint64_t writeFailures = 0;
    std::uint64_t records = 0;
    std::uint64_t packBytes = 0;
    bool operator==(const Totals&) const = default;
};

[[nodiscard]] bool Requested();
[[nodiscard]] std::uint64_t MaxBytes();
[[nodiscard]] std::filesystem::path DefaultPath();
[[nodiscard]] std::string Describe(const Totals& totals);

class Store {
public:
    Store(VkDevice device, PFN_vkGetDeviceProcAddr deviceProc, std::filesystem::path path, bool probePipelineCache);
    ~Store();
    Store(const Store&) = delete;
    Store& operator=(const Store&) = delete;

    [[nodiscard]] std::optional<VkPipeline> CreateCompute(const VkComputePipelineCreateInfo& info, const Identity& identity, VkPipelineCache cache, PipelineCacheSynchronization* synchronization);
    [[nodiscard]] Totals Snapshot() const;
    [[nodiscard]] const std::filesystem::path& Path() const { return pack->Path(); }

private:
    struct Functions {
        PFN_vkCreateComputePipelines createComputePipelines = nullptr;
        PFN_vkDestroyPipeline destroyPipeline = nullptr;
        PFN_vkGetPipelineKeyKHR getPipelineKey = nullptr;
        PFN_vkCreatePipelineBinariesKHR createPipelineBinaries = nullptr;
        PFN_vkDestroyPipelineBinaryKHR destroyPipelineBinary = nullptr;
        PFN_vkGetPipelineBinaryDataKHR getPipelineBinaryData = nullptr;
        PFN_vkReleaseCapturedPipelineDataKHR releaseCapturedPipelineData = nullptr;
    };
    struct Counters {
        std::atomic<std::uint64_t> hits{0};
        std::atomic<std::uint64_t> misses{0};
        std::atomic<std::uint64_t> otherKeys{0};
        std::atomic<std::uint64_t> appended{0};
        std::atomic<std::uint64_t> appendedBytes{0};
        std::atomic<std::uint64_t> fallbacks{0};
        std::atomic<std::uint64_t> unstored{0};
        std::atomic<std::uint64_t> cached{0};
        std::atomic<std::uint64_t> cacheHits{0};
        std::atomic<std::uint64_t> writeFailures{0};
    };

    [[nodiscard]] VkPipeline fromBinaries(const VkComputePipelineCreateInfo& info, const Record& record);
    [[nodiscard]] std::optional<VkPipeline> buildAndStore(const VkComputePipelineCreateInfo& info, const Identity& identity, const Key& pipelineKey, bool replace);
    [[nodiscard]] bool storing();
    [[nodiscard]] std::optional<Record> capture(VkPipeline pipeline, const Identity& identity, const Key& pipelineKey, VkResult& failure);
    void report();

    VkDevice device = VK_NULL_HANDLE;
    bool probePipelineCache = false;
    Functions functions;
    Key globalKey;
    std::shared_ptr<Pack> pack;
    Counters counters;
    std::atomic<bool> fullReported{false};
    std::mutex reportMutex;
    std::condition_variable reportWake;
    bool stopping = false;
    std::thread reporter;
};

}

#endif
