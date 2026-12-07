#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/PipelineBinaryStore.hpp"
#include "prx/libSceAgcDriver/Graphics/include/PipelineJournal.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Texture.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "prx/libc/include/GuestArena.hpp"
#include "prx/libc/include/GuestWriteWatch.hpp"
#include "tests/CommandLineArgument.hpp"
#include "../NarrowConstantStoreFixture.hpp"
#include "Recompiler.hpp"
#include "VulkanTestDevice.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#endif
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using AgcDriver::Graphics::Require;
using StoreState = AgcDriver::VulkanDevice::PipelineBinaryStoreState;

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
        using ShaderRecompiler::RecompileRequest;
        using ShaderRecompiler::ShaderComputeStageInfo;
        using ShaderRecompiler::ShaderStage;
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

std::vector<std::uint8_t> Dispatch(AgcDriver::VulkanDevice& device, Block& block, const char* what) {
    using namespace NarrowConstantStoreFixture;
    ComputeProgram program(device, block);
    const auto result = ShaderRecompiler::Recompile(program.request);
    std::memset(block.data, Fill, block.bytes);
    device.Dispatch(result, 1, 1, 1, {}, program.Address());
    device.WaitIdle();
    for (std::size_t offset = 0; offset < Threads * LaneBytes; ++offset) {
        const auto expected = ExpectedLane[offset % LaneBytes];
        Require(block.data[offset] == expected, std::string(what) + ": byte " + std::to_string(offset) + " is " + std::to_string(block.data[offset]) + ", expected " + std::to_string(expected));
    }
    return {block.data, block.data + Threads * LaneBytes};
}

AgcDriver::Graphics::PipelineBinaries::Totals Running(const AgcDriver::VulkanDevice& device, const char* what) {
    Require(device.PipelineBinaryStoreStatus() == StoreState::Running, std::string(what) + ": the device runs no pipeline binary store");
    const auto totals = device.PipelineBinaryTotals();
    Require(totals.has_value(), std::string(what) + ": the device gives no pipeline binary totals");
    return *totals;
}

std::string Summary(const AgcDriver::Graphics::PipelineBinaries::Totals& totals) {
    return AgcDriver::Graphics::PipelineBinaries::Describe(totals);
}

void WriteBytes(const std::filesystem::path& path, std::span<const std::uint8_t> bytes) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    Require(static_cast<bool>(file), "cannot write " + path.string());
}

std::vector<std::uint8_t> ReadBytes(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    Require(static_cast<bool>(file), "cannot read " + path.string());
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

std::uint64_t StoreFirstRun(Block& block, const std::filesystem::path& output) {
    const auto device = OpenVulkanTestDevice();
    Require(device != nullptr, "the device storing the pipeline could not be opened");
    const auto before = Running(*device, "the storing device");
    Require(before.records == 0u && before.packBytes == 0u, "the pack is not empty before the first pipeline: " + Summary(before));
    WriteBytes(output, Dispatch(*device, block, "the dispatch that stores its pipeline"));
    const auto after = Running(*device, "the storing device");
    Require(after.misses >= 1u && after.hits == 0u && after.appended == after.misses && after.fallbacks == 0u && after.unstored == 0u && after.writeFailures == 0u && after.records == after.appended, "the first dispatch did not store its pipeline as binaries: " + Summary(after));
    Require(device->ComputePipelinesCreated() == after.misses, "the store built another number of pipelines than the device: " + std::to_string(device->ComputePipelinesCreated()));
    const auto path = AgcDriver::Graphics::PipelineBinaries::DefaultPath();
    std::error_code error;
    Require(std::filesystem::file_size(path, error) == after.packBytes && !error && after.packBytes > AgcDriver::Graphics::PipelineBinaries::FileHeaderBytes, "the pack in the version folder does not hold the stored pipeline");
    return after.appended;
}

void ExpectFromBinaries(AgcDriver::VulkanDevice& device, Block& block, const std::filesystem::path& output, std::uint64_t stored, const char* what) {
    const auto first = ReadBytes(output);
    const auto again = Dispatch(device, block, what);
    Require(again == first, std::string(what) + ": the dispatch result differs from the first run's");
    const auto totals = Running(device, what);
    Require(totals.hits == stored && totals.misses == 0u && totals.fallbacks == 0u && totals.appended == 0u && totals.records == stored, std::string(what) + ": the pipeline was not made from its stored binaries: " + Summary(totals));
    Require(device.ComputePipelinesCreated() == stored, std::string(what) + ": " + std::to_string(device.ComputePipelinesCreated()) + " pipelines created");
}

int RunSelf(const std::filesystem::path& self, const char* mode, const std::filesystem::path& output, std::uint64_t stored) {
#ifdef _WIN32
    static_cast<void>(self);
    std::wstring executable(32768, L'\0');
    executable.resize(GetModuleFileNameW(nullptr, executable.data(), static_cast<DWORD>(executable.size())));
    Require(!executable.empty(), "the test executable path cannot be read");
    return _wsystem((L"\"\"" + executable + L"\" " + std::filesystem::path(mode).wstring() + L" \"" + output.wstring() + L"\" " + std::to_wstring(stored) + L"\"").c_str());
#else
    return std::system(("\"" + self.string() + "\" " + mode + " \"" + output.string() + "\" " + std::to_string(stored)).c_str());
#endif
}

int ReopenChild(const std::filesystem::path& output, std::uint64_t stored) {
    Block block(BlockBytes);
    const auto device = OpenVulkanTestDevice();
    Require(device != nullptr, "the reopened device could not be opened");
    ExpectFromBinaries(*device, block, output, stored, "the reopened process");
    std::puts("pipeline binary store reopen: a new process makes the pipeline from the pack and dispatches the same result");
    return 0;
}

void ReopenTest(const std::filesystem::path& self, const std::filesystem::path& directory) {
    Block block(BlockBytes);
    const auto output = directory / "first-dispatch.bin";
    const auto stored = StoreFirstRun(block, output);
    Require(RunSelf(self, "--reopen-child", output, stored) == 0, "the reopened process failed");
    std::puts("pipeline binary store: a compute pipeline is stored as binaries and a new process makes it from them");
}

void SameProcessTest(const std::filesystem::path& directory) {
    Block block(BlockBytes);
    const auto output = directory / "first-dispatch.bin";
    const auto stored = StoreFirstRun(block, output);
    const auto device = OpenVulkanTestDevice();
    Require(device != nullptr, "the second device could not be opened");
    ExpectFromBinaries(*device, block, output, stored, "the second device of the process");
    std::puts("pipeline binary store same process: a second device makes the pipeline from the index the first one built");
}

void JournalReplayTest(const std::filesystem::path& directory) {
    Block block(BlockBytes);
    const auto output = directory / "first-dispatch.bin";
    std::uint64_t stored = 0;
    {
        const auto device = OpenVulkanTestDevice();
        Require(device != nullptr, "the recording device could not be opened");
        device->WaitForPipelineJournalReplay();
        WriteBytes(output, Dispatch(*device, block, "the journaled dispatch"));
        stored = Running(*device, "the recording device").appended;
        Require(stored >= 1u, "the journaled dispatch stored no pipeline");
        AgcDriver::Graphics::FlushPipelineJournal();
    }
    const auto device = OpenVulkanTestDevice();
    Require(device != nullptr, "the replaying device could not be opened");
    device->WaitForPipelineJournalReplay();
    const auto replayed = Running(*device, "the replaying device");
    Require(replayed.hits >= 1u && replayed.misses == 0u && replayed.fallbacks == 0u && replayed.appended == 0u, "the journal replay did not make its pipeline from the pack: " + Summary(replayed));
    const auto created = device->ComputePipelinesCreated();
    const auto again = Dispatch(*device, block, "the dispatch after the replay");
    Require(again == ReadBytes(output), "the dispatch after the replay differs from the first run's");
    const auto totals = Running(*device, "the replaying device");
    Require(totals.misses == 0u && totals.appended == 0u && device->ComputePipelinesCreated() == created + (totals.hits - replayed.hits), "the dispatch after the replay built a pipeline the store did not give: " + Summary(totals));
    std::puts("pipeline binary store journal replay: the replay makes the journaled pipeline from the pack and the dispatch takes it");
}

void OffTest() {
    Block block(BlockBytes);
    const auto device = OpenVulkanTestDevice();
    Require(device != nullptr, "the device could not be opened");
    Require(device->PipelineBinaryStoreStatus() == StoreState::NotRequested && !device->PipelineBinaryTotals().has_value(), "the store runs without APS5_PIPELINE_BINARY_STORE");
    static_cast<void>(Dispatch(*device, block, "the dispatch without the store"));
    std::error_code error;
    const auto path = AgcDriver::Graphics::PipelineBinaries::DefaultPath();
    Require(!path.empty() && !std::filesystem::exists(path, error), "a pack was written without APS5_PIPELINE_BINARY_STORE");
    std::puts("pipeline binary store off: without the switch no pack is written");
}

void FullTest() {
    Block block(BlockBytes);
    const auto device = OpenVulkanTestDevice();
    Require(device != nullptr, "the device could not be opened");
    static_cast<void>(Dispatch(*device, block, "the dispatch beside a pack with no room"));
    const auto totals = Running(*device, "the device whose pack has no room");
    Require(totals.misses >= 1u && totals.cached == totals.misses && totals.appended == 0u && totals.unstored == 0u && totals.records == 0u, "a compute pipeline the pack has no room for was not built through the pipeline cache: " + Summary(totals));
    Require(device->ComputePipelinesCreated() == totals.misses, "the store built another number of pipelines than the device: " + std::to_string(device->ComputePipelinesCreated()));
    std::puts("pipeline binary store full: a compute pipeline the pack has no room for is built through the pipeline cache, not without one");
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
        const std::string mode = argc >= 2 ? argv[1] : "";
        if (mode == "--reopen-child" && argc == 4) return ReopenChild(ArgumentPath(argv, 2), std::strtoull(argv[3], nullptr, 10));
        const auto directory = std::filesystem::temp_directory_path() / ("aps5-pipeline-binary-store-test-" + std::to_string(std::random_device{}()));
        std::filesystem::create_directories(directory);
        struct Cleanup {
            std::filesystem::path directory;
            ~Cleanup() {
                std::error_code error;
                std::filesystem::remove_all(directory, error);
            }
        } cleanup{directory};
        SetEnvironment("ANYPS5_NO_SHADER_CACHE", "0");
        SetEnvironment("ANYPS5_SHADER_CACHE_DIR", directory.string());
        SetEnvironment("APS5_NO_PREWARM_MANIFEST", "1");
        SetEnvironment("APS5_NO_PIPELINE_JOURNAL", mode == "--journal-replay" ? "0" : "1");
        SetEnvironment("APS5_PIPELINE_JOURNAL_THREADS", "1");
        SetEnvironment("APS5_PIPELINE_BINARY_STORE", mode == "--off" ? "0" : "1");
        if (mode == "--full") SetEnvironment("APS5_PIPELINE_BINARY_STORE_MAX_MIB", "0");
        if (mode == "--prefer-cache") {
            SetEnvironment("APS5_HEADLESS_PIPELINE_CACHE", "1");
            SetEnvironment("APS5_PIPELINE_BINARY_STORE", "0");
            Block block(BlockBytes);
            {
                const auto device = OpenVulkanTestDevice();
                if (!device) return VulkanTestSkipped;
                static_cast<void>(Dispatch(*device, block, "the dispatch that seeds the Vulkan cache"));
                device->SavePipelineCache();
            }
            SetEnvironment("APS5_PIPELINE_BINARY_STORE", "1");
            const auto device = OpenVulkanTestDevice();
            Require(device != nullptr, "the device using the Vulkan cache could not be opened");
            if (device->PipelineBinaryStoreStatus() == StoreState::Unsupported) return VulkanTestSkipped;
            static_cast<void>(Dispatch(*device, block, "the dispatch with an empty pack and a seeded Vulkan cache"));
            const auto totals = Running(*device, "the device using the Vulkan cache");
            Require(totals.misses != 0u && totals.cacheHits == totals.misses && totals.appended == 0u && totals.records == 0u, "the store recompiled a pipeline provided by the Vulkan cache: " + Summary(totals));
            std::puts("pipeline binary store: a seeded Vulkan cache supplies compute pipelines before compilation for the pack");
            return 0;
        }
        {
            const auto device = OpenVulkanTestDevice();
            if (!device) return VulkanTestSkipped;
            if (device->PipelineBinaryStoreStatus() == StoreState::Unsupported) {
                std::puts("skipped, the device cannot run the pipeline binary store (see the [pipeline-binaries] line)");
                return VulkanTestSkipped;
            }
        }
        if (mode == "--same-process") SameProcessTest(directory);
        else if (mode == "--journal-replay") JournalReplayTest(directory);
        else if (mode == "--off") OffTest();
        else if (mode == "--full") FullTest();
        else ReopenTest(std::filesystem::absolute(ArgumentPath(argv, 0)), directory);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
