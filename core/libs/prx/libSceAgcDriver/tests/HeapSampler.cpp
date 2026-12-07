#include "prx/libSceAgcDriver/Execution/include/HeapSampler.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <string_view>
#include <vector>
#include <windows.h>

namespace {

constexpr std::uint64_t Stride = 64 * 1024;
constexpr std::size_t BlockBytes = 1024 * 1024;
constexpr std::size_t BlocksPerPath = 8;
constexpr std::size_t SmallBlocks = 20000;
constexpr std::size_t SmallBlockBytes = 1024;
constexpr std::int64_t Slack = 4 * 1024 * 1024;

int failures = 0;

void Check(bool condition, const char* what) {
    if (condition) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

bool InThisExecutable(std::uint64_t address) {
    const auto base = reinterpret_cast<std::uint64_t>(GetModuleHandleW(nullptr));
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + dos->e_lfanew);
    return address >= base && address < base + nt->OptionalHeader.SizeOfImage;
}

std::int64_t BytesFromThisExecutable() {
    const auto samples = AgcDriver::ReadHeapSamples();
    std::int64_t bytes = 0;
    for (const auto& sample : samples.live) {
        const auto* frames = sample.frames.data();
        if (std::any_of(frames, frames + sample.frameCount, InThisExecutable)) bytes += static_cast<std::int64_t>(sample.weight);
    }
    return bytes;
}

bool Near(std::int64_t measured, std::int64_t expected) {
    return measured >= expected - Slack && measured <= expected + Slack;
}

void LargeBlocksAreCountedAtTheirSize() {
    const auto start = BytesFromThisExecutable();
    std::vector<void*> fromMalloc;
    std::vector<void*> fromNew;
    std::vector<void*> fromHeap;
    fromMalloc.reserve(BlocksPerPath);
    fromNew.reserve(BlocksPerPath);
    fromHeap.reserve(BlocksPerPath);
    for (std::size_t index = 0; index < BlocksPerPath; ++index) {
        fromMalloc.push_back(std::malloc(BlockBytes));
        fromNew.push_back(::operator new(BlockBytes));
        fromHeap.push_back(HeapAlloc(GetProcessHeap(), 0, BlockBytes));
    }
    const auto held = BytesFromThisExecutable() - start;
    Check(Near(held, static_cast<std::int64_t>(3 * BlocksPerPath * BlockBytes)), "blocks of 1 MiB from malloc, operator new and HeapAlloc are counted at their size");
    const HANDLE privateHeap = HeapCreate(0, 0, 0);
    void* elsewhere = HeapAlloc(privateHeap, 0, 8 * BlockBytes);
    Check(Near(BytesFromThisExecutable() - start, held), "a block of another heap is not counted");
    HeapFree(privateHeap, 0, elsewhere);
    HeapDestroy(privateHeap);
    fromMalloc[0] = std::realloc(fromMalloc[0], 2 * BlockBytes);
    Check(Near(BytesFromThisExecutable() - start, held + static_cast<std::int64_t>(BlockBytes)), "a block grown by realloc is counted at its new size");
    for (auto* block : fromMalloc) std::free(block);
    for (auto* block : fromNew) ::operator delete(block);
    for (auto* block : fromHeap) HeapFree(GetProcessHeap(), 0, block);
    Check(Near(BytesFromThisExecutable() - start, 0), "freed blocks leave the samples");
}

void SmallBlocksAreEstimated() {
    const auto start = BytesFromThisExecutable();
    std::vector<void*> blocks(SmallBlocks);
    for (auto& block : blocks) block = std::malloc(SmallBlockBytes);
    const auto estimate = static_cast<double>(BytesFromThisExecutable() - start);
    const auto expected = static_cast<double>(SmallBlocks * SmallBlockBytes);
    Check(estimate > expected * 0.7 && estimate < expected * 1.3, "blocks smaller than the stride are estimated within 30 %");
    for (auto* block : blocks) std::free(block);
}

void ReportNamesThisExecutable() {
    std::vector<void*> blocks(BlocksPerPath);
    for (auto& block : blocks) block = std::malloc(BlockBytes);
    const auto report = AgcDriver::FormatHeapSamples(AgcDriver::ReadHeapSamples(), 16);
    char path[MAX_PATH] = {};
    const auto length = GetModuleFileNameA(nullptr, path, MAX_PATH);
    const std::string_view file(path, length);
    const auto name = std::string(file.substr(file.find_last_of("\\/") + 1));
    Check(report.rfind("[heap-sites] private ", 0) == 0, "the report starts with the process heap line");
    Check(report.find("[heap-sites] by module: " + name + " ") != std::string::npos, "the report attributes the blocks to this executable first");
    Check(report.find("[heap-stack] # module " + name + " 0x") != std::string::npos, "the report names this executable for symbolize_samples.py");
    Check(report.find(";" + name + "+0x") != std::string::npos, "the report lists stacks through this executable");
    for (auto* block : blocks) std::free(block);
}

int Sampled() {
    Check(AgcDriver::StartHeapSampler(Stride), "the heap sampler starts");
    Check(!AgcDriver::StartHeapSampler(Stride), "the heap sampler starts once");
    Check(AgcDriver::ReadHeapSamples().strideBytes == Stride, "the stride is the one asked for");
    LargeBlocksAreCountedAtTheirSize();
    SmallBlocksAreEstimated();
    ReportNamesThisExecutable();
    return failures;
}

int Environment() {
    Check(!AgcDriver::StartHeapSampler(Stride), "APS5_HEAP_SAMPLE_KIB started the heap sampler before main");
    Check(AgcDriver::ReadHeapSamples().strideBytes == 128 * 1024, "APS5_HEAP_SAMPLE_KIB=96 samples one allocation per 128 KiB, the next power of two");
    return failures;
}

}

int main(int argc, char** argv) {
    const std::string_view mode = argc > 1 ? argv[1] : "sampled";
    const auto failed = mode == "environment" ? Environment() : Sampled();
    if (failed != 0) {
        std::fprintf(stderr, "%d heap sampler checks failed\n", failed);
        return 1;
    }
    std::printf("Heap sampler tests passed (%.*s)\n", static_cast<int>(mode.size()), mode.data());
    return 0;
}
