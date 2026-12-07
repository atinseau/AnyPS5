#include "prx/libSceAgcDriver/Execution/include/HeapSampler.hpp"
#include <algorithm>
#include <atomic>
#include <bit>
#include <cctype>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string_view>
#include <system_error>
#include <utility>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#include "prx/libSceAgcDriver/Execution/include/StackWalk.hpp"
#endif

namespace AgcDriver {

#ifdef _WIN32

namespace {

constexpr std::size_t TableBits = 16;
constexpr std::size_t TableSize = std::size_t{1} << TableBits;
constexpr std::size_t TableMask = TableSize - 1;
constexpr std::size_t TableLimit = TableSize / 8 * 7;
constexpr std::size_t FilterBits = 20;
constexpr std::size_t FilterSize = std::size_t{1} << FilterBits;
constexpr std::size_t CounterSlots = 256;
constexpr std::size_t SkippedFrames = 8;
constexpr std::uint64_t CaptureStackBytes = 64 * 1024;
constexpr std::size_t CallerFrames = 16;
constexpr std::size_t ReportedStacks = 48;
constexpr std::uint64_t MaximumStrideKib = std::uint64_t{1} << 30;
constexpr DWORD PatchMilliseconds = 1000;
constexpr std::uint64_t PatchesPerReport = 10;
constexpr std::array<std::string_view, 8> PlumbingModules{"ntdll.dll", "kernelbase.dll", "kernel32.dll", "ucrtbase.dll", "msvcrt.dll", "libstdc++-6.dll", "libgcc_s_seh-1.dll", "libwinpthread-1.dll"};

using HeapAllocFunction = LPVOID(WINAPI*)(HANDLE, DWORD, SIZE_T);
using HeapReAllocFunction = LPVOID(WINAPI*)(HANDLE, DWORD, LPVOID, SIZE_T);
using HeapFreeFunction = BOOL(WINAPI*)(HANDLE, DWORD, LPVOID);

struct Entry {
    std::uintptr_t address;
    HeapSample sample;
};

struct alignas(64) Counter {
    std::atomic<std::uint64_t> bytes{0};
};

struct DwarfModule {
    DwarfImage image;
    std::shared_ptr<const DwarfFrames> frames;
};

struct State {
    HANDLE processHeap = nullptr;
    HeapAllocFunction heapAlloc = nullptr;
    HeapReAllocFunction heapReAlloc = nullptr;
    HeapFreeFunction heapFree = nullptr;
    unsigned strideShift = 0;
    SRWLOCK lock = SRWLOCK_INIT;
    SRWLOCK dwarfLock = SRWLOCK_INIT;
    std::vector<DwarfModule>* dwarfModules = nullptr;
    Entry* table = nullptr;
    std::uint16_t* filter = nullptr;
    std::size_t used = 0;
    std::uint64_t dropped = 0;
    std::atomic<bool> started{false};
    std::atomic<std::uint64_t> hookedImports{0};
    std::array<Counter, CounterSlots> counters{};
};

State state;

std::size_t slotOf(std::uintptr_t address) {
    return static_cast<std::size_t>((static_cast<std::uint64_t>(address >> 4) * 0x9e3779b97f4a7c15ull) >> (64 - TableBits));
}

std::size_t filterOf(std::uintptr_t address) {
    return static_cast<std::size_t>((static_cast<std::uint64_t>(address >> 4) * 0xc2b2ae3d27d4eb4full) >> (64 - FilterBits));
}

bool chosen(SIZE_T bytes) {
    auto& counter = state.counters[(GetCurrentThreadId() >> 2) % CounterSlots].bytes;
    const std::uint64_t before = counter.fetch_add(bytes, std::memory_order_relaxed);
    return (before >> state.strideShift) != ((before + bytes) >> state.strideShift);
}

const DwarfModule* indexedModule(const DwarfImage& image) {
    const auto& modules = *state.dwarfModules;
    const auto found = std::lower_bound(modules.begin(), modules.end(), image.base, [](const DwarfModule& module, std::uint64_t base) { return module.image.base < base; });
    return found != modules.end() && found->image == image ? &*found : nullptr;
}

const DwarfFrames* dwarfFramesOf(std::uint64_t pc) {
    void* base = nullptr;
    if (RtlPcToFileHeader(reinterpret_cast<void*>(pc), &base) == nullptr) return nullptr;
    const auto* module = indexedModule(DwarfImage::At(reinterpret_cast<std::uint64_t>(base)));
    return module != nullptr ? module->frames.get() : nullptr;
}

std::uint32_t captureCallers(std::uint64_t returnAddress, std::array<std::uint64_t, HeapSampleFrames>& frames) {
    CONTEXT context{};
    RtlCaptureContext(&context);
    ULONG_PTR stackFloor = 0;
    ULONG_PTR stackTop = 0;
    GetCurrentThreadStackLimits(&stackFloor, &stackTop);
    if (context.Rsp < stackFloor + CaptureStackBytes || context.Rsp >= stackTop || !TryAcquireSRWLockShared(&state.dwarfLock)) return 0;
    const auto* block = reinterpret_cast<const NT_TIB*>(NtCurrentTeb());
    std::array<std::uint64_t, SkippedFrames + HeapSampleFrames> walked;
    const auto count = WalkNativeStack(context, false, reinterpret_cast<std::uint64_t>(block->StackLimit), reinterpret_cast<std::uint64_t>(block->StackBase), walked, dwarfFramesOf);
    ReleaseSRWLockShared(&state.dwarfLock);
    const auto searched = walked.begin() + std::min(count, SkippedFrames + 1);
    const auto first = std::find(walked.begin(), searched, returnAddress);
    if (first == searched) return 0;
    const auto kept = std::min(count - static_cast<std::size_t>(first - walked.begin()), frames.size());
    std::copy_n(first, kept, frames.begin());
    return static_cast<std::uint32_t>(kept);
}

void insert(std::uintptr_t address, const HeapSample& sample) {
    if (state.used >= TableLimit) {
        ++state.dropped;
        return;
    }
    auto slot = slotOf(address);
    while (state.table[slot].address != 0 && state.table[slot].address != address) slot = (slot + 1) & TableMask;
    if (state.table[slot].address == 0) {
        ++state.used;
        std::atomic_ref<std::uint16_t>(state.filter[filterOf(address)]).fetch_add(1, std::memory_order_relaxed);
    }
    state.table[slot] = Entry{address, sample};
}

bool take(std::uintptr_t address, HeapSample* removed) {
    auto slot = slotOf(address);
    while (state.table[slot].address != address) {
        if (state.table[slot].address == 0) return false;
        slot = (slot + 1) & TableMask;
    }
    if (removed != nullptr) *removed = state.table[slot].sample;
    std::atomic_ref<std::uint16_t>(state.filter[filterOf(address)]).fetch_sub(1, std::memory_order_relaxed);
    --state.used;
    auto hole = slot;
    for (auto next = (hole + 1) & TableMask; state.table[next].address != 0; next = (next + 1) & TableMask) {
        const auto home = slotOf(state.table[next].address);
        const bool stays = hole <= next ? (hole < home && home <= next) : (hole < home || home <= next);
        if (stays) continue;
        state.table[hole] = state.table[next];
        hole = next;
    }
    state.table[hole].address = 0;
    return true;
}

void record(void* block, SIZE_T bytes, std::uint64_t returnAddress) {
    const DWORD error = GetLastError();
    HeapSample sample;
    sample.bytes = bytes;
    sample.weight = std::max<std::uint64_t>(bytes, std::uint64_t{1} << state.strideShift);
    sample.frameCount = captureCallers(returnAddress, sample.frames);
    AcquireSRWLockExclusive(&state.lock);
    insert(reinterpret_cast<std::uintptr_t>(block), sample);
    ReleaseSRWLockExclusive(&state.lock);
    SetLastError(error);
}

void restore(void* block, const HeapSample& sample) {
    AcquireSRWLockExclusive(&state.lock);
    insert(reinterpret_cast<std::uintptr_t>(block), sample);
    ReleaseSRWLockExclusive(&state.lock);
}

bool forget(void* block, HeapSample* removed) {
    const auto address = reinterpret_cast<std::uintptr_t>(block);
    if (std::atomic_ref<std::uint16_t>(state.filter[filterOf(address)]).load(std::memory_order_relaxed) == 0) return false;
    AcquireSRWLockExclusive(&state.lock);
    const bool found = take(address, removed);
    ReleaseSRWLockExclusive(&state.lock);
    return found;
}

LPVOID WINAPI sampledHeapAlloc(HANDLE heap, DWORD flags, SIZE_T bytes) {
    void* block = state.heapAlloc(heap, flags, bytes);
    if (block != nullptr && heap == state.processHeap && chosen(bytes)) record(block, bytes, reinterpret_cast<std::uint64_t>(__builtin_return_address(0)));
    return block;
}

LPVOID WINAPI sampledHeapReAlloc(HANDLE heap, DWORD flags, LPVOID block, SIZE_T bytes) {
    if (heap != state.processHeap || block == nullptr) return state.heapReAlloc(heap, flags, block, bytes);
    HeapSample previous;
    const bool held = forget(block, &previous);
    void* moved = state.heapReAlloc(heap, flags, block, bytes);
    if (moved == nullptr) {
        if (held) restore(block, previous);
        return moved;
    }
    if (chosen(bytes)) record(moved, bytes, reinterpret_cast<std::uint64_t>(__builtin_return_address(0)));
    return moved;
}

BOOL WINAPI sampledHeapFree(HANDLE heap, DWORD flags, LPVOID block) {
    if (heap == state.processHeap && block != nullptr) forget(block, nullptr);
    return state.heapFree(heap, flags, block);
}

std::uint64_t replacementFor(const char* name) {
    if (std::strcmp(name, "HeapAlloc") == 0) return reinterpret_cast<std::uint64_t>(&sampledHeapAlloc);
    if (std::strcmp(name, "HeapReAlloc") == 0) return reinterpret_cast<std::uint64_t>(&sampledHeapReAlloc);
    if (std::strcmp(name, "HeapFree") == 0) return reinterpret_cast<std::uint64_t>(&sampledHeapFree);
    return 0;
}

std::uint64_t patchModule(HMODULE module) {
    const auto* base = reinterpret_cast<const std::uint8_t*>(module);
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) return 0;
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE || nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) return 0;
    const auto& directory = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    if (directory.VirtualAddress == 0) return 0;
    std::uint64_t patched = 0;
    for (const auto* descriptor = reinterpret_cast<const IMAGE_IMPORT_DESCRIPTOR*>(base + directory.VirtualAddress); descriptor->Name != 0; ++descriptor) {
        if (descriptor->OriginalFirstThunk == 0) continue;
        const auto* names = reinterpret_cast<const IMAGE_THUNK_DATA*>(base + descriptor->OriginalFirstThunk);
        auto* slots = reinterpret_cast<IMAGE_THUNK_DATA*>(const_cast<std::uint8_t*>(base) + descriptor->FirstThunk);
        for (; names->u1.AddressOfData != 0; ++names, ++slots) {
            if (IMAGE_SNAP_BY_ORDINAL(names->u1.Ordinal)) continue;
            const auto* byName = reinterpret_cast<const IMAGE_IMPORT_BY_NAME*>(base + names->u1.AddressOfData);
            const auto replacement = replacementFor(reinterpret_cast<const char*>(byName->Name));
            if (replacement == 0 || slots->u1.Function == replacement) continue;
            DWORD protection = 0;
            if (!VirtualProtect(&slots->u1.Function, sizeof(slots->u1.Function), PAGE_READWRITE, &protection)) continue;
            InterlockedExchange64(reinterpret_cast<LONG64 volatile*>(&slots->u1.Function), static_cast<LONG64>(replacement));
            VirtualProtect(&slots->u1.Function, sizeof(slots->u1.Function), protection, &protection);
            ++patched;
        }
    }
    return patched;
}

std::vector<HMODULE> enumerateModules() {
    std::vector<HMODULE> modules(512);
    DWORD needed = 0;
    for (;;) {
        const auto bytes = static_cast<DWORD>(modules.size() * sizeof(HMODULE));
        if (!K32EnumProcessModules(GetCurrentProcess(), modules.data(), bytes, &needed)) return {};
        if (needed <= bytes) break;
        modules.resize(needed / sizeof(HMODULE));
    }
    modules.resize(needed / sizeof(HMODULE));
    return modules;
}

void patchLoadedModules() {
    std::vector<DwarfModule> indexed;
    for (const auto module : enumerateModules()) {
        HMODULE pinned = nullptr;
        if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, reinterpret_cast<LPCWSTR>(module), &pinned)) continue;
        state.hookedImports.fetch_add(patchModule(pinned), std::memory_order_relaxed);
        const auto image = DwarfImage::At(reinterpret_cast<std::uint64_t>(pinned));
        const auto* known = indexedModule(image);
        if (known != nullptr) indexed.push_back(*known);
        else if (image.frames != nullptr) indexed.push_back({image, std::make_shared<DwarfFrames>(image.base, image.end, image.frames, image.framesEnd)});
        FreeLibrary(pinned);
    }
    std::sort(indexed.begin(), indexed.end(), [](const DwarfModule& left, const DwarfModule& right) { return left.image.base < right.image.base; });
    const auto sameImage = [](const DwarfModule& left, const DwarfModule& right) { return left.image == right.image; };
    if (std::equal(indexed.begin(), indexed.end(), state.dwarfModules->begin(), state.dwarfModules->end(), sameImage)) return;
    AcquireSRWLockExclusive(&state.dwarfLock);
    state.dwarfModules->swap(indexed);
    ReleaseSRWLockExclusive(&state.dwarfLock);
}

struct LoadedModule {
    std::uint64_t base = 0;
    std::uint64_t end = 0;
    std::uint32_t timestamp = 0;
    std::string name;
    bool plumbing = false;
};

std::vector<LoadedModule> loadedModules() {
    std::vector<LoadedModule> modules;
    for (const auto handle : enumerateModules()) {
        HMODULE pinned = nullptr;
        if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, reinterpret_cast<LPCWSTR>(handle), &pinned)) continue;
        char path[MAX_PATH] = {};
        const auto length = GetModuleFileNameA(pinned, path, MAX_PATH);
        const auto base = reinterpret_cast<std::uint64_t>(pinned);
        const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
        const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + dos->e_lfanew);
        const std::string_view file(path, length);
        LoadedModule module;
        module.base = base;
        module.end = base + nt->OptionalHeader.SizeOfImage;
        module.timestamp = nt->FileHeader.TimeDateStamp;
        module.name = std::string(file.substr(file.find_last_of("\\/") + 1));
        std::string lower = module.name;
        std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
        module.plumbing = std::find(PlumbingModules.begin(), PlumbingModules.end(), lower) != PlumbingModules.end();
        modules.push_back(std::move(module));
        FreeLibrary(pinned);
    }
    std::sort(modules.begin(), modules.end(), [](const LoadedModule& left, const LoadedModule& right) { return left.base < right.base; });
    return modules;
}

const LoadedModule* moduleOf(const std::vector<LoadedModule>& modules, std::uint64_t address) {
    const auto found = std::upper_bound(modules.begin(), modules.end(), address, [](std::uint64_t value, const LoadedModule& module) { return value < module.base; });
    if (found == modules.begin() || address >= std::prev(found)->end) return nullptr;
    return &*std::prev(found);
}

std::string frameName(const LoadedModule* module, std::uint64_t address) {
    char text[MAX_PATH + 32];
    if (module == nullptr) std::snprintf(text, sizeof(text), "?+0x%llx", static_cast<unsigned long long>(address));
    else std::snprintf(text, sizeof(text), "%s+0x%llx", module->name.c_str(), static_cast<unsigned long long>(address - module->base));
    return text;
}

double mebibytes(std::uint64_t bytes) {
    return static_cast<double>(bytes) / 1048576.0;
}

DWORD WINAPI reportLoop(LPVOID) {
    for (std::uint64_t round = 1;; ++round) {
        Sleep(PatchMilliseconds);
        patchLoadedModules();
        if (round % PatchesPerReport != 0) continue;
        const auto text = FormatHeapSamples(ReadHeapSamples(), ReportedStacks);
        std::fwrite(text.data(), 1, text.size(), stderr);
        std::fflush(stderr);
    }
}

std::uint64_t environmentStride() {
    const char* text = std::getenv("APS5_HEAP_SAMPLE_KIB");
    if (text == nullptr || *text == '\0') return 0;
    std::uint64_t kib = 0;
    const auto* end = text + std::strlen(text);
    const auto parsed = std::from_chars(text, end, kib);
    if (parsed.ec != std::errc{} || parsed.ptr != end || kib > MaximumStrideKib) {
        std::fprintf(stderr, "[heap-sites] APS5_HEAP_SAMPLE_KIB must be a whole number of KiB up to %llu, not '%s'; the process heap is not sampled\n", static_cast<unsigned long long>(MaximumStrideKib), text);
        return 0;
    }
    return kib << 10;
}

struct EnvironmentStart {
    EnvironmentStart() {
        const auto stride = environmentStride();
        if (stride == 0 || !StartHeapSampler(stride)) return;
        const HANDLE reporter = CreateThread(nullptr, 0, reportLoop, nullptr, 0, nullptr);
        if (reporter == nullptr) {
            std::fprintf(stderr, "[heap-sites] the report thread did not start (error %lu); the process heap is sampled but not reported\n", static_cast<unsigned long>(GetLastError()));
            return;
        }
        CloseHandle(reporter);
        std::fprintf(stderr, "[heap-sites] sampling the process heap: one allocation per %llu KiB allocated, reported every %llu s\n", static_cast<unsigned long long>((std::uint64_t{1} << state.strideShift) >> 10), static_cast<unsigned long long>(PatchesPerReport * PatchMilliseconds / 1000));
    }
};

EnvironmentStart environmentStart;

}

bool StartHeapSampler(std::uint64_t strideBytes) {
    if (strideBytes == 0 || state.started.exchange(true)) return false;
    const HMODULE kernel = GetModuleHandleW(L"kernelbase.dll");
    state.heapAlloc = reinterpret_cast<HeapAllocFunction>(reinterpret_cast<void*>(GetProcAddress(kernel, "HeapAlloc")));
    state.heapReAlloc = reinterpret_cast<HeapReAllocFunction>(reinterpret_cast<void*>(GetProcAddress(kernel, "HeapReAlloc")));
    state.heapFree = reinterpret_cast<HeapFreeFunction>(reinterpret_cast<void*>(GetProcAddress(kernel, "HeapFree")));
    constexpr std::size_t tableBytes = TableSize * sizeof(Entry);
    void* memory = VirtualAlloc(nullptr, tableBytes + FilterSize * sizeof(std::uint16_t), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (state.heapAlloc == nullptr || state.heapReAlloc == nullptr || state.heapFree == nullptr || memory == nullptr) {
        if (memory != nullptr) VirtualFree(memory, 0, MEM_RELEASE);
        return false;
    }
    state.processHeap = GetProcessHeap();
    state.strideShift = static_cast<unsigned>(std::bit_width(strideBytes - 1));
    state.table = static_cast<Entry*>(memory);
    std::uninitialized_value_construct_n(state.table, TableSize);
    state.filter = reinterpret_cast<std::uint16_t*>(static_cast<std::byte*>(memory) + tableBytes);
    std::uninitialized_value_construct_n(state.filter, FilterSize);
    state.dwarfModules = new std::vector<DwarfModule>();
    patchLoadedModules();
    return true;
}

HeapSamples ReadHeapSamples() {
    HeapSamples result;
    if (state.table == nullptr) return result;
    result.strideBytes = std::uint64_t{1} << state.strideShift;
    result.hookedImports = state.hookedImports.load(std::memory_order_relaxed);
    AcquireSRWLockShared(&state.lock);
    const auto used = state.used;
    ReleaseSRWLockShared(&state.lock);
    result.live.reserve(used + used / 8 + 64);
    AcquireSRWLockShared(&state.lock);
    result.dropped = state.dropped;
    for (std::size_t slot = 0; slot < TableSize && result.live.size() < result.live.capacity(); ++slot) {
        if (state.table[slot].address != 0) result.live.push_back(state.table[slot].sample);
    }
    ReleaseSRWLockShared(&state.lock);
    return result;
}

std::string FormatHeapSamples(const HeapSamples& samples, std::size_t topStacks) {
    if (samples.strideBytes == 0) return {};
    const auto modules = loadedModules();
    std::map<std::string, std::pair<std::uint64_t, std::uint64_t>> byModule;
    std::map<std::vector<std::uint64_t>, std::uint64_t> byStack;
    std::uint64_t sampled = 0;
    for (const auto& sample : samples.live) {
        sampled += sample.weight;
        std::size_t owner = 0;
        while (owner < sample.frameCount) {
            const auto* module = moduleOf(modules, sample.frames[owner]);
            if (module == nullptr || !module->plumbing) break;
            ++owner;
        }
        std::string owningModule = "(no stack)";
        if (owner < sample.frameCount) {
            const auto* module = moduleOf(modules, sample.frames[owner]);
            owningModule = module != nullptr ? module->name : "?";
        }
        auto& total = byModule[owningModule];
        total.first += sample.weight;
        ++total.second;
        const auto kept = std::min<std::size_t>(sample.frameCount, owner + CallerFrames);
        if (kept != 0) byStack[std::vector<std::uint64_t>(sample.frames.begin(), sample.frames.begin() + kept)] += sample.weight;
    }
    HEAP_SUMMARY heap{};
    heap.cb = sizeof(heap);
    if (!HeapSummary(GetProcessHeap(), 0, &heap)) heap = HEAP_SUMMARY{};
    PROCESS_MEMORY_COUNTERS_EX counters{};
    K32GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters), sizeof(counters));
    std::string text;
    char line[768];
    std::snprintf(line, sizeof(line), "[heap-sites] private %.0f MiB; process heap allocates %.0f MiB and commits %.0f MiB; %zu samples estimate %.1f MiB live (one per %llu KiB allocated), %.1f MiB of the heap not sampled; %llu imports hooked, %llu samples dropped at the table limit\n",
        mebibytes(counters.PrivateUsage), mebibytes(heap.cbAllocated), mebibytes(heap.cbCommitted), samples.live.size(), mebibytes(sampled), static_cast<unsigned long long>(samples.strideBytes >> 10),
        mebibytes(heap.cbAllocated) - mebibytes(sampled), static_cast<unsigned long long>(samples.hookedImports), static_cast<unsigned long long>(samples.dropped));
    text += line;
    std::vector<std::pair<std::string, std::pair<std::uint64_t, std::uint64_t>>> owners(byModule.begin(), byModule.end());
    std::sort(owners.begin(), owners.end(), [](const auto& left, const auto& right) { return left.second.first > right.second.first; });
    text += "[heap-sites] by module:";
    std::string_view separator = " ";
    for (const auto& [name, total] : owners) {
        std::snprintf(line, sizeof(line), "%s %.1f MiB in %llu samples", name.c_str(), mebibytes(total.first), static_cast<unsigned long long>(total.second));
        text += separator;
        text += line;
        separator = ", ";
    }
    text += '\n';
    std::vector<std::pair<std::vector<std::uint64_t>, std::uint64_t>> stacks(byStack.begin(), byStack.end());
    std::sort(stacks.begin(), stacks.end(), [](const auto& left, const auto& right) { return left.second > right.second; });
    stacks.resize(std::min(stacks.size(), topStacks));
    std::map<std::string, const LoadedModule*> named;
    std::string stackLines;
    std::uint64_t printed = 0;
    for (const auto& [frames, bytes] : stacks) {
        stackLines += "[heap-stack] ";
        for (auto frame = frames.rbegin(); frame != frames.rend(); ++frame) {
            const auto* module = moduleOf(modules, *frame);
            if (module != nullptr) named.emplace(module->name, module);
            if (frame != frames.rbegin()) stackLines += ';';
            stackLines += frameName(module, *frame);
        }
        stackLines += ' ' + std::to_string(bytes >> 10) + '\n';
        printed += bytes;
    }
    for (const auto& [name, module] : named) {
        std::snprintf(line, sizeof(line), "[heap-stack] # module %s 0x%llx 0x%lx\n", name.c_str(), static_cast<unsigned long long>(module->end - module->base), static_cast<unsigned long>(module->timestamp));
        text += line;
    }
    text += stackLines;
    std::snprintf(line, sizeof(line), "[heap-sites] the %zu stacks above hold %.1f MiB of the %.1f MiB sampled, over %zu stacks in all\n", stacks.size(), mebibytes(printed), mebibytes(sampled), byStack.size());
    text += line;
    return text;
}

#else

bool StartHeapSampler(std::uint64_t) {
    return false;
}

HeapSamples ReadHeapSamples() {
    return {};
}

std::string FormatHeapSamples(const HeapSamples&, std::size_t) {
    return {};
}

#endif

}
