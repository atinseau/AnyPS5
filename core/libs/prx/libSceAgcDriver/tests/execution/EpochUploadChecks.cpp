#include "prx/libSceAgcDriver/Execution/include/GuestMemory.hpp"
#include "prx/libSceAgcDriver/Execution/include/VulkanDevice.hpp"
#include "prx/libSceAgcDriver/Graphics/include/GuestBufferMemory.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Recorder.hpp"
#include "prx/libSceAgcDriver/Graphics/include/Resources.hpp"
#include "prx/libSceAgcDriver/Graphics/include/RuntimeSwitches.hpp"
#include "prx/libc/include/GuestAllocations.hpp"
#include "prx/libc/include/GuestArena.hpp"
#include "prx/libc/include/GuestWriteWatch.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#endif
#include "VulkanTestDevice.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <span>
#include <string>
#include <thread>

namespace AgcDriver {

struct VulkanDeviceTestAccess {
    static Graphics::Context ContextOf(const VulkanDevice& device) { return device.graphicsContext(); }
};

}

namespace {

namespace GuestMemory = AgcDriver::GuestMemory;
using AgcDriver::Graphics::GuestBufferMemory;
using AgcDriver::Graphics::Require;
using AgcDriver::Graphics::RuntimeSwitch;
namespace RuntimeSwitches = AgcDriver::Graphics::RuntimeSwitches;

constexpr std::size_t BlockBytes = 0x40000;
constexpr std::size_t Words = BlockBytes / 4;

bool enabled = false;

std::uint64_t Address(const std::uint32_t* block) {
    return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(block));
}

std::uint32_t* NewBlock() {
#ifdef _WIN32
    auto* block = static_cast<std::uint32_t*>(GuestArena::GuestArenaAllocate_nid_postfix(BlockBytes, 65536));
    if (block != nullptr) GuestArena::GuestArenaCommit_nid_postfix(block, BlockBytes, PAGE_READWRITE, BlockBytes);
#else
    constexpr std::uintptr_t alignment = 65536;
    void* mapped = mmap(nullptr, BlockBytes + alignment, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    auto* block = mapped == MAP_FAILED ? nullptr : reinterpret_cast<std::uint32_t*>((reinterpret_cast<std::uintptr_t>(mapped) + alignment - 1) & ~(alignment - 1));
    if (block != nullptr) GuestWriteWatch::GuestWriteWatchRegister_nid_postfix(block, BlockBytes);
#endif
    Require(block != nullptr, "epoch upload checks: cannot allocate a guest block");
    std::fill(block, block + Words, 1u);
    GuestAllocations::Mutation().Add(block, BlockBytes, true, true, true);
    Require(GuestMemory::Watched(Address(block), BlockBytes), "epoch upload checks: the guest block is not write-watched");
    return block;
}

enum class Checks { None, Served, Walked, Either };

struct Built {
    std::uint32_t first = 0;
    std::uint32_t last = 0;
    std::uint64_t served = 0;
    std::uint64_t walked = 0;
};

Built Build(const AgcDriver::Graphics::Context& context, const std::uint32_t* block) {
    const auto before = GuestBufferMemory::UploadCheckTotals();
    GuestBufferMemory memory(context);
    memory.AddReadable(Address(block), BlockBytes);
    memory.Upload(false);
    std::uint32_t adjustment = 0;
    const auto descriptor = memory.Descriptor(Address(block), BlockBytes, adjustment);
    AgcDriver::Graphics::Buffer readback(context, BlockBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    AgcDriver::Graphics::CommandBatch batch(context);
    AgcDriver::Graphics::RecordMemoryBarrier(context, batch.Handle(), VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    AgcDriver::Graphics::CopyBuffer(context, batch.Handle(), descriptor.buffer, descriptor.offset, readback.Handle(), 0, BlockBytes);
    batch.SubmitAndWait();
    readback.Invalidate();
    const auto after = GuestBufferMemory::UploadCheckTotals();
    Built built{0, 0, after.served - before.served, after.walked - before.walked};
    std::memcpy(&built.first, readback.Bytes().data(), 4);
    std::memcpy(&built.last, readback.Bytes().data() + BlockBytes - 4, 4);
    return built;
}

void Expect(const Built& built, Checks checks, std::uint32_t first, std::uint32_t last, const std::string& what) {
    std::printf("epoch upload checks: %s: %llu served, %llu walked, words %u and %u\n", what.c_str(), static_cast<unsigned long long>(built.served), static_cast<unsigned long long>(built.walked), built.first, built.last);
    Require(built.first == first && built.last == last, "epoch upload checks: " + what + " read " + std::to_string(built.first) + " and " + std::to_string(built.last) + ", expected " + std::to_string(first) + " and " + std::to_string(last));
    if (!enabled || checks == Checks::None) {
        Require(built.served == 0 && built.walked == 0, "epoch upload checks: " + what + " counted a check");
        return;
    }
    Require(checks != Checks::Served || (built.served != 0 && built.walked == 0), "epoch upload checks: " + what + " walked the range although the walk of its epoch still held");
    Require(checks != Checks::Walked || built.walked != 0, "epoch upload checks: " + what + " reused a walk that no longer held");
}

std::uint32_t* landing = nullptr;

void LandOnAccess(std::uint64_t address, std::size_t bytes) {
    if (landing == nullptr || address > Address(landing) || address + bytes <= Address(landing)) return;
    auto* const target = landing;
    landing = nullptr;
    *target = 7u;
    static_cast<void>(GuestMemory::MarkWritten(Address(target), 4));
}

void NoteWrite(AgcDriver::Graphics::Recorder& recorder, std::uint64_t address, std::size_t bytes) {
    std::lock_guard lock(GuestMemory::GpuMutex());
    recorder.NotePendingWrite(address, bytes);
}

}

int main() {
    try {
#ifdef _WIN32
        _putenv_s("APS5_NO_LEASE_MIRROR", "1");
#else
        setenv("APS5_NO_LEASE_MIRROR", "1", 1);
#endif
        const auto device = OpenVulkanTestDevice();
        if (!device) return VulkanTestSkipped;
        if (!GuestMemory::WriteWatched()) {
            std::puts("skipped, guest memory has no write watch");
            return VulkanTestSkipped;
        }
        const char* text = std::getenv("APS5_EPOCH_UPLOAD_CHECKS");
        enabled = text != nullptr && text[0] != '\0' && text[0] != '0' && std::getenv("APS5_NO_COLLECT_MEMO") == nullptr;
        const char* every = std::getenv("APS5_VERIFY_EPOCH_UPLOAD_CHECKS");
        const bool verify = enabled && every != nullptr && std::strtoull(every, nullptr, 10) == 1;
        const auto totals = [] { return GuestBufferMemory::UploadCheckTotals(); };
        auto context = AgcDriver::VulkanDeviceTestAccess::ContextOf(*device);
        context.hostImportAlignment = 0;
        auto* block = NewBlock();
        auto* other = NewBlock();

        Expect(Build(context, block), Checks::None, 1u, 1u, "the first build of the range");
        Expect(Build(context, block), Checks::None, 1u, 1u, "a build on a thread without a collect epoch");

        GuestMemory::BumpCollectEpoch();
        Expect(Build(context, block), Checks::Walked, 1u, 1u, "the first build of an epoch");
        Expect(Build(context, block), Checks::Served, 1u, 1u, "the second build of an epoch");
        Expect(Build(context, other), Checks::None, 1u, 1u, "the first build of another range");
        Expect(Build(context, block), Checks::Served, 1u, 1u, "a build after another range was built");

        block[0] = 2u;
        if (verify) {
            const auto rejected = totals().rejected;
            Expect(Build(context, block), Checks::Served, 2u, 1u, "a verified build after a CPU store within the epoch");
            Require(totals().rejected == rejected + 1, "epoch upload checks: the verification missed a CPU store within the epoch");
        }
        GuestMemory::BumpCollectEpoch();
        Expect(Build(context, block), Checks::Walked, 2u, 1u, "a build after a CPU store and an ordering point");
        Expect(Build(context, block), Checks::Either, 2u, 1u, "the build that walks the copy of the new epoch");
        Expect(Build(context, block), Checks::Served, 2u, 1u, "a build served by the walk of the new epoch");

        const std::uint32_t stored = 3u;
        GuestMemory::Write(Address(block) + BlockBytes - 4, std::as_bytes(std::span(&stored, 1)));
        Expect(Build(context, block), Checks::Walked, 2u, 3u, "a build after a driver store within the epoch");
        Expect(Build(context, block), Checks::Either, 2u, 3u, "the build that walks the copy made after the driver store");
        Expect(Build(context, block), Checks::Served, 2u, 3u, "a build served after the driver store");

        const std::uint32_t elsewhere = 4u;
        GuestMemory::Write(Address(other), std::as_bytes(std::span(&elsewhere, 1)));
        Expect(Build(context, block), Checks::Served, 2u, 3u, "a build after a driver store to another range");

        auto* const recorder = AgcDriver::Graphics::Recorder::Active();
        Require(recorder != nullptr, "epoch upload checks: no active recorder");
        const auto dropped = totals().dropped;
        NoteWrite(*recorder, Address(block) + 0x10000, 64);
        Require(!enabled || totals().dropped == dropped + 1, "epoch upload checks: a recorded GPU write did not drop the walk under it");
        block[1] = 5u;
        block[0] = 5u;
        device->WaitIdle();
        Expect(Build(context, block), Checks::Either, 5u, 3u, "a build after a recorded GPU write that finished within the epoch");
        Expect(Build(context, block), Checks::Either, 5u, 3u, "the build that walks the copy made after the GPU write");
        Expect(Build(context, block), Checks::Served, 5u, 3u, "a build served after the GPU write");
        NoteWrite(*recorder, Address(other) + 0x10000, 64);
        device->WaitIdle();
        Expect(Build(context, block), Checks::Served, 5u, 3u, "a build after a recorded GPU write to another range");

        GuestArena::GuestArenaSetHostWriteEndHook_nid_no_patch(&GuestBufferMemory::NoteHostWrite);
        std::uint64_t hostDropped = 0;
        const auto readRejected = totals().rejected;
        {
            const GuestArena::HostWrite read(reinterpret_cast<std::byte*>(block) + 0x10000, 0x10000);
            Require(read.Open(), "epoch upload checks: the file read's destination did not open");
            Expect(Build(context, block), Checks::Either, 5u, 3u, "a build while a file is read into the range");
            block[0x10000 / 4] = 11u;
            block[0] = 12u;
            hostDropped = totals().dropped;
        }
        Require(!enabled || totals().dropped == hostDropped + 1 || (verify && totals().rejected == readRejected + 1), "epoch upload checks: a finished file read did not drop the walk under it");
        const auto readRejections = totals().rejected - readRejected;
        Expect(Build(context, block), Checks::Either, 12u, 3u, "a build after a file read into the range within the epoch");
        Expect(Build(context, block), Checks::Either, 12u, 3u, "the build that walks the copy made after the file read");
        Expect(Build(context, block), Checks::Served, 12u, 3u, "a build served after the file read");
        {
            const GuestArena::HostWrite read(other, 64);
            Require(read.Open(), "epoch upload checks: another range did not open for a file read");
        }
        Expect(Build(context, block), Checks::Served, 12u, 3u, "a build after a file read into another range");

        const bool checksSet = RuntimeSwitches::Set(RuntimeSwitch::EpochUploadChecks);
        RuntimeSwitches::Assign(RuntimeSwitch::EpochUploadChecks, false);
        Expect(Build(context, block), Checks::None, 12u, 3u, "a build with APS5_EPOCH_UPLOAD_CHECKS switched off");
        const auto droppedWhileOff = totals().dropped;
        NoteWrite(*recorder, Address(block) + 0x10000, 64);
        Require(!enabled || totals().dropped == droppedWhileOff + 1, "epoch upload checks: a recorded GPU write did not drop the walk under it while APS5_EPOCH_UPLOAD_CHECKS was off");
        block[0] = 13u;
        device->WaitIdle();
        RuntimeSwitches::Assign(RuntimeSwitch::EpochUploadChecks, checksSet);
        Expect(Build(context, block), Checks::Either, 13u, 3u, "a build after APS5_EPOCH_UPLOAD_CHECKS came back on over a GPU write noted while it was off");
        Expect(Build(context, block), Checks::Either, 13u, 3u, "the build that walks the copy made after the switch came back on");
        Expect(Build(context, block), Checks::Served, 13u, 3u, "a build served after the switch came back on");

        const auto epoch = GuestMemory::ThreadCollectEpoch();
        std::thread([&] {
            GuestMemory::BumpCollectEpoch();
            block[0] = 6u;
            Expect(Build(context, block), Checks::Walked, 6u, 3u, "a build of another queue's newer epoch");
            Expect(Build(context, block), Checks::Walked, 6u, 3u, "the build that walks the copy of the newer epoch");
        }).join();
        Require(GuestMemory::ThreadCollectEpoch() == epoch, "epoch upload checks: another thread moved this thread's epoch");
        Expect(Build(context, block), Checks::Served, 6u, 3u, "a build of an older epoch served by the walk of a newer one");

        {
            const auto hook = GuestMemory::CurrentFlushHook();
            landing = block;
            GuestMemory::SetFlushHook(&LandOnAccess);
            const auto landed = Build(context, block);
            GuestMemory::SetFlushHook(hook);
            Require(landing == nullptr, "epoch upload checks: the build did not ask for pending results");
            landing = nullptr;
            Expect(landed, Checks::Walked, 7u, 3u, "a build whose access lands a pending result");
        }
        Expect(Build(context, block), Checks::Either, 7u, 3u, "the build that walks the copy made after the result landed");
        Expect(Build(context, block), Checks::Served, 7u, 3u, "a build served after the result landed");

        static_cast<void>(NewBlock());
        Expect(Build(context, block), Checks::Walked, 7u, 3u, "a build after the guest registered another range");
        Expect(Build(context, block), Checks::Served, 7u, 3u, "a second build after the guest registered another range");

        GuestAllocations::GuestAllocationsInvalidate_nid_postfix(static_cast<std::uintptr_t>(Address(block)), BlockBytes);
        Expect(Build(context, block), Checks::Walked, 7u, 3u, "a build after the mapping of the range changed");
        Expect(Build(context, block), Checks::Served, 7u, 3u, "a second build after the mapping of the range changed");

        GuestMemory::Unwatch(Address(other), BlockBytes);
        Expect(Build(context, block), Checks::Walked, 7u, 3u, "a build after another range left the write watch");
        Expect(Build(context, block), Checks::Served, 7u, 3u, "a second build after another range left the write watch");

        const auto counts = totals();
        Require(enabled || (counts.served == 0 && counts.walked == 0 && counts.dropped == 0 && counts.verified == 0), "epoch upload checks: checks were counted with the walk reuse off");
        Require(!verify || counts.verified == counts.served, "epoch upload checks: APS5_VERIFY_EPOCH_UPLOAD_CHECKS=1 left a served check unverified");
        Require(counts.rejected == (verify ? 1u + readRejections : 0u), "epoch upload checks: " + std::to_string(counts.rejected) + " checks were refused by the verification");
        std::puts("epoch upload checks tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
