#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_DISPATCH_GPUMODEELIGIBILITY_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_DRIVER_DISPATCH_GPUMODEELIGIBILITY_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>

namespace ShaderRecompiler {
struct IrResourcePlan;
}

namespace AgcDriver::DriverDetail {

enum GpuModeBit : std::uint32_t {
    GpuModeStorageImage = 1u << 0u,
    GpuModeImageAtomic = 1u << 1u,
    GpuModeMultisample = 1u << 2u,
    GpuModeNestedTable = 1u << 3u,
    GpuModeImageShape = 1u << 4u,
    GpuModeBufferOverImage = 1u << 5u,
    GpuModeStage = 1u << 6u,
    GpuModeIncompletePlan = 1u << 7u,
    GpuModeUniformFill = 1u << 8u,
    GpuModeGcn = 1u << 9u,
    GpuModeDirectImage = 1u << 10u,
    GpuModeVertexFetch = 1u << 11u,
    GpuModeNotCaptured = 1u << 12u,
};

inline constexpr std::size_t GpuModeBitCount = 13;

inline constexpr std::uint32_t GpuModeRefusals = GpuModeStorageImage | GpuModeImageAtomic | GpuModeMultisample | GpuModeNestedTable | GpuModeImageShape | GpuModeBufferOverImage | GpuModeStage | GpuModeIncompletePlan | GpuModeUniformFill | GpuModeGcn;

inline constexpr const char* GpuModeBitNames[GpuModeBitCount] = {"storage image", "image atomic", "multisample", "nested table", "image shape", "buffer over image", "stage", "incomplete plan", "uniform fill", "GCN", "direct T#", "vertex fetch", "not captured"};

enum GpuModePacket : std::size_t { GpuModeDispatchDirect, GpuModeDispatchIndirect, GpuModeDraw, GpuModePacketCount };

inline constexpr const char* GpuModePacketNames[GpuModePacketCount] = {"dispatch direct", "dispatch indirect", "draw"};

[[nodiscard]] std::uint32_t GpuModeClass(const ShaderRecompiler::IrResourcePlan& plan);
[[nodiscard]] bool GpuModeConditionalReads(const ShaderRecompiler::IrResourcePlan& plan);
[[nodiscard]] std::string GpuModeLabel(std::uint32_t mask);

struct GpuModeEvidence {
    std::uint32_t mask = 0;
    bool captured = false;
    bool conditional = false;

    void Note(const ShaderRecompiler::IrResourcePlan* plan);
    [[nodiscard]] std::uint32_t Class() const { return captured ? mask : GpuModeNotCaptured; }
};

struct GpuModeRow {
    std::uint64_t packets = 0;
    double captureMs = 0;
    double driverMs = 0;

    void Add(const GpuModeRow& other) {
        packets += other.packets;
        captureMs += other.captureMs;
        driverMs += other.driverMs;
    }
};

class GpuModeTally {
public:
    void Add(GpuModePacket packet, const GpuModeEvidence& evidence, double captureMs, double driverMs);
    [[nodiscard]] std::string Report() const;

private:
    std::array<std::map<std::uint32_t, GpuModeRow>, GpuModePacketCount> classes;
    std::array<GpuModeRow, GpuModePacketCount> conditional;
};

}

#endif
