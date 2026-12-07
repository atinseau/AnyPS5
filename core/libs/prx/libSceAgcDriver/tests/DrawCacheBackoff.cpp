#include "prx/libSceAgcDriver/Execution/include/Driver/Driver.hpp"
#include "prx/libSceAgcDriver/Graphics/include/RuntimeSwitches.hpp"
#include "prx/libc/include/Shutdown.hpp"
#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>

namespace AgcDriver::DriverDetail {

struct DriverTestAccess {
    static bool EntriesThisDraw() { return Driver::Get().drawEntriesThisDraw(); }
    static void DataHitFound() { Driver::noteDrawDataHit(); }
    static void DataHitFinished(std::uint64_t stagesReused) { Driver::noteDrawDataStagesReused(stagesReused); }
};

}

namespace {

using AgcDriver::DriverDetail::DriverTestAccess;
using AgcDriver::Graphics::RuntimeSwitch;
namespace RuntimeSwitches = AgcDriver::Graphics::RuntimeSwitches;

constexpr std::uint64_t PhaseDraws = 32768;
constexpr std::uint64_t MeasuredDraws = 8192;

void Require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

std::uint64_t DrawsGivenEntries(bool needsReuse, std::uint64_t stagesReused) {
    RuntimeSwitches::Assign(RuntimeSwitch::DrawBackoffNeedsReuse, needsReuse);
    std::uint64_t given = 0;
    for (std::uint64_t draw = 0; draw < PhaseDraws; ++draw) {
        if (!DriverTestAccess::EntriesThisDraw()) continue;
        DriverTestAccess::DataHitFound();
        DriverTestAccess::DataHitFinished(stagesReused);
        if (draw >= PhaseDraws - MeasuredDraws) ++given;
    }
    std::printf("APS5_DRAW_BACKOFF_NEEDS_REUSE %s, data-only hits reusing %llu stages: %llu of the last %llu draws used the draw cache\n", needsReuse ? "set" : "unset", static_cast<unsigned long long>(stagesReused), static_cast<unsigned long long>(given), static_cast<unsigned long long>(MeasuredDraws));
    return given;
}

bool BackedOff(std::uint64_t given) {
    return given != 0 && given * 8 <= MeasuredDraws;
}

void Run() {
    Require(RuntimeSwitches::Find("APS5_DRAW_BACKOFF_NEEDS_REUSE") == RuntimeSwitch::DrawBackoffNeedsReuse, "APS5_DRAW_BACKOFF_NEEDS_REUSE is not a runtime switch");
    Require(DrawsGivenEntries(false, 0) == MeasuredDraws, "without the switch, data-only hits that reuse no stage let the draw cache back off");
    Require(BackedOff(DrawsGivenEntries(true, 0)), "with the switch, data-only hits that reuse no stage kept every draw on the draw cache");
    Require(DrawsGivenEntries(true, 1) == MeasuredDraws, "with the switch, data-only hits that reuse a stage did not bring every draw back to the draw cache");
    Require(BackedOff(DrawsGivenEntries(true, 0)), "with the switch, the draw cache did not back off again once its data-only hits stopped reusing stages");
    Require(DrawsGivenEntries(false, 0) == MeasuredDraws, "turning the switch off did not bring every draw back to the draw cache");
}

}

int main() {
    try {
        Run();
        LibcRunShutdown_nid_postfix();
        std::puts("draw cache back-off tests passed");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAILED: %s\n", error.what());
        try { LibcRunShutdown_nid_postfix(); } catch (...) {}
        return 1;
    }
}
