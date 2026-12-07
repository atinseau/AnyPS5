#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_HEAPSAMPLER_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_EXECUTION_INCLUDE_HEAPSAMPLER_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace AgcDriver {

inline constexpr std::size_t HeapSampleFrames = 24;

struct HeapSample {
    std::uint64_t bytes = 0;
    std::uint64_t weight = 0;
    std::uint32_t frameCount = 0;
    std::array<std::uint64_t, HeapSampleFrames> frames{};
};

struct HeapSamples {
    std::uint64_t strideBytes = 0;
    std::uint64_t hookedImports = 0;
    std::uint64_t dropped = 0;
    std::vector<HeapSample> live;
};

bool StartHeapSampler(std::uint64_t strideBytes);
HeapSamples ReadHeapSamples();
std::string FormatHeapSamples(const HeapSamples& samples, std::size_t topStacks);

}

#endif
