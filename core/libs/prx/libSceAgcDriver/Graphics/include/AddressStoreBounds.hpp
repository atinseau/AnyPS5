#ifndef CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_ADDRESSSTOREBOUNDS_HPP
#define CORE_LIBS_PRX_LIBSCEAGCDRIVER_GRAPHICS_INCLUDE_ADDRESSSTOREBOUNDS_HPP

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace AgcDriver::Graphics {

enum class AddressStoreRefusal : std::uint32_t { None, Sites, Decode, IndirectBranch, Instruction, Bound, Count };

[[nodiscard]] std::optional<std::vector<std::uint32_t>> SpirvAddressStoreSites(std::span<const std::uint32_t> words);
[[nodiscard]] AddressStoreRefusal ProveAddressStoresAbove(std::span<const std::uint32_t> code, std::span<const std::uint32_t> sites, std::uint64_t limit);
[[nodiscard]] const char* AddressStoreRefusalName(AddressStoreRefusal refusal);

}

#endif
