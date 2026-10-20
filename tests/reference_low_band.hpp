#pragma once
#include <array>
#include <cstddef>
#include <functional>
#include <map>
#include <optional>
#include <span>

namespace verification {
using BandReferenceColour = std::array<long double, 3>;
using BandReferencePixel = std::function<std::optional<BandReferenceColour>(std::size_t, std::size_t)>;
// Independent streaming direct row/column sums in long double. Does not call
// the production integral/filter/warp/band reconstruction implementation.
std::map<std::size_t, BandReferenceColour> reference_low_band(std::size_t width, std::size_t height, std::size_t radius,
                                                              std::span<const std::size_t> requested,
                                                              const BandReferencePixel &sample);
} // namespace verification
