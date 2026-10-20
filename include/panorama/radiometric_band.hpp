#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace panorama {
using BandColour = std::array<float, 3>;
struct ObservedLowBand {
    std::vector<BandColour> rgb;
    std::vector<std::uint8_t> valid;
};
// Full, fixed-size BOX footprint in the common chart. No reflection, hole
// filling, partial-window renormalization, gamma encoding or gamut clipping.
// Only the original registered FLOAT samples enter the sum.
ObservedLowBand observed_box_band(std::size_t width, std::size_t height, std::span<const BandColour> rgb,
                                  std::span<const std::uint8_t> observed, std::size_t radius);
// The selected original source keeps its high band. Convex weights apply to
// LOW bands, not to the original same-location RGB values. This operation must
// be recorded separately from ordinary convex feathering in provenance.
BandColour mix_low_bands(const BandColour &primary, const BandColour &primary_low, std::span<const BandColour> low,
                         std::span<const float> weights);
} // namespace panorama
