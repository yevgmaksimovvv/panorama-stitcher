#pragma once

#include <bitset>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace panorama {

// The owner raster uses one byte. On the internal zero-based map, 255 is
// reserved for an unobserved pixel. On the stored one-based map, 0 is absent.
// Capture discovery and rotation calibration use unrestricted source indices.
inline constexpr std::size_t maximum_spherical_sources=
    std::numeric_limits<std::uint8_t>::max();
using SphericalSourceMask = std::bitset<maximum_spherical_sources>;
inline constexpr std::size_t preferred_spherical_sources=32;
inline constexpr std::size_t default_fisheye_source_limit=15;

} // namespace panorama
