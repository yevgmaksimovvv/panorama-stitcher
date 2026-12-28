#pragma once
#include "panorama/series_graph.hpp"
#include "projected_corners.hpp"

namespace panorama::detail {
// Both refinement methods update poses in the same normalized frame.
// Multiplication deliberately leaves the scale unchanged until the caller normalizes it.
inline Homography raw_product(const Homography &a, const Homography &b) {
    Homography c{};
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            for (std::size_t k = 0; k < 3; ++k)
                c[3 * i + j] += a[3 * i + k] * b[3 * k + j];
    return c;
}

inline Homography refinement_coordinates(SeriesFrame f) {
    return {2. / (f.width - 1), 0, -1, 0, 2. / (f.height - 1), -1, 0, 0, 1};
}

inline std::array<Homography, 8> refinement_generators() {
    std::array<Homography, 8> e{};
    for (std::size_t k = 0; k < 8; ++k)
        e[k][k] = 1;
    e[0][8] = -1;
    e[4][8] = -1;
    return e;
}

inline bool valid_refinement_footprints(std::span<const Homography> normalized, std::span<const SeriesFrame> frames,
                                        const Homography &from_reference, std::span<const Homography> to_normalized) {
    for (std::size_t i = 0; i < frames.size(); ++i) {
        const auto h = raw_product(from_reference, raw_product(normalized[i], to_normalized[i]));
        if (!invert_homography(h) || !bounded_projected_corners(h, frames[i].width, frames[i].height))
            return false;
    }
    return true;
}
} // namespace panorama::detail
