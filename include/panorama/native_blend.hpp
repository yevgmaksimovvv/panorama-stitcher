#pragma once
#include "panorama/native_render.hpp"
#include <filesystem>

namespace panorama {
struct NativeBlendConfig {
    double maximum_native_gradient = .003;
    double maximum_colour_difference = .06;
    std::size_t maximum_blended_pixels = 4'000'000;
};
struct NativeBlendPixel {
    std::size_t pixel = 0;
    std::array<float, 15> weights{}; // Original slots; colour always sampled from ORIGINAL RGB.
};
struct NativeBlendResult {
    bool completed = false, edges_supported = false;
    std::string_view status = "not_processed";
    std::vector<std::array<float, 3>> linear_rgb;
    std::vector<NativeBlendPixel> blends;
    std::size_t attempted_pixels = 0, footprint_refusals = 0, clipped_refusals = 0;
    std::size_t detail_refusals = 0, colour_refusals = 0, primary_refusals = 0, unchanged_pixels = 0;
    std::size_t proposed_pixels = 0, restored_pixels = 0, blocked_edges = 0;
    std::size_t audited_edges = 0, fixed_primary_edges = 0, conflicting_edges = 0, unknown_edges = 0;
    double maximum_excess = 0, fixed_primary_squared_excess_before = 0,
           fixed_primary_squared_excess_after = 0;
};
// Conservative first transfer: interpolate working LOW-TEXTURE convex weights,
// never working RGB. Reject absent/clipped/disagreeing/native-detail
// contributors. Immutable safe primary, coverage, poses and colour maps remain
// available. Audit ALL edges touching a blend, including equal-primary edges;
// cascade restoration uses the exact unchanged native threshold, without
// numerical slack. This operator is NOT a native quality/camera/final-panorama
// certificate.
NativeBlendResult blend_native_originals(std::span<const RgbImage> originals,
                                         const NativePrimaryComposition &primary,
                                         const SeriesComposition &working,
                                         const NativeBlendConfig &config = {});
void write_native_blend(const std::filesystem::path &root, const NativePrimaryComposition &primary,
                        const SeriesComposition &working, const NativeBlendResult &result,
                        const NativeBlendConfig &config = {});
} // namespace panorama
