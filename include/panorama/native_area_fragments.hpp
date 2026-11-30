#pragma once
#include "panorama/native_area_raster.hpp"

namespace panorama {
class NativeProjectiveSource;
struct NativeAreaFragment {
    std::size_t pixel = 0, source = 0, native_pixel = 0, vertices = 0;
    std::array<Point2d, 12> polygon{};      // Relative to this output pixel's centre.
    std::array<double, 3> raw_linear_rgb{}; // Constant on this acquired native box.
};
// Geometry-selected output pixels only; no RGB chooses what is captured.
// Native pixels are split at every mesh-cell boundary before clipping.
std::vector<NativeAreaFragment>
collect_native_area_fragments(const RgbImage &image, const ForwardSourceMesh &mesh,
                              const NativeAreaRegion &region, std::span<const std::uint8_t> selected,
                              std::size_t source, const NativeAreaBudget &budget = {},
                              std::size_t maximum_fragments = 1'000'000);
std::vector<NativeAreaFragment>
collect_native_area_fragments(const RgbImage &image, const NativeProjectiveSource &model,
                              const NativeAreaRegion &region, std::span<const std::uint8_t> selected,
                              std::size_t source, const NativeAreaBudget &budget = {},
                              std::size_t maximum_fragments = 1'000'000);
struct NativeFragmentFusionBudget {
    std::size_t maximum_fragments = 256, maximum_segment_pairs = 1'000'000,
                maximum_vertical_segments = 1'000'000;
};
struct NativeFragmentFusion {
    double coverage = 0;
    double overlap_area = 0, overlap_disagreement_integral = 0, maximum_overlap_disagreement = 0;
    std::array<double, 3> preferred_integral{}, uniform_integral{};
    std::array<double, 15> preferred_source_mass{}, uniform_source_mass{};
    std::array<double, 15> available_source_mass{};
    std::array<std::array<double, 3>, 15> preferred_raw_integrals{}, uniform_raw_integrals{};
    std::array<std::array<double, 3>, 15> available_raw_integrals{};
    std::size_t segment_pairs = 0, vertical_segments = 0;
    std::size_t fragment_count = 0;
};
// All fragments belong to ONE output pixel. Source fragments must partition
// each acquired view without positive-area self-overlap. Sweep their complete
// arrangement. Preferred: use the first available source in priority order at
// EVERY world point, filling only where higher-priority data is absent.
// Uniform: average the distinct visible views at that same world point.
// Both integrals have the SAME true union coverage. This avoids extrapolating
// a sharp partial view across the part of a pixel it never observed.
NativeFragmentFusion integrate_native_area_fragments(std::span<const NativeAreaFragment> fragments,
                                                     std::span<const radiometry::ColourMap> maps,
                                                     std::span<const std::size_t> priority,
                                                     const NativeFragmentFusionBudget &budget = {});

struct NativeAreaSubcell {
    std::array<double,3> rgb{};
    double coverage=0;
    std::uint16_t contributors=0;
};
// Repartition the same acquired fragments into a finer grid. Each subcell
// uses the same source priority and mixture as the parent pixel.
std::vector<NativeAreaSubcell> subdivide_native_area_pixel(
    std::span<const NativeAreaFragment> fragments,std::span<const radiometry::ColourMap> maps,
    std::span<const std::size_t> priority,double primary_weight,std::size_t scale);
} // namespace panorama
