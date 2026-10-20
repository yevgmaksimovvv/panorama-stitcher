#pragma once
#include "panorama/regional_validation.hpp"
namespace panorama {
struct RegionalCanvasConfig {
    std::size_t maximum_pixels = 8000000, tile_size = 32, maximum_side = 65536;
};
struct RegionalFootprint {
    std::size_t component = 0;
    std::vector<Point2d> source, world;
};
struct RegionalCanvasLayer {
    RgbImage rgb{0, 0, {}};
    std::vector<std::uint8_t> valid; // Observation availability, not confidence.
};
struct RegionalCanvas {
    bool available = false, source_domain_complete = false;
    std::string_view status = "not_processed";
    long long origin_x = 0, origin_y = 0;
    std::size_t width = 0, height = 0;
    // Layers 0/1 are alternative geometric components of the SAME source
    // photograph. Layer 2 is the target. They are not three independent photos.
    std::array<RegionalCanvasLayer, 3> layers;
    RgbImage checkerboard{0, 0, {}};
    std::vector<std::uint8_t> coverage_bits, source_multiplicity, source_index;
    std::vector<std::uint8_t> source_domain_state, source_domain_bits;
    std::vector<RegionalFootprint> footprints;
    double source_area = 0, assigned_source_area = 0, unassigned_source_area = 0, ambiguous_source_area = 0,
           area_roundoff_tolerance = 0;
    std::size_t unassigned_source_pixels = 0, ambiguous_source_pixels = 0;
    std::size_t covered_pixels = 0, overlap_pixels = 0, source_only = 0, target_only = 0, ambiguous_inverse_pixels = 0;
    std::array<std::size_t, 3> layer_pixels{}, selected_layer_pixels{};
    std::vector<std::string_view> reasons;
};
// Full geometric union, not a final panorama. Every defined observation has
// its own layer and mask, including both inverse branches in collisions.
// Rejects an incomplete/ambiguous SOURCE domain, pole or canvas budget excess;
// it never fills an undefined source region with a guessed primary H.
RegionalCanvas build_regional_canvas(const RgbImage &source, const RgbImage &target, const RegionalMotionMap &motion,
                                     const RegionalCanvasConfig &config = {});
// Available original-source coordinates for a factory-built field. Both
// branches remain separate; world can lie outside the target frame.
std::array<std::optional<Point2d>, 2> regional_source_observations(const RegionalMotionMap &motion, Point2d world);
} // namespace panorama
