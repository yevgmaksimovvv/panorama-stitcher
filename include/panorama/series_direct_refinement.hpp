#pragma once
#include "panorama/series_refinement.hpp"
namespace panorama {
enum class DirectSampling { point, matched_footprint, gradient_field };
struct SeriesDirectConfig {
    // At least this many patches in BOTH directions on a connected supporting
    // graph. Other edges retain all available patches, without equalizing a
    // sparse edge's weight to that of a fully supported pair.
    std::size_t columns = 17, rows = 13, maximum_samples = 50000, minimum_per_direction = 8;
    // Native callers opt into larger bounded storage; working defaults stay.
    std::size_t maximum_image_pixels = 8'000'000, maximum_total_pixels = 32'000'000;
    std::size_t maximum_iterations = 20, maximum_damping_trials = 8;
    double huber_distance = .3, initial_damping = .001, maximum_increment = .02;
    double sampling_margin = 6, minimum_tensor_ratio = .02;
    // Quality selects the frozen samples once; this lower floor only prevents
    // unstable division inside their continuous fitting objective.
    double normalization_stddev_floor = 1e-6;
    DirectSampling sampling = DirectSampling::point;
    GuidedConfig patches;
};
struct SeriesDirectSample {
    std::size_t edge = 0, source = 0, target = 0;
    Point2d centre;
    bool selected = false;
    double distance_before = -1, distance_after = -1;
    double source_stddev = -1, target_stddev_before = -1, target_stddev_after = -1;
    std::string_view decision = "not_processed";
};
struct SeriesDirectRefinement {
    // Cost uses robust normalized PATCH residuals, not point reprojection px.
    // Lower fitting cost does not authorize series/panorama acceptance.
    SeriesRefinement fit;
    std::vector<SeriesDirectSample> samples;
    std::vector<std::size_t> selected_per_direction;
    std::vector<double> initial_gradient, initial_normal;
    std::size_t rejected_low_contrast_steps = 0, rejected_patch_bounds_steps = 0,
                rejected_footprint_steps = 0;
};
void validate_series_direct_config(const SeriesDirectConfig &config);
SeriesDirectRefinement refine_series_direct(std::span<const RgbImage> images,
                                            std::span<const SeriesEdge> edges,
                                            std::span<const std::uint8_t> eligible,
                                            std::span<const Homography> initial, std::size_t reference = 0,
                                            const SeriesDirectConfig &config = {});
// Unsmoothed LINEAR luminance, avoiding RGB8 quantization in fitting pyramids.
// Same objective, selection, budgets and proposal-only contract as RGB input.
SeriesDirectRefinement refine_series_direct_luminance(std::span<const FloatImage> images,
                                            std::span<const SeriesEdge> edges,
                                            std::span<const std::uint8_t> eligible,
                                            std::span<const Homography> initial, std::size_t reference = 0,
                                            const SeriesDirectConfig &config = {});
struct SeriesDirectPyramidLevel {
    double scale = 1;
    SeriesDirectRefinement refinement;
    std::vector<Homography> native_proposed;
};
struct SeriesDirectPyramid {
    bool improved_fit = false;
    std::vector<Homography> initial, proposed;
    std::vector<SeriesDirectPyramidLevel> levels;
};
// Fixed 4,2,1 fitting schedule. Each pixel centre is lifted by
// native=(level+.5)*scale-.5, including nondivisible image dimensions.
// Every scale has its OWN frozen fitting support/objective; costs across
// scales are not comparable. No validation or published H selects a scale.
// Reference gauge is identity. The final ORIGINAL-pixel audit remains required.
SeriesDirectPyramid refine_series_direct_pyramid(std::span<const RgbImage> images,
                                            std::span<const SeriesEdge> edges,
                                            std::span<const std::uint8_t> eligible,
                                            std::span<const Homography> initial, std::size_t reference = 0,
                                            const SeriesDirectConfig &config = {});
} // namespace panorama
