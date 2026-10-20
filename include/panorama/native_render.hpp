#pragma once
#include "panorama/native_geometry.hpp"
#include "panorama/series_composition.hpp"

namespace panorama {
struct NativeRepairConfig {
    bool enabled = false;
    std::size_t radius = 16, maximum_radius = 64, maximum_nodes = 200'000, maximum_work_nodes = 8'000'000,
                maximum_rounds = 8;
    std::size_t maximum_seed_pixels = 2'000'000;
    double keep_cost = .5, smoothness = .1;
};
struct NativeRepairStatistics {
    std::string_view status = "not_requested";
    std::size_t initial_conflicts = 0, initial_unknown = 0, rounds = 0, attempted_cuts = 0, feasible_cuts = 0;
    std::size_t infeasible_cuts = 0, budget_refusals = 0, work_nodes = 0, maximum_cut_nodes = 0;
    std::size_t source_changes = 0, changed_pixels = 0, maximum_radius_used = 0;
};
struct NativeRenderConfig {
    std::size_t working_pixel_budget = 1'000'000, maximum_canvas_pixels = 32'000'000,
                maximum_canvas_side = 16'384;
    std::size_t maximum_original_pixels = 256'000'000, tile_width = 256;
    double conflict_threshold = .06;
    NativeRepairConfig repair;
    SeriesColourPolicy colour_policy = SeriesColourPolicy::validated_only;
    PixelSupport pixel_support = PixelSupport::sample_centres;
};
struct NativeSeamWitness {
    std::size_t first = 0, second = 0, first_source = 0, second_source = 0;
    bool observed_gradient = false;
    double excess = -1;
};
struct NativeSeamObservation {
    std::size_t first = 0, second = 0, first_source = 0, second_source = 0;
    // Bit 0: A(p), 1: A(q), 2: B(p), 3: B(q). Missing values are NOT zero-error observations.
    std::uint8_t observed = 0;
    std::array<std::array<float, 3>, 4> colours{};
    double excess = -1;
};
struct NativePrimaryComposition {
    bool completed = false, seam_supported = false;
    std::string_view status = "not_processed";
    NativeSeriesCoordinates coordinates;
    NativeCanvasBounds canvas;
    std::vector<std::array<float, 3>> linear_rgb;
    std::vector<std::uint8_t> source_index;   // Original slots; 255 = outside ALL native observations.
    std::vector<std::uint16_t> coverage_bits; // All original source footprints, not only the selected source.
    std::vector<std::uint8_t>
        seam_problem_pixels; // 1=exceeded edge, 2=unknown edge; ALL endpoints, not capped witnesses.
    std::vector<std::uint64_t> original_fingerprints, working_fingerprints;
    std::vector<SeriesColourMap> colour_maps;
    std::vector<std::size_t> selected_source_pixels;
    std::size_t original_pixels = 0, covered_pixels = 0, overlap_pixels = 0, working_primary_pixels = 0;
    std::size_t fallback_pixels = 0, untransferred_working_blend_pixels = 0;
    std::size_t selected_native_clipped_taps = 0, display_clipped_pixels = 0, row_cache_bytes = 0;
    std::size_t seam_edges = 0, conflicting_seam_edges = 0, unknown_seam_edges = 0;
    double maximum_seam_excess = 0;
    double conflict_threshold = .06;
    std::size_t emitted_seam_observations = 0;
    NativeRepairStatistics repair;
    std::vector<NativeSeamWitness> seam_witnesses; // First 512 failures; every edge is still counted/audited.
    bool original_colours_for_review = false;
    PixelSupport pixel_support = PixelSupport::sample_centres;
    std::vector<std::uint8_t> review_risk; // Same pair bits, plus 32 = native detail ranking unverified.
};
// First native-resolution stage: one original-RGB sample per contributing
// source, lifted primary ownership, complete native union and streamed native
// seam audit. Working RGB is NEVER enlarged into the output. The original ->
// working preparation is recomputed and checked against the colour-fit inputs.
// This does NOT transfer working blending or validate native geometry, colour
// or quality. Even a passed seam audit remains a PRIMARY-ONLY DIAGNOSTIC, not
// permission to publish a final panorama or camera/360/reliability certificate.
NativePrimaryComposition render_native_primary(
    std::span<const RgbImage> originals, std::span<const RgbImage> working_images,
    const SeriesPipelineResult &working_geometry, const SeriesPhotometry &working_photometry,
    const SeriesComposition &working_composition, const NativeRenderConfig &config = {},
    const std::function<void(std::size_t completed_rows, std::size_t total_rows)> &progress = {},
    const std::function<void(const NativeSeamObservation &)> &seam_observer = {});
} // namespace panorama
