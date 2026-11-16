#pragma once
#include "panorama/coverage_gap.hpp"
#include "panorama/quality.hpp"
#include "panorama/rotation_focal.hpp"
#include "panorama/series_photometry.hpp"
#include "panorama/series_surface.hpp"
#include "panorama/subpixel_bridge.hpp"

namespace panorama {
enum class SeriesProjectionMode { automatic, planar, cylindrical };
enum class SeriesSourceQualityMode { normalized_focus, pairwise_detail };
struct SeriesCompositionConfig {
    SeriesProjectionMode projection = SeriesProjectionMode::automatic;
    double projection_focal =
        0; // Explicit chart parameter if positive; zero requests image-based estimation.
    std::size_t maximum_canvas_pixels = 8000000, maximum_cached_pixels = 32000000;
    std::size_t coarse_step = 4, maximum_refine_nodes = 200000, refine_radius = 8;
    std::size_t maximum_rounds = 4, feather_radius = 2;
    std::size_t radiometric_feather_radius = 32;
    double radiometric_texture_limit = .003, radiometric_agreement = .06;
    std::size_t refine_tile_size = 256, maximum_refine_sweeps = 8, maximum_refine_work_nodes = 8000000;
    double quality_strength = 1, border_strength = .02, clipped_cost = 4;
    double information_strength = 1; // Matched-overlap quantization proxy, NOT measured sensor noise.
    double smoothness = .1, disagreement_strength = 1, edge_strength = 4;
    double conflict_threshold = .06; // Directed cross-source jump ABOVE the observed native edge contrast.
    double feather_agreement = .02;  // Raw same-location RGB agreement; no edge-contrast subtraction.
    bool quality_aware = true;
    SeriesSourceQualityMode source_quality_mode = SeriesSourceQualityMode::pairwise_detail;
    bool normalize_window_costs = true;     // Explicit ablation of overlapping-window cost density.
    bool float_colour_blending = true;      // Unclipped canonical coordinates, not clamped PNG values.
    bool penalize_display_clipping = false; // Legacy ablation; float output does not lose these samples.
    bool radiometric_band_blending = false; // Experimental: preserve primary detail, blend only low bands.
    SourceQualityConfig quality;
    SeriesColourPolicy colour_policy = SeriesColourPolicy::validated_only;
    bool subpixel_bridge_evidence = false;
    PixelSupport pixel_support = PixelSupport::sample_centres;
    bool convex_handoff_repair = false;        // Immutable registered RGB; no post-feathering.
    std::size_t maximum_convex_handoffs = 128; // Work budget, NOT a quality threshold.
    bool prove_coverage_gaps = false;          // Geometry-only no-data edges, not relaxed joined seams.
    // REVIEW ONLY: optimize the remaining atlas when both uniquely forced
    // endpoints depend on native half-pixel border reconstruction. Their
    // measured conflicts stay in the final audit and forbid panorama export.
    bool review_forced_native_border_conflicts = false;
    // Quality-fusion work budget; zero inherits maximum_rounds. Retaining a
    // feasible improving iterate does not claim expansion stationarity.
    std::size_t maximum_quality_rounds = 0;
};
struct SeriesBlendPixel {
    std::size_t pixel = 0;
    std::array<float, 15> weights{}; // ORIGINAL input slots, sparse pixels only.
    bool low_frequency = false;
    bool radiometric_band = false;
};
struct SeriesAtlasWitness {
    std::size_t x = 0, y = 0;
    std::size_t first_source = 0, second_source = 0;
    double colour_difference = 0;
};
struct SeriesAtlasCoreEdge {
    std::array<std::size_t, 4> first_cell{}, second_cell{}; // x, y, width, height in output pixels.
    std::uint16_t first_sources = 0, second_sources = 0;    // Original input slots.
    std::array<std::uint16_t, 15> allowed_target{}; // Original source slot -> allowed original target bits.
};
struct SeriesAtlasRefinementStep {
    std::size_t attempt = 0, nodes = 0, core_nodes = 0, core_edges = 0, maximum_core_cell_side = 0;
    std::string_view status = "not_processed";
};
struct SeriesJointHandoffTrial {
    std::size_t pixels = 0, existing_pixels = 0, outer_rounds = 0, links = 0, iterations = 0;
    std::size_t changed_pixels = 0;
    double maximum_excess = 0;
    std::string_view status = "not_processed", outer_status = "not_requested";
};
struct SeriesSubpixelSeam {
    std::size_t first = 0, second = 0, first_source = 0, second_source = 0;
    SubpixelBridge observation;
};
struct SeriesRawSeamSample {
    std::size_t first = 0, second = 0, source = 0;
    bool first_observed = false, second_observed = false;
    std::array<float, 3> first_rgb{}, second_rgb{};
};
struct SeriesCoverageGap {
    std::size_t first = 0, second = 0;
    CoverageGapProof proof;
};
struct SeriesNativeBorderConflict {
    std::size_t first=0,second=0,first_source=0,second_source=0;
    Point2d first_original{},second_original{};
    bool measured=false;
    double excess=0,cross_jump=0;
};
struct SeriesComposition {
    bool completed = false, seam_supported = false, graph_converged = false;
    std::string_view status = "not_processed";
    SeriesSurface surface;
    RotationFocalFit projection_focal_fit;
    bool projection_focal_estimated = false;
    SourceQualityWindow quality_window;
    std::size_t source_quality_pairs = 0, source_quality_pair_pixels = 0, source_quality_compared_points = 0;
    std::size_t source_quality_complete_pixels = 0, source_quality_abstained_overlap_pixels = 0;
    bool quality_repair_adopted = false;
    std::string_view quality_repair_status = "not_requested";
    std::size_t quality_repair_eligible_pixels = 0, quality_repair_changed_pixels = 0;
    std::size_t quality_repair_support_reverted_pixels = 0;
    double quality_repair_initial_energy = -1, quality_repair_final_energy = -1;
    long long origin_x = 0, origin_y = 0;
    RgbImage panorama{0, 0, {}}, checkerboard{0, 0, {}}, coverage{0, 0, {}}, source_map{0, 0, {}},
        seam_overlay{0, 0, {}};
    std::vector<std::uint8_t> source_index; // 255 outside observations; primary source otherwise.
    std::vector<SeriesBlendPixel> blends;
    std::vector<std::array<float, 3>> linear_rgb; // Exact computed colours before display clipping/encoding.
    std::vector<std::size_t> selected_source_pixels;
    std::size_t covered_pixels = 0, overlap_pixels = 0, cached_pixels = 0;
    std::size_t coarse_step_used = 0, coarse_nodes = 0, refine_nodes = 0;
    std::size_t refine_band_nodes = 0, refine_work_nodes = 0, refine_cuts = 0, refine_sweeps = 0;
    bool tiled_refinement = false;
    std::vector<std::size_t>
        atlas_source_order; // Original input slots; every frame remains in measurement/coverage.
    std::size_t atlas_seed_attempts = 0;
    std::size_t atlas_resolution_refinements = 0, atlas_blocked_nodes = 0;
    std::vector<SeriesAtlasWitness> atlas_witnesses;
    std::size_t low_frequency_blended_pixels = 0, refused_blend_edges = 0;
    std::size_t locally_reverted_blend_pixels = 0;
    std::size_t radiometric_band_pixels = 0;
    double maximum_rendered_excess = 0;
    std::size_t seam_edges = 0, conflicting_seam_edges = 0, unknown_seam_edges = 0;
    std::size_t seam_radiance_disagreements = 0;
    double maximum_seam_excess = 0, maximum_seam_radiance_difference = 0;
    std::size_t selected_quality_unknown = 0, selected_introduced_clipping = 0;
    std::size_t selected_native_low_information = 0;
    double initial_energy = -1, coarse_energy = -1, final_energy = -1;
    bool original_colours_for_review = false;
    std::size_t constraint_atlas_attempts = 0, constraint_atlas_revisions = 0, constraint_atlas_decisions = 0;
    std::string_view constraint_atlas_status = "not_requested";
    std::size_t constraint_atlas_core_nodes = 0, constraint_atlas_core_edges = 0;
    std::vector<SeriesAtlasCoreEdge> atlas_constraint_core;
    std::vector<SeriesAtlasRefinementStep> atlas_refinement_log;
    std::vector<SeriesJointHandoffTrial> joint_handoff_trials;
    std::vector<std::optional<LocalDeformation>> source_deformations;
    std::vector<ForwardSourceMesh> source_meshes;
    bool native_geometry_checked=false,native_geometry_supported=false,native_geometry_review=false;
    std::vector<SeriesSubpixelSeam> subpixel_seams;
    std::vector<SeriesBlendPixel> convex_handoffs; // Separate from transferable feather blends.
    std::vector<SeriesRawSeamSample> raw_seam_samples;
    std::vector<SeriesCoverageGap> coverage_gaps;
    std::vector<SeriesNativeBorderConflict> forced_native_border_conflicts;
    bool review_atlas_optimized=false; // Never substitutes for seam_supported.
    std::vector<std::uint8_t> review_risk; // 64 = adjacent proved estimated no-data interval.
    PixelSupport pixel_support = PixelSupport::sample_centres;
    bool quality_repair_converged = false, quality_repair_budget_limited = false;
    std::vector<Homography> source_poses; // Owned exact global maps, not inferred from colour parameters.
};
void validate_series_composition_config(const SeriesCompositionConfig &config);
// Full planar union from ORIGINAL RGB, common affine maps, own multi-source
// seams, hard observed-transition constraints and bounded full-resolution cuts.
// Refused geometry/photometry is not rendered. A supported planar component
// still does not certify camera/sphere coverage or calibrated series reliability.
SeriesComposition compose_series(std::span<const RgbImage> images, const SeriesPipelineResult &geometry,
                                 const SeriesPhotometry &photometry,
                                 const SeriesCompositionConfig &config = {},
                                 std::span<const std::optional<LocalDeformation>> deformations = {},
                                 std::span<const ForwardSourceMesh> meshes = {},
                                 const NativeImageGeometryAudit *native_geometry = nullptr);
bool series_panorama_permitted(const SeriesComposition &result);
const RgbImage &renderable_series_panorama(const SeriesComposition &result);
} // namespace panorama
