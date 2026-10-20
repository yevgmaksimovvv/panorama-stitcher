#pragma once
#include "panorama/geometry.hpp"
#include "panorama/image.hpp"
#include "panorama/quality.hpp"
#include "panorama/radiometry.hpp"
#include "panorama/regions.hpp"
#include <array>

namespace panorama {
struct CompositionConfig {
    std::size_t coarse_step = 4, refine_radius = 8, feather_radius = 3;
    std::size_t maximum_canvas_pixels = 8'000'000, maximum_refine_nodes = 200'000;
    double conflict_threshold = .06;
    bool region_aware = true;
    RegionConfig regions;
    bool quality_aware = true;
    double quality_strength = .02;
    SourceQualityConfig quality;
    bool adaptive_photometry = true;
    bool joint_rgb_photometry = false; // Explicit legacy ablation for native-window eligibility.
    bool local_photometry_shape = true;
};
struct SourceQualityGuidance {
    SourceQualityMaps source, target;
    FloatImage advantage;         // + favours source, - favours target; not a probability.
    FloatImage shape_correlation; // -2 unavailable, otherwise normalized correlation
    FloatImage blur_preference;   // directional noise-debiased blur comparison, -2 unavailable
    std::size_t comparable_pixels = 0, preferred_source = 0, preferred_target = 0;
    bool seam_safety_checked = false, seam_safety_fallback = false;
    std::size_t proposed_conflicting_edges = 0, baseline_conflicting_edges = 0;
    std::size_t proposed_unexplained_edges = 0, baseline_unexplained_edges = 0;
    std::size_t repaired_conflicting_edges = 0, repaired_unexplained_edges = 0;
    std::size_t selected_conflicting_edges = 0, selected_unexplained_edges = 0;
    std::size_t repair_rounds = 0, repair_groups = 0;
    std::size_t introduced_source_clipping_pixels = 0;
    std::size_t introduced_target_clipping_pixels = 0;
    double source_quantization_floor = 0, target_quantization_floor = 0;
};
struct PairComposition {
    RgbImage panorama, naive_checkerboard, coverage, source_map, conflict_map, seam_overlay;
    FloatImage source_weight, disagreement;
    long long origin_x = 0, origin_y = 0;
    std::array<double, 3> gain{1, 1, 1}, bias{};
    std::array<double, 3> highlight_endpoint{};
    std::array<std::size_t, 3> highlight_samples{};
    std::size_t covered_pixels = 0, overlap_pixels = 0, source_only = 0, target_only = 0;
    std::size_t source_pixels = 0, target_pixels = 0, blended_pixels = 0, conflict_pixels = 0;
    std::size_t seam_edges = 0, conflicting_seam_edges = 0, coarse_nodes = 0, refine_nodes = 0,
                coarse_step_used = 0;
    double coarse_energy = 0, final_energy = 0;
    std::optional<RegionGuidance> region_guidance = std::nullopt;
    std::optional<SourceQualityGuidance> quality_guidance = std::nullopt;
    std::array<double, 3> target_gain{1, 1, 1}, target_bias{};
    radiometry::PairEvidence radiometry{};
    std::size_t introduced_source_clipping = 0, introduced_target_clipping = 0;
    std::optional<FloatImage> quantization_floor = std::nullopt;
    std::size_t amplified_quantization_pixels = 0;
    bool seam_constraints_satisfied = true;
    std::size_t protected_conflict_edges = 0, protected_seam_groups = 0, unexplained_protected_seam_edges = 0;
    std::string_view seam_constraint_status = "legacy_relative_safety";
    bool feather_safety_fallback = false;
    struct SeamAttempt {
        std::size_t radius = 0, nodes = 0;
        bool regions = false;
        std::string_view status = "not_processed";
    };
    std::vector<SeamAttempt> seam_attempts{};
    // Computed linear-light samples, before display encoding. Never reconstructed from RGB8.
    std::vector<std::array<float, 3>> linear_rgb{};
};
struct CompositionMapping {
    long long origin_x = 0, origin_y = 0;
    std::size_t width = 0, height = 0;
    RegionSourceMapping world_to_source;
    // Selection eligibility only; raw observations must be retained separately
    // by the typed geometry owner. Empty means every mapped source is eligible.
    std::span<const std::uint8_t> source_allowed;
    bool protect_conflict_seams = false;
    bool require_photometric_validation = false;
    bool require_photometric_shape = false;
    std::size_t photometric_patch_radius = 0;
    std::size_t maximum_seam_band_radius = 32, maximum_seam_repair_rounds = 3;
};
void validate_composition_config(const CompositionConfig &config);
// Samples original RGB once into linear light. No RGB8 warp/PNG intermediate.
// The caller certifies complete source bounds; complete target bounds are checked.
PairComposition compose_mapped_pair(const RgbImage &source, const RgbImage &target,
                                    const CompositionMapping &mapping, const CompositionConfig &config = {});
// Uses the full bounding union of both projected footprints. No crop, synthesis
// or replacement by the target frame. Exposure fit is robust; seams are selected
// by our min-cut; feathering is forbidden in locally conflicting regions.
PairComposition compose_pair(const RgbImage &source, const RgbImage &target,
                             const Homography &source_to_target, const CompositionConfig &config = {});
// A refused result still contains diagnostic imagery. Use this checked accessor
// for the final panorama; allowed rendering is not a calibrated quality claim.
const RgbImage &renderable_panorama(const PairComposition &result);
} // namespace panorama
