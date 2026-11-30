#pragma once

#include "panorama/rotation_camera.hpp"
#include "panorama/spherical_capacity.hpp"
#include <filesystem>
#include <functional>

namespace panorama {
struct RotationCameraImageReview;

struct SphericalCompositionConfig {
    std::size_t width = 1024; // Height is exactly half the width.
    std::size_t maximum_seam_nodes = 131072;
    double longitude_offset = 0;
    bool refine_seams = true;
    std::size_t maximum_repair_nodes = 32768;
    bool protect_nearest_seams = false;
};

struct SphericalColourCheck {
    std::size_t first = 0, second = 0, channel = 0;
    std::size_t training = 0, validation = 0;
    double validation_p95 = -1;
    bool used = false;
};

struct SphericalComposition {
    RgbImage rgb{};
    std::vector<SphericalSourceMask> coverage;
    std::vector<std::uint8_t> owner; // Original source index, or 255 for unobserved.
    std::vector<std::uint8_t> seam_risk; // 0=none, 1=measured, 2=conflict, 3=unmeasured.
    std::vector<std::uint8_t> nearest_owner,nearest_seam_risk;
    std::vector<std::array<double, 3>> applied_gains;
    std::vector<SphericalColourCheck> colour_checks;
    std::size_t seam_width = 0, seam_nodes = 0, covered = 0, overlaps = 0, coverage_fallback_pixels = 0;
    std::size_t seam_edges = 0, cut_wrap_edges = 0, wrap_neighbour_edges = 0, wrap_seam_edges = 0;
    std::size_t conflicting_seams = 0, unmeasured_seams = 0, introduced_clipped_pixels = 0;
    std::size_t initial_conflicting_seams = 0, initial_unmeasured_seams = 0;
    std::size_t nearest_conflicting_seams = 0,nearest_unmeasured_seams = 0,nearest_seam_edges = 0;
    std::size_t nearest_worse_edges = 0;
    std::size_t proposed_worse_edges = 0,proposed_new_clips = 0;
    std::size_t repair_cuts = 0, repair_adopted_cuts = 0, repair_work_nodes = 0, repair_budget_refusals = 0;
    std::size_t common_source_repairs = 0;
    std::size_t repaired_source_pixels = 0, repair_wrap_edges = 0;
    double maximum_seam_excess = 0, initial_energy = 0, energy = 0;
    bool colour_supported = false, cut_converged = false, coarse_proposal_refused = false;
    bool seams_supported() const {
        return cut_converged && seam_nodes && covered && !conflicting_seams && !unmeasured_seams;
    }
};
struct SphericalSourceSample {
    std::array<double,3> linear_rgb;
    double priority; // Smaller is preferred before considering a seam.
    double optical_radius_squared = -1; // Original sensor radius in units of the short side.
};
using SphericalSourceSampler =
    std::function<std::optional<SphericalSourceSample>(std::size_t source,std::size_t pixel,std::size_t width)>;
// Widths requested from the same source model for colour fit, bounded cut and final audit.
std::vector<std::size_t> spherical_sample_widths(const SphericalCompositionConfig &config);
SphericalComposition compose_spherical_samples(std::size_t source_count,const SphericalSourceSampler &sample,
                                                const SphericalCompositionConfig &config = {});
struct SphericalColourUpdateAudit {
    std::size_t new_clipped_centres = 0,worse_edges = 0,conflicting_edges = 0,unmeasured_edges = 0;
};
// Fixed ownership. The alternative supplies corrected linear RGB at exactly
// the same projections as the original source sampler.
SphericalColourUpdateAudit audit_spherical_colour_update(const SphericalComposition &basis,
                                                         const SphericalSourceSampler &original,
                                                         const SphericalSourceSampler &alternative);

enum class SphericalExtensionStatus : std::uint8_t { none, adopted, excess, unmeasured, saturated };
enum class SphericalExtensionColour { source_gradient, absolute_jump };
using SphericalExtensionWitness = std::function<bool(std::size_t,std::size_t,std::uint8_t,std::uint8_t)>;
struct SphericalCoverageExtension {
    std::vector<SphericalExtensionStatus> status;
    std::size_t added_source_edges = 0;
    double maximum_excess = 0;
};
// Proposed owners refer only to holes (255 denotes no proposal). The sampler
// supplies original linear RGB, including any separately verified rim taps.
// Use absolute_jump for samples with different intra-cell footprints. An
// supplied witness then checks shared subcell support in place of centre overlap.
SphericalCoverageExtension guard_spherical_coverage_extension(const SphericalComposition &basis,
                                                              std::span<const std::uint8_t> proposed,
                                                              const SphericalSourceSampler &observed,
                                                              SphericalExtensionColour colour=SphericalExtensionColour::source_gradient,
                                                              const SphericalExtensionWitness &shared_footprint={});

struct SphericalReprojectionSample {
    std::size_t witness; // Overlapping camera at the unchanged spherical direction.
    std::array<double,3> linear_rgb; // Remeasured original sample from the existing owner.
};
struct SphericalReprojection {
    std::vector<bool> accepted;
    std::size_t components = 0, rejected_components = 0, touched_edges = 0;
    std::size_t conflicting_before = 0, conflicting_after = 0, unmeasured_before = 0, unmeasured_after = 0;
};
// Commit whole connected components on the periodic grid. Preserve acquired
// ownership, existing transitions and highlights. Intra-owner patch edges
// also need support from the unchanged original image or a shared witness.
SphericalReprojection guard_spherical_reprojection(
    const SphericalComposition &basis,const SphericalSourceSampler &original,
    std::span<const std::optional<SphericalReprojectionSample>> proposals);

// Two independently verified patches can share a render when their edited
// vertices and incident raster edges are disjoint, including longitude wrap.
std::vector<bool> select_isolated_spherical_patch(std::size_t width,std::size_t height,
                                                  std::span<const std::uint8_t> pinned,
                                                  std::span<const std::uint8_t> candidate);

struct FrozenSphericalSeamRepair {
    std::vector<std::uint8_t> owner,risk;
    std::size_t moves = 0,work_nodes = 0,changed_pixels = 0,graph_passes = 0,blocked_switch_centres = 0;
    std::size_t conflicts_before = 0,conflicts_after = 0,unmeasured_before = 0,unmeasured_after = 0;
    std::size_t conflicts_without_third_camera = 0,conflicts_with_saturated_owner = 0;
    std::size_t joint_trials=0,joint_moves=0;
    std::size_t unmeasured_without_common_camera = 0;
    std::vector<std::size_t> conflicts_by_pair_before,conflicts_by_pair_after;
    bool budget_exhausted = false;
};
// Replace affected labels atomically. A proposed single-camera move
// propagates through any original owner whose unchanged edge would fail.
// A bounded joint search can assign different cameras at neighbouring pixels.
// Old failing edges can improve, and no previously verified edge may worsen.
FrozenSphericalSeamRepair repair_frozen_spherical_seam(
    const SphericalComposition &basis,const SphericalSourceSampler &original,
    std::span<const std::uint8_t> protected_pixels,std::size_t maximum_work = 131072);

// Conditional RGB projection of explicit cameras. Colour fits and the cut
// use bounded grids. At output resolution each owned pixel is sampled from
// its ORIGINAL, and every transition is audited, including last-to-first x.
SphericalComposition compose_spherical(std::span<const RgbImage> images,
                                        std::span<const RotationCamera> cameras,
                                        const SphericalCompositionConfig &config = {});

// Binds the audited cameras to the actual input pixels and writes an RGBA
// diagnostic, masks and evidence. A missing/refused rig cannot grant export.
void write_spherical_loop_review(const std::filesystem::path &output, std::span<const RgbImage> images,
                                  const RotationCameraImageReview *review,
                                  const SphericalCompositionConfig &config = {});
} // namespace panorama
