#pragma once

#include "panorama/rotation_camera.hpp"
#include <filesystem>

namespace panorama {
struct RotationCameraImageReview;

struct SphericalCompositionConfig {
    std::size_t width = 1024; // Height is exactly half the width.
    std::size_t maximum_seam_nodes = 131072;
    double longitude_offset = 0;
    bool refine_seams = true;
    std::size_t maximum_repair_nodes = 32768;
};

struct SphericalColourCheck {
    std::size_t first = 0, second = 0, channel = 0;
    std::size_t training = 0, validation = 0;
    double validation_p95 = -1;
    bool used = false;
};

struct SphericalComposition {
    RgbImage rgb{};
    std::vector<std::uint16_t> coverage;
    std::vector<std::uint8_t> owner; // Original source index, or 255 for unobserved.
    std::vector<std::uint8_t> seam_risk; // 0=none, 1=measured, 2=conflict, 3=unmeasured.
    std::vector<std::array<double, 3>> applied_gains;
    std::vector<SphericalColourCheck> colour_checks;
    std::size_t seam_width = 0, seam_nodes = 0, covered = 0, overlaps = 0, coverage_fallback_pixels = 0;
    std::size_t seam_edges = 0, cut_wrap_edges = 0, wrap_neighbour_edges = 0, wrap_seam_edges = 0;
    std::size_t conflicting_seams = 0, unmeasured_seams = 0, introduced_clipped_pixels = 0;
    std::size_t initial_conflicting_seams = 0, initial_unmeasured_seams = 0;
    std::size_t repair_cuts = 0, repair_adopted_cuts = 0, repair_work_nodes = 0, repair_budget_refusals = 0;
    std::size_t repaired_source_pixels = 0, repair_wrap_edges = 0;
    double maximum_seam_excess = 0, initial_energy = 0, energy = 0;
    bool colour_supported = false, cut_converged = false;
    bool seams_supported() const {
        return cut_converged && seam_nodes && covered && !conflicting_seams && !unmeasured_seams;
    }
};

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
