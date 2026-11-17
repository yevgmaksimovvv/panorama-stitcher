#pragma once
#include "panorama/series_graph.hpp"
namespace panorama {
struct RotationFocalConfig {
    double minimum_ratio = .05, maximum_ratio = 20, minimum_profile_curvature = 1e-6;
    double maximum_orthogonality_error = .02;
    std::size_t grid_samples = 81, refinement_steps = 48;
    bool operator==(const RotationFocalConfig &) const = default;
};
struct RotationFocalFit {
    bool available = false, rotation_compatible = false;
    std::string_view status = "not_processed";
    double focal_ratio = -1, profile_curvature = -1, rms_orthogonality_error = -1, maximum_orthogonality_error = -1;
};
void validate_rotation_focal_config(const RotationFocalConfig &config);
// H_i ~ K_reference R_i inverse(K_i), centred square-pixel shared-focal model.
// Ratio multiplies each frame's maximum dimension. Own bounded 1-D search;
// flat/roll-only/translation-only profiles are not reported as calibrated.
// available identifies a projection parameter, NOT a camera/reliability certificate.
RotationFocalFit estimate_rotation_focal(std::span<const SeriesFrame> frames, std::span<const Homography> poses,
                                         std::size_t reference = 0, const RotationFocalConfig &config = {});
} // namespace panorama
