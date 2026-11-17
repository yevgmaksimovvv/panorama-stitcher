#pragma once
#include "panorama/rotation_camera_bundle.hpp"

namespace panorama {
struct RotationCameraStart {
    bool available = false, qualified = false, converged = false;
    bool focal_domain_limited = false, numerically_stalled = false;
    bool lens_domain_limited = false;
    std::string_view status = "not_processed";
    double initial_cost = -1, final_cost = -1;
    std::size_t parameters = 0, numerical_rank = 0;
    bool operator==(const RotationCameraStart &) const = default;
};
struct RotationCameraInitialization {
    std::size_t reference = 0;
    RotationCameraConfig camera_configuration;
    RotationCameraBundleConfig bundle_configuration;
    std::vector<SeriesFrame> frames;
    std::vector<std::vector<Homography>> seeds;
    std::vector<SeriesFitMatch> matches;
    std::vector<RotationCameraStart> starts;
    // A finite unqualified fallback is diagnostic only. No RGB outcome enters
    // selection.
    std::optional<std::size_t> selected;
    bool qualified = false;
};
// All supplied starts fit the SAME original-pixel observations and objective.
// Numerical qualification precedes minimum training cost. This bounded search
// never grants unique calibration, native RGB support or publication
// permission.
RotationCameraInitialization
initialize_rotation_cameras(std::span<const SeriesFrame> frames,
                            std::span<const std::vector<Homography>> seeds,
                            std::span<const SeriesFitMatch> matches, std::size_t reference,
                            const RotationCameraConfig &camera_configuration = {},
                            const RotationCameraBundleConfig &bundle_configuration = {});
} // namespace panorama
