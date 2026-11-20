#include "panorama/rotation_camera_initialization.hpp"
#include <cmath>
#include <stdexcept>

namespace panorama {
RotationCameraInitialization
initialize_rotation_cameras(std::span<const SeriesFrame> frames,
                            std::span<const std::vector<Homography>> seeds,
                            std::span<const SeriesFitMatch> matches, std::size_t reference,
                            const RotationCameraConfig &camera_configuration,
                            const RotationCameraBundleConfig &bundle_configuration) {
    validate_rotation_camera_bundle_config(bundle_configuration);
    if (frames.size() < 2 || frames.size() > 15 || reference >= frames.size() || seeds.empty() ||
        seeds.size() > 32 || matches.empty() || matches.size() > bundle_configuration.maximum_matches ||
        bundle_configuration.shared_normalized_focal !=
            (camera_configuration.intrinsics == RotationCameraIntrinsics::shared_normalized_focal))
        throw std::invalid_argument("Invalid bounded camera initialization context");
    for (const auto &frame : frames)
        if (!frame.width || !frame.height || checked_area(frame.width, frame.height) > maximum_original_image_pixels)
            throw std::invalid_argument("Invalid camera initialization sensor");
    for (const auto &m : matches) {
        if (m.source >= frames.size() || m.target >= frames.size() || m.source == m.target ||
            !std::isfinite(m.weight) || m.weight <= 0 || m.weight > 1)
            throw std::invalid_argument("Invalid camera initialization observation");
        for (const auto &[frame, p] :
             {std::pair{frames[m.source], m.points.left}, std::pair{frames[m.target], m.points.right}})
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || p.x < -.5 || p.y < -.5 ||
                p.x > frame.width - .5 || p.y > frame.height - .5)
                throw std::invalid_argument("Camera initialization observation is outside its sensor");
    }
    RotationCameraInitialization out;
    out.reference = reference;
    out.frames.assign(frames.begin(), frames.end());
    out.seeds.assign(seeds.begin(), seeds.end());
    out.matches.assign(matches.begin(), matches.end());
    out.camera_configuration = camera_configuration;
    out.bundle_configuration = bundle_configuration;
    for (const auto &seed : seeds) {
        if (seed.size() != frames.size())
            throw std::invalid_argument("Camera initialization seed lost an original source");
        RotationCameraStart start;
        const auto model = estimate_rotation_cameras(frames, seed, reference, camera_configuration);
        start.available = model.available;
        start.status = model.status;
        if (model.available) {
            const auto fit = refine_rotation_cameras(model.cameras, matches, reference, bundle_configuration);
            start.status = fit.status;
            start.converged = fit.converged;
            start.focal_domain_limited = fit.focal_domain_limited;
            start.lens_domain_limited = fit.lens_domain_limited;
            start.numerically_stalled = fit.numerically_stalled;
            start.parameters = fit.parameters;
            start.numerical_rank = fit.numerical_rank;
            start.initial_cost = fit.initial_cost;
            start.final_cost = fit.final_cost;
            start.qualified = fit.converged && !fit.focal_domain_limited && !fit.lens_domain_limited && !fit.numerically_stalled &&
                              fit.parameters && fit.parameters == fit.numerical_rank && fit.final_cost >= 0 &&
                              std::isfinite(fit.final_cost);
        }
        out.starts.push_back(start);
        if (!start.available)
            continue;
        // Prefer numerical qualification, then finite cost. Stable input order
        // breaks exact objective ties; it is not a uniqueness certificate.
        const auto better = [&] {
            if (!out.selected)
                return true;
            const auto &old = out.starts[*out.selected];
            if (start.qualified != old.qualified)
                return start.qualified;
            const bool finite = start.final_cost >= 0 && std::isfinite(start.final_cost);
            const bool old_finite = old.final_cost >= 0 && std::isfinite(old.final_cost);
            return finite && (!old_finite || start.final_cost < old.final_cost);
        };
        if (better())
            out.selected = out.starts.size() - 1;
    }
    out.qualified = out.selected && out.starts[*out.selected].qualified;
    return out;
}
} // namespace panorama
