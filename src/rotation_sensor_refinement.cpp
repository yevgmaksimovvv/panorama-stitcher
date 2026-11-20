#include "panorama/rotation_sensor_refinement.hpp"
#include "panorama/rotation_sensor_map.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace panorama {
RotationSensorRefinementReview review_rotation_sensor_refinement(
    std::span<const RgbImage> images, const RotationCameraImageReview &rigid,
    const std::function<void(std::size_t, std::size_t)> &progress) {
    RotationSensorRefinementReview result;
    const auto cameras = selected_rotation_cameras(rigid);
    const auto poses = selected_rotation_camera_poses(rigid);
    if (!rigid.completed || !rigid.native.processing_completed || !rigid.bundle || cameras.empty())
        return result;
    if (cameras.size() != images.size() || !std::ranges::equal(rigid.native.source_cameras, cameras) ||
        !std::ranges::equal(rigid.native.original_poses, poses) || !rigid.native.source_deformations.empty())
        throw std::invalid_argument("Sensor refinement requires the bound rigid original-RGB audit");
    const auto &bundle = *rigid.bundle;
    result.fitting_rows = bundle.matches.size();
    if (result.fitting_rows < 8 || result.fitting_rows > 4096) {
        result.status = "refused_sensor_fitting_row_budget";
        return result;
    }
    std::vector<CoupledDeformationFrame> frames;
    std::vector<CoupledDeformationObservation> fitting;
    std::vector<double> weights;
    for (std::size_t i = 0; i < images.size(); ++i)
        frames.push_back({images[i].width, images[i].height, poses[i], {}, false,
                          cameras[i].division_coefficient()});
    for (const auto &match : bundle.matches) {
        fitting.push_back({match.source, match.target, match.points.left, match.points.right});
        weights.push_back(std::sqrt(match.weight));
    }
    CoupledDeformationConfig config;
    // One fixed fraction of the aperture on every source and scene. Positive
    // support stays inside the sensor, so neither the border nor coverage moves.
    config.new_field_radius = .125;
    config.huber_native_threshold = bundle.configuration.huber_pixels;
    result.fitting = refine_coupled_deformations(frames, fitting, bundle.reference, config, weights, cameras);
    result.status = result.fitting.status;
    if (!result.fitting.available)
        return result;
    for (const auto &field : result.fitting.proposed) {
        if (field && !certify_rotation_sensor_field(*field)) {
            result.status = "refused_unproved_sensor_field";
            return result;
        }
        result.certified_fields += field.has_value();
    }

    std::vector<NativeGeometryPair> pairs;
    for (const auto &pair : rigid.native.pairs)
        pairs.push_back({pair.first, pair.second, pair.required});
    const auto &baseline = rigid.native;
    result.native = audit_native_image_geometry(images, poses, pairs, baseline.configuration, progress,
                                                result.fitting.proposed, {}, baseline.sampling_reference_poses,
                                                cameras);
    result.frozen = assess_native_refinement(baseline, *result.native);
    result.image_supported = result.native->image_alignment_supported && result.frozen->nonregressing &&
                             result.frozen->material_gain;
    if (!result.native->image_alignment_supported)
        result.status = "refused_sensor_native_rgb";
    else if (!result.frozen->nonregressing)
        result.status = "refused_sensor_frozen_rgb_regression";
    else if (!result.frozen->material_gain)
        result.status = "refused_sensor_no_material_gain";
    else
        result.status = "sensor_refinement_image_supported";
    return result;
}
} // namespace panorama
