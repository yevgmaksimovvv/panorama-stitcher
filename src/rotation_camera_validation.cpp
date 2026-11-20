#include "panorama/rotation_camera_validation.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace panorama {
namespace {
std::vector<SeriesFrame> review_frames(std::span<const RgbImage> images,
                                       std::span<const NativeGeometryPair> pairs, std::size_t reference) {
    if (images.size() < 2 || images.size() > 15 || reference >= images.size() || pairs.empty())
        throw std::invalid_argument("Incomplete rotation camera/original image context");
    std::vector<SeriesFrame> frames;
    std::size_t total = 0;
    for (const auto &image : images) {
        const auto n = checked_area(image.width, image.height);
        if (n > maximum_original_image_pixels || image.pixels.size() != 3 * n ||
            n > maximum_original_series_pixels - total)
            throw std::invalid_argument("Rotation camera original image budget differs");
        frames.push_back({image.width, image.height});
        total += n;
    }
    std::vector<bool> seen(images.size() * images.size());
    for (const auto &p : pairs) {
        if (p.first >= p.second || p.second >= images.size() || seen[p.first * images.size() + p.second])
            throw std::invalid_argument("Invalid rotation camera pair obligations");
        seen[p.first * images.size() + p.second] = true;
    }
    return frames;
}
bool complete_original_domains(std::span<const RotationCamera> cameras,
                               std::span<const std::array<std::size_t, 2>> sizes) {
    if (cameras.size() < 2 || cameras.size() > 15 || cameras.size() != sizes.size())
        throw std::invalid_argument("Camera source domain slots differ");
    bool complete = true;
    for (std::size_t f = 0; f < cameras.size(); ++f) {
        const auto &k = cameras[f].intrinsics();
        complete = complete && sizes[f] == std::array{k.width, k.height};
        for (Point2d p : std::array<Point2d, 4>{{{-.5, -.5},
                                                 {double(k.width) - .5, -.5},
                                                 {-.5, double(k.height) - .5},
                                                 {double(k.width) - .5, double(k.height) - .5}}}) {
            const auto ray = cameras[f].original_direction(p);
            const auto back = ray ? cameras[f].original_coordinate(*ray) : std::nullopt;
            const auto roundoff =
                64 * std::numeric_limits<double>::epsilon() *
                std::max({1., double(k.width), double(k.height), std::abs(k.cx), std::abs(k.cy), k.fx, k.fy});
            complete = complete && back && std::hypot(back->x - p.x, back->y - p.y) <= roundoff;
        }
    }
    return complete;
}
bool eligible_visible(std::span<const RotationCamera> cameras, const NativeImageGeometryAudit &audit) {
    for (const auto &o : audit.observations)
        if (o.eligible) {
            if (o.source >= cameras.size() || o.target >= cameras.size())
                throw std::invalid_argument("Invalid camera visibility observation");
            const auto ray = cameras[o.source].original_direction(o.source_point);
            if (!ray || !cameras[o.target].original_coordinate(*ray))
                return false;
        }
    return true;
}
void finish_camera_review(RotationCameraImageReview &out) {
    const auto cameras = selected_rotation_cameras(out);
    out.visibility.clear();
    out.eligible_not_visible = out.matched_not_visible = 0;
    out.eligible_behind_camera = out.matched_behind_camera = 0;
    for (std::size_t i = 0; i < out.native.observations.size(); ++i) {
        const auto &o = out.native.observations[i];
        const auto ray = cameras[o.source].original_direction(o.source_point);
        const auto axis = cameras[o.target].optical_axis();
        const bool front = ray && (ray->x * axis.x + ray->y * axis.y + ray->z * axis.z) > 0;
        const bool visible = ray && cameras[o.target].original_coordinate(*ray).has_value();
        out.visibility.push_back({i, visible, front});
        if (o.eligible && !front) {
            ++out.eligible_behind_camera;
            out.matched_behind_camera += o.match_valid;
        }
        if (o.eligible && !visible) {
            ++out.eligible_not_visible;
            out.matched_not_visible += o.match_valid;
        }
    }
    const bool absolute = out.native.processing_completed && out.native.image_alignment_supported &&
                          out.native.required_graph_connected && !out.eligible_not_visible;
    out.completed = true;
    if (out.kind == RotationCameraReviewKind::new_physical_hypothesis) {
        const bool numerical = out.initialization && out.initialization->qualified && out.bundle &&
                               out.bundle->converged && !out.bundle->focal_domain_limited &&
                               !out.bundle->lens_domain_limited &&
                               !out.bundle->numerically_stalled && out.bundle->parameters &&
                               out.bundle->numerical_rank == out.bundle->parameters;
        const bool domains = out.hypothesis_visibility &&
                             out.hypothesis_visibility->complete_source_domains &&
                             out.hypothesis_visibility->eligible_samples_coobservable &&
                             out.hypothesis_visibility->fitting_observations_positive_depth;
        out.image_supported = numerical && domains && absolute;
        out.status = out.image_supported ? "new_physical_hypothesis_supported_by_native_landmarks"
                     : !numerical ? "refused_new_physical_hypothesis_numerical_qualification"
                                  : "refused_new_physical_hypothesis_absolute_original_rgb_or_visibility";
        out.bundle_status = out.status;
    } else {
        out.image_supported = (out.model.rotation_compatible || out.bundle_adopted) && absolute;
        out.status = out.image_supported ? "rotation_hypothesis_supported_by_native_landmarks"
                     : out.eligible_not_visible
                         ? "refused_camera_eligible_homographic_samples_not_physically_visible"
                     : !out.native.image_alignment_supported
                         ? "refused_camera_original_rgb_alignment"
                         : "refused_camera_original_homographies_not_rotation_compatible";
    }
}
} // namespace
RotationBundleVisibilityProtection assess_rotation_bundle_visibility(std::span<const RotationCamera> cameras,
                                                                     const NativeImageGeometryAudit &before,
                                                                     const NativeImageGeometryAudit &after) {
    if (cameras.size() < 2 || cameras.size() > 15 || cameras.size() != before.original_sizes.size() ||
        cameras.size() != after.original_sizes.size())
        throw std::invalid_argument("Camera bundle visibility source slots differ");
    RotationBundleVisibilityProtection out;
    out.complete_source_domains = complete_original_domains(cameras, before.original_sizes) &&
                                  complete_original_domains(cameras, after.original_sizes);
    out.frozen_matches_coobservable = true;
    for (const auto &o : before.observations)
        if (o.match_valid) {
            if (o.source >= cameras.size() || o.target >= cameras.size())
                throw std::invalid_argument("Invalid frozen camera observation");
            const auto forward = cameras[o.source].original_direction(o.source_point),
                       backward = cameras[o.target].original_direction(o.matched);
            out.frozen_matches_coobservable = out.frozen_matches_coobservable && forward && backward &&
                                              cameras[o.target].original_coordinate(*forward) &&
                                              cameras[o.source].original_coordinate(*backward);
        }
    out.eligible_samples_coobservable = eligible_visible(cameras, after);
    return out;
}
RotationHypothesisVisibility
assess_rotation_hypothesis_visibility(std::span<const RotationCamera> cameras,
                                      const NativeImageGeometryAudit &native,
                                      std::span<const SeriesFitMatch> fitting_matches) {
    RotationHypothesisVisibility out{complete_original_domains(cameras, native.original_sizes),
                                     eligible_visible(cameras, native), !fitting_matches.empty()};
    for (const auto &m : fitting_matches) {
        if (m.source >= cameras.size() || m.target >= cameras.size())
            throw std::invalid_argument("New camera hypothesis fitting source is absent");
        out.fitting_observations_positive_depth =
            out.fitting_observations_positive_depth &&
            rotation_camera_residual(cameras[m.source], cameras[m.target], m.points).valid;
    }
    return out;
}
std::span<const RotationCamera> selected_rotation_cameras(const RotationCameraImageReview &r) {
    if (r.kind == RotationCameraReviewKind::new_physical_hypothesis && r.bundle &&
        r.bundle->proposed_poses.size() == r.model.cameras.size() &&
        r.bundle->proposed.size() == r.model.cameras.size())
        return r.bundle->proposed;
    if (!r.bundle_adopted)
        return r.model.cameras;
    if (!r.bundle || !r.bundle->improved_fit || r.bundle->proposed.size() != r.model.cameras.size())
        throw std::invalid_argument("Missing adopted camera bundle provenance");
    return r.bundle->proposed;
}
std::span<const Homography> selected_rotation_camera_poses(const RotationCameraImageReview &r) {
    if (r.kind == RotationCameraReviewKind::new_physical_hypothesis && r.bundle &&
        r.bundle->proposed_poses.size() == r.model.cameras.size() &&
        r.bundle->proposed.size() == r.model.cameras.size())
        return r.bundle->proposed_poses;
    if (!r.bundle_adopted)
        return r.model.camera_poses;
    if (!r.bundle || !r.bundle->improved_fit || r.bundle->proposed_poses.size() != r.model.cameras.size())
        throw std::invalid_argument("Missing adopted camera pose snapshot");
    return r.bundle->proposed_poses;
}
NativeImageGeometryConfig rotation_camera_native_config() {
    NativeImageGeometryConfig config;
    config.sampling = NativePatchSampling::common_footprint;
    config.descriptor = NativePatchDescriptor::gaussian_grid;
    config.query_placement = NativeQueryPlacement::source_harris_positive;
    config.maximum_inverse_iterations = 256;
    config.search_support=NativeSearchSupport::acquired_translations;
    return config;
}
RotationCameraImageReview review_rotation_camera_images(
    std::span<const RgbImage> images, std::span<const Homography> poses,
    std::span<const NativeGeometryPair> pairs, std::size_t reference,
    const RotationCameraConfig &camera_config, const NativeImageGeometryConfig &native_config,
    const std::function<void(std::size_t, std::size_t)> &progress,
    std::span<const SeriesFitMatch> fitting_matches, const RotationCameraBundleConfig &bundle_config,
    std::span<const Homography> sampling_reference) {
    if (images.size() < 2 || images.size() > 15 || poses.size() != images.size() || pairs.empty())
        throw std::invalid_argument("Incomplete rotation camera/original image context");
    validate_native_image_geometry_config(native_config);
    if (native_config.sampling != NativePatchSampling::common_footprint)
        throw std::invalid_argument("Rotation camera review requires a frozen common-footprint audit");
    const auto frames = review_frames(images, pairs, reference);
    RotationCameraImageReview out;
    if (!sampling_reference.empty() && sampling_reference.size() != images.size())
        throw std::invalid_argument("Camera review sampling reference lost an original source");
    out.sampling_reference_poses.assign(sampling_reference.empty() ? poses.begin()
                                                                   : sampling_reference.begin(),
                                        sampling_reference.empty() ? poses.end() : sampling_reference.end());
    for (const auto &h : out.sampling_reference_poses)
        if (!invert_homography(h))
            throw std::invalid_argument("Invalid frozen camera sampling chart");
    out.model = estimate_rotation_cameras(frames, poses, reference, camera_config);
    if (!out.model.available) {
        out.completed = true;
        out.status = out.model.status;
        return out;
    }
    out.native = audit_native_image_geometry(images, out.model.camera_poses, pairs, native_config, progress,
                                             {}, {}, out.sampling_reference_poses, out.model.cameras);
    if (!fitting_matches.empty()) {
        if (bundle_config.shared_normalized_focal !=
            (camera_config.intrinsics == RotationCameraIntrinsics::shared_normalized_focal))
            throw std::invalid_argument("Camera bundle intrinsic parameter model differs from initializer");
        out.bundle = refine_rotation_cameras(out.model.cameras, fitting_matches, reference, bundle_config);
        out.bundle_status = out.bundle->status;
        if (out.bundle->improved_fit) {
            auto proposed = audit_native_image_geometry(images, out.bundle->proposed_poses, pairs,
                                                        native_config, progress, {}, {},
                                                        out.sampling_reference_poses, out.bundle->proposed);
            out.bundle_guard = assess_native_refinement(out.native, proposed);
            out.bundle_visibility =
                assess_rotation_bundle_visibility(out.bundle->proposed, out.native, proposed);
            const bool absolute = proposed.image_alignment_supported && proposed.required_graph_connected &&
                                  out.bundle_visibility->eligible_samples_coobservable;
            const auto &guard = *out.bundle_guard;
            // NativeRefinementGuard explicitly separates frozen-target geometry
            // from re-search success. Use that documented decision only with
            // absolute AFTER image gates and complete/coobservable source domains.
            // Lost after-search matches remain in both audit ledgers.
            out.bundle_adopted = absolute && !out.bundle->focal_domain_limited &&
                                 !out.bundle->lens_domain_limited &&
                                 !out.bundle->numerically_stalled && guard.frozen_targets_nonregressing &&
                                 guard.material_gain && out.bundle_visibility->complete_source_domains &&
                                 out.bundle_visibility->frozen_matches_coobservable;
            if (out.bundle_adopted) {
                out.bundle_baseline_native = std::move(out.native);
                out.native = std::move(proposed);
                out.bundle_status = "camera_bundle_adopted_after_absolute_rgb_and_frozen_targets";
            } else {
                out.bundle_proposal_native = std::move(proposed);
                out.bundle_status =
                    out.bundle->lens_domain_limited ? "camera_bundle_refused_lens_domain_limit"
                    : out.bundle->focal_domain_limited  ? "camera_bundle_refused_focal_domain_limit"
                    : out.bundle->numerically_stalled ? "camera_bundle_refused_numerical_stall"
                    : !absolute ? "camera_bundle_refused_absolute_original_rgb_or_visibility"
                                : "camera_bundle_refused_frozen_native_guard";
            }
        }
    }
    finish_camera_review(out);
    return out;
}
RotationCameraImageReview review_rotation_camera_hypotheses(
    std::span<const RgbImage> images, std::span<const std::vector<Homography>> seeds,
    std::span<const Homography> sampling_reference, std::span<const NativeGeometryPair> pairs,
    std::span<const SeriesFitMatch> fitting_matches, std::size_t reference,
    const std::function<void(std::size_t, std::size_t)> &progress,
    const RotationCameraBundleConfig &bundle_config, bool automatic_model,
    const RotationCameraSelectionConfig &selection_config) {
    if (sampling_reference.size() != images.size())
        throw std::invalid_argument("Camera multi-start needs one predeclared sampling reference");
    const auto frames = review_frames(images, pairs, reference);
    for (const auto &h : sampling_reference)
        if (!invert_homography(h))
            throw std::invalid_argument("Invalid frozen camera sampling chart");
    RotationCameraImageReview out;
    out.kind = RotationCameraReviewKind::new_physical_hypothesis;
    out.model.reference = reference;
    out.sampling_reference_poses.assign(sampling_reference.begin(), sampling_reference.end());
    RotationCameraConfig camera_config;
    if (bundle_config.shared_normalized_focal)
        camera_config.intrinsics = RotationCameraIntrinsics::shared_normalized_focal;
    auto effective_config = bundle_config;
    if (automatic_model) {
        out.model_selection = select_rotation_camera_family(frames, fitting_matches, reference,
                                                            selection_config, camera_config, bundle_config);
        if (!out.model_selection->available) {
            out.completed = true;
            out.model.original_poses.assign(sampling_reference.begin(), sampling_reference.end());
            out.status = out.model_selection->status;
            return out;
        }
        effective_config.refine_division_lenses =
            *out.model_selection->selected == RotationCameraFamily::division;
        effective_config.shared_division_coefficient &= effective_config.refine_division_lenses;
    }
    out.initialization =
        initialize_rotation_cameras(frames, seeds, fitting_matches, reference, camera_config, effective_config);
    const auto &initialization = *out.initialization;
    if (initialization.selected) {
        out.model = estimate_rotation_cameras(frames, initialization.seeds[*initialization.selected],
                                              reference, initialization.camera_configuration);
        out.bundle = refine_rotation_cameras(out.model.cameras, initialization.matches, reference,
                                             initialization.bundle_configuration);
        const auto cameras = selected_rotation_cameras(out);
        const auto poses = selected_rotation_camera_poses(out);
        out.native = audit_native_image_geometry(images, poses, pairs, rotation_camera_native_config(),
                                                 progress, {}, {}, out.sampling_reference_poses, cameras);
        out.hypothesis_visibility =
            assess_rotation_hypothesis_visibility(cameras, out.native, out.bundle->matches);
        finish_camera_review(out);
    } else {
        out.completed = true;
        out.model.original_poses.assign(sampling_reference.begin(), sampling_reference.end());
        out.sampling_reference_poses = out.model.original_poses;
        out.status = "refused_camera_multistart_no_available_initializer";
    }
    return out;
}
SphericalRayCoverage sample_spherical_ray_coverage(std::span<const RotationCamera> cameras, std::size_t width,
                                                   std::size_t height, std::size_t maximum_queries) {
    if (cameras.empty() || cameras.size() > 15 || !width || !height || width > 8'000'000 / height ||
        width != 2 * height || !maximum_queries || maximum_queries > 64'000'000)
        throw std::invalid_argument("Invalid sampled spherical coverage request");
    const auto area = width * height;
    if (area > maximum_queries / cameras.size())
        throw std::length_error("Spherical ray query budget exceeded");
    SphericalRayCoverage out;
    out.width = width;
    out.height = height;
    out.frames = cameras.size();
    out.cameras.assign(cameras.begin(), cameras.end());
    out.source_mask.resize(area);
    for (std::size_t y = 0; y < height; ++y)
        for (std::size_t x = 0; x < width; ++x) {
            const auto ray = equirectangular_direction({double(x), double(y)}, width, height);
            auto &mask = out.source_mask[y * width + x];
            for (std::size_t f = 0; f < cameras.size(); ++f)
                if (cameras[f].original_coordinate(ray))
                    mask |= std::uint16_t(1U << f);
            out.sampled_covered_directions += mask != 0;
        }
    return out;
}
} // namespace panorama
