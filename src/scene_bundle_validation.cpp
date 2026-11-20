#include "panorama/scene_bundle_validation.hpp"
#include "panorama/rotation_camera_selection.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>

namespace panorama {
RotationTranslationMeasurement measure_scene_pair(
    std::span<const RotationCamera> cameras, std::span<const Direction3d> centres, const SceneTrack &track) {
    if (track.status != SceneTrackStatus::usable || track.observations.size() != 2 ||
        track.observations[0].frame >= track.observations[1].frame || track.observations[1].frame >= cameras.size() ||
        (!centres.empty() && centres.size() != cameras.size()))
        throw std::invalid_argument("Invalid two-view scene measurement");
    const auto &a = track.observations[0], &b = track.observations[1];
    RotationTranslationFit fit;
    if (!centres.empty()) {
        const auto &left = centres[a.frame], &right = centres[b.frame];
        fit.baseline = {right.x-left.x,right.y-left.y,right.z-left.z};
        fit.available = std::hypot(fit.baseline.x,fit.baseline.y,fit.baseline.z) > 1e-12;
    }
    return measure_rotation_translation(cameras[a.frame],cameras[b.frame],fit,{a.pixel,b.pixel});
}

SceneBundleValidation validate_scene_bundle_with_two_view_holdout(
    std::span<const RotationCamera> cameras, std::span<const SceneTrack> tracks) {
    if (cameras.size() < 2 || cameras.size() > 15 || tracks.size() > 4096)
        throw std::invalid_argument("Invalid joint validation work budget");
    const RotationCameraSelectionConfig spatial;
    SceneBundleValidation result;
    result.folds.resize(spatial.folds);
    std::vector<SceneTrack> multiview;
    std::vector<std::size_t> multiview_ids;
    for (std::size_t i = 0; i < tracks.size(); ++i) {
        const auto &t = tracks[i];
        if (t.status != SceneTrackStatus::usable)
            continue;
        if (t.observations.size() >= 3) {
            multiview.push_back(t);
            multiview_ids.push_back(i);
            continue;
        }
        if (t.observations.size() != 2)
            throw std::invalid_argument("Invalid scene validation track");
        Point2d anchor{2,2};
        for (const auto &o : t.observations) {
            if (o.frame >= cameras.size() || !cameras[o.frame].original_direction(o.pixel))
                throw std::invalid_argument("Invalid acquired holdout coordinate");
            const auto &k = cameras[o.frame].intrinsics();
            const Point2d normalized{(o.pixel.x+.5)/k.width,(o.pixel.y+.5)/k.height};
            if (std::tie(normalized.x,normalized.y) < std::tie(anchor.x,anchor.y))
                anchor = normalized;
        }
        const auto col = std::min(spatial.columns-1,std::size_t(anchor.x*spatial.columns));
        const auto row = std::min(spatial.rows-1,std::size_t(anchor.y*spatial.rows));
        result.observations.push_back({i,(col+2*row)%spatial.folds,{},{}});
    }
    for (std::size_t fold = 0; fold < result.folds.size(); ++fold) {
        auto &evaluated = result.folds[fold];
        auto training = multiview;
        evaluated.fitting_multiview = multiview.size();
        evaluated.fitting_track_ids = multiview_ids;
        for (const auto &r : result.observations) {
            if (r.fold == fold) {
                ++evaluated.heldout_two_view;
                continue;
            }
            ++evaluated.fitting_two_view;
            training.push_back(tracks[r.track]);
            evaluated.fitting_track_ids.push_back(r.track);
        }
        evaluated.seed = seed_scene_positions(cameras,training);
        evaluated.bundle = refine_scene_bundle(cameras,training,evaluated.seed);
        const auto &bundle = evaluated.bundle;
        const bool candidate = (bundle.improved || bundle.status == "stationary") &&
                               bundle.numerical_rank == bundle.camera_parameters;
        for (auto &r : result.observations) {
            if (r.fold != fold)
                continue;
            r.fixed_rotations = measure_scene_pair(cameras,evaluated.seed.centres,tracks[r.track]);
            if (candidate)
                r.joint = measure_scene_pair(bundle.cameras,bundle.centres,tracks[r.track]);
        }
    }
    return result;
}
} // namespace panorama
