#pragma once
#include "panorama/projective_lens_bundle.hpp"
#include "panorama/rotation_camera_selection.hpp"
namespace panorama {
enum class SceneGeometryFamily { rotation_pinhole, rotation_division, projective, projective_division };
inline std::string_view scene_geometry_family_name(SceneGeometryFamily f) {
    switch (f) {
    case SceneGeometryFamily::rotation_pinhole:
        return "rotation_pinhole";
    case SceneGeometryFamily::rotation_division:
        return "rotation_division";
    case SceneGeometryFamily::projective:
        return "projective";
    case SceneGeometryFamily::projective_division:
        return "projective_division";
    }
    return "invalid";
}
struct SceneGeometryFold {
    bool qualified = false;
    std::string_view status = "not_processed";
    std::size_t training = 0, validation = 0, tracks = 0, rank = 0, parameters = 0, selected_start = 0;
    double training_cost = -1, validation_loss = -1;
    std::vector<ProjectiveLensSource> sources;
};
struct SceneGeometryScore {
    SceneGeometryFamily family = SceneGeometryFamily::rotation_pinhole;
    bool qualified = false;
    std::size_t parameters = 0;
    double mean_loss = -1, standard_error = -1;
    std::vector<SceneGeometryFold> folds;
};
struct SceneGeometrySelection {
    bool completed = false, available = false;
    std::string_view status = "not_processed";
    RotationCameraSelection
        camera_validation; // Owns the common matching pool, groups and TRAINING-ONLY seeds.
    ProjectiveLensBundleConfig projective_configuration;
    std::array<SceneGeometryScore, 4> candidates;
    std::optional<SceneGeometryFamily> selected;
};
// Same native-pixel predictive error and EXACT SAME whole-track folds for all
// four hypotheses. A planar map can win without calibrating a360camera.
SceneGeometrySelection select_scene_geometry(std::span<const SeriesFrame> frames,
                                             std::span<const SeriesFitMatch> matches, std::size_t reference,
                                             const RotationCameraSelectionConfig &protocol = {},
                                             const RotationCameraConfig &camera = {},
                                             const RotationCameraBundleConfig &rotation = {},
                                             const ProjectiveLensBundleConfig &projective = {});
std::optional<SceneGeometryFamily>
choose_validated_scene_geometry(const std::array<SceneGeometryScore, 4> &scores);
std::uint64_t scene_geometry_selection_fingerprint(const SceneGeometrySelection &selection);
} // namespace panorama
