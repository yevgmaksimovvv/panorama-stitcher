#pragma once
#include "panorama/rotation_camera_initialization.hpp"

namespace panorama {
enum class RotationCameraFamily { pinhole, division };
struct RotationCameraSelectionConfig {
    std::size_t folds = 3, columns = 4, rows = 4;
    double grouping_radius = 3; // Same native-coordinate alias radius as OrientedConfig.
    std::size_t minimum_validation_tracks_per_frame = 8;
    double minimum_validation_hull_fraction = .01;
    std::size_t maximum_group_distance_checks = 32'000'000;
    bool operator==(const RotationCameraSelectionConfig &) const = default;
};
struct RotationCameraTrack {
    std::size_t fold = 0, points = 0, observations = 0;
    Point2d anchor_normalized{};
};
struct RotationCameraFoldFit {
    bool qualified = false;
    std::string_view status = "not_processed";
    std::size_t training_observations = 0, validation_observations = 0, validation_tracks = 0;
    std::size_t numerical_rank = 0, parameters = 0, starts = 0, selected_start = 0;
    double training_cost = -1, validation_loss = -1;
    std::vector<Homography> training_tree, training_seed;
    std::vector<RotationCamera> cameras;
};
struct RotationCameraFamilyScore {
    RotationCameraFamily family = RotationCameraFamily::pinhole;
    bool qualified = false;
    double mean_loss = -1, standard_error = -1;
    std::vector<RotationCameraFoldFit> folds;
};
struct RotationCameraSelection {
    bool completed = false, available = false;
    std::string_view status = "not_processed";
    std::size_t reference = 0, group_distance_checks = 0;
    RotationCameraSelectionConfig configuration;
    RotationCameraConfig camera_configuration;
    RotationCameraBundleConfig bundle_configuration;
    std::vector<SeriesFrame> frames;
    std::vector<SeriesFitMatch> matches;
    std::vector<RotationCameraTrack> tracks;
    std::vector<std::size_t> observation_tracks, observation_folds;
    std::array<RotationCameraFamilyScore, 2> candidates;
    std::optional<RotationCameraFamily> selected;
};
void validate_rotation_camera_selection_config(const RotationCameraSelectionConfig &configuration);
// Simpler qualified family within one SE of the best validation loss:
// https://glmnet.stanford.edu/book/cross-validation.html
std::optional<RotationCameraFamily>
choose_validated_camera_family(const std::array<RotationCameraFamilyScore, 2> &scores);
std::uint64_t rotation_camera_selection_fingerprint(const RotationCameraSelection &selection);
inline std::string_view rotation_camera_family_name(RotationCameraFamily family) {
    return family == RotationCameraFamily::division ? "division" : "pinhole";
}
// Numeric fitting observations ONLY: no RGB, audit outcome or all-data seed is
// accepted by this interface. Exact/shared and <=3px source aliases are grouped
// transitively into whole tracks before spatial fold assignment. All matches
// remain in exactly one validation fold and in the other training folds.
// Each training seed is rebuilt by DLT/tree/projective relaxation from that
// fold's training rows ONLY; both camera families receive the same seeds.
// Compare track-balanced held-out symmetric Huber losses; choose the simpler
// family within one SE of the best fold mean (a selection heuristic, not a CI).
// Descriptor pixel supports can overlap; this is out-of-fit geometry validation
// of a preselected matching pool, NOT independent scenes or an RGB certificate.
RotationCameraSelection
select_rotation_camera_family(std::span<const SeriesFrame> frames, std::span<const SeriesFitMatch> matches,
                              std::size_t reference, const RotationCameraSelectionConfig &configuration = {},
                              const RotationCameraConfig &camera_configuration = {},
                              const RotationCameraBundleConfig &bundle_configuration = {});
} // namespace panorama
