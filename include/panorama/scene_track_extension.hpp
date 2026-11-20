#pragma once

#include "panorama/native_image_geometry.hpp"
#include "panorama/scene_tracks.hpp"

namespace panorama {
struct SceneTrackExtensionAttempt {
    std::size_t track = 0, third_frame = 0;
    std::array<NativeGeometryObservation,2> measurements;
    double agreement_px = -1;
    std::string_view status = "not_processed";
};
struct SceneTrackExtension {
    double reservation_radius_px = 0, maximum_target_agreement_px = 0;
    std::vector<SeriesFitMatch> added;
    std::vector<SceneTrackExtensionAttempt> attempts;
};

// Only ordered third views adjacent to either frame in a two-view track.
// Both original patches must independently find the same acquired point
// using the unchanged native gates. A proposed third measurement must stay
// outside the planned source-Harris audit centres on all three originals.
// Retains refused attempts, including physically absent third views.
SceneTrackExtension extend_ordered_scene_tracks(
    std::span<const RgbImage> originals, std::span<const RotationCamera> cameras,
    std::span<const SceneTrack> tracks, const NativeImageGeometryConfig &audit_config,
    const std::function<void(std::size_t,std::size_t)> &progress = {});

struct SceneTripletAttempt {
    std::size_t previous = 0, middle = 0, next = 0;
    NativeGeometryObservation to_previous, to_next;
    std::optional<NativeGeometryObservation> cross_check; // Previous -> next, starts from the measured previous pixel.
    double closure_error_px = -1;
    std::string_view status = "not_processed";
};
struct SceneTripletDiscovery {
    double reservation_radius_px = 0, maximum_closure_error_px = 0;
    std::vector<SeriesFitMatch> added;
    std::vector<SceneTripletAttempt> attempts;
};

// Select an original middle-frame corner in each native cell with physically
// acquired centre rays in both adjacent frames. All three RGB pair
// measurements must pass. Two routes to the last frame must agree, and
// all measured centres must respect the ordinary RGB audit reservations.
// A failed triplet contributes no pair rows.
SceneTripletDiscovery discover_ordered_scene_triplets(
    std::span<const RgbImage> originals, std::span<const RotationCamera> cameras,
    const NativeImageGeometryConfig &audit_config,
    const std::function<void(std::size_t,std::size_t)> &progress = {});
} // namespace panorama
