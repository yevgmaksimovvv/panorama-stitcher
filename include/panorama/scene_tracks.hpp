#pragma once

#include "panorama/series_refinement.hpp"

namespace panorama {
struct SceneTrackObservation {
    std::size_t frame = 0;
    Point2d pixel{};
    double weight = 1; // Largest incident fitting weight for this actual pixel.
    double pixel_sigma = 1; // Measurement scale in this sensor's pixel units.
};
enum class SceneTrackStatus { usable, conflicting_observations };
struct SceneTrack {
    SceneTrackStatus status = SceneTrackStatus::usable;
    std::vector<SceneTrackObservation> observations; // Exactly one acquired pixel per frame when usable.
    std::size_t source_matches = 0;
};
struct SceneTrackAssembly {
    bool completed = false;
    std::size_t alias_checks = 0, conflict_checks = 0;
    std::vector<SceneTrack> tracks;
    std::vector<std::size_t> match_tracks; // One disposition for every input row, including rejected tracks.
};
// The alias radius is shared with the camera-family validation. An in-frame
// chain of near matches cannot connect two distinct pixels past that radius
// in a physical track. Such components are always exported as conflicts.
SceneTrackAssembly assemble_scene_tracks(std::span<const SeriesFrame> frames,
                                         std::span<const SeriesFitMatch> matches,
                                         double grouping_radius = 3, std::size_t maximum_work = 32'000'000);
} // namespace panorama
