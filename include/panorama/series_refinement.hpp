#pragma once
#include "panorama/series_graph.hpp"
namespace panorama {
struct SeriesFitMatch {
    std::size_t source = 0, target = 0;
    PointPair points;
    double weight = 1;
};
struct SeriesRefinementConfig {
    std::size_t maximum_iterations = 30, maximum_damping_trials = 8, maximum_matches = 100000;
    double huber_pixels = 1.5, initial_damping = 1e-3, maximum_increment = .1;
    // Explicit native opt-in; working-resolution defaults and positional
    // initialization of the pre-existing parameters remain unchanged.
    std::size_t maximum_image_pixels = 8'000'000, maximum_total_pixels = 120'000'000;
};
struct SeriesRefinementStep {
    std::size_t iteration = 0, damping_trial = 0;
    double damping = 0, cost = 0, increment = 0;
    bool accepted = false;
};
struct SeriesRefinement {
    // A fitting proposal is NOT permission to publish a final panorama.
    bool improved_fit = false, converged = false;
    std::string_view status = "not_processed";
    std::size_t reference = 0, parameters = 0, matches = 0, accepted_steps = 0;
    double initial_cost = -1, final_cost = -1;
    std::vector<Homography> initial, proposed;
    std::vector<SeriesRefinementStep> steps;
};
std::vector<SeriesFitMatch> collect_series_fit_matches(const SeriesAlignment &alignment);
SeriesRefinement refine_series_projective(std::span<const SeriesFrame> frames,
                                          std::span<const SeriesFitMatch> matches,
                                          std::span<const Homography> initial, std::size_t reference,
                                          const SeriesRefinementConfig &config = {});
} // namespace panorama
