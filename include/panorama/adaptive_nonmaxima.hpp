#pragma once
#include "panorama/harris.hpp"
#include <span>

namespace panorama {
struct AdaptiveNonmaxConfig {
    std::size_t maximum_points = 600;
    std::size_t maximum_candidates = 250'000, maximum_node_visits = 32'000'000;
};
struct AdaptiveNonmaxResult {
    bool completed = false;
    std::string_view status = "not_processed";
    std::size_t node_visits = 0;
    // Input order; infinity means no sufficiently stronger neighbour. -1 is
    // uncomputed on explicit work-budget exhaustion, never a zero radius.
    std::vector<double> radius_squared;
    std::vector<std::size_t> selected_input_indices;
    std::vector<Keypoint> points;
};
// Brown/Szeliski/Winder, CVPR 2005, section 3:
// https://www.microsoft.com/en-us/research/wp-content/uploads/2005/06/cvpr05.pdf
// r_i=min distance(i,j) with f_i < (9/10) f_j. We use ORIGINAL Harris R,
// not the paper's harmonic-mean response. 10*f_i < 9*f_j is an exact
// comparison of finite float scores in double, including the strict boundary.
// Own augmented balanced kd-tree; no approximate neighbours or score cutoff.
// Equal radii use response descending, then (y,x). This deterministic tie rule
// does not promise uniform coverage for a flat equal-response candidate set.
AdaptiveNonmaxResult select_adaptive_nonmaxima(std::span<const Keypoint> candidates,
                                               const AdaptiveNonmaxConfig &configuration = {});
} // namespace panorama
