#pragma once
#include "panorama/geometry.hpp"
namespace panorama {
struct RobustHomographyFit {
    Homography initial{}, proposed{};
    bool improved = false;
    double noise_scale = -1, cost_before = -1, cost_after = -1;
    std::vector<double> errors_before, errors_after, weights;
    std::vector<double> accepted_costs;
};
// Fixed fitting observations, estimated MAD noise, positive Cauchy weights,
// weighted normalized DLT and a monotone geometric-cost line search. No image
// reference or acceptance threshold is an input. This only proposes a model;
// all unweighted geometry/image/coverage gates remain mandatory afterwards.
RobustHomographyFit refine_homography_robust(std::span<const PointPair> fitting, const Homography &initial);
} // namespace panorama
