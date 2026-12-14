#pragma once
#include "sphere_gap.hpp"
#include <nlohmann/json.hpp>

namespace missing {
// Structural analogies are synthetic. They never add a photographed ray.
inline constexpr double repeatBlendDegrees = 2. * supportedInteriorDepthDegrees;
struct RepeatPreview {
    cv::Mat rgba, synthetic, sourcePixels, weights;
    nlohmann::json components;
    cv::Mat aligned{}, alignedMask{}, taps{};
};
RepeatPreview proposePlanarRepeats(const cv::Mat &strict, const cv::Mat &observed, const cv::Mat &baseline,
                                   const std::vector<SphereHole> &holes, bool refine=false);
} // namespace missing
