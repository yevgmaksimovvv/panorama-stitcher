#pragma once

#include <opencv2/core.hpp>
#include <nlohmann/json_fwd.hpp>

namespace missing {

// Both predictions use only reliable appearance outside the lens margin.
// The second additionally withholds a band of measured context.
// A successful change is a diagnostic hypothesis, never an observation.
struct RimShapeResult {
    cv::Mat preview;
    cv::Mat changed;
};

double measuredPeakNoise(const cv::Mat& wanted,const cv::Mat& estimated,const cv::Mat& holdout);
RimShapeResult proposeRimShape(const cv::Mat& measured,const cv::Mat& prior,
                              const cv::Mat& wider,const cv::Mat& component,
                              double heldoutNoise,nlohmann::json& evidence);

} // namespace missing
