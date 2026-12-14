#pragma once

#include "sphere_gap.hpp"
#include <nlohmann/json_fwd.hpp>

namespace missing {

cv::Mat predictGapTexture(const cv::Mat& pixels,const cv::Mat& observed);
cv::Mat predictGapContour(const cv::Mat& pixels,const cv::Mat& observed);
cv::Mat predictGapTextureColourFusion(const cv::Mat& pixels,const cv::Mat& observed);

// True only when the alternative has no observed colour or edge regression
// in any independent same-shape test and improves colour in at least one.
bool chooseGapFusion(const GapChart& chart,nlohmann::json& evidence);

} // namespace missing
