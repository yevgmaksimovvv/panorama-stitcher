#pragma once

#include "panorama/fisheye_rotation.hpp"

#include <opencv2/core.hpp>

namespace preview {

struct Filled {
    cv::Mat boundary, contour, texture;
    cv::Mat guide, uncertainty;
    unsigned tangentCharts=0, flatTextureCharts=0, textureFallbacks=0, linkedContours=0;
};

Filled fill(const cv::Mat& strictBgr,const cv::Mat& observed,const cv::Mat& holes,
            const std::optional<panorama::FisheyeSensor>& lens);
unsigned continueVisibleContours(const cv::Mat& bgr,const cv::Mat& observed,cv::Mat& guided,cv::Mat& guideMask);
// Join unambiguous measured boundaries with endpoint position and tangent.
enum class BoundaryInterpolation { Hermite, Chord, SharedQuadratic };
unsigned continueBoundaryTangents(const cv::Mat& bgr,const cv::Mat& observed,
                                  cv::Mat& guided,cv::Mat& guideMask,
                                  BoundaryInterpolation interpolation=BoundaryInterpolation::Hermite);

} // namespace preview
