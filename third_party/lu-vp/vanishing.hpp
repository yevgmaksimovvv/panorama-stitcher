#pragma once
#include <array>
#include <opencv2/core.hpp>
#include <optional>
#include <span>

namespace panorama::vendor::lu_vp {
struct OrthogonalFrame {
    std::array<cv::Vec3d, 3> axes;
    std::array<int, 3> supporting_lines;
};
// Coordinates and focal length refer to a calibrated perspective chart.
std::optional<OrthogonalFrame> estimate(std::span<const cv::Vec4f> segments, cv::Point2d principal,
                                        double focal);
} // namespace panorama::vendor::lu_vp
