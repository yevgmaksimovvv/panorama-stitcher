#pragma once
#include <opencv2/core.hpp>

namespace panorama::vendor::opencv_ecc {
// Align one single-channel image with another. map is a contiguous 2x3
// CV_32F inverse mapping from template coordinates to input coordinates.
double align_affine(const cv::Mat& reference, const cv::Mat& input, cv::Mat& map,
                    cv::TermCriteria criteria, const cv::Mat& input_mask, int gaussian_size=5);
}
