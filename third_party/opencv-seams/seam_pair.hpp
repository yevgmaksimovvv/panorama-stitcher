#pragma once
#include <opencv2/core.hpp>

namespace panorama::vendor::opencv_seams {
// Select pixels for the donor in a pair of equally positioned colour charts.
// Returning zero retains the original. Masks describe acquired samples.
cv::Mat propose_colour_seam(const cv::Mat &original,const cv::Mat &donor,
                            const cv::Mat &original_support,const cv::Mat &donor_support);
}
