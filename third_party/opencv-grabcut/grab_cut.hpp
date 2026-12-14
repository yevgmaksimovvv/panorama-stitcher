#pragma once
#include <opencv2/core.hpp>

namespace panorama::opencv_port {
// Local build of the tagged OpenCV segmentation kernel, not cv::grabCut.
void grab_cut(cv::InputArray image, cv::InputOutputArray mask, cv::Rect rectangle,
              cv::InputOutputArray background, cv::InputOutputArray foreground,
              int iterations, int mode);
}
