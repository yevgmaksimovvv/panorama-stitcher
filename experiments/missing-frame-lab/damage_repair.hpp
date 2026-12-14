#pragma once

#include <opencv2/core.hpp>

namespace missing {

struct DamageRepair {
    cv::Mat suspect;
    cv::Mat replace;
    cv::Mat appearanceConflict;
    cv::Mat blurSuspect;
};

DamageRepair locateDamage(const cv::Mat& captured, const cv::Mat& donor,
                          const cv::Mat& corroborated, const cv::Mat& domain);
cv::Mat clippedPixels(const cv::Mat& image);

} // namespace missing
