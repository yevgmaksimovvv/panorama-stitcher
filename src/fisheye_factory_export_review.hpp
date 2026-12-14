#pragma once

#include <filesystem>
#include <optional>
#include <opencv2/core.hpp>

namespace panorama::fisheye_cli {
struct FactoryCapture;
struct FactoryRingAlignment;

namespace export_review {
struct CorrelationWindow {
    int radius;
    int search;
    double minimum_score;
    double minimum_separation;
};
// Both template centres must have complete observed support in the supplied
// mask. The reverse search must return to the original location within 1 px.
std::optional<cv::Point> reciprocal_match(const cv::Mat& first,const cv::Mat& second,
    const cv::Mat& safe_centres,cv::Point centre,CorrelationWindow window);
// All charts use the same local angular coordinates. The mask certifies the
// complete template footprint at each nonzero centre in all three images.
struct Landmark {
    cv::Point other_sensor;
    cv::Point export_from_first;
    cv::Point export_from_second;
};
std::optional<Landmark> measure(const cv::Mat& first, const cv::Mat& second, const cv::Mat& encoded,
                                const cv::Mat& safe_centres, cv::Point centre);
}

void write_factory_export_landmarks(const std::filesystem::path& directory, const FactoryCapture& capture,
                                    const FactoryRingAlignment* selected);
}
