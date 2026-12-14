#pragma once

#include <functional>
#include <optional>
#include <vector>

#include <opencv2/core.hpp>

namespace missing {

struct SphereHole {
    std::vector<cv::Point> pixels;
    cv::Vec3d direction;
    double radiusDegrees;
    double minimumPitch;
    double maximumPitch;
    bool wraps;
    bool zenith;
    bool nadir;
};

struct GapChart {
    cv::Mat pixels, observed;
    cv::Mat targetShape;
    std::vector<cv::Point2f> targets;
    double maxMissingDepthDegrees;
    double boundaryObservedFraction;
    double nearContextChromaDeviation;
    bool touchesUncertainContext=false;
};

using GapPredictor=std::function<cv::Mat(const cv::Mat&,const cv::Mat&)>;

inline constexpr double tangentChartRadiusLimitDegrees=30.;
inline constexpr double supportedInteriorDepthDegrees=3.;
inline constexpr double minimumSurroundingSupport=.9;
inline constexpr double maximumContextChromaShiftLab8=12.;

std::vector<SphereHole> sphereHoles(const cv::Mat& mask);
std::optional<GapChart> makeGapChart(const SphereHole& hole,const cv::Mat& bgr,const cv::Mat& observed,
                                     const cv::Mat& uncertain={});
std::optional<GapChart> makeComponentCompletionChart(const SphereHole& hole,const cv::Mat& bgr,
                                                      const cv::Mat& observed);
void compositeGap(const SphereHole& hole,const GapChart& chart,const GapPredictor& predictor,cv::Mat& rgba);
cv::Mat makePerspectiveView(const cv::Mat& sphere,double yaw,double pitch,double fieldOfView);
cv::Mat angularDisk(cv::Size size,double yaw,double pitch,double radius);
cv::Mat rotateObservedSphere(const cv::Mat& reference,const cv::Matx33d& referenceFromTarget,
                            cv::Size targetSize);

} // namespace missing
