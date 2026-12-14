#pragma once

#include <array>
#include <optional>
#include <vector>

#include <opencv2/core.hpp>

namespace missing {

using Rotation = cv::Matx33d;

struct PoseAnchor {
    int slot;
    Rotation rotation;
};

inline constexpr std::array trajectoryLabels{"linear", "hermite_so3", "uniform"};

struct RingTrajectory {
    int period;
    double step;
    cv::Vec3d axis;
    Rotation phase;
    std::vector<int> slots;
    std::vector<cv::Vec3d> residuals;
    double maximumChartAngle;
    double spinSignMargin;
    double spinAxisMedianResidualDegrees;
    std::array<Rotation,3> predict(int slot) const;
};

struct ModelChoice {
    int index;
    std::array<double,3> medianDegrees;
    int completedFolds;
};

std::optional<RingTrajectory> fitRing(int period, const std::vector<PoseAnchor>& anchors);
std::optional<ModelChoice> checkTrajectories(int period, const std::vector<PoseAnchor>& anchors);
double angularError(Rotation a, Rotation b);

} // namespace missing
