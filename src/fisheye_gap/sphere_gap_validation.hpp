#pragma once

#include "sphere_gap.hpp"
#include <nlohmann/json_fwd.hpp>

namespace missing {

inline constexpr std::size_t minimumLocalHoldoutDirections=3;
inline constexpr double minimumLocalEdgeF1=.5;

// Count independent directions with measured copies of the target silhouette.
// Lack of a probe is evidence of missing context, not failure of the predictor.
std::vector<cv::Point> localHoldoutDirections(const GapChart& chart);

struct GapStructureSupport {
    std::size_t enteringContourSamples,representativeControls;
    bool sufficient() const {
        return enteringContourSamples==0 || representativeControls>=minimumLocalHoldoutDirections;
    }
};

// An observed contour entering the hole needs controls that themselves
// contain an entering contour. Copying an equally shaped blank region does
// not test whether a structured edge can be continued.
GapStructureSupport measureStructureSupport(const GapChart& chart);

struct GapToneSupport {
    int observedContrast;
    std::vector<int> controlContrasts;
    std::size_t representativeControls;
    bool sufficient() const {
        constexpr int flatLightnessContrastLab8=12;
        return observedContrast<=flatLightnessContrastLab8 ||
            representativeControls>=minimumLocalHoldoutDirections;
    }
};

// Check the lightness contrast close enough to affect the missing samples.
// Flat controls must not certify a nearby intensity transition merely
// because there is no strong Canny edge touching the first missing cell.
GapToneSupport measureToneSupport(const GapChart& chart);

// Hold out copies of the actual hole silhouette in nearby measured areas.
// The predictor sees only the temporarily masked chart, never these samples.
nlohmann::json probeLocalGeneralization(const GapChart& chart,const GapPredictor& predictor);

// Diagnostic optical review also reports the median. It cannot change the
// existing p90 test or authorize a full-sphere export.
nlohmann::json reviewOpticalPrediction(const cv::Mat& wanted,const cv::Mat& estimate,const cv::Mat& mask);
bool passesLocalQuality(const nlohmann::json& check);
nlohmann::json probeGapCollar(const GapChart& chart,const GapPredictor& predictor,const cv::Mat& originalPrediction);

} // namespace missing
