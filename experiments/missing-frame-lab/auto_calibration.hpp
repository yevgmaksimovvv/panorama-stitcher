#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json_fwd.hpp>
#include <opencv2/core.hpp>

#include "panorama/fisheye_rotation.hpp"

namespace missing {

struct Survivor {
    int slot;
    std::filesystem::path jpeg;
    cv::Mat rgb;
    std::optional<std::string> captured;
    std::optional<cv::Matx33d> cameraToWorld;
};

struct Calibration {
    std::vector<Survivor> views;
    panorama::FisheyeProjection projection;
    double focalPerShortSide;
    std::size_t reference;
    std::vector<panorama::FisheyePairEvidence> controls;
    bool consistentCaptureOrder;
};

Calibration calibrate(const nlohmann::json& manifest, const std::filesystem::path& directory);
nlohmann::json calibrationEvidence(const Calibration& calibration);

} // namespace missing
