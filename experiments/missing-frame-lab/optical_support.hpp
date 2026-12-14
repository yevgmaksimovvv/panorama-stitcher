#pragma once

#include "panorama/fisheye_aperture.hpp"

#include <nlohmann/json_fwd.hpp>
#include <opencv2/core.hpp>
#include <span>

namespace missing {

using Aperture = panorama::FisheyeAcquiredAperture;

std::optional<Aperture> measureSupport(const cv::Mat& bgr);
std::optional<Aperture> inferSupport(cv::Size size, std::span<const Aperture> sensors);
nlohmann::json supportEvidence(const Aperture& support);
Aperture readSupport(const nlohmann::json& evidence);

} // namespace missing
