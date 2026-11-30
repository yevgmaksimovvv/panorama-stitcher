#pragma once

#include "fisheye_factory_projection.hpp"
#include "fisheye_factory_gravity.hpp"
#include "fisheye_nadir_view.hpp"
#include "panorama/fisheye_aperture.hpp"

namespace panorama::fisheye_cli {

struct FactoryCapture {
    capture_calibration::Calibration calibration;
    std::array<RgbImage,2> image;
    std::array<FisheyeAcquiredAperture,2> aperture;
    std::array<capture_calibration::Rotation,2> camera;
    std::uint64_t fingerprint;
};

struct FactoryOrientationAudit {
    std::optional<VerifiedHorizon> horizon;
    std::string_view direction_cue;
};

FactoryOrientationAudit verify_factory_orientation(const FactoryCapture &capture,
    const std::filesystem::path &image, const RgbImage &owners, const std::filesystem::path &logs);

FactoryOrientationAudit verify_factory_gravity(const capture_calibration::FactoryGravity &gravity,
    const std::filesystem::path &image, const std::filesystem::path &logs);

} // namespace panorama::fisheye_cli
