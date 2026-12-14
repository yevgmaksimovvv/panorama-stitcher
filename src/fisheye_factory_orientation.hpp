#pragma once

#include "fisheye_factory_projection.hpp"
#include "fisheye_factory_gravity.hpp"
#include "fisheye_factory_geometry.hpp"
#include "fisheye_nadir_view.hpp"
#include "fisheye_factory_aperture.hpp"
#include "panorama/fisheye_aperture.hpp"

namespace panorama::fisheye_cli {

struct FactoryCapture {
    capture_calibration::Calibration calibration;
    std::array<RgbImage,2> image;
    std::array<FisheyeAcquiredAperture,2> aperture;
    std::array<capture_calibration::Rotation,2> camera;
    std::uint64_t fingerprint;
    std::optional<FactoryInnerDisk> inner_disk{};
};

struct FactoryOrientationAudit {
    std::optional<VerifiedHorizon> horizon;
    std::string_view direction_cue;
};

struct PackedOrientationAudit {
    std::optional<VerifiedHorizon> horizon;
    std::string_view status;
};

PackedOrientationAudit review_packed_orientation(const std::filesystem::path& directory,
    std::span<const std::uint8_t> selected_png,const RgbImage& owners,
    std::span<const RgbImage* const> sources,const SeamSourceProjection& project);

FactoryOrientationAudit verify_factory_orientation(const FactoryCapture &capture,
    const std::filesystem::path &image, const RgbImage &owners, const std::filesystem::path &logs);

FactoryOrientationAudit verify_factory_gravity(const capture_calibration::FactoryGravity &gravity,
    const std::filesystem::path &image, const std::filesystem::path &logs,
    bool allow_visual_inclination=false);

FactoryOrientationAudit verify_factory_photo_posture(const std::filesystem::path &original,const FactoryCapture &capture,
    const std::filesystem::path &image,const RgbImage &owners,const std::filesystem::path &logs);

} // namespace panorama::fisheye_cli
