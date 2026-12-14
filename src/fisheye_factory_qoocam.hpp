#pragma once

#include "fisheye_factory_projection.hpp"

namespace panorama::fisheye_cli {

struct FactoryCapture;

struct QooCamCalibration {
    capture_calibration::Calibration optics;
    std::array<capture_calibration::Rotation,2> camera;
};

std::optional<QooCamCalibration> read_qoocam_calibration(const std::filesystem::path &file);
void verify_qoocam_alignment(FactoryCapture &capture,const std::filesystem::path &logs);
void verify_v6_alignment(FactoryCapture &capture,const std::filesystem::path &logs);

}
