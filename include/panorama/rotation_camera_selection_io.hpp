#pragma once
#include "panorama/rotation_camera_selection.hpp"
#include <filesystem>
namespace panorama {
// Replays numeric selection and verifies its complete context before creating output.
void write_rotation_camera_selection(const std::filesystem::path &output,
                                     const RotationCameraSelection &selection);
} // namespace panorama
