#pragma once
#include "panorama/native_image_geometry.hpp"
#include <filesystem>
namespace panorama {
void write_native_image_geometry(const std::filesystem::path &root, std::span<const RgbImage> originals,
                                 std::span<const Homography> poses, const NativeImageGeometryAudit &audit,
                                 const NativeImageGeometryConfig &config = {}, bool previews = true);
} // namespace panorama
