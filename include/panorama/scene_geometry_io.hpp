#pragma once
#include "panorama/scene_geometry_review.hpp"
#include "panorama/scene_geometry_selection.hpp"
#include <filesystem>
namespace panorama {
void write_scene_geometry_selection(const std::filesystem::path &output,
                                    const SceneGeometrySelection &selection);
void write_scene_geometry_review(const std::filesystem::path &output, std::span<const RgbImage> images,
                                 const SceneGeometryReview &review);
} // namespace panorama
