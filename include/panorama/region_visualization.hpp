#pragma once
#include "panorama/regions.hpp"
#include <filesystem>
namespace panorama {
RgbImage contour_overlay(const RgbImage &image, const RegionAnalysis &analysis);
RgbImage region_overlay(const RgbImage &image, const RegionMap &map);
RgbImage association_overlay(const RgbImage &a, const RgbImage &b, const RegionGuidance &guidance);
RgbImage protected_overlay(const RgbImage &panorama, const RegionGuidance &guidance);
void write_region_analysis(const std::filesystem::path &root, const RgbImage &image, const RegionAnalysis &analysis);
void write_region_guidance(const std::filesystem::path &root, const RgbImage &a, const RgbImage &b,
                           const RgbImage &panorama, const RegionGuidance &guidance);
} // namespace panorama
