#pragma once
#include "panorama/series_pipeline.hpp"
#include <filesystem>
namespace panorama {
// Diagnostic output, never a panorama. The caller owns/protects the output dir.
void write_series_geometry(const std::filesystem::path &output, std::span<const RgbImage> images,
                           std::span<const std::string_view> names, const SeriesPipelineResult &result,
                           const SeriesPipelineConfig &config);
} // namespace panorama
