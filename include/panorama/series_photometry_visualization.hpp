#pragma once
#include "panorama/series_photometry.hpp"
#include <filesystem>
namespace panorama {
// Own raster/CSV evidence; output must be new or empty. Refusal never writes
// corrected frames/checkerboard or a final-looking panorama.
void write_series_photometry(const std::filesystem::path &output, std::span<const RgbImage> images,
                             const SeriesPipelineResult &geometry, const SeriesPhotometry &result,
                             const SeriesPhotometryConfig &config = {});
} // namespace panorama
