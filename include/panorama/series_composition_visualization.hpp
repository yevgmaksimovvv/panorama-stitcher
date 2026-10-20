#pragma once
#include "panorama/series_composition.hpp"
#include <filesystem>
namespace panorama {
// Runtime images and machine-readable original-source provenance, not a report.
// Refusal never writes planar-panorama.png. Output must be new or empty.
void write_series_composition(const std::filesystem::path &output, const SeriesComposition &result,
                              std::size_t original_frames, const SeriesCompositionConfig &config = {});
} // namespace panorama
