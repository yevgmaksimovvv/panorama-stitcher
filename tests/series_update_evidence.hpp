#pragma once
#include "panorama/series_update_guard.hpp"
#include <filesystem>
namespace verification {
void save_series_update_evidence(const std::filesystem::path &output, std::span<const panorama::RgbImage> images,
                                 std::span<const panorama::SeriesEdge> edges,
                                 const panorama::SeriesImageEvidence &pixels, const panorama::SeriesUpdateGuard &guard);
}
