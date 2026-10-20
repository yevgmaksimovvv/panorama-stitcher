#pragma once
#include "panorama/composition.hpp"
#include <filesystem>
namespace panorama {
RgbImage source_quality_overlay(const PairComposition &result);
void write_source_quality(const std::filesystem::path &root, const PairComposition &result,
                          const CompositionConfig &config);
} // namespace panorama
