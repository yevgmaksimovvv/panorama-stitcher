#pragma once
#include <filesystem>
namespace panorama {
struct PairComposition;
struct CompositionConfig;
void write_radiometry(const std::filesystem::path &root, const PairComposition &result,
                      const CompositionConfig &config);
} // namespace panorama
