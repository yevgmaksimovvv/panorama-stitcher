#pragma once
#include "panorama/regional_alignment.hpp"
#include <filesystem>
namespace panorama {
void write_regional_alignment(const std::filesystem::path &root, const RgbImage &a, const RgbImage &b,
                              const RegionalPairAlignment &result, const RegionalPairConfig &config);
}
