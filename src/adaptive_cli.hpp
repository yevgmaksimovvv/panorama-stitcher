#pragma once
#include "panorama/adaptive_alignment.hpp"
#include <filesystem>
namespace panorama {
void write_adaptive_alignment(const std::filesystem::path &root, const RgbImage &a, const RgbImage &b,
                              const AdaptivePairAlignment &result, const AdaptiveAlignmentConfig &config = {});
}
