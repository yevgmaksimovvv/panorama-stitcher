#pragma once
#include "panorama/reliability.hpp"
#include <filesystem>
namespace panorama {
RgbImage reliability_overlay(const RgbImage &target, const PairReliability &report, bool show_points = false);
RgbImage reliability_stability_overlay(const RgbImage &target, const PairReliability &report);
void write_pair_reliability(const std::filesystem::path &output, const RgbImage &source, const RgbImage &target,
                            const PairAlignment &alignment, const AlignmentConfig &alignment_config = {},
                            const ReliabilityConfig &config = {});
} // namespace panorama
