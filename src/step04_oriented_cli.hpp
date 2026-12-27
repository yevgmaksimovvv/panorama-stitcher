#pragma once
#include "panorama/oriented_matching.hpp"
#include <filesystem>
#include <iosfwd>
namespace panorama {
struct OrientedPair {
    OrientedFeatures left, right;
    OrientedMatches matching;
};
struct OrientedPairView {
    const OrientedFeatures &left, &right;
    const OrientedMatches &matching;
};
OrientedPair analyze_oriented_pair(const RgbImage &left, const RgbImage &right, const OrientedConfig &config = {},
                                   const MatchConfig &matching = {});
void write_oriented_pair(const std::filesystem::path &directory, const RgbImage &left, const RgbImage &right,
                         OrientedPairView result, const OrientedConfig &config = {},
                         const MatchConfig &matching = {});
int run_step04_oriented(std::span<const std::string_view> argv, std::ostream &out, std::ostream &err);
} // namespace panorama
