#pragma once
#include "reference_harris.hpp"
#include <string>
namespace reference {
struct PatchPoint {
    std::size_t x, y;
};
struct PatchVector {
    std::size_t origin;
    std::array<float, 81> values;
    double mean, stddev;
};
struct PatchOracle {
    std::vector<PatchVector> descriptors;
    std::vector<std::pair<std::size_t, std::string>> rejected;
};
PatchOracle normalized_patches(const Plane &image, std::span<const PatchPoint> points, std::size_t radius = 12,
                               double sigma = 1, double floor = 0.01);
struct PatchMatch {
    std::size_t query = 0, train = 0;
    double distance = 0, second = 0, ratio = 0;
    std::string decision = "no_target";
};
std::vector<PatchMatch> sorted_match_oracle(std::span<const std::array<float, 81>> a,
                                            std::span<const std::array<float, 81>> b, double ratio = 0.8,
                                            double max_distance = 0.8);
} // namespace reference
