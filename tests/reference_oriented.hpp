#pragma once
#include "reference.hpp"
#include <optional>
#include <string>
namespace reference {
Plane oriented_gaussian(const Plane &image, double sigma);
Plane pyramid_oracle(const Plane &image, double scale);
std::vector<double> orientation_oracle(std::span<const float> gx, std::span<const float> gy, std::size_t width,
                                       std::size_t height, std::size_t x, std::size_t y, std::size_t radius = 12,
                                       std::size_t maximum = 2);
struct CanonicalOracle {
    std::array<float, 81> values{};
    double mean = 0, stddev = 0;
};
std::optional<CanonicalOracle> canonical_oracle(const Plane &image, double x, double y, double angle,
                                                std::size_t radius = 12, double floor = 0.01);
struct GroupVector {
    std::size_t group;
    std::array<float, 81> values;
};
struct GroupProposal {
    std::size_t query = 0, train = 0, left = 0, right = 0;
    double distance = 0, second = 0, ratio = 0;
    std::string decision = "no_target";
};
std::vector<GroupProposal> group_matching_oracle(std::size_t groups_a, std::span<const GroupVector> a,
                                                 std::size_t groups_b, std::span<const GroupVector> b,
                                                 double ratio = 0.8, double maximum = 0.8);
} // namespace reference
