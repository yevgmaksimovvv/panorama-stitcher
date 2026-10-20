#pragma once
#include "reference.hpp"
namespace reference {
using HarrisFields = std::array<Plane, 5>;
Plane harris_luminance(std::span<const std::uint8_t> rgb, std::size_t width, std::size_t height);
HarrisFields harris(const Plane &gray, double pre_sigma = 1, double tensor_sigma = 1.6, double k = 0.04);
struct InterestPoint {
    std::size_t x, y;
    float response;
};
struct NmsSettings {
    std::size_t radius = 5, border = 9, maximum_points = 400;
    double relative_threshold = 0.01, absolute_threshold = 1e-12;
};
struct Suppression {
    Plane candidates, maxima;
    std::vector<InterestPoint> points;
    std::size_t candidate_count = 0, maximum_count = 0;
    double peak = 0, threshold = 0;
};
Suppression brute_nms(const Plane &response, const NmsSettings &config = {});
} // namespace reference
