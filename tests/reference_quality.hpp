#pragma once
#include "reference.hpp"
namespace reference {
using QualityFields = std::array<Plane, 10>;
QualityFields quality(std::span<const std::uint8_t> rgb, std::size_t width, std::size_t height, std::size_t radius = 7,
                      double contrast_floor = 0.015);
void quality_self_test();
using SourceQualityFields = std::array<Plane, 5>;
SourceQualityFields source_quality(const Plane &gray, std::span<const std::uint8_t> observed,
                                   std::span<const std::uint8_t> clipped, std::size_t radius = 7,
                                   std::size_t block = 16, double sigma = 1.2, double minimum_structure = .001);
using SourcePairFields = std::array<Plane, 4>;
SourcePairFields source_pair_quality(const Plane &a, const Plane &b, std::span<const std::uint8_t> observed,
                                     const Plane &noise_a, const Plane &noise_b, std::size_t radius = 7,
                                     double sigma = 1.2);
} // namespace reference
