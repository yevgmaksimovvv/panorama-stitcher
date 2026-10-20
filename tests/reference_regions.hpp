#pragma once
#include <array>
#include <cstdint>
#include <span>
#include <vector>
namespace reference {
std::vector<std::uint32_t> region_partition(std::span<const std::uint8_t> rgb, std::size_t w, std::size_t h,
                                            double sigma, double scale, std::size_t minimum_size);
std::vector<std::uint8_t> hysteresis_oracle(std::span<const float> suppressed, std::size_t w, std::size_t h, double low,
                                            double high);
} // namespace reference
