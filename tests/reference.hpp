#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

// Test-only oracle. Deliberately has no dependency on panorama headers or filters.
namespace reference {
enum class Border { Reflect101, Replicate };
struct Plane {
    std::size_t width = 0;
    std::size_t height = 0;
    std::vector<float> pixels;
};
inline constexpr std::array<std::string_view, 7> names{
    "gray", "gaussian", "sobel_x", "sobel_y", "sobel_magnitude", "sobel_direction", "laplacian"};
using Fields = std::array<Plane, names.size()>;
inline constexpr double field_tolerance = 3e-7;
inline constexpr double angle_tolerance = 5e-7;

Plane correlate(const Plane &input, std::span<const long double> kernel, std::size_t kernel_width,
                std::size_t kernel_height, Border border);
Fields calculate(std::span<const std::uint8_t> rgb, std::size_t width, std::size_t height, double sigma,
                 std::size_t radius, Border border);
Plane read_pfm(const std::filesystem::path &path);
double maximum_error(const Plane &actual, const Plane &expected, const Plane *magnitude = nullptr);
void self_test();
} // namespace reference
