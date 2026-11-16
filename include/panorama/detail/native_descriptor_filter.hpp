#pragma once
#include <array>
#include <cmath>
#include <span>
#include <stdexcept>

namespace panorama::detail {
inline constexpr std::size_t native_descriptor_filter_radius = 3;
// Fixed sigma=1 discrete Gaussian, as used by the feature scale-space and our
// Harris derivative prefilter. A new measurement operator, not a fitted blur.
inline const std::array<double, 7> &native_descriptor_filter_weights() {
    static const auto weights = [] {
        std::array<double, 7> out{};
        double sum = 0;
        for (int i = -3; i <= 3; ++i) sum += out[std::size_t(i + 3)] = std::exp(-.5 * i * i);
        for (auto &value : out) value /= sum;
        return out;
    }();
    return weights;
}
// VALID convolution on an already geometrically corresponding descriptor
// grid. All six extra rows/columns must be actually observed. No padding,
// extrapolation, selective mask, or residual-dependent kernel is allowed.
inline void filter_native_descriptor_grid(std::span<const double> input, std::size_t side,
                                          std::span<double> horizontal, std::span<double> output) {
    if (side < 7 || side > 33 || input.size() != side * side ||
        horizontal.size() != side * (side - 6) || output.size() != (side - 6) * (side - 6))
        throw std::invalid_argument("Invalid native descriptor filtering domain/buffer");
    const auto width = side - 6;
    const auto &weights = native_descriptor_filter_weights();
    for (std::size_t y = 0; y < side; ++y)
        for (std::size_t x = 0; x < width; ++x) {
            double sum = 0;
            for (std::size_t k = 0; k < 7; ++k) sum += weights[k] * input[y * side + x + k];
            horizontal[y * width + x] = sum;
        }
    for (std::size_t y = 0; y < width; ++y)
        for (std::size_t x = 0; x < width; ++x) {
            double sum = 0;
            for (std::size_t k = 0; k < 7; ++k) sum += weights[k] * horizontal[(y + k) * width + x];
            output[y * width + x] = sum;
        }
}
// VALID box mean. The radius is the actual colour measurement support, not
// a blur chosen from a matching residual. The same linear operator is also
// applied to the analytic image derivatives during subpixel refinement.
inline void mean_native_descriptor_grid(std::span<const double> input, std::size_t side, std::size_t radius,
                                        std::span<double> horizontal, std::span<double> output) {
    if (!radius || radius > 15 || side <= 2 * radius || side > 63 || input.size() != side * side ||
        horizontal.size() != side * (side - 2 * radius) ||
        output.size() != (side - 2 * radius) * (side - 2 * radius))
        throw std::invalid_argument("Invalid native colour-mean descriptor domain/buffer");
    const auto width = side - 2 * radius, window = 2 * radius + 1;
    for (std::size_t y = 0; y < side; ++y) {
        double sum = 0;
        for (std::size_t k = 0; k < window; ++k) sum += input[y * side + k];
        for (std::size_t x = 0; x < width; ++x) {
            horizontal[y * width + x] = sum / window;
            if (x + 1 < width) sum += input[y * side + x + window] - input[y * side + x];
        }
    }
    for (std::size_t x = 0; x < width; ++x) {
        double sum = 0;
        for (std::size_t k = 0; k < window; ++k) sum += horizontal[k * width + x];
        for (std::size_t y = 0; y < width; ++y) {
            output[y * width + x] = sum / window;
            if (y + 1 < width) sum += horizontal[(y + window) * width + x] - horizontal[y * width + x];
        }
    }
}
} // namespace panorama::detail
