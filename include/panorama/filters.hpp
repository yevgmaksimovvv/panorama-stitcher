#pragma once

#include "panorama/image.hpp"
#include <cstddef>
#include <vector>

namespace panorama {

enum class BorderMode { Reflect101, Replicate };

struct Kernel {
    std::size_t width;
    std::size_t height;
    std::vector<double> coefficients;
};

[[nodiscard]] std::size_t border_index(std::ptrdiff_t index, std::size_t length, BorderMode mode);
// Correlation uses I(x + dx, y + dy); convolution flips both kernel axes.
[[nodiscard]] FloatImage correlate_2d(const FloatImage& image, const Kernel& kernel,
                                    BorderMode mode = BorderMode::Reflect101);
[[nodiscard]] FloatImage convolve_2d(const FloatImage& image, const Kernel& kernel,
                                   BorderMode mode = BorderMode::Reflect101);
[[nodiscard]] std::vector<double> gaussian_kernel_1d(double sigma, std::size_t radius = 0);
[[nodiscard]] FloatImage gaussian_blur(const FloatImage& image, double sigma,
                                     std::size_t radius = 0,
                                     BorderMode mode = BorderMode::Reflect101);

struct SobelResult {
    FloatImage x;
    FloatImage y;
    FloatImage magnitude;
    FloatImage direction;  // atan2(dy, dx), radians; zero-magnitude direction is undefined.
};

// Kernels are divided by 8: an interior unit ramp has derivative +1.
[[nodiscard]] SobelResult sobel(const FloatImage& image, BorderMode mode = BorderMode::Reflect101);
// Four-neighbour kernel: [[0,1,0],[1,-4,1],[0,1,0]].
[[nodiscard]] FloatImage laplacian(const FloatImage& image, BorderMode mode = BorderMode::Reflect101);

}  // namespace panorama
