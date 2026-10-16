#include "panorama/filters.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace panorama {

std::size_t border_index(std::ptrdiff_t index, std::size_t length, BorderMode mode) {
    if (length == 0 || length > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max() / 4)) {
        throw std::invalid_argument("Invalid border extent");
    }
    if (mode != BorderMode::Reflect101 && mode != BorderMode::Replicate) {
        throw std::invalid_argument("Unsupported border mode");
    }
    if (length == 1) return 0;
    const auto size = static_cast<std::ptrdiff_t>(length);
    if (mode == BorderMode::Replicate) {
        return static_cast<std::size_t>(std::clamp(index, std::ptrdiff_t{0}, size - 1));
    }
    const auto period = 2 * (size - 1);
    auto position = index % period;
    if (position < 0) position += period;
    return static_cast<std::size_t>(position < size ? position : period - position);
}

namespace {
void validate_kernel(const Kernel& kernel) {
    const auto area = checked_area(kernel.width, kernel.height);
    if (kernel.width % 2 == 0 || kernel.height % 2 == 0 || area != kernel.coefficients.size() ||
        !std::all_of(kernel.coefficients.begin(), kernel.coefficients.end(),
                     [](double value) { return std::isfinite(value); })) {
        throw std::invalid_argument("Kernel must be odd-sized, finite and have the exact buffer size");
    }
}
}  // namespace

FloatImage correlate_2d(const FloatImage& image, const Kernel& kernel, BorderMode mode) {
    validate_kernel(kernel);
    validate_finite(image);
    FloatImage result(image.width(), image.height());
    const auto cx = static_cast<std::ptrdiff_t>(kernel.width / 2);
    const auto cy = static_cast<std::ptrdiff_t>(kernel.height / 2);
    for (std::size_t y = 0; y < image.height(); ++y) {
        for (std::size_t x = 0; x < image.width(); ++x) {
            double sum = 0;
            for (std::size_t ky = 0; ky < kernel.height; ++ky) {
                const auto iy = border_index(static_cast<std::ptrdiff_t>(y) + static_cast<std::ptrdiff_t>(ky) - cy,
                                             image.height(), mode);
                for (std::size_t kx = 0; kx < kernel.width; ++kx) {
                    const auto ix = border_index(static_cast<std::ptrdiff_t>(x) + static_cast<std::ptrdiff_t>(kx) - cx,
                                                 image.width(), mode);
                    sum += image.at(ix, iy) * kernel.coefficients[ky * kernel.width + kx];
                }
            }
            result.at(x, y) = static_cast<float>(sum);
        }
    }
    validate_finite(result);
    return result;
}

FloatImage convolve_2d(const FloatImage& image, const Kernel& kernel, BorderMode mode) {
    validate_kernel(kernel);
    auto flipped = kernel;
    std::reverse(flipped.coefficients.begin(), flipped.coefficients.end());
    return correlate_2d(image, flipped, mode);
}

std::vector<double> gaussian_kernel_1d(double sigma, std::size_t radius) {
    if (!std::isfinite(sigma) || sigma <= 0 || sigma > 1024) {
        throw std::invalid_argument("Gaussian sigma must be finite and in (0, 1024]");
    }
    if (radius == 0) radius = static_cast<std::size_t>(std::ceil(3 * sigma));
    if (radius > 4096) throw std::invalid_argument("Gaussian radius exceeds 4096");
    std::vector<double> kernel(2 * radius + 1);
    for (std::size_t i = 0; i < kernel.size(); ++i) {
        const auto offset = (static_cast<double>(i) - static_cast<double>(radius)) / sigma;
        kernel[i] = std::exp(-0.5 * offset * offset);
    }
    const auto sum = std::accumulate(kernel.begin(), kernel.end(), 0.0);
    for (auto& value : kernel) value /= sum;
    return kernel;
}

FloatImage gaussian_blur(const FloatImage& image, double sigma, std::size_t radius, BorderMode mode) {
    const auto kernel = gaussian_kernel_1d(sigma, radius);
    // Two 1-D passes; no dense KxK neighbourhood is materialized.
    const auto horizontal = correlate_2d(image, Kernel{kernel.size(), 1, kernel}, mode);
    return correlate_2d(horizontal, Kernel{1, kernel.size(), kernel}, mode);
}

SobelResult sobel(const FloatImage& image, BorderMode mode) {
    auto x = correlate_2d(image, Kernel{3, 3, {-0.125, 0, 0.125, -0.25, 0, 0.25, -0.125, 0, 0.125}}, mode);
    auto y = correlate_2d(image, Kernel{3, 3, {-0.125, -0.25, -0.125, 0, 0, 0, 0.125, 0.25, 0.125}}, mode);
    FloatImage magnitude(image.width(), image.height());
    FloatImage direction(image.width(), image.height());
    for (std::size_t i = 0; i < x.pixels().size(); ++i) {
        magnitude.pixels()[i] = std::hypot(x.pixels()[i], y.pixels()[i]);
        direction.pixels()[i] = std::atan2(y.pixels()[i], x.pixels()[i]);
    }
    validate_finite(magnitude);
    validate_finite(direction);
    return {std::move(x), std::move(y), std::move(magnitude), std::move(direction)};
}

FloatImage laplacian(const FloatImage& image, BorderMode mode) {
    return convolve_2d(image, Kernel{3, 3, {0, 1, 0, 1, -4, 1, 0, 1, 0}}, mode);
}

}  // namespace panorama
