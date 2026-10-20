#include "reference_direct_patch.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace reference {
DirectPatchOracle direct_patch_oracle(std::size_t width, std::size_t height, std::span<const float> pixels,
                                      const std::array<float, 81> &source,
                                      const std::array<std::array<double, 2>, 81> &points,
                                      const std::array<double, 9> &mapping,
                                      const std::array<std::array<double, 9>, 8> &derivatives) {
    if (width < 2 || height < 2 || pixels.size() != width * height)
        throw std::invalid_argument("Invalid independent patch image");
    const auto residual = [&](const std::array<long double, 9> &h) {
        std::array<long double, 81> values;
        long double mean = 0, squared = 0;
        for (std::size_t i = 0; i < 81; ++i) {
            const long double px = points[i][0], py = points[i][1], den = h[6] * px + h[7] * py + h[8];
            if (std::abs(den) < 1e-25L)
                throw std::runtime_error("Unbounded reference patch");
            const long double x = ((h[0] * px + h[1] * py + h[2]) / den + 1) * (width - 1) / 2;
            const long double y = ((h[3] * px + h[4] * py + h[5]) / den + 1) * (height - 1) / 2;
            if (x < 0 || y < 0 || x > width - 1 || y > height - 1)
                throw std::runtime_error("Reference patch outside image");
            const auto a = std::size_t(std::floor(x)), b = std::size_t(std::floor(y)), aa = std::min(width - 1, a + 1),
                       bb = std::min(height - 1, b + 1);
            const long double u = x - a, v = y - b;
            values[i] = (1 - u) * (1 - v) * pixels[b * width + a] + u * (1 - v) * pixels[b * width + aa] +
                        (1 - u) * v * pixels[bb * width + a] + u * v * pixels[bb * width + aa];
            mean += values[i];
        }
        mean /= 81;
        for (auto value : values)
            squared += (value - mean) * (value - mean);
        if (squared < 1e-20L)
            throw std::runtime_error("Flat independent patch");
        for (std::size_t i = 0; i < 81; ++i)
            values[i] = (values[i] - mean) / std::sqrt(squared) - source[i];
        return values;
    };
    std::array<long double, 9> h;
    std::copy(mapping.begin(), mapping.end(), h.begin());
    DirectPatchOracle out;
    const auto zero = residual(h);
    for (std::size_t i = 0; i < 81; ++i)
        out.residuals[i] = double(zero[i]);
    constexpr long double epsilon = 1e-7L;
    for (std::size_t k = 0; k < 8; ++k) {
        auto plus = h, minus = h;
        for (std::size_t j = 0; j < 9; ++j) {
            plus[j] += epsilon * derivatives[k][j];
            minus[j] -= epsilon * derivatives[k][j];
        }
        const auto a = residual(plus), b = residual(minus);
        for (std::size_t i = 0; i < 81; ++i)
            out.jacobian[i][k] = double((a[i] - b[i]) / (2 * epsilon));
    }
    return out;
}
} // namespace reference
