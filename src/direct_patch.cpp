#include "panorama/detail/direct_patch.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace panorama::detail {
namespace {
template <bool Footprint>
DirectPatchLinearization
linearize_patch(const FloatImage &target, const CanonicalPatch &source, const std::array<Point2d, 81> &points,
                const Homography &h, const std::array<Homography, 8> &derivatives, bool need_jacobian,
                double minimum_stddev, double margin, std::size_t maximum_target_pixels, Point2d step) {
    if constexpr (Footprint)
        if (!std::isfinite(step.x) || !std::isfinite(step.y) || step.x <= 0 || step.y <= 0 || step.x > 4 ||
            step.y > 4)
            throw std::invalid_argument("Invalid direct footprint quadrature spacing");
    if (!maximum_target_pixels || maximum_target_pixels > 32'000'000 || target.width() < 2 ||
        target.height() < 2 || target.pixels().size() > maximum_target_pixels ||
        !std::isfinite(minimum_stddev) || minimum_stddev <= 0 || minimum_stddev > .5 ||
        !std::isfinite(margin) || margin < 0 || margin > 32)
        throw std::invalid_argument("Invalid direct patch configuration");
    double matrix_scale = 0, source_energy = 0, source_mean = 0;
    for (auto v : h) {
        if (!std::isfinite(v))
            throw std::invalid_argument("Nonfinite direct patch mapping");
        matrix_scale = std::max(matrix_scale, std::abs(v));
    }
    if (matrix_scale == 0)
        throw std::invalid_argument("Zero direct patch mapping");
    if (need_jacobian)
        for (const auto &d : derivatives)
            for (auto v : d)
                if (!std::isfinite(v))
                    throw std::invalid_argument("Nonfinite direct patch derivative");
    for (auto v : source.values) {
        if (!std::isfinite(v))
            throw std::invalid_argument("Invalid direct source sample");
        source_energy += double(v) * v;
        source_mean += v;
    }
    if (std::abs(source_energy - 1) > .001 || std::abs(source_mean) > .001)
        throw std::invalid_argument("Direct source patch must be zero-mean/unit-L2");
    DirectPatchLinearization out;
    std::array<double, 81> values{};
    std::array<std::array<double, 8>, 81> intensity_jacobian{};
    const auto pixels = target.pixels();
    const auto width = target.width(), height = target.height();
    const double sx = (width - 1) / 2., sy = (height - 1) / 2.;
    double mean = 0;
    for (std::size_t i = 0; i < 81; ++i) {
        constexpr int extent = Footprint ? 1 : 0;
        constexpr std::array<double, 3> weights{.25, .5, .25};
        double average = 0;
        for (int ky = -extent; ky <= extent; ++ky)
            for (int kx = -extent; kx <= extent; ++kx) {
                auto p = points[i];
                double weight = 1;
                if constexpr (Footprint) {
                    p.x += kx * step.x;
                    p.y += ky * step.y;
                    weight = weights[std::size_t(kx + 1)] * weights[std::size_t(ky + 1)];
                }
                if (!std::isfinite(p.x) || !std::isfinite(p.y))
                    throw std::invalid_argument("Invalid direct source location");
                const double w = h[6] * p.x + h[7] * p.y + h[8];
                if (!std::isfinite(w) || std::abs(w) < 1e-12 * matrix_scale)
                    return out;
                const double nx = (h[0] * p.x + h[1] * p.y + h[2]) / w,
                             ny = (h[3] * p.x + h[4] * p.y + h[5]) / w;
                const double x = (nx + 1) * sx, y = (ny + 1) * sy;
                if (!std::isfinite(x) || !std::isfinite(y) || x < margin || y < margin ||
                    x > width - 1 - margin || y > height - 1 - margin)
                    return out;
                const auto x0 = std::size_t(x), y0 = std::size_t(y), x1 = std::min(width - 1, x0 + 1),
                           y1 = std::min(height - 1, y0 + 1);
                const double u = x - x0, v = y - y0;
                const double a = pixels[y0 * width + x0], b = pixels[y0 * width + x1],
                             c = pixels[y1 * width + x0], d = pixels[y1 * width + x1];
                const double value = (1 - u) * (1 - v) * a + u * (1 - v) * b + (1 - u) * v * c + u * v * d;
                if (!std::isfinite(value) || value < 0 || value > 1)
                    throw std::invalid_argument("Invalid direct target luminance");
                average += weight * value;
                if (!need_jacobian)
                    continue;
                const double gx = (1 - v) * (b - a) + v * (d - c), gy = (1 - u) * (c - a) + u * (d - b);
                for (std::size_t k = 0; k < 8; ++k) {
                    const auto &dh = derivatives[k];
                    const double dx = dh[0] * p.x + dh[1] * p.y + dh[2],
                                 dy = dh[3] * p.x + dh[4] * p.y + dh[5],
                                 dw = dh[6] * p.x + dh[7] * p.y + dh[8];
                    intensity_jacobian[i][k] +=
                        weight * (gx * sx * (dx - nx * dw) / w + gy * sy * (dy - ny * dw) / w);
                }
            }
        values[i] = average;
        mean += average;
    }
    mean /= 81;
    double squared = 0;
    for (auto value : values)
        squared += (value - mean) * (value - mean);
    out.target_stddev = std::sqrt(squared / 81);
    if (out.target_stddev < minimum_stddev)
        return out;
    const double norm = std::sqrt(squared);
    std::array<double, 8> mean_derivative{}, projection{};
    if (need_jacobian)
        for (std::size_t i = 0; i < 81; ++i)
            for (std::size_t k = 0; k < 8; ++k) {
                mean_derivative[k] += intensity_jacobian[i][k] / 81;
                projection[k] += (values[i] - mean) / norm * intensity_jacobian[i][k];
            }
    out.squared_distance = 0;
    for (std::size_t i = 0; i < 81; ++i) {
        const double normalized = (values[i] - mean) / norm;
        out.residuals[i] = normalized - source.values[i];
        out.squared_distance += out.residuals[i] * out.residuals[i];
        if (need_jacobian)
            for (std::size_t k = 0; k < 8; ++k)
                out.jacobian[i][k] =
                    (intensity_jacobian[i][k] - mean_derivative[k] - normalized * projection[k]) / norm;
    }
    out.observed = true;
    return out;
}
} // namespace
DirectPatchLinearization linearize_direct_patch(const FloatImage &target, const CanonicalPatch &source,
                                                const std::array<Point2d, 81> &points, const Homography &h,
                                                const std::array<Homography, 8> &derivatives,
                                                bool need_jacobian, double minimum_stddev, double margin,
                                                std::size_t maximum) {
    return linearize_patch<false>(target, source, points, h, derivatives, need_jacobian, minimum_stddev,
                                  margin, maximum, {});
}
DirectPatchLinearization
linearize_footprint_direct_patch(const FloatImage &target, const CanonicalPatch &source,
                                 const std::array<Point2d, 81> &points, Point2d step, const Homography &h,
                                 const std::array<Homography, 8> &derivatives, bool need_jacobian,
                                 double minimum_stddev, double margin, std::size_t maximum) {
    return linearize_patch<true>(target, source, points, h, derivatives, need_jacobian, minimum_stddev,
                                 margin, maximum, step);
}
} // namespace panorama::detail
