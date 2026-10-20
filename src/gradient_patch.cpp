#include "panorama/detail/gradient_patch.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace panorama::detail {
namespace {
struct Sample {
    double value, dx, dy;
};
std::optional<Sample> sample(const FloatImage &im, double x, double y) {
    // sigma=1 Gaussian radius 3 + Sobel radius 1. No reflected padding is
    // allowed to masquerade as an observed image gradient.
    if (im.width() < 9 || im.height() < 9 || !std::isfinite(x) || !std::isfinite(y) || x < 4 || y < 4 ||
        x > im.width() - 5 || y > im.height() - 5)
        return {};
    const auto ix = std::size_t(x), iy = std::size_t(y);
    const auto u = x - ix, v = y - iy;
    const auto p = im.pixels();
    const double a = p[iy * im.width() + ix], b = p[iy * im.width() + ix + 1],
                 c = p[(iy + 1) * im.width() + ix], d = p[(iy + 1) * im.width() + ix + 1];
    if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c) || !std::isfinite(d))
        throw std::invalid_argument("Nonfinite direct gradient pixels");
    return Sample{std::lerp(std::lerp(a, b, u), std::lerp(c, d, u), v), (1 - v) * (b - a) + v * (d - c),
                  (1 - u) * (c - a) + u * (d - b)};
}
void validate(const GradientPlanes &g) {
    if (g.x.width() != g.y.width() || g.x.height() != g.y.height() || g.x.pixels().size() > 32'000'000)
        throw std::invalid_argument("Direct gradient planes have different extents/budget");
}
} // namespace
std::optional<std::array<Point2d, 81>> sample_direct_source_gradients(const GradientPlanes &g,
                                                                      const std::array<Point2d, 81> &points) {
    validate(g);
    std::array<Point2d, 81> result;
    double energy = 0;
    for (std::size_t i = 0; i < 81; ++i) {
        const auto x = (points[i].x + 1) * (g.x.width() - 1) / 2,
                   y = (points[i].y + 1) * (g.x.height() - 1) / 2;
        const auto a = sample(g.x, x, y), b = sample(g.y, x, y);
        if (!a || !b)
            return {};
        result[i] = {a->value, b->value};
        energy += a->value * a->value + b->value * b->value;
    }
    if (energy <= 1e-16)
        return {};
    return result;
}
DirectPatchLinearization linearize_gradient_direct_patch(
    const FloatImage &target, const GradientPlanes &g, const std::array<Point2d, 81> &source,
    const std::array<Point2d, 81> &points, std::array<std::size_t, 2> dimensions, const Homography &h,
    const std::array<Homography, 8> &derivatives, bool jacobian, double noise, std::size_t maximum) {
    validate(g);
    if (target.width() != g.x.width() || target.height() != g.x.height() || !maximum ||
        maximum > 32'000'000 || target.pixels().size() > maximum || dimensions[0] < 2 || dimensions[1] < 2 ||
        checked_area(dimensions[0], dimensions[1]) > 32'000'000 || !std::isfinite(noise) || noise < 1e-6 ||
        noise > .1)
        throw std::invalid_argument("Invalid direct angular-gradient configuration");
    double scale = 0;
    for (auto v : h) {
        if (!std::isfinite(v))
            throw std::invalid_argument("Nonfinite gradient mapping");
        scale = std::max(scale, std::abs(v));
    }
    if (!scale)
        throw std::invalid_argument("Zero gradient mapping");
    double source_energy = 0;
    for (auto s : source) {
        if (!std::isfinite(s.x) || !std::isfinite(s.y) || std::abs(s.x) > 1 || std::abs(s.y) > 1)
            throw std::invalid_argument("Source gradients are not normalized image derivatives");
        source_energy += s.x * s.x + s.y * s.y;
    }
    if (source_energy <= 1e-16)
        return {};
    if (jacobian)
        for (const auto &d : derivatives)
            for (auto v : d)
                if (!std::isfinite(v))
                    throw std::invalid_argument("Nonfinite gradient mapping derivative");
    const auto sx = (target.width() - 1) / 2., sy = (target.height() - 1) / 2., ax = (dimensions[0] - 1) / 2.,
               ay = (dimensions[1] - 1) / 2.;
    DirectPatchLinearization out;
    std::array<double, 81> intensity;
    double mean = 0;
    out.squared_distance = 0;
    constexpr double smooth_squared = 1e-12;
    for (std::size_t i = 0; i < 81; ++i) {
        const auto p = points[i], s = source[i];
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(s.x) || !std::isfinite(s.y))
            throw std::invalid_argument("Invalid direct source gradient/location");
        const auto w = h[6] * p.x + h[7] * p.y + h[8];
        if (!std::isfinite(w) || std::abs(w) < 1e-12 * scale)
            return {};
        const auto u = (h[0] * p.x + h[1] * p.y + h[2]) / w, v = (h[3] * p.x + h[4] * p.y + h[5]) / w;
        const auto x = (u + 1) * sx, y = (v + 1) * sy;
        const auto gx = sample(g.x, x, y), gy = sample(g.y, x, y), value = sample(target, x, y);
        if (!gx || !gy || !value)
            return {};
        intensity[i] = value->value;
        mean += intensity[i];
        const auto ux = (h[0] - u * h[6]) / w, uy = (h[1] - u * h[7]) / w, vx = (h[3] - v * h[6]) / w,
                   vy = (h[4] - v * h[7]) / w;
        const auto jxx = sx * ux / ax, jxy = sx * uy / ay, jyx = sy * vx / ax, jyy = sy * vy / ay;
        const auto tx = jxx * gx->value + jyx * gy->value, ty = jxy * gx->value + jyy * gy->value;
        const auto sn = std::sqrt(s.x * s.x + s.y * s.y + noise * noise),
                   tn2 = tx * tx + ty * ty + noise * noise, denom = sn * std::sqrt(tn2);
        const std::array<double, 3> cross{noise * (s.y - ty) / denom, noise * (tx - s.x) / denom,
                                          (s.x * ty - s.y * tx) / denom};
        double squared = 0;
        for (auto c : cross)
            squared += c * c;
        const auto root = std::sqrt(squared + smooth_squared);
        const auto residual = (root - std::sqrt(smooth_squared)) / 9;
        out.residuals[i] = residual;
        out.squared_distance += residual * residual;
        if (!jacobian)
            continue;
        for (std::size_t k = 0; k < 8; ++k) {
            const auto &d = derivatives[k];
            const auto dw = d[6] * p.x + d[7] * p.y + d[8];
            const auto du = (d[0] * p.x + d[1] * p.y + d[2] - u * dw) / w,
                       dv = (d[3] * p.x + d[4] * p.y + d[5] - v * dw) / w;
            const auto dux = (d[0] - du * h[6] - u * d[6] - ux * dw) / w,
                       duy = (d[1] - du * h[7] - u * d[7] - uy * dw) / w,
                       dvx = (d[3] - dv * h[6] - v * d[6] - vx * dw) / w,
                       dvy = (d[4] - dv * h[7] - v * d[7] - vy * dw) / w;
            const auto dgx = gx->dx * sx * du + gx->dy * sy * dv, dgy = gy->dx * sx * du + gy->dy * sy * dv;
            const auto dtx = sx * dux / ax * gx->value + sy * dvx / ax * gy->value + jxx * dgx + jyx * dgy,
                       dty = sx * duy / ay * gx->value + sy * dvy / ay * gy->value + jxy * dgx + jyy * dgy;
            const auto projection = (tx * dtx + ty * dty) / tn2;
            const std::array<double, 3> dc{-noise * dty / denom - cross[0] * projection,
                                           noise * dtx / denom - cross[1] * projection,
                                           (s.x * dty - s.y * dtx) / denom - cross[2] * projection};
            double dot = 0;
            for (std::size_t c = 0; c < 3; ++c)
                dot += cross[c] * dc[c];
            out.jacobian[i][k] = dot / (9 * root);
            if (!std::isfinite(out.jacobian[i][k]))
                throw std::invalid_argument("Nonfinite angular-gradient linearization");
        }
    }
    mean /= 81;
    double squared = 0;
    for (auto value : intensity)
        squared += (value - mean) * (value - mean);
    out.target_stddev = std::sqrt(squared / 81);
    out.observed = true;
    return out;
}
} // namespace panorama::detail
