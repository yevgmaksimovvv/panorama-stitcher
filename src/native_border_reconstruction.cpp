#include "panorama/native_border_reconstruction.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace panorama {
namespace {
struct Axis {
    std::array<std::size_t, 3> index{};
    std::size_t count = 1;
    double coordinate = 0;
    bool outside = false;
};
Axis axis(double x, std::size_t length) {
    Axis a;
    if (x >= 0 && x <= length - 1) {
        a.index[0] = std::size_t(x);
        a.index[1] = std::min(a.index[0] + 1, length - 1);
        a.count = 2;
        a.coordinate = x - a.index[0];
        return a;
    }
    a.outside = true;
    a.count = std::min<std::size_t>(3, length);
    const bool low = x < 0;
    for (std::size_t k = 0; k < a.count; ++k)
        a.index[k] = low ? k : length - 1 - k;
    a.coordinate = low ? x : double(length - 1) - x;
    return a;
}
double value(const Axis &a, const std::array<double, 3> &v) {
    if (!a.outside)
        return (1 - a.coordinate) * v[0] + a.coordinate * v[1];
    if (a.count == 1)
        return v[0];
    const auto d0 = v[1] - v[0], d1 = a.count == 3 ? v[2] - v[1] : d0;
    auto slope = (d0 > 0 && d1 > 0) ? std::min(d0, d1) : (d0 < 0 && d1 < 0) ? std::max(d0, d1) : 0.;
    // Outward coordinate lies in [-.5,0]. This bound is independent of
    // the queried subpixel location and prevents radiance overshoot.
    slope = std::clamp(slope, -2 * (1 - v[0]), 2 * v[0]);
    return v[0] + a.coordinate * slope;
}
} // namespace
NativeBorderRgbSample reconstruct_native_border(const RgbImage &image, double x, double y,
                                                std::span<const double, 256> lookup,
                                                NativeBorderReconstruction reconstruction) {
    const auto area = checked_area(image.width, image.height);
    if (!image.width || !image.height || image.pixels.size() != 3 * area || !std::isfinite(x) ||
        !std::isfinite(y) || x < -.5 || y < -.5 || x > double(image.width) - .5 ||
        y > double(image.height) - .5 ||
        (reconstruction != NativeBorderReconstruction::constant_edge &&
         reconstruction != NativeBorderReconstruction::monotone_linear))
        throw std::invalid_argument("Invalid native acquired-cell reconstruction request");
    NativeBorderRgbSample result;
    const auto read = [&](std::size_t xx, std::size_t yy, unsigned c) {
        const auto code = image.pixels[3 * (yy * image.width + xx) + c];
        const auto v = lookup[code];
        if (!std::isfinite(v) || v < 0 || v > 1)
            throw std::invalid_argument("Invalid normalized linear source lookup");
        result.native_clipped |= code <= 8 || code >= 250;
        return v;
    };
    if (reconstruction == NativeBorderReconstruction::constant_edge ||
        (x >= 0 && y >= 0 && x <= image.width - 1 && y <= image.height - 1)) {
        x = std::clamp(x, 0., double(image.width - 1));
        y = std::clamp(y, 0., double(image.height - 1));
        const auto ix = std::size_t(x), iy = std::size_t(y), jx = std::min(ix + 1, image.width - 1),
                   jy = std::min(iy + 1, image.height - 1);
        const auto u = x - ix, v = y - iy;
        for (unsigned c = 0; c < 3; ++c) {
            const auto row = [&](std::size_t yy) {
                const auto left = read(ix, yy, c);
                return u > 0 ? std::lerp(left, read(jx, yy, c), u) : left;
            };
            // A constant white footprint stays exactly 1. Zero-weight taps
            // must not contribute to native_clipped.
            const auto top = row(iy);
            result.linear_rgb[c] = v > 0 ? std::lerp(top, row(jy), v) : top;
        }
        return result;
    }
    const auto ax = axis(x, image.width), ay = axis(y, image.height);
    for (unsigned c = 0; c < 3; ++c) {
        std::array<std::array<double, 3>, 3> taps{};
        for (std::size_t j = 0; j < ay.count; ++j)
            for (std::size_t i = 0; i < ax.count; ++i)
                taps[j][i] = read(ax.index[i], ay.index[j], c);
        std::array<double, 3> rows{}, columns{};
        for (std::size_t j = 0; j < ay.count; ++j)
            rows[j] = value(ax, taps[j]);
        for (std::size_t i = 0; i < ax.count; ++i) {
            std::array<double, 3> v{};
            for (std::size_t j = 0; j < ay.count; ++j)
                v[j] = taps[j][i];
            columns[i] = value(ay, v);
        }
        result.linear_rgb[c] = .5 * (value(ay, rows) + value(ax, columns));
        if (!std::isfinite(result.linear_rgb[c]) || result.linear_rgb[c] < -1e-14 ||
            result.linear_rgb[c] > 1 + 1e-14)
            throw std::logic_error("Limited border reconstruction lost its normalized radiance bound");
    }
    return result;
}
} // namespace panorama
