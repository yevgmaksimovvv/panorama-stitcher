#include "panorama/native_footprint.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace panorama {
namespace {
using M = std::array<double, 4>;
double response(double x) {
    x = std::abs(x);
    return x <= .5 ? .75 - x * x : x < 1.5 ? .5 * (1.5 - x) * (1.5 - x) : 0;
}
std::optional<M> inverse(M m) {
    const auto determinant = m[0] * m[3] - m[1] * m[2];
    const auto size = m[0] * m[0] + m[1] * m[1] + m[2] * m[2] + m[3] * m[3];
    if (!std::isfinite(size) || !std::isfinite(determinant) ||
        std::abs(determinant) <= 128 * std::numeric_limits<double>::epsilon() * size)
        return {};
    return M{m[3] / determinant, -m[1] / determinant, -m[2] / determinant, m[0] / determinant};
}
std::optional<NativeFootprintKernel> kernel(M transform) {
    const auto back = inverse(transform);
    if (!back)
        return {};
    const auto rx = std::ceil(1.5 * (std::abs((*back)[0]) + std::abs((*back)[1]))),
               ry = std::ceil(1.5 * (std::abs((*back)[2]) + std::abs((*back)[3])));
    if (!std::isfinite(rx) || !std::isfinite(ry) || rx > 256 || ry > 256 ||
        (2 * rx + 1) * (2 * ry + 1) > 65536)
        return {};
    NativeFootprintKernel out;
    double sum = 0;
    for (int y = -int(ry); y <= int(ry); ++y)
        for (int x = -int(rx); x <= int(rx); ++x) {
            const auto w =
                response(transform[0] * x + transform[1] * y) * response(transform[2] * x + transform[3] * y);
            if (w == 0)
                continue;
            if (out.taps.size() >= 4096)
                return {};
            out.taps.push_back({x, y, w});
            sum += w;
            out.min_x = std::min(out.min_x, x);
            out.max_x = std::max(out.max_x, x);
            out.min_y = std::min(out.min_y, y);
            out.max_y = std::max(out.max_y, y);
        }
    if (!(sum > 0) || !std::isfinite(sum))
        return {};
    for (auto &t : out.taps)
        t.weight /= sum;
    return out;
}
} // namespace
NativeFootprintPair make_native_footprints(M j) {
    for (auto x : j)
        if (!std::isfinite(x))
            throw std::invalid_argument("Nonfinite native sampling Jacobian");
    NativeFootprintPair out;
    const auto back = inverse(j);
    if (!back) {
        out.status = "sampling_metric_unproved";
        return out;
    }
    const auto a = kernel(j), b = kernel(*back);
    if (!a || !b) {
        out.status = "sampling_kernel_work_budget";
        return out;
    }
    const auto xx = (*back)[0] * (*back)[0] + (*back)[1] * (*back)[1],
               yy = (*back)[2] * (*back)[2] + (*back)[3] * (*back)[3],
               xy = (*back)[0] * (*back)[2] + (*back)[1] * (*back)[3];
    const auto gap = std::hypot(xx - yy, 2 * xy), lambda_low = .5 * (xx + yy - gap),
               high = std::max(1., std::sqrt(.5 * (xx + yy + gap))),
               low = std::max(1., std::sqrt(std::max(0., lambda_low)));
    out.source_spacing = high;
    // SPD square root of max(I,(J^T J)^-1), in SOURCE coordinates.
    // A scalar worst-axis step would undersample the other axis after tilt.
    out.source_basis = {low, 0, 0, low};
    if (gap > 0 && high > low) {
        const auto amount = (high - low) / gap;
        out.source_basis[0] += amount * (xx - lambda_low);
        out.source_basis[1] = amount * xy;
        out.source_basis[2] = amount * xy;
        out.source_basis[3] += amount * (yy - lambda_low);
    }
    out.source = *a;
    out.target = *b;
    out.available = true;
    out.status = "native_cross_footprint_available";
    return out;
}
NativeFilterResult filter_native_region(const FloatImage &raw, const NativeFootprintKernel &k, Point2d low,
                                        Point2d high, std::size_t budget) {
    if (!raw.width() || !raw.height() || !budget || budget > 8'000'000 || k.taps.empty() ||
        k.taps.size() > 4096 || !std::isfinite(low.x) || !std::isfinite(low.y) || !std::isfinite(high.x) ||
        !std::isfinite(high.y) || low.x > high.x || low.y > high.y)
        throw std::invalid_argument("Invalid native filter region/work budget");
    NativeFilterResult out;
    int minx = 0, maxx = 0, miny = 0, maxy = 0;
    double mass = 0;
    for (const auto &t : k.taps) {
        if (t.x < -256 || t.x > 256 || t.y < -256 || t.y > 256 || !std::isfinite(t.weight) || t.weight < 0)
            throw std::invalid_argument("Invalid native footprint filter tap");
        minx = std::min(minx, t.x);
        maxx = std::max(maxx, t.x);
        miny = std::min(miny, t.y);
        maxy = std::max(maxy, t.y);
        mass += t.weight;
    }
    if (minx != k.min_x || maxx != k.max_x || miny != k.min_y || maxy != k.max_y ||
        std::abs(mass - 1) > 64 * std::numeric_limits<double>::epsilon() * k.taps.size())
        throw std::invalid_argument("Untrusted native kernel bounds/normalization");
    if (low.x < 0 || low.y < 0 || high.x > raw.width() - 1 || high.y > raw.height() - 1) {
        out.status = "sampling_region_outside_original";
        return out;
    }
    const auto x0 = std::size_t(std::floor(low.x)), y0 = std::size_t(std::floor(low.y)),
               x1 = std::min(raw.width() - 1, std::size_t(std::floor(high.x)) + 1),
               y1 = std::min(raw.height() - 1, std::size_t(std::floor(high.y)) + 1);
    if (static_cast<long long>(x0) + k.min_x < 0 || static_cast<long long>(y0) + k.min_y < 0 ||
        static_cast<long long>(x1) + k.max_x >= static_cast<long long>(raw.width()) ||
        static_cast<long long>(y1) + k.max_y >= static_cast<long long>(raw.height())) {
        out.status = "sampling_kernel_outside_original";
        return out;
    }
    const auto width = x1 - x0 + 1, height = y1 - y0 + 1;
    if (width > budget / height || width * height > budget / k.taps.size()) {
        out.work_unproved = true;
        out.status = "sampling_region_work_budget";
        return out;
    }
    FloatImage filtered(width, height);
    const auto pixels = raw.pixels();
    for (std::size_t y = 0; y < height; ++y)
        for (std::size_t x = 0; x < width; ++x) {
            double value = 0;
            for (const auto &t : k.taps) {
                const auto index = std::size_t(static_cast<long long>(y0 + y) + t.y) * raw.width() +
                                   std::size_t(static_cast<long long>(x0 + x) + t.x);
                const auto sample = pixels[index];
                if (!std::isfinite(sample))
                    throw std::invalid_argument("Nonfinite original native filter sample");
                value += t.weight * sample;
            }
            filtered.at(x, y) = float(value);
        }
    out.region = NativeFilteredRegion{{double(x0), double(y0)}, std::move(filtered)};
    out.status = "complete_native_filtered_region";
    return out;
}
} // namespace panorama
