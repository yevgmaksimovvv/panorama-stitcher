#include "panorama/oriented_matching.hpp"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace panorama {
namespace {
double signed_sample(const FloatImage &image, double x, double y) {
    const auto ix = std::size_t(x), iy = std::size_t(y);
    const auto jx = std::min(ix + 1, image.width() - 1), jy = std::min(iy + 1, image.height() - 1);
    const auto u = x - ix, v = y - iy;
    const auto value = std::lerp(std::lerp(double(image.at(ix, iy)), double(image.at(jx, iy)), u),
                                 std::lerp(double(image.at(ix, jy)), double(image.at(jx, jy)), u), v);
    if (!std::isfinite(value)) throw std::invalid_argument("Nonfinite gradient descriptor sample");
    return value;
}
}
std::optional<GradientDescriptor> sample_gradient_descriptor(const SobelResult &g, double x, double y,
                                                            double angle, std::size_t radius) {
    if (!g.x.width() || !g.x.height() || g.x.width() != g.y.width() || g.x.height() != g.y.height() ||
        !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(angle) || radius < 2 || radius > 64)
        throw std::invalid_argument("Invalid gradient descriptor dimensions/coordinates");
    constexpr auto tau = 2 * std::numbers::pi;
    const auto cosine = std::cos(angle), sine = std::sin(angle);
    const auto extent = radius * (std::abs(cosine) + std::abs(sine));
    if (x - extent < 0 || y - extent < 0 || x + extent > g.x.width() - 1 || y + extent > g.x.height() - 1)
        return {};
    std::array<double, 128> values{};
    for (unsigned sy = 0; sy < 16; ++sy)
        for (unsigned sx = 0; sx < 16; ++sx) {
            const auto u = (double(sx) + .5 - 8) * radius / 8,
                       v = (double(sy) + .5 - 8) * radius / 8;
            const auto px = x + cosine * u - sine * v, py = y + sine * u + cosine * v;
            const auto gx = signed_sample(g.x, px, py), gy = signed_sample(g.y, px, py);
            auto direction = std::fmod(std::atan2(gy, gx) - angle, tau);
            if (direction < 0) direction += tau;
            const auto magnitude = std::hypot(gx, gy) * std::exp(-(u*u + v*v) / (2. * radius * radius));
            const auto bx = (double(sx) + .5) / 4 - .5, by = (double(sy) + .5) / 4 - .5,
                       orientation = direction * 8 / tau;
            const auto ix = int(std::floor(bx)), iy = int(std::floor(by)), io = int(std::floor(orientation));
            const auto fx = bx - ix, fy = by - iy, fo = orientation - io;
            for (int dy = 0; dy < 2; ++dy)
                for (int dx = 0; dx < 2; ++dx) {
                    const auto xx = ix + dx, yy = iy + dy;
                    if (xx < 0 || yy < 0 || xx >= 4 || yy >= 4) continue;
                    for (int od = 0; od < 2; ++od)
                        values[std::size_t((yy * 4 + xx) * 8 + (io + od) % 8)] +=
                            magnitude * (dx ? fx : 1-fx) * (dy ? fy : 1-fy) * (od ? fo : 1-fo);
                }
        }
    double square = 0;
    for (auto value : values) square += value * value;
    if (!(square > 1e-24)) return {};
    const auto norm = std::sqrt(square);
    square = 0;
    for (auto &value : values) { value = std::min(.2, value / norm); square += value * value; }
    if (!(square > 0)) return {};
    GradientDescriptor result;
    const auto final_norm = std::sqrt(square);
    for (std::size_t k = 0; k < values.size(); ++k) result.values[k] = float(values[k] / final_norm);
    return result;
}
}
