#pragma once
#include "reference_deformed_geometry.hpp"

// Independent cross-filter for the colour-window descriptor. The homography
// fixes both sampling footprints even when the point map includes deformation.
namespace verification::reference_deformation {
using Basis = std::array<long double, 4>;
struct Tap {
    int x, y;
    long double weight;
};
inline std::vector<Tap> aperture(Basis map, Basis back) {
    // Integrate a unit tent over the pixel, using its cumulative integral.
    const auto response = [](long double t) {
        const auto integral = [](long double u) {
            const auto v = std::max(0.L, 1 - std::abs(u));
            return u < 0 ? v * v / 2 : 1 - v * v / 2;
        };
        return integral(t + .5L) - integral(t - .5L);
    };
    const auto extent = [&](int row) {
        const auto bound = 1.5L * (std::abs(back[row]) + std::abs(back[row + 1]));
        if (!(bound <= 256)) throw std::runtime_error("Unbounded colour aperture");
        return int(std::ceil(bound));
    };
    const int rx = extent(0), ry = extent(2);
    std::vector<Tap> taps;
    long double mass = 0;
    for (int y = -ry; y <= ry; ++y)
        for (int x = -rx; x <= rx; ++x) {
            const auto weight = response(map[0] * x + map[1] * y) * response(map[2] * x + map[3] * y);
            if (weight > 0) {
                taps.push_back({x, y, weight});
                mass += weight;
            }
        }
    if (taps.empty() || taps.size() > 4096) throw std::runtime_error("Invalid colour aperture");
    for (auto &tap : taps) tap.weight /= mass;
    return taps;
}
inline Basis sampling_basis(Basis back) {
    // Rotate to the principal axes of the inverse Jacobian. Sample no
    // finer than one source pixel along either axis, then rotate back.
    const auto [a, b, c, d] = back;
    const auto angle = std::atan2(2 * (a * c + b * d), a * a + b * b - c * c - d * d) / 2;
    const auto u = std::cos(angle), v = std::sin(angle);
    const auto major = std::max(1.L, std::hypot(u * a + v * c, u * b + v * d));
    const auto minor = std::max(1.L, std::hypot(u * c - v * a, u * d - v * b));
    return {major * u * u + minor * v * v, (major - minor) * u * v,
            (major - minor) * u * v, minor * u * u + major * v * v};
}
inline long double filtered(const panorama::RgbImage &image, Point p, std::size_t channel,
                            const std::vector<Tap> &taps) {
    if (!(p[0] >= 0 && p[0] < image.width && p[1] >= 0 && p[1] < image.height))
        throw std::runtime_error("Colour grid outside original image");
    const int x = int(p[0]), y = int(p[1]);
    long double value = 0;
    for (int j = 0; j <= 1; ++j)
        for (int i = 0; i <= 1; ++i) {
            const auto w = (1 - std::abs(p[0] - x - i)) * (1 - std::abs(p[1] - y - j));
            if (!w) continue;
            long double sum = 0;
            for (const auto &tap : taps) {
                const auto px = x + i + tap.x, py = y + j + tap.y;
                if (px < 0 || py < 0 || std::size_t(px) >= image.width || std::size_t(py) >= image.height)
                    throw std::runtime_error("Incomplete colour aperture in original image");
                const auto code = image.pixels[3 * (std::size_t(py) * image.width + px) + channel];
                sum += tap.weight * linear_channel(code);
            }
            value += w * float(sum);
        }
    return value;
}
template <class Mapper>
inline std::optional<long double> window_distance(const panorama::RgbImage &source,
                                                  const panorama::RgbImage &target, Point centre,
                                                  std::size_t channel, const Mapper &map,
                                                  const std::array<long double, 9> &h, std::size_t radius) {
    if (!radius || radius > 4) throw std::runtime_error("Invalid colour window radius");
    const auto z = h[6] * centre[0] + h[7] * centre[1] + h[8];
    if (z == 0) return {};
    Basis forward{};
    for (int i = 0; i < 2; ++i) {
        const auto t = (h[3 * i] * centre[0] + h[3 * i + 1] * centre[1] + h[3 * i + 2]) / z;
        for (int j = 0; j < 2; ++j)
            forward[2 * i + j] = (h[3 * i + j] - t * h[6 + j]) / z;
    }
    const auto [a, b, c, d] = forward;
    const auto det = a * d - b * c;
    if (det == 0) return {};
    const Basis back{d / det, -b / det, -c / det, a / det};
    const auto first = aperture(forward, back), second = aperture(back, forward);
    const auto [xx, xy, yx, yy] = sampling_basis(back);
    const auto half = 5 + int(radius), side = 2 * half + 1;
    std::vector<Point> grid(side * side);
    for (int y = -half; y <= half; ++y)
        for (int x = -half; x <= half; ++x) {
            const Point p{centre[0] + xx * x + xy * y, centre[1] + yx * x + yy * y};
            const auto q = map(p);
            if (q[0] < 4 || q[1] < 4 || q[0] > target.width - 5 || q[1] > target.height - 5)
                return {};
            grid[(y + half) * side + x + half] = {filtered(source, p, channel, first),
                                                   filtered(target, q, channel, second)};
        }
    // Explicit square sums over the common grid, without padding or
    // separable filtering. Every entry of both 11x11 descriptors is observed.
    std::array<long double, 121> left{}, right{};
    const int width = 2 * int(radius) + 1;
    for (int k = 0; k < 121; ++k)
        for (int y = 0; y < width; ++y)
            for (int x = 0; x < width; ++x) {
                const auto &pair = grid[(k / 11 + y) * side + k % 11 + x];
                left[k] += pair[0] / (width * width);
                right[k] += pair[1] / (width * width);
            }
    return normalized_distance(left, right);
}
} // namespace verification::reference_deformation
