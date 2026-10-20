#include "reference_harris.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace reference {
namespace {
void validate(const Plane &p) {
    if (p.width == 0 || p.height == 0 || p.width > 8'000'000 / p.height || p.pixels.size() != p.width * p.height)
        throw std::invalid_argument("Harris oracle dimensions invalid");
    for (auto v : p.pixels)
        if (!std::isfinite(v))
            throw std::invalid_argument("Harris oracle non-finite field");
}
Plane gaussian(const Plane &p, double sigma) {
    if (sigma == 0)
        return p;
    const auto radius = static_cast<int>(std::ceil(3 * sigma));
    const auto side = 2 * radius + 1;
    std::vector<long double> kernel;
    long double total = 0;
    for (int y = -radius; y <= radius; ++y)
        for (int x = -radius; x <= radius; ++x) {
            const auto v =
                std::exp(-(static_cast<long double>(x) * x + static_cast<long double>(y) * y) / (2.0L * sigma * sigma));
            kernel.push_back(v);
            total += v;
        }
    for (auto &v : kernel)
        v /= total;
    return correlate(p, kernel, static_cast<std::size_t>(side), static_cast<std::size_t>(side), Border::Reflect101);
}
} // namespace
Plane harris_luminance(std::span<const std::uint8_t> rgb, std::size_t w, std::size_t h) {
    if (w == 0 || h == 0 || w > 8'000'000 / h || rgb.size() != 3 * w * h)
        throw std::invalid_argument("Invalid oracle RGB input");
    Plane result{w, h, std::vector<float>(w * h)};
    for (std::size_t i = 0; i < w * h; ++i) {
        long double value = 0;
        constexpr std::array<long double, 3> weights{0.2126L, 0.7152L, 0.0722L};
        for (std::size_t c = 0; c < 3; ++c) {
            const long double code = rgb[3 * i + c] / 255.0L;
            const auto linear = code <= 0.04045L ? code / 12.92L : std::pow((code + 0.055L) / 1.055L, 2.4L);
            value += weights[c] * linear;
        }
        result.pixels[i] = static_cast<float>(value);
    }
    return result;
}
HarrisFields harris(const Plane &gray, double pre, double tensor, double k) {
    validate(gray);
    if (!std::isfinite(pre) || pre < 0 || pre > 8 || (pre > 0 && pre < 0.25) || !std::isfinite(tensor) ||
        tensor < 0.25 || tensor > 8 || !std::isfinite(k) || k <= 0 || k >= 0.25)
        throw std::invalid_argument("Invalid Harris oracle settings");
    for (auto v : gray.pixels)
        if (v < 0 || v > 1)
            throw std::invalid_argument("Invalid oracle luminance range");
    HarrisFields fields;
    fields[0] = gaussian(gray, pre);
    constexpr std::array<long double, 9> kx{-0.125L, 0, 0.125L, -0.25L, 0, 0.25L, -0.125L, 0, 0.125L};
    constexpr std::array<long double, 9> ky{-0.125L, -0.25L, -0.125L, 0, 0, 0, 0.125L, 0.25L, 0.125L};
    const auto dx = correlate(fields[0], kx, 3, 3, Border::Reflect101),
               dy = correlate(fields[0], ky, 3, 3, Border::Reflect101);
    Plane xx{gray.width, gray.height, std::vector<float>(gray.pixels.size())}, xy = xx, yy = xx;
    for (std::size_t i = 0; i < xx.pixels.size(); ++i) {
        const long double x = dx.pixels[i], y = dy.pixels[i];
        xx.pixels[i] = static_cast<float>(x * x);
        xy.pixels[i] = static_cast<float>(x * y);
        yy.pixels[i] = static_cast<float>(y * y);
    }
    fields[1] = gaussian(xx, tensor);
    fields[2] = gaussian(xy, tensor);
    fields[3] = gaussian(yy, tensor);
    fields[4] = Plane{gray.width, gray.height, std::vector<float>(gray.pixels.size())};
    for (std::size_t i = 0; i < gray.pixels.size(); ++i) {
        // Separate eigensystem formulation, unlike the production determinant formula.
        const long double a = fields[1].pixels[i], b = fields[2].pixels[i], c = fields[3].pixels[i];
        const auto trace = a + c, gap = std::sqrt((a - c) * (a - c) + 4 * b * b);
        const auto l1 = (trace + gap) / 2, l2 = (trace - gap) / 2;
        fields[4].pixels[i] = static_cast<float>(l1 * l2 - static_cast<long double>(k) * (l1 + l2) * (l1 + l2));
    }
    return fields;
}
Suppression brute_nms(const Plane &response, const NmsSettings &c) {
    validate(response);
    if (c.radius < 1 || c.radius > 64 || c.border > 4096 || c.maximum_points == 0 || c.maximum_points > 100'000 ||
        !std::isfinite(c.relative_threshold) || c.relative_threshold < 0 || c.relative_threshold > 1 ||
        !std::isfinite(c.absolute_threshold) || c.absolute_threshold < 0)
        throw std::invalid_argument("Invalid NMS oracle settings");
    const auto w = response.width, h = response.height;
    Plane zero{w, h, std::vector<float>(w * h)};
    Suppression result{zero, zero, {}, 0, 0, 0, c.absolute_threshold};
    if (c.border >= w || c.border >= h || c.border >= w - c.border || c.border >= h - c.border)
        return result;
    for (std::size_t y = c.border; y < h - c.border; ++y)
        for (std::size_t x = c.border; x < w - c.border; ++x)
            result.peak = std::max(result.peak, static_cast<double>(response.pixels[y * w + x]));
    result.threshold = std::max(c.absolute_threshold, result.peak * c.relative_threshold);
    std::vector<InterestPoint> maxima;
    for (std::size_t y = c.border; y < h - c.border; ++y)
        for (std::size_t x = c.border; x < w - c.border; ++x) {
            const auto i = y * w + x;
            if (response.pixels[i] <= 0 || response.pixels[i] < result.threshold)
                continue;
            result.candidates.pixels[i] = 1;
            ++result.candidate_count;
            bool keep = true;
            const auto y0 = y > c.radius ? std::max(c.border, y - c.radius) : c.border,
                       x0 = x > c.radius ? std::max(c.border, x - c.radius) : c.border;
            for (std::size_t ny = y0; keep && ny < std::min(h - c.border, y + c.radius + 1); ++ny)
                for (std::size_t nx = x0; nx < std::min(w - c.border, x + c.radius + 1); ++nx) {
                    const auto j = ny * w + nx;
                    if (response.pixels[j] > response.pixels[i] ||
                        (response.pixels[j] == response.pixels[i] && j < i)) {
                        keep = false;
                        break;
                    }
                }
            if (keep) {
                result.maxima.pixels[i] = 1;
                maxima.push_back({x, y, response.pixels[i]});
            }
        }
    result.maximum_count = maxima.size();
    // Row-major insertion order already defines the tie rule; stable sort only by score.
    std::stable_sort(maxima.begin(), maxima.end(),
                     [](const auto &a, const auto &b) { return a.response > b.response; });
    if (maxima.size() > c.maximum_points)
        maxima.resize(c.maximum_points);
    result.points = std::move(maxima);
    return result;
}
} // namespace reference
