#include "reference_regions.hpp"
#include "reference.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <tuple>
namespace reference {
std::vector<std::uint32_t> region_partition(std::span<const std::uint8_t> rgb, std::size_t w, std::size_t h,
                                            double sigma, double scale, std::size_t minimum_size) {
    const auto n = w * h, radius = static_cast<std::size_t>(std::ceil(3 * sigma));
    std::vector<long double> kernel(2 * radius + 1);
    long double sum = 0;
    for (std::size_t i = 0; i < kernel.size(); ++i) {
        const long double x = (static_cast<long double>(i) - radius) / sigma;
        kernel[i] = std::exp(-x * x / 2);
        sum += kernel[i];
    }
    for (auto &v : kernel)
        v /= sum;
    std::array<Plane, 3> channels;
    for (std::size_t k = 0; k < 3; ++k) {
        Plane p{w, h, std::vector<float>(n)};
        for (std::size_t i = 0; i < n; ++i)
            p.pixels[i] = rgb[3 * i + k] / 255.f;
        p = correlate(p, kernel, kernel.size(), 1, Border::Reflect101);
        channels[k] = correlate(p, kernel, 1, kernel.size(), Border::Reflect101);
    }
    struct E {
        std::size_t a, b;
        double d;
    };
    std::vector<E> edges;
    // Deliberately enumerate ALL vertex pairs, no production neighbourhood/DSU code.
    for (std::size_t a = 0; a < n; ++a)
        for (std::size_t b = a + 1; b < n; ++b) {
            const auto x = std::abs(static_cast<long long>(a % w) - static_cast<long long>(b % w));
            const auto y = std::abs(static_cast<long long>(a / w) - static_cast<long long>(b / w));
            if (x > 1 || y > 1)
                continue;
            double d = 0;
            for (const auto &c : channels) {
                const double v = c.pixels[a] - c.pixels[b];
                d += v * v;
            }
            // Production orientation: vertical/right diagonals plus down-left diagonal.
            edges.push_back({a, b, std::sqrt(d)});
        }
    std::sort(edges.begin(), edges.end(),
              [](const E &a, const E &b) { return std::tie(a.d, a.a, a.b) < std::tie(b.d, b.a, b.b); });
    std::vector<std::uint32_t> label(n);
    std::iota(label.begin(), label.end(), 0);
    std::vector<double> internal(n);
    const auto merge = [&](std::uint32_t a, std::uint32_t b, double d) {
        const auto next = std::min(a, b);
        internal[next] = std::max({d, internal[a], internal[b]});
        for (auto &id : label)
            if (id == a || id == b)
                id = next;
    };
    for (const auto &e : edges) {
        const auto a = label[e.a], b = label[e.b];
        if (a == b)
            continue;
        const auto sa = std::count(label.begin(), label.end(), a), sb = std::count(label.begin(), label.end(), b);
        if (e.d <= std::min(internal[a] + scale / sa, internal[b] + scale / sb))
            merge(a, b, e.d);
    }
    for (const auto &e : edges) {
        const auto a = label[e.a], b = label[e.b];
        if (a == b)
            continue;
        if (static_cast<std::size_t>(std::count(label.begin(), label.end(), a)) < minimum_size ||
            static_cast<std::size_t>(std::count(label.begin(), label.end(), b)) < minimum_size)
            merge(a, b, e.d);
    }
    std::vector<std::uint32_t> ids(n);
    std::uint32_t next = 0;
    for (auto &id : label) {
        if (!ids[id])
            ids[id] = ++next;
        id = ids[id];
    }
    return label;
}
std::vector<std::uint8_t> hysteresis_oracle(std::span<const float> a, std::size_t w, std::size_t h, double low,
                                            double high) {
    std::vector<std::uint8_t> mask(a.size());
    for (std::size_t i = 0; i < a.size(); ++i)
        mask[i] = a[i] >= high;
    bool changed = true;
    while (changed) {
        changed = false;
        const auto previous = mask;
        for (std::size_t y = 0; y < h; ++y)
            for (std::size_t x = 0; x < w; ++x)
                if (!previous[y * w + x] && a[y * w + x] >= low) {
                    for (std::size_t yy = y ? y - 1 : 0; yy < std::min(h, y + 2); ++yy)
                        for (std::size_t xx = x ? x - 1 : 0; xx < std::min(w, x + 2); ++xx)
                            if (previous[yy * w + xx]) {
                                mask[y * w + x] = 1;
                                changed = true;
                            }
                }
    }
    return mask;
}
} // namespace reference
