#include "reference_reliability.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace reference {
namespace {
using P = std::array<long double, 2>;
using M = std::array<long double, 9>;
M inverse(const ReliabilityMatrix &v) {
    M h;
    std::copy(v.begin(), v.end(), h.begin());
    const long double d =
        h[0] * (h[4] * h[8] - h[5] * h[7]) - h[1] * (h[3] * h[8] - h[5] * h[6]) + h[2] * (h[3] * h[7] - h[4] * h[6]);
    return {(h[4] * h[8] - h[5] * h[7]) / d, (h[2] * h[7] - h[1] * h[8]) / d, (h[1] * h[5] - h[2] * h[4]) / d,
            (h[5] * h[6] - h[3] * h[8]) / d, (h[0] * h[8] - h[2] * h[6]) / d, (h[2] * h[3] - h[0] * h[5]) / d,
            (h[3] * h[7] - h[4] * h[6]) / d, (h[1] * h[6] - h[0] * h[7]) / d, (h[0] * h[4] - h[1] * h[3]) / d};
}
template <class T> P map(const T &h, P p) {
    const long double z = h[6] * p[0] + h[7] * p[1] + h[8];
    if (std::abs(z) < 1e-12L)
        return {INFINITY, INFINITY};
    return {(h[0] * p[0] + h[1] * p[1] + h[2]) / z, (h[3] * p[0] + h[4] * p[1] + h[5]) / z};
}
long double distance(P a, P b) { return std::hypot(a[0] - b[0], a[1] - b[1]); }
long double turn(P a, P b, P c) { return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]); }
double q95(std::vector<long double> v) {
    if (v.empty())
        return -1;
    const auto i = (v.size() - 1) * 95 / 100;
    std::nth_element(v.begin(), v.begin() + i, v.end());
    return double(v[i]);
}
// Gift wrapping rather than production's monotone chain.
std::vector<P> polygon(std::vector<P> p) {
    std::sort(p.begin(), p.end());
    p.erase(std::unique(p.begin(), p.end()), p.end());
    if (p.size() < 3)
        return {};
    std::vector<P> out;
    std::size_t i = 0;
    do {
        out.push_back(p[i]);
        std::size_t next = (i + 1) % p.size();
        for (std::size_t j = 0; j < p.size(); ++j) {
            const auto t = turn(p[i], p[next], p[j]);
            if (t < 0 || (t == 0 && distance(p[i], p[j]) > distance(p[i], p[next])))
                next = j;
        }
        i = next;
    } while (i != 0 && out.size() <= p.size());
    return out;
}
} // namespace
ReliabilityOracle reliability_oracle(const std::optional<ReliabilityMatrix> &model,
                                     const std::vector<ReliabilityMatrix> &subsets,
                                     const std::vector<ReliabilitySample> &points, const ReliabilitySettings &s) {
    const auto columns = (s.bw + s.cell_size - 1) / s.cell_size, rows = (s.bh + s.cell_size - 1) / s.cell_size;
    ReliabilityOracle out{std::vector<ReliabilityCell>(columns * rows), std::vector<std::uint8_t>(s.bw * s.bh)};
    const auto inv = model ? inverse(*model) : M{};
    std::vector<P> support;
    for (const auto &p : points)
        if (p.inlier)
            support.push_back({p.bx, p.by});
    const auto poly = polygon(support);
    if (model)
        for (std::size_t y = 0; y < s.bh; ++y)
            for (std::size_t x = 0; x < s.bw; ++x) {
                const auto p = map(inv, {static_cast<long double>(x), static_cast<long double>(y)});
                if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || p[0] < -1e-9L || p[1] < -1e-9L ||
                    p[0] > s.aw - 1 + 1e-9L || p[1] > s.ah - 1 + 1e-9L)
                    continue;
                out.mask[y * s.bw + x] = 1;
                auto &c = out.cells[y / s.cell_size * columns + x / s.cell_size];
                ++c.pixels;
                c.x += x;
                c.y += y;
            }
    std::vector<M> inverses;
    for (const auto &h : subsets)
        inverses.push_back(inverse(h));
    for (auto &c : out.cells) {
        if (!c.pixels)
            continue;
        c.x /= c.pixels;
        c.y /= c.pixels;
        const P query{c.x, c.y};
        c.inside = poly.size() >= 3;
        for (std::size_t i = 0; i < poly.size(); ++i)
            if (turn(poly[i], poly[(i + 1) % poly.size()], query) < -1e-7L)
                c.inside = false;
        std::vector<P> neighbours, vectors;
        std::vector<long double> errors, drifts;
        for (const auto &p : points) {
            const P b{p.bx, p.by}, a{p.ax, p.ay};
            if (distance(b, query) > s.radius)
                continue;
            const auto error = model ? std::max(distance(map(*model, a), b), distance(map(inv, b), a)) : INFINITY;
            if (p.inlier) {
                ++c.inliers;
                neighbours.push_back(b);
                errors.push_back(error);
            } else {
                ++c.outliers;
                if (model && error > s.threshold && error < .1L * std::hypot(s.bw, s.bh)) {
                    const auto q = map(*model, a);
                    vectors.push_back({b[0] - q[0], b[1] - q[1]});
                }
            }
        }
        c.residual = q95(errors);
        if (neighbours.size() >= 3) {
            P m{};
            for (auto p : neighbours) {
                m[0] += p[0];
                m[1] += p[1];
            }
            for (auto &v : m)
                v /= neighbours.size();
            long double xx = 0, yy = 0, xy = 0;
            for (auto p : neighbours) {
                xx += (p[0] - m[0]) * (p[0] - m[0]);
                yy += (p[1] - m[1]) * (p[1] - m[1]);
                xy += (p[0] - m[0]) * (p[1] - m[1]);
            }
            const auto largest = (xx + yy + std::sqrt((xx - yy) * (xx - yy) + 4 * xy * xy)) / 2;
            c.spread = largest > 0 ? double(std::max(0.L, xx * yy - xy * xy) / (largest * (largest + 1e-12L))) : 0;
        }
        if (model) {
            const auto a = map(inv, query);
            for (std::size_t i = 0; i < subsets.size(); ++i)
                drifts.push_back(std::max(distance(map(subsets[i], a), query), distance(map(inverses[i], query), a)));
        }
        c.drift = q95(drifts);
        if (!std::isfinite(c.drift))
            c.drift = -1;
        if (vectors.size() >= 3 && vectors.size() > c.inliers) {
            P m{};
            for (auto p : vectors) {
                m[0] += p[0];
                m[1] += p[1];
            }
            for (auto &v : m)
                v /= vectors.size();
            long double variance = 0;
            for (auto p : vectors) {
                auto d = distance(p, m);
                variance += d * d;
            }
            variance /= vectors.size();
            const auto length = std::hypot(m[0], m[1]);
            c.conflict = length > s.threshold && std::sqrt(variance) <= std::max(1.L, .35L * length);
        }
        if (!s.gates)
            continue;
        if (c.conflict) {
            c.level = 1;
            continue;
        }
        if (!c.inside || c.inliers < s.minimum_support || c.spread < .02 || c.drift < 0)
            continue;
        c.index = .3 * std::min(1., double(c.inliers) / s.high_support) +
                  .35 / (1 + std::pow(c.residual / s.threshold, 2)) + .35 / (1 + c.drift);
        c.level = c.drift > s.maximum_drift
                      ? 1
                      : (c.inliers >= s.high_support && c.residual <= s.high_error && c.drift <= s.high_drift ? 3 : 2);
    }
    return out;
}
} // namespace reference
