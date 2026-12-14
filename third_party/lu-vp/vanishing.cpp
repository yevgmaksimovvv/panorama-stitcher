// C++ adaptation of Ray Phan's MIT-licensed XiaohuLuVPDetection.
// See UPSTREAM.md and LICENSE. The sampling and voting implement Lu et al., WACV 2017.
#include "vanishing.hpp"
#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>

#include <numbers>
#include <numeric>
#include <random>
#include <vector>

namespace panorama::vendor::lu_vp {
namespace {
using Ray = cv::Vec3d;
constexpr double pi = std::numbers::pi;
struct Line {
    Ray equation;
    double length, angle;
    cv::Point2d midpoint;
};
struct Bin {
    int lat, lon;
};
Bin bin(Ray v) {
    return {std::clamp(int(std::acos(std::clamp(v[2], 0., 1.)) * 180 / pi), 0, 89),
            std::clamp(int((std::atan2(v[0], v[1]) + pi) * 180 / pi), 0, 359)};
}
std::optional<Ray> intersect(const Line &a, const Line &b, cv::Point2d center, double f) {
    const Ray p = a.equation.cross(b.equation);
    if (std::abs(p[2]) < 1e-8)
        return {};
    return cv::normalize(Ray(p[0] / p[2] - center.x, p[1] / p[2] - center.y, f));
}
unsigned randomIndex(std::mt19937 &generator, unsigned high) {
    unsigned mask = high;
    for (unsigned shift : {1u, 2u, 4u, 8u, 16u})
        mask |= mask >> shift;
    unsigned i;
    do {
        i = generator() & mask;
    } while (i > high);
    return i;
}
Ray forward(Ray v) {
    if (std::abs(v[2]) < 1e-8)
        v[2] = .001;
    v = cv::normalize(v);
    return v[2] < 0 ? -v : v;
}
} // namespace
std::optional<OrthogonalFrame> estimate(std::span<const cv::Vec4f> segments, cv::Point2d center, double f) {
    if (!std::isfinite(f) || f <= 0.)
        return {};
    std::vector<Line> lines;
    for (const auto &l : segments) {
        const double dx = l[0] - l[2], dy = l[1] - l[3], length = std::hypot(dx, dy);
        if (!std::isfinite(length) || length < 1.)
            continue;
        double angle = std::atan2(dy, dx);
        if (angle < 0.)
            angle += pi;
        lines.push_back({Ray(l[0], l[1], 1.).cross(Ray(l[2], l[3], 1.)),
                         length,
                         angle,
                         {(l[0] + l[2]) * .5, (l[1] + l[3]) * .5}});
    }
    if (lines.size() < 6)
        return {};
    cv::Mat grid = cv::Mat::zeros(90, 360, CV_32F);
    for (size_t a = 0; a < lines.size(); ++a)
        for (size_t b = a + 1; b < lines.size(); ++b) {
            double angle = std::abs(lines[a].angle - lines[b].angle);
            angle = std::min(angle, pi - angle);
            if (angle > pi / 3)
                continue;
            if (auto ray = intersect(lines[a], lines[b], center, f)) {
                const auto idx = bin(*ray);
                grid.at<float>(idx.lat, idx.lon) +=
                    std::sqrt(lines[a].length * lines[b].length) * (.2 + std::sin(2 * angle));
            }
        }
    if (!cv::countNonZero(grid))
        return {};
    cv::Mat smooth;
    cv::blur(grid, smooth, {3, 3});
    grid += smooth;
    std::mt19937 generator(771);
    std::vector<unsigned> order(lines.size());
    double best = -1.;
    std::array<Ray, 3> axes{};
    int accepted = 0;
    const int trials = int(std::log(1. - .9999) / std::log(1. - 1. / 12.));
    for (int attempt = 0; attempt < 32 * trials && accepted < trials; ++attempt) {
        std::iota(order.begin(), order.end(), 0u);
        for (unsigned n = unsigned(order.size() - 1); n > 0; --n)
            std::swap(order[n], order[randomIndex(generator, n)]);
        const auto first = intersect(lines[order[0]], lines[order[1]], center, f);
        if (!first)
            continue;
        ++accepted;
        for (int i = 0; i < 360; ++i) {
            const auto t = i * pi / 180., s = std::sin(t), c = std::cos(t);
            const auto phi = std::atan2(-(*first)[2], (*first)[0] * s + (*first)[1] * c);
            const Ray second = forward({std::sin(phi) * s, std::sin(phi) * c, std::cos(phi)});
            const std::array triad{*first, second, forward(first->cross(second))};
            double vote = 0.;
            for (const auto &p : triad) {
                const auto b = bin(p);
                vote += grid.at<float>(b.lat, b.lon);
            }
            if (vote > best) {
                best = vote;
                axes = triad;
            }
        }
    }
    if (best <= 0.)
        return {};
    // Same right / left / vertical ordering as the Python implementation.
    auto vp = [&](int i) {
        return cv::Point2d(center.x + f * axes[i][0] / axes[i][2], center.y + f * axes[i][1] / axes[i][2]);
    };
    int vertical = 0;
    for (int i = 1; i < 3; ++i)
        if (std::abs(vp(i).y) > std::abs(vp(vertical).y))
            vertical = i;
    int a = (vertical + 1) % 3, b = (vertical + 2) % 3;
    if (vp(a).x < vp(b).x)
        std::swap(a, b);
    OrthogonalFrame result{{axes[a], axes[b], axes[vertical]}, {}};
    for (const auto &line : lines) {
        double most = std::cos(pi / 30);
        int chosen = -1;
        for (int i = 0; i < 3; ++i) {
            const auto v = result.axes[i];
            const cv::Point2d d{center.x + f * v[0] / v[2] - line.midpoint.x,
                                center.y + f * v[1] / v[2] - line.midpoint.y};
            const double n = cv::norm(d);
            if (n < 1e-10)
                continue;
            const double agreement = std::abs((d.x * std::cos(line.angle) + d.y * std::sin(line.angle)) / n);
            if (agreement > most) {
                most = agreement;
                chosen = i;
            }
        }
        if (chosen >= 0)
            ++result.supporting_lines[chosen];
    }
    return result;
}
} // namespace panorama::vendor::lu_vp
