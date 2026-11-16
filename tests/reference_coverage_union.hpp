#pragma once
#include "panorama/inverse_mesh.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

// Independent oracle for 1..3 convex source footprints: enumerate intersections
// of every supporting LINE, retain points in ALL halfplanes, take their convex
// hull, then apply inclusion-exclusion. No production clipping or x sweep.
namespace verification::coverage_oracle {
struct P {
    long double x, y;
};
using Quad = std::array<P, 4>;
inline P sub(P a, P b) { return {a.x - b.x, a.y - b.y}; }
inline long double cross(P a, P b) { return a.x * b.y - a.y * b.x; }
inline long double intersection(std::span<const Quad> shapes) {
    std::vector<std::pair<P, P>> lines;
    for (const auto &q : shapes)
        for (unsigned i = 0; i < 4; ++i)
            lines.push_back({q[i], q[(i + 1) % 4]});
    std::vector<P> points;
    for (std::size_t i = 0; i < lines.size(); ++i)
        for (std::size_t j = i + 1; j < lines.size(); ++j) {
            const auto a = lines[i].first, b = lines[j].first, u = sub(lines[i].second, a),
                       v = sub(lines[j].second, b), e = sub(b, a);
            const auto denominator = cross(u, v);
            if (!denominator)
                continue;
            const auto t = cross(e, v) / denominator;
            const P point{a.x + t * u.x, a.y + t * u.y};
            bool inside = true;
            for (const auto &line : lines) {
                const auto edge = sub(line.second, line.first), relative = sub(point, line.first);
                const auto error = 64 * std::numeric_limits<long double>::epsilon() *
                                   (std::abs(edge.x * relative.y) + std::abs(edge.y * relative.x) + 1);
                inside &= cross(edge, relative) >= -error;
            }
            if (inside)
                points.push_back(point);
        }
    if (points.size() < 3)
        return 0;
    std::sort(points.begin(), points.end(), [](P a, P b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
    points.erase(std::unique(points.begin(), points.end(), [](P a, P b) { return a.x == b.x && a.y == b.y; }),
                 points.end());
    std::vector<P> hull;
    for (auto p : points) {
        while (hull.size() > 1 && cross(sub(hull.back(), hull[hull.size() - 2]), sub(p, hull.back())) <= 0)
            hull.pop_back();
        hull.push_back(p);
    }
    const auto lower = hull.size();
    for (std::size_t i = points.size() - 1; i-- > 0;) {
        const auto p = points[i];
        while (hull.size() > lower &&
               cross(sub(hull.back(), hull[hull.size() - 2]), sub(p, hull.back())) <= 0)
            hull.pop_back();
        hull.push_back(p);
    }
    if (hull.size() < 4)
        return 0;
    hull.pop_back();
    long double sum = 0;
    for (std::size_t i = 1; i + 1 < hull.size(); ++i)
        sum += cross(sub(hull[i], hull[0]), sub(hull[i + 1], hull[0]));
    return sum / 2;
}
inline double pixel_union(std::span<const Quad> shapes, long double x, long double y) {
    if (shapes.empty() || shapes.size() > 3)
        throw std::invalid_argument("Coverage oracle supports one to three convex footprints");
    const Quad box{{{x - .5L, y - .5L}, {x + .5L, y - .5L}, {x + .5L, y + .5L}, {x - .5L, y + .5L}}};
    long double sum = 0;
    for (unsigned mask = 1; mask < (1U << shapes.size()); ++mask) {
        std::vector<Quad> subset{box};
        unsigned count = 0;
        for (std::size_t i = 0; i < shapes.size(); ++i)
            if (mask & (1U << i)) {
                subset.push_back(shapes[i]);
                ++count;
            }
        sum += (count % 2 ? 1 : -1) * intersection(subset);
    }
    return double(sum);
}
inline Quad quad(const panorama::ForwardSourceMesh &m) {
    const auto v = m.vertices();
    if (v.size() != 4)
        throw std::invalid_argument("Oracle requires a single convex mesh cell");
    return {{{v[0].x, v[0].y}, {v[1].x, v[1].y}, {v[3].x, v[3].y}, {v[2].x, v[2].y}}};
}
} // namespace verification::coverage_oracle
