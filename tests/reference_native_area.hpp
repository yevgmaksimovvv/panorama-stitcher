#pragma once
#include "panorama/native_area_raster.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>

// Independent pixel-FIRST source partition and vertex/intersection/hull area
// oracle. Never calls production polygon clipping, bilinear interpolation,
// inverse queries, or sRGB conversion. Checks the selected output locations.
namespace verification::area_oracle {
struct P {
    long double x, y;
};
inline P sub(P a, P b) { return {a.x - b.x, a.y - b.y}; }
inline long double cross(P a, P b) { return a.x * b.y - a.y * b.x; }
inline long double intersection_area(std::array<P, 4> quad, long double x, long double y) {
    const std::array<P, 4> box{
        {{x - .5L, y - .5L}, {x + .5L, y - .5L}, {x + .5L, y + .5L}, {x - .5L, y + .5L}}};
    std::vector<P> points;
    const auto inside = [](const auto &polygon, P q) {
        for (unsigned i = 0; i < 4; ++i)
            if (cross(sub(polygon[(i + 1) % 4], polygon[i]), sub(q, polygon[i])) < 0)
                return false;
        return true;
    };
    for (auto p : quad)
        if (inside(box, p))
            points.push_back(p);
    for (auto p : box)
        if (inside(quad, p))
            points.push_back(p);
    for (unsigned i = 0; i < 4; ++i)
        for (unsigned j = 0; j < 4; ++j) {
            const auto a = quad[i], b = box[j], u = sub(quad[(i + 1) % 4], a), v = sub(box[(j + 1) % 4], b),
                       e = sub(b, a);
            const auto denominator = cross(u, v);
            if (!denominator)
                continue;
            const auto t = cross(e, v) / denominator, s = cross(e, u) / denominator;
            if (t >= 0 && t <= 1 && s >= 0 && s <= 1)
                points.push_back({a.x + t * u.x, a.y + t * u.y});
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
    long double area = 0;
    const auto origin = hull[0];
    for (std::size_t i = 1; i + 1 < hull.size(); ++i)
        area += cross(sub(hull[i], origin), sub(hull[i + 1], origin));
    return area / 2;
}
using FragmentObserver = std::function<void(std::size_t, std::size_t, const std::array<P, 4> &,
                                            const std::array<long double, 3> &)>;
inline panorama::NativeAreaRaster raster(const panorama::RgbImage &im,
                                         const panorama::ForwardSourceMesh &mesh,
                                         panorama::NativeAreaRegion region,
                                         std::span<const std::uint8_t> selected,
                                         const FragmentObserver &observer = {}) {
    const auto w = region.width, h = region.height;
    if (selected.size() != w * h)
        throw std::invalid_argument("Oracle selection shape differs");
    panorama::NativeAreaRaster out;
    out.region = region;
    out.coverage.resize(w * h);
    out.linear_integral.resize(w * h);
    std::vector<std::size_t> prefix((w + 1) * (h + 1));
    for (std::size_t y = 0; y < h; ++y)
        for (std::size_t x = 0; x < w; ++x)
            prefix[(y + 1) * (w + 1) + x + 1] = selected[y * w + x] + prefix[(y + 1) * (w + 1) + x] +
                                                prefix[y * (w + 1) + x + 1] - prefix[y * (w + 1) + x];
    const auto d = mesh.domain();
    const auto vertices = mesh.vertices();
    const long double sx = static_cast<long double>(im.width) / (d.columns - 1),
                      sy = static_cast<long double>(im.height) / (d.rows - 1);
    std::array<long double, 256> lut{};
    for (unsigned i = 0; i < 256; ++i) {
        const auto v = i / 255.L;
        lut[i] = v <= .04045L ? v / 12.92L : std::pow((v + .055L) / 1.055L, 2.4L);
    }
    for (std::size_t y = 0; y < im.height; ++y)
        for (std::size_t x = 0; x < im.width; ++x) {
            const auto first_x = std::min(d.columns - 2, std::size_t(std::floor(x / sx))),
                       last_x = std::min(d.columns - 2, std::size_t(std::floor((x + 1) / sx))),
                       first_y = std::min(d.rows - 2, std::size_t(std::floor(y / sy))),
                       last_y = std::min(d.rows - 2, std::size_t(std::floor((y + 1) / sy)));
            for (std::size_t cy = first_y; cy <= last_y; ++cy)
                for (std::size_t cx = first_x; cx <= last_x; ++cx) {
                    const auto l = std::max(x - .5L, -.5L + cx * sx),
                               r = std::min(x + .5L, -.5L + (cx + 1) * sx),
                               t = std::max(y - .5L, -.5L + cy * sy),
                               b = std::min(y + .5L, -.5L + (cy + 1) * sy);
                    if (r <= l || b <= t)
                        continue;
                    const auto a = vertices[cy * d.columns + cx], bb = vertices[cy * d.columns + cx + 1],
                               cc = vertices[(cy + 1) * d.columns + cx],
                               dd = vertices[(cy + 1) * d.columns + cx + 1];
                    const auto value = [&](long double xx, long double yy) {
                        const auto u = (xx + .5L - cx * sx) / sx, v = (yy + .5L - cy * sy) / sy;
                        return P{
                            a.x + (bb.x - a.x) * u + (cc.x - a.x) * v + (dd.x - bb.x - cc.x + a.x) * u * v,
                            a.y + (bb.y - a.y) * u + (cc.y - a.y) * v + (dd.y - bb.y - cc.y + a.y) * u * v};
                    };
                    const std::array<P, 4> quad{{value(l, t), value(r, t), value(r, b), value(l, b)}};
                    auto minx = quad[0].x, maxx = minx, miny = quad[0].y, maxy = miny;
                    for (auto p : quad) {
                        minx = std::min(minx, p.x);
                        maxx = std::max(maxx, p.x);
                        miny = std::min(miny, p.y);
                        maxy = std::max(maxy, p.y);
                    }
                    const auto ax = std::size_t(std::clamp(std::floor(minx - region.x + .5L), 0.L,
                                                           static_cast<long double>(w))),
                               bx = std::size_t(std::clamp(std::ceil(maxx - region.x + .5L), 0.L,
                                                           static_cast<long double>(w))),
                               ay = std::size_t(std::clamp(std::floor(miny - region.y + .5L), 0.L,
                                                           static_cast<long double>(h))),
                               by = std::size_t(std::clamp(std::ceil(maxy - region.y + .5L), 0.L,
                                                           static_cast<long double>(h)));
                    if (ax == bx || ay == by ||
                        prefix[by * (w + 1) + bx] - prefix[by * (w + 1) + ax] - prefix[ay * (w + 1) + bx] +
                                prefix[ay * (w + 1) + ax] ==
                            0)
                        continue;
                    for (std::size_t yy = ay; yy < by; ++yy)
                        for (std::size_t xx = ax; xx < bx; ++xx) {
                            const auto p = yy * w + xx;
                            if (!selected[p])
                                continue;
                            const auto mass = intersection_area(quad, region.x + xx, region.y + yy);
                            if (mass < 0)
                                throw std::runtime_error("Independent area intersection lost orientation");
                            out.coverage[p] += double(mass);
                            for (unsigned c = 0; c < 3; ++c)
                                out.linear_integral[p][c] +=
                                    double(mass * lut[im.pixels[3 * (y * im.width + x) + c]]);
                            if (observer && mass > 0) {
                                auto local = quad;
                                for (auto &point : local) {
                                    point.x -= static_cast<long double>(region.x) + xx;
                                    point.y -= static_cast<long double>(region.y) + yy;
                                }
                                std::array<long double, 3> colour{};
                                for (unsigned c = 0; c < 3; ++c)
                                    colour[c] = lut[im.pixels[3 * (y * im.width + x) + c]];
                                observer(p, y * im.width + x, local, colour);
                            }
                        }
                }
        }
    return out;
}
} // namespace verification::area_oracle
