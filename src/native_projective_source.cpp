#include "panorama/native_projective_source.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace panorama {
namespace {
Homography normalize(Homography h) {
    double maximum = 0;
    for (auto v : h) {
        if (!std::isfinite(v))
            throw std::invalid_argument("Nonfinite projective source matrix");
        maximum = std::max(maximum, std::abs(v));
    }
    if (!maximum)
        throw std::invalid_argument("Zero projective source matrix");
    int exponent = 0;
    std::frexp(maximum, &exponent);
    for (auto &v : h)
        v = std::ldexp(v, -exponent);
    return h;
}
Homography inverse(const Homography &h) {
    const auto value = invert_homography(h);
    if (!value)
        throw std::invalid_argument("Singular projective source matrix");
    return *value;
}
ForwardSourceMesh footprint(std::size_t width, std::size_t height, const Homography &h) {
    if (!width || !height || width > 32'000'000 / height)
        throw std::invalid_argument("Invalid projective source dimensions");
    const std::array<Point2d, 4> native{{{-.5, -.5},
                                         {double(width) - .5, -.5},
                                         {-.5, double(height) - .5},
                                         {double(width) - .5, double(height) - .5}}};
    std::array<Point2d, 4> world{};
    int sign = 0;
    for (unsigned i = 0; i < 4; ++i) {
        const auto p = native[i];
        const auto z = h[6] * p.x + h[7] * p.y + h[8];
        const auto current = z > 0 ? 1 : z < 0 ? -1 : 0;
        if (!current || (sign && sign != current))
            throw std::invalid_argument("Projective source crosses the chart horizon");
        sign = current;
        const auto q = project(h, p);
        if (!q || std::max(std::abs(q->x), std::abs(q->y)) > 1e9)
            throw std::invalid_argument("Unbounded projective source footprint");
        world[i] = *q;
    }
    const long double ax = static_cast<long double>(world[1].x) - world[0].x,
                      ay = static_cast<long double>(world[1].y) - world[0].y,
                      bx = static_cast<long double>(world[2].x) - world[0].x,
                      by = static_cast<long double>(world[2].y) - world[0].y;
    if (ax * by - ay * bx < 0) {
        std::swap(world[0], world[1]);
        std::swap(world[2], world[3]);
    }
    ForwardSourceMesh result(width, height, 2, 2, world);
    if (!result.certificate().injective)
        throw std::invalid_argument("Projective footprint could not be certified");
    return result;
}
} // namespace
NativeProjectiveSource::NativeProjectiveSource(std::size_t w, std::size_t h, const Homography &matrix)
    : width_(w), height_(h), h_(normalize(matrix)), inverse_(inverse(h_)), footprint_(footprint(w, h, h_)) {
    const auto a = *project(h_, {-.5, -.5}), b = *project(h_, {double(w) - .5, -.5}),
               c = *project(h_, {-.5, double(h) - .5});
    reversed_ = (static_cast<long double>(b.x) - a.x) * (static_cast<long double>(c.y) - a.y) -
                    (static_cast<long double>(b.y) - a.y) * (static_cast<long double>(c.x) - a.x) <
                0;
}
std::optional<Point2d> NativeProjectiveSource::original_to_reference(Point2d p) const {
    if (!std::isfinite(p.x) || !std::isfinite(p.y))
        throw std::invalid_argument("Nonfinite native projective point");
    if (p.x < -.5 || p.y < -.5 || p.x > double(width_) - .5 || p.y > double(height_) - .5)
        return {};
    const auto q = project(h_, p);
    if (!q)
        throw std::runtime_error("Certified projective point has an unresolved projection");
    return q;
}
std::optional<Point2d> NativeProjectiveSource::reference_to_original(Point2d world) const {
    if (!std::isfinite(world.x) || !std::isfinite(world.y))
        throw std::invalid_argument("Nonfinite reference projective point");
    // This query is membership ONLY. Its bilinear source coordinate is discarded.
    if (!source_mesh_original_coordinate(footprint_, world, 256))
        return {};
    const auto p = project(inverse_, world);
    if (!p)
        throw std::runtime_error("Acquired projective point has an unresolved inverse");
    const Point2d bounded{std::clamp(p->x, -.5, double(width_) - .5),
                          std::clamp(p->y, -.5, double(height_) - .5)};
    const auto error = std::max(std::abs(p->x - bounded.x), std::abs(p->y - bounded.y));
    if (error > 1e-12 * std::max(width_, height_))
        throw std::runtime_error("Projective inverse contradicts its acquired footprint");
    const auto check = project(h_, bounded);
    if (!check || std::hypot(check->x - world.x, check->y - world.y) > 1e-7)
        throw std::runtime_error("Projective inverse failed original coordinate verification");
    return bounded;
}
std::array<Point2d, 4> NativeProjectiveSource::native_pixel_relative_quad(std::size_t x, std::size_t y,
                                                                          Point2d centre) const {
    if (x >= width_ || y >= height_ || !std::isfinite(centre.x) || !std::isfinite(centre.y))
        throw std::invalid_argument("Invalid projective native pixel request");
    Homography local = h_;
    for (unsigned c = 0; c < 3; ++c) {
        local[c] -= centre.x * h_[6 + c];
        local[3 + c] -= centre.y * h_[6 + c];
    }
    const std::array<Point2d, 4> corners{{{double(x) - .5, double(y) - .5},
                                          {double(x) + .5, double(y) - .5},
                                          {double(x) + .5, double(y) + .5},
                                          {double(x) - .5, double(y) + .5}}};
    std::array<Point2d, 4> result;
    for (unsigned i = 0; i < 4; ++i) {
        const auto p = project(local, corners[i]);
        if (!p)
            throw std::runtime_error("Native projective pixel crosses the chart horizon");
        result[i] = *p;
    }
    return result;
}
} // namespace panorama
