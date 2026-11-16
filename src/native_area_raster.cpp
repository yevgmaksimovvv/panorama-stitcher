#include "panorama/native_area_raster.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace panorama {
namespace {
struct Polygon {
    std::array<Point2d, 12> p{};
    std::size_t size = 0;
    void push(Point2d v) {
        if (size == p.size())
            throw std::logic_error("Native area polygon capacity exceeded");
        p[size++] = v;
    }
};
Polygon clip(const Polygon &in, unsigned axis, double bound, bool lower) {
    Polygon out;
    if (!in.size)
        return out;
    auto previous = in.p[in.size - 1];
    const auto coordinate = [axis](Point2d p) { return axis ? p.y : p.x; };
    auto a = coordinate(previous) - bound;
    bool inside_a = lower ? a >= 0 : a <= 0;
    for (std::size_t i = 0; i < in.size; ++i) {
        const auto current = in.p[i];
        const auto b = coordinate(current) - bound;
        const bool inside_b = lower ? b >= 0 : b <= 0;
        if (inside_a != inside_b) {
            const auto t = a / (a - b);
            Point2d hit{std::lerp(previous.x, current.x, t), std::lerp(previous.y, current.y, t)};
            (axis ? hit.y : hit.x) = bound;
            out.push(hit);
        }
        if (inside_b)
            out.push(current);
        previous = current;
        a = b;
        inside_a = inside_b;
    }
    return out;
}
double area(const Polygon &p) {
    if (p.size < 3)
        return 0;
    // Translate before cross products: large chart origins must not erase
    // a subpixel sliver through cancellation of ~origin^2 quantities.
    long double sum = 0;
    const auto o = p.p[0];
    for (std::size_t i = 1; i + 1 < p.size; ++i) {
        const long double ax = p.p[i].x - o.x, ay = p.p[i].y - o.y, bx = p.p[i + 1].x - o.x,
                          by = p.p[i + 1].y - o.y;
        sum += ax * by - ay * bx;
    }
    if (sum < -1e-12L)
        throw std::logic_error("Certified native area piece lost orientation");
    return double(std::max(0.L, sum) / 2);
}
Point2d bilinear(std::array<Point2d, 4> p, double u, double v) {
    return {std::lerp(std::lerp(p[0].x, p[1].x, u), std::lerp(p[3].x, p[2].x, u), v),
            std::lerp(std::lerp(p[0].y, p[1].y, u), std::lerp(p[3].y, p[2].y, u), v)};
}
} // namespace
NativeAreaRaster rasterize_native_pixel_areas(const RgbImage &image, const ForwardSourceMesh &mesh,
                                              const NativeAreaRegion &r, const NativeAreaBudget &budget) {
    const auto n = checked_area(image.width, image.height);
    if (!n || image.pixels.size() != 3 * n || n > 32'000'000 || image.width != mesh.width() ||
        image.height != mesh.height() || !mesh.certificate().injective || !r.width || !r.height ||
        !budget.maximum_pixels || budget.maximum_pixels > 32'000'000 ||
        r.width > budget.maximum_pixels / r.height || !budget.maximum_pieces ||
        !budget.maximum_contributions || !std::isfinite(r.x) || !std::isfinite(r.y) ||
        std::max(std::abs(r.x), std::abs(r.y)) > 1e9 || r.x + r.width > 1e9 || r.y + r.height > 1e9)
        throw std::invalid_argument("Invalid certified native area raster or work budget");
    NativeAreaRaster out;
    out.region = r;
    out.coverage.resize(r.width * r.height);
    out.linear_integral.resize(r.width * r.height);
    std::array<double, 256> lookup{};
    for (std::size_t i = 0; i < 256; ++i)
        lookup[i] = srgb_to_linear(i / 255.);
    const auto &d = mesh.domain();
    const auto vertices = mesh.vertices();
    const double sx = (d.right - d.left) / (d.columns - 1), sy = (d.bottom - d.top) / (d.rows - 1);
    long double total = 0, retained = 0;
    for (std::size_t cy = 0; cy + 1 < d.rows; ++cy)
        for (std::size_t cx = 0; cx + 1 < d.columns; ++cx) {
            const auto left = d.left + cx * sx,
                       right = cx + 2 == d.columns ? d.right : d.left + (cx + 1) * sx, top = d.top + cy * sy,
                       bottom = cy + 2 == d.rows ? d.bottom : d.top + (cy + 1) * sy;
            const std::array<Point2d, 4> cell{
                vertices[cy * d.columns + cx], vertices[cy * d.columns + cx + 1],
                vertices[(cy + 1) * d.columns + cx + 1], vertices[(cy + 1) * d.columns + cx]};
            const auto x0 = std::size_t(std::max(0., std::floor(left + .5))),
                       y0 = std::size_t(std::max(0., std::floor(top + .5))),
                       x1 = std::min(image.width, std::size_t(std::ceil(right + .5))),
                       y1 = std::min(image.height, std::size_t(std::ceil(bottom + .5)));
            for (std::size_t y = y0; y < y1; ++y)
                for (std::size_t x = x0; x < x1; ++x) {
                    if (++out.pieces > budget.maximum_pieces)
                        throw std::length_error("Native area piece work budget exhausted");
                    const auto l = std::max(left, double(x) - .5), rr = std::min(right, double(x) + .5),
                               t = std::max(top, double(y) - .5), b = std::min(bottom, double(y) + .5);
                    if (rr <= l || b <= t)
                        continue;
                    Polygon p;
                    for (const auto q : std::array<Point2d, 4>{{{l, t}, {rr, t}, {rr, b}, {l, b}}})
                        p.push(bilinear(cell, (q.x - left) / sx, (q.y - top) / sy));
                    total += area(p);
                    p = clip(clip(clip(clip(p, 0, r.x - .5, true), 0, r.x + r.width - .5, false), 1, r.y - .5,
                                  true),
                             1, r.y + r.height - .5, false);
                    if (!p.size)
                        continue;
                    double minx = p.p[0].x, maxx = minx, miny = p.p[0].y, maxy = miny;
                    for (std::size_t i = 1; i < p.size; ++i) {
                        minx = std::min(minx, p.p[i].x);
                        maxx = std::max(maxx, p.p[i].x);
                        miny = std::min(miny, p.p[i].y);
                        maxy = std::max(maxy, p.p[i].y);
                    }
                    const auto ax = std::min(r.width, std::size_t(std::max(0., std::floor(minx - r.x + .5)))),
                               ay =
                                   std::min(r.height, std::size_t(std::max(0., std::floor(miny - r.y + .5)))),
                               bx = std::min(r.width, std::size_t(std::max(0., std::ceil(maxx - r.x + .5)))),
                               by = std::min(r.height, std::size_t(std::max(0., std::ceil(maxy - r.y + .5))));
                    for (std::size_t yy = ay; yy < by; ++yy)
                        for (std::size_t xx = ax; xx < bx; ++xx) {
                            if (++out.contributions > budget.maximum_contributions)
                                throw std::length_error("Native area contribution work budget exhausted");
                            const auto patch =
                                clip(clip(clip(clip(p, 0, r.x + xx - .5, true), 0, r.x + xx + .5, false), 1,
                                          r.y + yy - .5, true),
                                     1, r.y + yy + .5, false);
                            const auto weight = area(patch);
                            if (!weight)
                                continue;
                            const auto pixel = yy * r.width + xx;
                            out.coverage[pixel] += weight;
                            retained += weight;
                            for (unsigned c = 0; c < 3; ++c)
                                out.linear_integral[pixel][c] +=
                                    weight * lookup[image.pixels[3 * (y * image.width + x) + c]];
                        }
                }
        }
    out.complete_mapped_area = double(total);
    out.retained_mapped_area = double(retained);
    for (auto coverage : out.coverage)
        if (coverage < 0 || coverage > 1 + 2e-7)
            throw std::logic_error("Certified native area raster double-counted acquired coverage");
    return out;
}
NativeAreaBorders reconstruct_native_area_borders(std::span<const NativeAreaRaster> rasters,
                                                  std::span<const radiometry::ColourMap> maps,
                                                  std::span<const std::uint8_t> primary,
                                                  std::span<const std::uint16_t> contributors,
                                                  std::span<const std::array<float, 3>> baseline) {
    if (rasters.empty() || rasters.size() > 15 || maps.size() != rasters.size() ||
        primary.size() != baseline.size() || contributors.size() != baseline.size() ||
        baseline.size() > 8'000'000)
        throw std::invalid_argument("Native area border context dimensions differ");
    const auto region = rasters.front().region;
    if (!region.width || !region.height || region.width > 8'000'000 / region.height ||
        region.width * region.height != baseline.size())
        throw std::invalid_argument("Native area border canvas dimensions differ");
    for (std::size_t f = 0; f < rasters.size(); ++f) {
        const auto &r = rasters[f];
        if (r.region.x != region.x || r.region.y != region.y || r.region.width != region.width ||
            r.region.height != region.height || r.coverage.size() != baseline.size() ||
            r.linear_integral.size() != baseline.size())
            throw std::invalid_argument("Native area border source chart differs");
        for (unsigned c = 0; c < 3; ++c)
            if (!std::isfinite(maps[f].gain[c]) || maps[f].gain[c] <= 0 || !std::isfinite(maps[f].bias[c]))
                throw std::invalid_argument("Nonfinite native area colour map");
        for (std::size_t p = 0; p < baseline.size(); ++p) {
            const auto mass = r.coverage[p];
            if (!std::isfinite(mass) || mass < 0 || mass > 1 + 2e-7)
                throw std::invalid_argument("Invalid native area source coverage");
            for (auto value : r.linear_integral[p])
                if (!std::isfinite(value) || value < -1e-12 || value > mass + 1e-12)
                    throw std::invalid_argument("Native area integral is not supported by acquired RGB");
        }
    }
    NativeAreaBorders out;
    out.rgb.assign(baseline.begin(), baseline.end());
    out.changed.resize(baseline.size());
    out.contributors.assign(contributors.begin(), contributors.end());
    for (std::size_t p = 0; p < baseline.size(); ++p) {
        if (primary[p] == 255) {
            if (contributors[p])
                throw std::invalid_argument("Unobserved area baseline has source contributors");
            for (const auto &r : rasters)
                if (r.coverage[p] > 0) {
                    ++out.unrepresented_area_pixels;
                    break;
                }
            continue;
        }
        if (primary[p] >= rasters.size() || !(contributors[p] & (1U << primary[p])) ||
            contributors[p] >= (1U << rasters.size()) || rasters[primary[p]].coverage[p] <= 0)
            throw std::invalid_argument("Native area primary is outside its acquired coverage");
        for (auto v : baseline[p])
            if (!std::isfinite(v))
                throw std::invalid_argument("Nonfinite native baseline colour");
        // Numerical full-area classification only; no photometric/quality
        // residual enters this mask. The integration error is tested separately.
        if (rasters[primary[p]].coverage[p] >= 1 - 1e-9)
            continue;
        out.changed[p] = 1;
        ++out.changed_pixels;
        out.contributors[p] = 0;
        double mass = 0;
        std::array<double, 3> value{};
        for (std::size_t f = 0; f < rasters.size(); ++f) {
            const auto &r = rasters[f];
            if (!r.coverage[p])
                continue;
            mass += r.coverage[p];
            out.contributors[p] |= std::uint16_t(1U << f);
            for (unsigned c = 0; c < 3; ++c)
                value[c] += maps[f].gain[c] * r.linear_integral[p][c] + maps[f].bias[c] * r.coverage[p];
        }
        for (unsigned c = 0; c < 3; ++c) {
            const auto colour = float(value[c] / mass);
            if (!std::isfinite(colour))
                throw std::overflow_error("Area border colour exceeded float output range");
            out.maximum_change = std::max(out.maximum_change, std::abs(value[c] / mass - baseline[p][c]));
            out.rgb[p][c] = colour;
        }
    }
    return out;
}
} // namespace panorama
