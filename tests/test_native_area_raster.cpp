#include "panorama/native_area_raster.hpp"
#include "reference_native_area.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
using namespace panorama;
namespace {
void require(bool v, const char *m) {
    if (!v)
        throw std::runtime_error(m);
}
ForwardSourceMesh affine(std::size_t w, std::size_t h, double a = 1, double b = 0, double c = 0, double d = 1,
                         double tx = 0, double ty = 0, std::size_t columns = 2, std::size_t rows = 2) {
    std::vector<Point2d> points;
    for (std::size_t y = 0; y < rows; ++y)
        for (std::size_t x = 0; x < columns; ++x) {
            const double u = -.5 + double(w) * x / (columns - 1), v = -.5 + double(h) * y / (rows - 1);
            points.push_back({a * u + b * v + tx, c * u + d * v + ty});
        }
    return {w, h, columns, rows, points};
}
RgbImage image(std::size_t w, std::size_t h) {
    RgbImage im{w, h, std::vector<std::uint8_t>(3 * w * h)};
    for (std::size_t i = 0; i < im.pixels.size(); ++i)
        im.pixels[i] = std::uint8_t((i * 71 + i / 7) % 256);
    return im;
}
void identity() {
    const auto im = image(7, 5);
    const auto result = rasterize_native_pixel_areas(im, affine(7, 5), {0, 0, 7, 5});
    require(result.complete_mapped_area == 35 && result.retained_mapped_area == 35,
            "Identity lost acquired area");
    double maximum = 0;
    for (std::size_t p = 0; p < 35; ++p) {
        require(std::abs(result.coverage[p] - 1) < 1e-14, "Identity source-pixel coverage changed");
        for (unsigned c = 0; c < 3; ++c)
            maximum = std::max(maximum, std::abs(result.linear_integral[p][c] -
                                                 srgb_to_linear(im.pixels[3 * p + c] / 255.)));
    }
    require(maximum < 1e-14, "Identity source radiance changed beyond double geometric roundoff");
    std::cout << "Identity box-radiance maximum absolute error " << maximum << '\n';
}
void translation() {
    const auto im = image(3, 2);
    const auto result = rasterize_native_pixel_areas(im, affine(3, 2, 1, 0, 0, 1, .25, -.3), {-1, -1, 6, 5});
    for (std::size_t y = 0; y < 5; ++y)
        for (std::size_t x = 0; x < 6; ++x) {
            const auto p = y * 6 + x;
            double mass = 0;
            std::array<double, 3> sum{};
            for (std::size_t yy = 0; yy < 2; ++yy)
                for (std::size_t xx = 0; xx < 3; ++xx) {
                    const auto overlap = [](double a, double b, double c, double d) {
                        return std::max(0., std::min(b, d) - std::max(a, c));
                    };
                    const auto area =
                        overlap(double(x) - 1.5, double(x) - .5, double(xx) - .25, double(xx) + .75) *
                        overlap(double(y) - 1.5, double(y) - .5, double(yy) - .8, double(yy) + .2);
                    mass += area;
                    for (unsigned c = 0; c < 3; ++c)
                        sum[c] += area * srgb_to_linear(im.pixels[3 * (yy * 3 + xx) + c] / 255.);
                }
            require(std::abs(mass - result.coverage[p]) < 2e-15,
                    "Subpixel pixel-box coverage differs from interval oracle");
            for (unsigned c = 0; c < 3; ++c)
                require(std::abs(sum[c] - result.linear_integral[p][c]) < 2e-15,
                        "Subpixel source-cell colour differs from interval oracle");
        }
}
void diamond() {
    RgbImage im{1, 1, {97, 155, 224}};
    const auto a = std::sqrt(.5);
    const auto result = rasterize_native_pixel_areas(im, affine(1, 1, a, -a, a, a), {-1, -1, 3, 3});
    const auto centre = 2 * std::sqrt(2.) - 2, side = (1 - centre) / 4;
    for (std::size_t p = 0; p < 9; ++p) {
        const auto expected = p == 4 ? centre : (p == 1 || p == 3 || p == 5 || p == 7) ? side : 0.;
        require(std::abs(expected - result.coverage[p]) < 7e-16,
                "Rotated native cell differs from analytic diamond/box intersection");
    }
    require(std::abs(result.retained_mapped_area - 1) < 7e-16, "Rotated acquired box lost area");
    const auto far =
        rasterize_native_pixel_areas(im, affine(1, 1, a, -a, a, a, 1e8, -1e8), {1e8 - 1, -1e8 - 1, 3, 3});
    require(std::abs(far.coverage[4] - centre) < 4e-8,
            "Large chart origin erased fractional border coverage");
}
void conservation() {
    const auto im = image(7, 5);
    const std::size_t columns = 4, rows = 3;
    auto base = affine(7, 5, 1.1, .13, .08, .9, 0, 0, columns, rows);
    std::vector<Point2d> vertices(base.vertices().begin(), base.vertices().end());
    vertices[columns + 1].x += .17;
    vertices[columns + 2].y -= .11;
    const ForwardSourceMesh mesh(7, 5, columns, rows, vertices);
    const auto raster = rasterize_native_pixel_areas(im, mesh, {-3, -3, 16, 14});
    long double expected = 0;
    std::array<long double, 3> colour{};
    // Independent integral of det(J). On each bilinear mesh cell it is an
    // AFFINE function of source u,v, so its rectangle average is its centre.
    for (std::size_t y = 0; y < 5; ++y)
        for (std::size_t x = 0; x < 7; ++x)
            for (std::size_t cy = 0; cy + 1 < rows; ++cy)
                for (std::size_t cx = 0; cx + 1 < columns; ++cx) {
                    const long double sx = 7.L / (columns - 1), sy = 5.L / (rows - 1),
                                      l = std::max<long double>(x - .5L, -.5L + cx * sx),
                                      r = std::min<long double>(x + .5L, -.5L + (cx + 1) * sx),
                                      t = std::max<long double>(y - .5L, -.5L + cy * sy),
                                      b = std::min<long double>(y + .5L, -.5L + (cy + 1) * sy);
                    if (r <= l || b <= t)
                        continue;
                    const long double u = ((l + r) / 2 + .5L - cx * sx) / sx,
                                      v = ((t + b) / 2 + .5L - cy * sy) / sy;
                    const auto a = vertices[cy * columns + cx], bb = vertices[cy * columns + cx + 1],
                               cc = vertices[(cy + 1) * columns + cx],
                               dd = vertices[(cy + 1) * columns + cx + 1];
                    const long double dxu = ((bb.x - a.x) + v * (dd.x - bb.x - cc.x + a.x)) / sx,
                                      dyu = ((bb.y - a.y) + v * (dd.y - bb.y - cc.y + a.y)) / sx,
                                      dxv = ((cc.x - a.x) + u * (dd.x - bb.x - cc.x + a.x)) / sy,
                                      dyv = ((cc.y - a.y) + u * (dd.y - bb.y - cc.y + a.y)) / sy;
                    const auto area = (dxu * dyv - dyu * dxv) * (r - l) * (b - t);
                    expected += area;
                    for (unsigned c = 0; c < 3; ++c)
                        colour[c] += area * srgb_to_linear(im.pixels[3 * (y * 7 + x) + c] / 255.);
                }
    require(std::abs(raster.complete_mapped_area - expected) < 3e-13 &&
                std::abs(raster.retained_mapped_area - expected) < 3e-13,
            "Nonaffine mesh lost native mapped area across cells");
    for (unsigned c = 0; c < 3; ++c) {
        long double actual = 0;
        for (const auto &p : raster.linear_integral)
            actual += p[c];
        require(std::abs(actual - colour[c]) < 3e-13, "Nonaffine integration lost source radiance");
    }
    auto fine =
             rasterize_native_pixel_areas(im, affine(7, 5, 1.1, .13, .08, .9, 0, 0, 8, 6), {-3, -3, 16, 14}),
         coarse = rasterize_native_pixel_areas(im, affine(7, 5, 1.1, .13, .08, .9), {-3, -3, 16, 14});
    for (std::size_t i = 0; i < fine.coverage.size(); ++i) {
        require(std::abs(fine.coverage[i] - coarse.coverage[i]) < 1e-13,
                "Artificial affine mesh subdivision changed acquired coverage");
        for (unsigned c = 0; c < 3; ++c)
            require(std::abs(fine.linear_integral[i][c] - coarse.linear_integral[i][c]) < 1e-13,
                    "Artificial affine mesh subdivision changed area colours");
    }
    std::cout << "Nonaffine native area and linear RGB conserved against independent Jacobian integral\n";
}
void invalid() {
    const auto im = image(3, 2);
    const auto mesh = affine(3, 2);
    const auto rejects = [&](auto f) {
        bool failed = false;
        try {
            f();
        } catch (const std::invalid_argument &) {
            failed = true;
        } catch (const std::length_error &) {
            failed = true;
        }
        require(failed, "Invalid native area input/budget silently accepted");
    };
    rejects([&] { (void)rasterize_native_pixel_areas(im, mesh, {0, 0, 0, 3}); });
    rejects([&] { (void)rasterize_native_pixel_areas(im, mesh, {0, 0, 3, 2}, {5, 20, 20}); });
    rejects([&] { (void)rasterize_native_pixel_areas(im, mesh, {0, 0, 3, 2}, {20, 1, 20}); });
    rejects([&] { (void)rasterize_native_pixel_areas(im, mesh, {0, 0, 3, 2}, {20, 20, 1}); });
    rejects([&] { (void)rasterize_native_pixel_areas(im, affine(2, 2), {0, 0, 3, 2}); });
    const auto outside = rasterize_native_pixel_areas(im, mesh, {100, 100, 2, 2});
    require(outside.retained_mapped_area == 0 && outside.complete_mapped_area == 6,
            "Outside area became fabricated source data");
}
void oracle() {
    const auto im = image(7, 5);
    const auto base = affine(7, 5, 1.1, .13, .08, .9, 0, 0, 4, 3);
    auto points = std::vector<Point2d>(base.vertices().begin(), base.vertices().end());
    points[5].x += .17;
    points[6].y -= .11;
    const ForwardSourceMesh mesh(7, 5, 4, 3, points);
    const NativeAreaRegion roi{-3, -3, 16, 14};
    const auto actual = rasterize_native_pixel_areas(im, mesh, roi),
               expected =
                   verification::area_oracle::raster(im, mesh, roi, std::vector<std::uint8_t>(16 * 14, 1));
    for (std::size_t p = 0; p < 16 * 14; ++p) {
        require(std::abs(actual.coverage[p] - expected.coverage[p]) < 3e-13,
                "Independent intersection/hull oracle refutes native pixel coverage");
        for (unsigned c = 0; c < 3; ++c)
            require(std::abs(actual.linear_integral[p][c] - expected.linear_integral[p][c]) < 3e-13,
                    "Independent intersection/hull oracle refutes native pixel radiance");
    }
}
void borders() {
    RgbImage a{3, 2, std::vector<std::uint8_t>(18, 100)}, b{3, 2, std::vector<std::uint8_t>(18, 200)};
    const NativeAreaRegion roi{-1, -1, 7, 5};
    const std::vector<NativeAreaRaster> rasters{
        rasterize_native_pixel_areas(a, affine(3, 2, 1, 0, 0, 1, .25, -.3), roi),
        rasterize_native_pixel_areas(b, affine(3, 2, 1, 0, 0, 1, 1.5, .15), roi)};
    const auto radiance = srgb_to_linear(100 / 255.);
    std::array<radiometry::ColourMap, 2> maps;
    maps[0].gain.fill(2);
    maps[1].gain.fill(2 * radiance / srgb_to_linear(200 / 255.));
    for (auto &map : maps)
        map.bias.fill(1.2);
    std::vector<std::uint8_t> primary(35, 255);
    std::vector<std::uint16_t> contributors(35);
    std::vector<std::array<float, 3>> rgb(35);
    for (std::size_t p = 0; p < 35; ++p)
        for (std::size_t f = 0; f < 2; ++f)
            if (rasters[f].coverage[p] > .5) {
                primary[p] = std::uint8_t(f);
                contributors[p] = std::uint16_t(1U << f);
                rgb[p].fill(float(2 * radiance + 1.2));
                break;
            }
    const auto result = reconstruct_native_area_borders(rasters, maps, primary, contributors, rgb);
    require(result.changed_pixels > 0 && result.unrepresented_area_pixels > 0,
            "Fractional source borders or additional area-only coverage were not exercised");
    for (std::size_t p = 0; p < 35; ++p) {
        if (primary[p] == 255) {
            require(!result.changed[p] && result.rgb[p] == rgb[p] && !result.contributors[p],
                    "Unobserved baseline silently fabricated centre support");
            continue;
        }
        for (auto v : result.rgb[p])
            require(v > 1 && std::abs(v - (2 * radiance + 1.2)) < 1e-7,
                    "Normalized area reconstruction darkened a calibrated constant field or clipped float "
                    "radiance");
        if (!result.changed[p])
            require(result.rgb[p] == rgb[p], "Whole-primary source pixels changed");
    }
    const auto rejects = [&](auto f) {
        bool failed = false;
        try {
            f();
        } catch (const std::invalid_argument &) {
            failed = true;
        }
        require(failed, "Malformed area-border context accepted");
    };
    auto stale = rasters;
    stale[1].region.x += .25;
    rejects([&] { (void)reconstruct_native_area_borders(stale, maps, primary, contributors, rgb); });
    stale = rasters;
    stale[0].coverage[0] = -1;
    rejects([&] { (void)reconstruct_native_area_borders(stale, maps, primary, contributors, rgb); });
    stale = rasters;
    stale[0].linear_integral[0][0] = 2;
    rejects([&] { (void)reconstruct_native_area_borders(stale, maps, primary, contributors, rgb); });
    auto invalid_maps = maps;
    invalid_maps[0].gain[0] = 0;
    rejects(
        [&] { (void)reconstruct_native_area_borders(rasters, invalid_maps, primary, contributors, rgb); });
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Supply native area raster test case");
        const std::string_view which(argv[1]);
        if (which == "identity")
            identity();
        else if (which == "translation")
            translation();
        else if (which == "diamond")
            diamond();
        else if (which == "conservation")
            conservation();
        else if (which == "oracle")
            oracle();
        else if (which == "borders")
            borders();
        else if (which == "invalid")
            invalid();
        else
            throw std::invalid_argument("Unknown native area test case");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
