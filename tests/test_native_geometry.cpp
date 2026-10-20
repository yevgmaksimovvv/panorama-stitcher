#include "panorama/native_geometry.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string_view>

namespace {
using namespace panorama;
using Point = std::array<long double, 2>;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
    bool rejected = false;
    try {
        f();
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "Invalid native coordinate input was accepted");
}
Point reference_project(const Homography &h, Point p) {
    const long double z = h[6] * p[0] + h[7] * p[1] + h[8];
    return {(h[0] * p[0] + h[1] * p[1] + h[2]) / z, (h[3] * p[0] + h[4] * p[1] + h[5]) / z};
}
Point reference_grid(Point p, SeriesFrame from, SeriesFrame to) {
    return {(p[0] + .5L) * to.width / from.width - .5L, (p[1] + .5L) * to.height / from.height - .5L};
}
Point reference_surface(Point p, const SeriesSurface &s) {
    if (s.kind == SeriesSurfaceKind::planar)
        return p;
    const long double x = (p[0] - s.principal.x) / s.focal;
    return {s.principal.x + s.focal * std::atan(x), s.principal.y + (p[1] - s.principal.y) / std::sqrt(1 + x * x)};
}
void grid() {
    const NativePixelGrid g{{101, 79}, {37, 28}};
    const auto a = native_to_working_grid(g), b = working_to_native_grid(g);
    for (const Point p : {Point{0, 0}, Point{100, 78}, Point{25.5L, 61.25L}}) {
        const auto expected = reference_grid(p, g.original, g.working);
        const auto actual = project(a, {double(p[0]), double(p[1])});
        const auto back = actual ? project(b, *actual) : std::nullopt;
        require(actual && back && std::abs(actual->x - expected[0]) < 1e-12 &&
                    std::abs(actual->y - expected[1]) < 1e-12 && std::abs(back->x - p[0]) < 1e-11 &&
                    std::abs(back->y - p[1]) < 1e-11,
                "Pixel-centre conversion differs from independent rational-grid oracle");
    }
    require(project(a, {0, 0})->x < 0 && project(a, {100, 78})->x > g.working.width - 1,
            "Original first/last pixel centres were cropped to the working centre hull");
}
void oracle() {
    std::mt19937 rng(999983);
    std::size_t checked = 0;
    for (std::size_t trial = 0; trial < 320; ++trial) {
        std::array<NativePixelGrid, 3> grids;
        std::array<Homography, 3> poses;
        for (std::size_t i = 0; i < 3; ++i) {
            auto &g = grids[i];
            g.original = {std::size_t(41 + rng() % 2200), std::size_t(37 + rng() % 1700)};
            g.working = {std::size_t(11 + rng() % 20), std::size_t(11 + rng() % 20)};
            // Unequal scale factors are deliberate, including different frame sizes.
            poses[i] = {1 + .01 * (int(rng() % 7) - 3),
                        .03,
                        double(int(rng() % 9) - 4),
                        -.02,
                        1 + .01 * (int(rng() % 7) - 3),
                        double(int(rng() % 9) - 4),
                        .0002,
                        -.0001,
                        1};
        }
        const auto reference = trial % 3;
        poses[reference] = identity_homography;
        for (const auto kind : {SeriesSurfaceKind::planar, SeriesSurfaceKind::cylindrical}) {
            const SeriesSurface surface{kind, 27.3, {12.4, 14.1}};
            const auto lifted = lift_native_coordinates(grids, poses, surface, reference);
            for (std::size_t i = 0; i < grids.size(); ++i)
                for (std::size_t j = 0; j < 40; ++j) {
                    const Point p{(grids[i].original.width - 1) * (rng() / static_cast<long double>(rng.max())),
                                  (grids[i].original.height - 1) * (rng() / static_cast<long double>(rng.max()))};
                    const auto working = reference_grid(p, grids[i].original, grids[i].working);
                    const auto projected = reference_surface(reference_project(poses[i], working), surface);
                    const auto expected =
                        reference_grid(projected, grids[reference].working, grids[reference].original);
                    const auto q = project(lifted.poses[i], {double(p[0]), double(p[1])});
                    const auto actual = q ? series_surface_point(lifted.surface, *q) : std::nullopt;
                    require(actual && std::abs(actual->x - expected[0]) < 1e-8L &&
                                std::abs(actual->y - expected[1]) < 1e-8L,
                            "Native source/projected-chart conversion does not commute with independent oracle");
                    const auto ref_back = series_reference_point(lifted.surface, *actual);
                    require(ref_back && std::hypot(ref_back->x - q->x, ref_back->y - q->y) < 1e-8,
                            "Lifted chart did not retain a one-warp inverse");
                    ++checked;
                }
        }
    }
    std::cout << "independent native grid/projective/cylindrical points=" << checked << '\n';
}
void half_pixel() {
    const std::array<NativePixelGrid, 2> grids{{{{9, 7}, {4, 3}}, {{101, 80}, {5, 4}}}};
    const std::array<Homography, 2> poses{{{1.04, .06, -1.2, -.02, .97, 2.1, .0004, .0002, 1}, identity_homography}};
    const auto lifted = lift_native_coordinates(grids, poses, {}, 1);
    const Point p{3, 2};
    const auto actual = project(lifted.poses[0], {3, 2});
    // Deliberately wrong scale-only conversion: the regression must detect it.
    const auto wrong_work = Point{p[0] * grids[0].working.width / grids[0].original.width,
                                  p[1] * grids[0].working.height / grids[0].original.height};
    const auto wrong_ref = reference_project(poses[0], wrong_work);
    const auto wrong = Point{wrong_ref[0] * grids[1].original.width / grids[1].working.width,
                             wrong_ref[1] * grids[1].original.height / grids[1].working.height};
    require(actual && std::hypot(actual->x - wrong[0], actual->y - wrong[1]) > .1,
            "Native coordinate negative control failed to expose a scale-only half-pixel error");
}
void bounds() {
    const std::array<NativePixelGrid, 1> grid{{{{100, 80}, {10, 8}}}};
    const std::array<Homography, 1> poses{identity_homography};
    const auto lifted = lift_native_coordinates(grid, poses);
    const auto all = native_canvas_bounds(lifted);
    require(all.available && all.origin_x <= 0 && all.origin_y <= 0 &&
                all.origin_x + static_cast<long long>(all.width) > 99 &&
                all.origin_y + static_cast<long long>(all.height) > 79,
            "Native bounds cropped original pixel-centre border bands");
    const auto work_bounds = series_surface_bounds(grid[0].working, poses[0], {});
    const auto wrong_min = project(lifted.working_chart_to_native, {work_bounds->min_x, work_bounds->min_y}),
               wrong_max = project(lifted.working_chart_to_native, {work_bounds->max_x, work_bounds->max_y});
    require(wrong_min && wrong_max && wrong_min->x > 4 && wrong_max->x < 95,
            "Original-border negative control did not distinguish scaled working bounds");
    for (const auto kind : {SeriesSurfaceKind::planar, SeriesSurfaceKind::cylindrical}) {
        const std::array<Homography, 1> transformed{{{.97, .15, -4, -.08, 1.03, 5, .0003, -.0001, 1}}};
        const auto coordinates = lift_native_coordinates(grid, transformed, {kind, 6.3, {5.2, 4.1}});
        const auto b = native_canvas_bounds(coordinates);
        require(b.available, "Valid native curve footprint was refused");
        for (std::size_t edge = 0; edge < 4; ++edge)
            for (std::size_t i = 0; i <= 20000; ++i) {
                const long double t = i / 20000.L;
                const Point p = edge == 0   ? Point{99 * t, 0}
                                : edge == 1 ? Point{99, 79 * t}
                                : edge == 2 ? Point{99 * t, 79}
                                            : Point{0, 79 * t};
                const auto working = reference_grid(p, grid[0].original, grid[0].working);
                const auto q = reference_grid(
                    reference_surface(reference_project(transformed[0], working), {kind, 6.3, {5.2, 4.1}}),
                    grid[0].working, grid[0].original);
                require(q[0] >= b.origin_x - 1e-9L && q[1] >= b.origin_y - 1e-9L &&
                            q[0] <= b.origin_x + b.width - 1 + 1e-9L && q[1] <= b.origin_y + b.height - 1 + 1e-9L,
                        "Original curved edge extrema escaped native union bounds");
            }
    }
    require(!native_canvas_bounds(lifted, 100).available, "Native canvas pixel budget was bypassed");
}
void large_frames() {
    const NativePixelGrid grid{{3888, 2592}, {1224, 816}};
    rejects([&] { (void)series_surface_bounds(grid.original, identity_homography, {}); });
    require(bool(series_surface_bounds(grid.original, identity_homography, {}, 32'000'000)),
            "Explicit original-resolution bound analysis rejected a 10MP source");
    const std::array<NativePixelGrid, 2> grids{grid, grid};
    const std::array<Homography, 2> poses{identity_homography, Homography{1, 0, 120, 0, 1, 0, 0, 0, 1}};
    auto lifted = lift_native_coordinates(grids, poses, {SeriesSurfaceKind::cylindrical, 1400, {611.5, 407.5}});
    require(native_canvas_bounds(lifted).available, "Native 10MP source union bounds were unavailable");
    lifted.poses[1] = {1, 0, 0, 0, 1, 0, .01, 0, -1};
    const auto refused = native_canvas_bounds(lifted);
    require(!refused.available && refused.refused_frame == 1 && refused.status == "refused_native_frame_footprint",
            "Native bounds silently dropped a frame crossing a projective pole");
}
void invalid() {
    const NativePixelGrid good{{100, 80}, {50, 40}};
    for (const auto g : {NativePixelGrid{{0, 80}, {50, 40}}, NativePixelGrid{{100, 80}, {101, 40}},
                         NativePixelGrid{{100, 80}, {50, 81}}, NativePixelGrid{{32'000'001, 1}, {1, 1}}})
        rejects([&] { (void)native_to_working_grid(g); });
    const std::array<NativePixelGrid, 1> grids{good};
    const std::array<Homography, 1> poses{identity_homography};
    rejects([&] { (void)lift_native_coordinates({}, poses); });
    rejects([&] { (void)lift_native_coordinates(grids, {}); });
    rejects([&] { (void)lift_native_coordinates(grids, poses, {}, 1); });
    const std::array<Homography, 1> singular{Homography{}};
    rejects([&] { (void)lift_native_coordinates(grids, singular); });
    auto c = lift_native_coordinates(grids, poses);
    rejects([&] { (void)native_canvas_bounds(c, 32'000'001); });
    c.surface = {SeriesSurfaceKind::cylindrical, 100, {1e300, 1e300}};
    require(!native_canvas_bounds(c).available, "An out-of-integer-range native origin was converted unsafely");
    rejects([&] { (void)series_surface_bounds(good.original, poses[0], {}, 32'000'001); });
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Expected native geometry test name");
        const std::string_view name = argv[1];
        if (name == "grid")
            grid();
        else if (name == "oracle")
            oracle();
        else if (name == "half_pixel")
            half_pixel();
        else if (name == "bounds")
            bounds();
        else if (name == "large_frames")
            large_frames();
        else if (name == "invalid")
            invalid();
        else
            throw std::invalid_argument("Unknown native geometry test");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
