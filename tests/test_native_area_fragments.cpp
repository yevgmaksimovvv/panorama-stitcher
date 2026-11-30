#include "panorama/native_area_fragments.hpp"
#include "panorama/native_coverage_union.hpp"
#include "reference_coverage_union.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <stdexcept>
using namespace panorama;
namespace {
void require(bool v, const char *m) {
    if (!v)
        throw std::runtime_error(m);
}
NativeAreaFragment rect(std::size_t source, double left, double right, std::array<double, 3> rgb) {
    NativeAreaFragment f;
    f.source = source;
    f.vertices = 4;
    f.polygon = {Point2d{left, -.5}, Point2d{right, -.5}, Point2d{right, .5}, Point2d{left, .5}};
    f.raw_linear_rgb = rgb;
    return f;
}
void preferred() {
    const std::array fragments{rect(0, -.5, .1, {1, 0, 0}), rect(1, -.5, .5, {0, 0, 1})};
    const std::array<radiometry::ColourMap, 2> maps{};
    const auto r = integrate_native_area_fragments(fragments, maps, std::array<std::size_t, 2>{0, 1});
    require(std::abs(r.coverage - 1) < 1e-15 && std::abs(r.preferred_integral[0] - .6) < 1e-15 &&
                std::abs(r.preferred_integral[2] - .4) < 1e-15,
            "Preferred renderer extrapolated the sharp partial view across unobserved area");
    require(std::abs(r.uniform_integral[0] - .3) < 1e-15 && std::abs(r.uniform_integral[2] - .7) < 1e-15,
            "Uniform per-world-point mixture differs from analytic visibility integration");
    require(std::abs(r.preferred_source_mass[0] - .6) < 1e-15 &&
                std::abs(r.preferred_source_mass[1] - .4) < 1e-15,
            "Preferred source ownership lost native area provenance");
    const auto reversed = integrate_native_area_fragments(fragments, maps, std::array<std::size_t, 2>{1, 0});
    require(std::abs(reversed.preferred_integral[2] - 1) < 1e-15 && reversed.preferred_integral[0] == 0,
            "Priority did not select the first genuinely available acquired view");
    auto colour = maps;
    colour[0].gain.fill(2);
    colour[0].bias.fill(-.1);
    colour[1].bias.fill(1.2);
    const auto signed_result =
        integrate_native_area_fragments(fragments, colour, std::array<std::size_t, 2>{0, 1});
    require(std::abs(signed_result.preferred_integral[0] - 1.62) < 1e-14 &&
                std::abs(signed_result.preferred_integral[1] - .42) < 1e-14,
            "Area fusion clipped canonical colour or applied affine offsets without coverage mass");
}
void support() {
    const std::array<radiometry::ColourMap, 2> maps{};
    const std::array<std::size_t, 2> order{0, 1};
    const auto duplicate = integrate_native_area_fragments(
        std::array{rect(0, -.2, .2, {1, 0, 0}), rect(1, -.2, .2, {0, 0, 1})}, maps, order);
    require(std::abs(duplicate.coverage - .4) < 1e-15 &&
                std::abs(duplicate.preferred_integral[0] - .4) < 1e-15 &&
                std::abs(duplicate.uniform_integral[0] - .2) < 1e-15,
            "Duplicate captured footprint doubled opacity");
    const auto gap = integrate_native_area_fragments(
        std::array{rect(0, -.5, -.3, {1, 0, 0}), rect(1, .3, .5, {0, 0, 1})}, maps, order);
    require(std::abs(gap.coverage - .4) < 1e-15 && std::abs(gap.preferred_integral[0] - .2) < 1e-15 &&
                std::abs(gap.preferred_integral[2] - .2) < 1e-15,
            "Area fusion painted unobserved geometry between disjoint fragments");
    const auto detail=subdivide_native_area_pixel(std::array{rect(0,-.5,-.125,{1,0,0}),
                                                            rect(1,.125,.5,{0,0,1})},maps,order,1.,8);
    double mass=0,red=0,blue=0;
    for (std::size_t p=0;p<detail.size();++p) {
        const auto &sample=detail[p];
        const auto col=p%8;
        const auto sources=col<3 ? 1U : col>4 ? 2U : 0U;
        require(sample.contributors==sources && sample.coverage==double(sources!=0),
                "A finer raster confused two disjoint original supports or filled their gap");
        mass+=sample.coverage;
        red+=sample.coverage*sample.rgb[0];
        blue+=sample.coverage*sample.rgb[2];
    }
    require(mass==48 && red==24 && blue==24,"Subpixel refinement changed parent area or colour mass");
    const auto empty = integrate_native_area_fragments({}, maps, order);
    require(empty.coverage == 0 && empty.preferred_integral == std::array<double, 3>{},
            "Empty source support produced rendered radiance");
}
void oracle() {
    for (unsigned k = 0; k < 8; ++k) {
        const auto theta = .17 * k, co = std::cos(theta), si = std::sin(theta);
        std::vector<NativeAreaFragment> fragments;
        const std::array<std::array<double, 6>, 3> matrices{
            {{{.5 * co, -.4 * si, .5 * si, .4 * co, -.12, .08}},
             {{.5, -.13, .08, .5, .16, -.14}},
             {{.45, .06, -.04, .48, -.08, .17}}}};
        std::vector<verification::coverage_oracle::Quad> shapes;
        for (std::size_t f = 0; f < 3; ++f) {
            NativeAreaFragment piece;
            piece.source = f;
            piece.vertices = 4;
            piece.raw_linear_rgb = {.15 + .2 * f, .7 - .1 * f, .2 + .1 * f};
            const auto &m = matrices[f];
            std::array<Point2d, 4> q{};
            std::size_t j = 0;
            for (auto p : std::array<Point2d, 4>{{{-.5, -.5}, {.5, -.5}, {.5, .5}, {-.5, .5}}})
                q[j++] = {m[0] * p.x + m[1] * p.y + m[4], m[2] * p.x + m[3] * p.y + m[5]};
            for (unsigned i = 0; i < 4; ++i)
                piece.polygon[i] = q[i];
            fragments.push_back(piece);
            verification::coverage_oracle::Quad shape{};
            for (unsigned i = 0; i < 4; ++i)
                shape[i] = {q[i].x, q[i].y};
            shapes.push_back(shape);
        }
        const std::array<radiometry::ColourMap, 3> maps{};
        const auto r = integrate_native_area_fragments(fragments, maps, std::array<std::size_t, 3>{0, 1, 2});
        long double area = 0;
        std::array<long double, 3> preferred{}, uniform{};
        const verification::coverage_oracle::Quad box{{{-.5, -.5}, {.5, -.5}, {.5, .5}, {-.5, .5}}};
        for (unsigned mask = 1; mask < 8; ++mask) {
            std::vector<verification::coverage_oracle::Quad> subset{box};
            unsigned count = 0, last = 0;
            for (unsigned f = 0; f < 3; ++f)
                if (mask & (1U << f)) {
                    subset.push_back(shapes[f]);
                    ++count;
                    last = f;
                }
            const auto a = verification::coverage_oracle::intersection(subset), sign = count % 2 ? 1.L : -1.L;
            area += sign * a;
            for (unsigned c = 0; c < 3; ++c) {
                preferred[c] += sign * a * fragments[last].raw_linear_rgb[c];
                for (unsigned f = 0; f < 3; ++f)
                    if (mask & (1U << f))
                        uniform[c] += sign * a * fragments[f].raw_linear_rgb[c] / count;
            }
        }
        require(std::abs(r.coverage - area) < 2e-11,
                "Independent inclusion-exclusion refutes fragment union area");
        for (unsigned c = 0; c < 3; ++c)
            require(std::abs(r.preferred_integral[c] - preferred[c]) < 2e-11 &&
                        std::abs(r.uniform_integral[c] - uniform[c]) < 2e-11,
                    "Independent inclusion-exclusion refutes fragment radiance ownership");
    }
}
void capture() {
    RgbImage image{3, 2, std::vector<std::uint8_t>(18)};
    for (std::size_t i = 0; i < image.pixels.size(); ++i)
        image.pixels[i] = std::uint8_t(30 + i * 11);
    std::vector<Point2d> points;
    for (unsigned y = 0; y < 3; ++y)
        for (unsigned x = 0; x < 3; ++x) {
            const auto u = -.5 + 1.5 * x, v = -.5 + y;
            points.push_back({1.1 * u + .1 * v + .2, .05 * u + .9 * v - .1});
        }
    points[4].x += .07;
    const ForwardSourceMesh mesh(3, 2, 3, 3, points);
    const NativeAreaRegion region{-1, -1, 7, 5};
    std::vector<std::uint8_t> selected(35, 1);
    selected[2] = selected[15] = 0;
    auto fragments = collect_native_area_fragments(image, mesh, region, selected, 0);
    const auto reference = rasterize_native_pixel_areas(image, mesh, region);
    std::map<std::size_t, std::vector<NativeAreaFragment>> groups;
    for (const auto &f : fragments) {
        require(selected[f.pixel] && f.native_pixel < 6,
                "Native capture read outside selected/acquired cells");
        groups[f.pixel].push_back(f);
    }
    const std::array<radiometry::ColourMap, 1> maps{};
    for (std::size_t p = 0; p < 35; ++p)
        if (selected[p]) {
            const auto r = integrate_native_area_fragments(groups[p], maps, std::array<std::size_t, 1>{0});
            require(std::abs(r.coverage - reference.coverage[p]) < 2e-13,
                    "Fragment partition changed acquired pixel coverage");
            for (unsigned c = 0; c < 3; ++c)
                require(std::abs(r.preferred_integral[c] - reference.linear_integral[p][c]) < 2e-13 &&
                            std::abs(r.uniform_integral[c] - reference.linear_integral[p][c]) < 2e-13,
                        "Fragment partition changed known native radiance");
        }
}
void invalid() {
    const std::array<radiometry::ColourMap, 2> maps{};
    const std::array<std::size_t, 2> order{0, 1};
    const auto a = rect(0, -.5, .1, {1, 0, 0}), b = rect(1, -.5, .5, {0, 0, 1});
    const auto rejects = [](auto f) {
        bool failed = false;
        try {
            f();
        } catch (const std::exception &) {
            failed = true;
        }
        require(failed, "Invalid fragment fusion context or budget accepted");
    };
    rejects([&] {
        (void)integrate_native_area_fragments(std::array{a, b}, maps, std::array<std::size_t, 2>{0, 0});
    });
    auto same = b;
    same.source = 0;
    rejects([&] { (void)integrate_native_area_fragments(std::array{a, same}, maps, order); });
    NativeFragmentFusionBudget budget;
    budget.maximum_fragments = 1;
    rejects([&] { (void)integrate_native_area_fragments(std::array{a, b}, maps, order, budget); });
    budget = {};
    budget.maximum_segment_pairs = 1;
    rejects([&] { (void)integrate_native_area_fragments(std::array{a, b}, maps, order, budget); });
    budget = {};
    budget.maximum_vertical_segments = 1;
    rejects([&] { (void)integrate_native_area_fragments(std::array{a, b}, maps, order, budget); });
    auto outside = a;
    outside.polygon[0].x = -.7;
    rejects([&] { (void)integrate_native_area_fragments(std::array{outside}, maps, order); });
}
void many_views() {
    std::vector<NativeAreaFragment> fragments;
    std::vector<radiometry::ColourMap> maps(15);
    std::vector<std::size_t> order(15);
    std::vector<double> events{-.5, .5};
    for (std::size_t f = 0; f < 15; ++f) {
        const auto left = -.35 + .02 * f, right = .35 - .007 * f;
        fragments.push_back(rect(f, left, right, {.1 + .03 * f, .8 - .02 * f, .2 + .01 * f}));
        events.push_back(left);
        events.push_back(right);
        order[f] = 14 - f;
    }
    const auto r = integrate_native_area_fragments(fragments, maps, order);
    std::sort(events.begin(), events.end());
    long double coverage = 0;
    std::array<long double, 3> preferred{}, uniform{};
    for (std::size_t i = 1; i < events.size(); ++i) {
        const auto x = (events[i - 1] + events[i]) / 2, width = events[i] - events[i - 1];
        std::vector<std::size_t> active;
        for (auto f : order)
            if (x > fragments[f].polygon[0].x && x < fragments[f].polygon[1].x)
                active.push_back(f);
        if (active.empty())
            continue;
        coverage += width;
        for (unsigned c = 0; c < 3; ++c) {
            preferred[c] += width * fragments[active[0]].raw_linear_rgb[c];
            long double sum = 0;
            for (auto f : active)
                sum += fragments[f].raw_linear_rgb[c];
            uniform[c] += width * sum / active.size();
        }
    }
    require(std::abs(r.coverage - coverage) < 2e-14 && std::abs(r.coverage - .7) < 2e-14,
            "Fifteen coobserved views increased acquired opacity");
    for (unsigned c = 0; c < 3; ++c)
        require(std::abs(r.preferred_integral[c] - preferred[c]) < 2e-13 &&
                    std::abs(r.uniform_integral[c] - uniform[c]) < 2e-13,
                "Independent rectangular visibility partition refutes 15-view radiance fusion");
    std::reverse(fragments.begin(), fragments.end());
    const auto reversed = integrate_native_area_fragments(fragments, maps, order);
    for (unsigned c = 0; c < 3; ++c)
        require(std::abs(reversed.preferred_integral[c] - r.preferred_integral[c]) < 1e-14 &&
                    std::abs(reversed.uniform_integral[c] - r.uniform_integral[c]) < 1e-14,
                "Fragment storage order changed preferred or uniform source radiance");
}
void sliver() {
    const double right = std::nextafter(.5, 1.);
    const std::array<Point2d, 4> vertices{{{-.5, -.5}, {right, -.5}, {-.5, .5}, {right, .5}}};
    const ForwardSourceMesh mesh(2, 1, 2, 2, vertices);
    const NativeAreaRegion region{0, 0, 2, 1};
    const auto coverage = rasterize_native_coverage_union(std::array{mesh}, region);
    require(coverage.coverage[1] > 0 && std::abs(coverage.coverage[1] - (right - .5)) < 1e-30,
            "Geometric query rounding dropped an acquired corner sliver");
    const RgbImage image{2, 1, {255, 0, 0, 0, 0, 255}};
    const std::array<std::uint8_t, 2> selected{0, 1};
    const auto fragments = collect_native_area_fragments(image, mesh, region, selected, 0);
    const std::array<radiometry::ColourMap, 1> maps{};
    const auto fused = integrate_native_area_fragments(fragments, maps, std::array<std::size_t, 1>{0});
    require(fused.coverage > 0 && std::abs(fused.coverage - coverage.coverage[1]) < 1e-30 &&
                fused.preferred_integral[0] == 0 &&
                std::abs(fused.preferred_integral[2] / fused.coverage - 1) < 1e-15,
            "Native corner sliver lost its acquired source colour");
    const auto delta = std::nextafter(-.5, 0.) + .5;
    NativeAreaFragment a;
    a.vertices = 3;
    a.polygon = {Point2d{-.5, -.5}, Point2d{-.5 + delta, -.5}, Point2d{-.5, -.5 + delta}};
    a.raw_linear_rgb = {1, 0, 0};
    auto b = a;
    b.source = 1;
    b.raw_linear_rgb = {0, 0, 1};
    const std::array<radiometry::ColourMap, 2> two_maps{};
    const auto triangle =
        integrate_native_area_fragments(std::array{a, b}, two_maps, std::array<std::size_t, 2>{0, 1});
    const auto exact = .5 * delta * delta;
    require(triangle.coverage == exact && triangle.preferred_integral[0] == exact &&
                triangle.uniform_integral[0] == .5 * exact,
            "A nonrepresentable midpoint doubled or erased a tiny acquired triangle");
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Supply native fragment test case");
        const std::string_view name(argv[1]);
        if (name == "preferred")
            preferred();
        else if (name == "support")
            support();
        else if (name == "oracle")
            oracle();
        else if (name == "capture")
            capture();
        else if (name == "many_views")
            many_views();
        else if (name == "sliver")
            sliver();
        else if (name == "invalid")
            invalid();
        else
            throw std::invalid_argument("Unknown native fragment test");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
