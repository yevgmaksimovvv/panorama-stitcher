#include "panorama/native_coverage_union.hpp"
#include "reference_coverage_union.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace panorama;
namespace {
void require(bool v, const char *m) {
    if (!v)
        throw std::runtime_error(m);
}
ForwardSourceMesh rectangle(double l, double t, double r, double b) {
    const std::array<Point2d, 4> q{{{l, t}, {r, t}, {l, b}, {r, b}}};
    return {1, 1, 2, 2, q};
}
ForwardSourceMesh affine(double a, double b, double c, double d, double tx, double ty) {
    std::vector<Point2d> q;
    for (double y : {-.5, .5})
        for (double x : {-.5, .5})
            q.push_back({a * x + b * y + tx, c * x + d * y + ty});
    return {1, 1, 2, 2, q};
}
double one(std::vector<ForwardSourceMesh> q) {
    return rasterize_native_coverage_union(q, {0, 0, 1, 1}).coverage[0];
}
void rectangles() {
    const auto a = rectangle(-.5, -.5, .2, .5), b = rectangle(-.1, -.5, .3, .5);
    const auto value = one({a, b});
    require(std::abs(value - .8) < 1e-15,
            "Overlapping rectangle union was replaced by clamped summed coverage");
    require(std::abs(one({a, a, a}) - .7) < 1e-15, "Duplicate captured views increased coverage opacity");
    require(std::abs(one({rectangle(-.5, -.5, -.3, .5), rectangle(.3, -.5, .5, .5)}) - .4) < 1e-15,
            "Union filled a real no-data gap");
    require(one({rectangle(10, 10, 11, 11)}) == 0, "Outside acquired footprint became opaque");
    constexpr double gap = 1e-10;
    require(std::abs(one({rectangle(-.5, -.5, 0, .5), rectangle(gap, -.5, .5, .5)}) - (1 - gap)) < 1e-15,
            "Numerical polygon merging erased a thin measured no-data gap");
    const auto left=rectangle(-.5,-.5,.4123,.5),right=rectangle(.4121,-.5,.5,.5);
    std::size_t budget=100;
    const auto joint=native_shared_area_witness(std::array{std::cref(left),std::cref(right)},{0,0,1,1},budget);
    require(joint && std::abs(joint->area-.0002)<1e-13 && joint->point.x>.4121 && joint->point.x<.4123 &&
                left.reference_to_original(joint->point) && right.reference_to_original(joint->point),
            "A real shared area between sample-grid coordinates was lost");
    const auto disjoint=rectangle(.42,-.5,.5,.5);
    require(!native_shared_area_witness(std::array{std::cref(left),std::cref(disjoint)},{0,0,1,1},budget),
            "Exact overlap search filled a gap between camera supports");
}
void diamonds() {
    const auto a = affine(.5, -.5, .5, .5, 0, 0), b = affine(.5, -.5, .5, .5, .25, 0);
    require(std::abs(one({a, b}) - .65625) < 1e-15,
            "Rotated diamond union differs from analytic inclusion-exclusion");
    const auto large = affine(std::sqrt(.5), -std::sqrt(.5), std::sqrt(.5), std::sqrt(.5), 0, 0);
    require(std::abs(one({large}) - (2 * std::sqrt(2.) - 2)) < 1e-15,
            "Clipped diamond union differs from analytic corner triangles");
}
void oracle() {
    for (unsigned k = 0; k < 12; ++k) {
        const auto angle = .13 * k, co = std::cos(angle), si = std::sin(angle);
        std::vector<ForwardSourceMesh> models{affine(.9 * co, -.6 * si, .9 * si, .6 * co, -.2, .1),
                                              affine(.7, -.17, .11, .8, .25, -.2),
                                              affine(.6, .12, -.09, .9, -.1, .22)};
        std::vector<verification::coverage_oracle::Quad> shapes;
        for (const auto &m : models)
            shapes.push_back(verification::coverage_oracle::quad(m));
        const auto actual = rasterize_native_coverage_union(models, {-1, -1, 3, 3});
        for (std::size_t y = 0; y < 3; ++y)
            for (std::size_t x = 0; x < 3; ++x) {
                const auto expected = verification::coverage_oracle::pixel_union(
                    shapes, static_cast<long double>(x) - 1, static_cast<long double>(y) - 1);
                require(std::abs(expected - actual.coverage[y * 3 + x]) < 2e-11,
                        "Independent supporting-line/hull inclusion-exclusion refutes union coverage");
            }
        std::reverse(models.begin(), models.end());
        const auto reversed = rasterize_native_coverage_union(models, {-1, -1, 3, 3});
        for (std::size_t p = 0; p < 9; ++p)
            require(std::abs(reversed.coverage[p] - actual.coverage[p]) < 1e-15,
                    "Source order changed acquired opacity");
    }
}
void subdivision() {
    std::vector<Point2d> points;
    for (unsigned y = 0; y < 3; ++y)
        for (unsigned x = 0; x < 3; ++x)
            points.push_back({-.5 + 1.5 * x, -.5 + 1.5 * y});
    points[4].x += .2;
    points[4].y -= .1;
    const ForwardSourceMesh interior(3, 3, 3, 3, points);
    const auto a = rasterize_native_coverage_union(std::array{interior}, {0, 0, 3, 3});
    for (auto v : a.coverage)
        require(std::abs(v - 1) < 2e-15,
                "Bilinear interior mesh subdivision changed acquired outer coverage");
    points[4] = {1, 1};
    points[3].x += .4;
    const ForwardSourceMesh concave(3, 3, 3, 3, points);
    const auto b = rasterize_native_coverage_union(std::array{concave}, {0, 0, 3, 3});
    require(std::abs(b.acquired_union_area - 8.4) < 3e-14 && std::abs(b.coverage[3] - 2. / 3) < 2e-15,
            "Nonconvex source boundary was replaced by its convex hull");
}
void invalid() {
    const auto a = rectangle(-.5, -.5, .1, .5), b = rectangle(-.1, -.5, .5, .5);
    const auto rejects = [](auto f) {
        bool failed = false;
        try {
            f();
        } catch (const std::exception &) {
            failed = true;
        }
        require(failed, "Invalid/over-budget native coverage silently dropped geometry");
    };
    rejects([&] { (void)rasterize_native_coverage_union({}, {0, 0, 1, 1}); });
    NativeCoverageBudget budget;
    budget.maximum_box_queries = 1;
    rejects([&] { (void)rasterize_native_coverage_union(std::array{a, b}, {0, 0, 1, 1}, budget); });
    budget = {};
    budget.maximum_polygons_per_pixel = 1;
    rejects([&] { (void)rasterize_native_coverage_union(std::array{a, b}, {0, 0, 1, 1}, budget); });
    budget = {};
    budget.maximum_mesh_cells = 1;
    rejects([&] { (void)rasterize_native_coverage_union(std::array{a, b}, {0, 0, 1, 1}, budget); });
    const std::array<Point2d, 4> folded{{{0, 0}, {1, 0}, {1, 1}, {0, 1}}};
    const ForwardSourceMesh invalid_mesh(1, 1, 2, 2, folded);
    rejects([&] { (void)rasterize_native_coverage_union(std::array{invalid_mesh}, {0, 0, 1, 1}); });
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Supply coverage union test case");
        const std::string_view name(argv[1]);
        if (name == "rectangles")
            rectangles();
        else if (name == "diamonds")
            diamonds();
        else if (name == "oracle")
            oracle();
        else if (name == "subdivision")
            subdivision();
        else if (name == "invalid")
            invalid();
        else
            throw std::invalid_argument("Unknown native coverage union test");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
