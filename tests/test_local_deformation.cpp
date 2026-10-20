#include "panorama/local_deformation.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace panorama;
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
template <class F> void rejects(F action) {
    bool rejected = false;
    try {
        action();
    } catch (const std::exception &) {
        rejected = true;
    }
    require(rejected, "Invalid or uncertified local deformation was accepted");
}
Point2d oracle(Point2d p, Point2d centre, Point2d coefficient, double radius) {
    const auto r = std::hypot(p.x - centre.x, p.y - centre.y) / radius;
    const auto w = r >= 1 ? 0 : std::pow(1 - r, 4) * (1 + 4 * r);
    return {p.x + coefficient.x * w, p.y + coefficient.y * w};
}
void analytic() {
    const Point2d centre{.7, .6}, delta{.005, -.003};
    constexpr double radius = .2, regularization = 1e-4;
    const std::array<LocalDisplacement, 1> points{{{centre, delta}}};
    const auto fit = fit_local_deformation(points, radius, regularization);
    require(fit.available && fit.fitting_residuals.size() == 1 && fit.proposed.lipschitz_bound < 1,
            "Smooth known displacement did not receive an analytic no-fold certificate");
    const Point2d coefficient{delta.x / (1 + regularization), delta.y / (1 + regularization)};
    require(std::hypot(fit.proposed.coefficients[0].x - coefficient.x,
                       fit.proposed.coefficients[0].y - coefficient.y) < 1e-15,
            "Single-centre interpolation differs from its independent scalar solution");
    double maximum_inverse = 0;
    for (std::size_t y = 0; y <= 50; ++y)
        for (std::size_t x = 0; x <= 50; ++x) {
            const Point2d p{double(x) / 50, double(y) / 50};
            const auto expected = oracle(p, centre, coefficient, radius);
            const auto actual = deform_local_point(fit.proposed, p);
            require(std::hypot(actual.x - expected.x, actual.y - expected.y) < 2e-15,
                    "Compact field differs from the independent polynomial oracle");
            const auto inverse = invert_local_point(fit.proposed, actual, 1e-12);
            require(bool(inverse), "Certified local map lost a known inverse");
            maximum_inverse = std::max(maximum_inverse, std::hypot(inverse->x - p.x, inverse->y - p.y));
            if (std::hypot(p.x - centre.x, p.y - centre.y) >= radius)
                require(actual.x == p.x && actual.y == p.y,
                        "Local repair moved an originally unchanged distant region");
            constexpr double epsilon = 1e-6;
            const auto a = deform_local_point(fit.proposed, {p.x + epsilon, p.y});
            const auto b = deform_local_point(fit.proposed, {p.x - epsilon, p.y});
            const auto c = deform_local_point(fit.proposed, {p.x, p.y + epsilon});
            const auto d = deform_local_point(fit.proposed, {p.x, p.y - epsilon});
            const auto xx = (a.x - b.x) / (2 * epsilon), yx = (a.y - b.y) / (2 * epsilon);
            const auto xy = (c.x - d.x) / (2 * epsilon), yy = (c.y - d.y) / (2 * epsilon);
            require(xx * yy - xy * yx > 0, "Independent native-grid Jacobian found a folded source map");
        }
    require(maximum_inverse <= 1e-12, "A posteriori inverse bound understated actual position error");
    for (const auto width : {96U, 192U, 800U, 3888U})
        for (std::size_t y = 0; y < 80; ++y) {
            const Point2d p{0, double(y)};
            const auto forward = deform_image_coordinate(&fit.proposed, width, 80, p);
            const auto inverse = undeform_image_coordinate(&fit.proposed, width, 80, p);
            require(forward.x == p.x && forward.y == p.y && inverse && inverse->x == p.x && inverse->y == p.y,
                    "Half-pixel normalization manufactured displacement in an unchanged original border");
        }
    require(!invert_local_point(fit.proposed, {.704, .597}, 1e-15, 1),
            "Inverse exhaustion silently returned an inaccurate last iterate");
    auto false_bound = fit.proposed;
    false_bound.lipschitz_bound = 0;
    rejects([&] { (void)deform_local_point(false_bound, centre); });
    false_bound = fit.proposed;
    false_bound.displacement_bound.x = 0;
    rejects([&] { (void)invert_local_point(false_bound, centre); });
    std::cout << "local field inverse max unit error=" << maximum_inverse << '\n';
}
void multiple() {
    std::vector<LocalDisplacement> points;
    for (std::size_t y = 0; y < 3; ++y)
        for (std::size_t x = 0; x < 3; ++x)
            points.push_back({{.2 + .3 * x, .2 + .3 * y}, {.0004 * (x + 1), -.0002 * (y + 1)}});
    const auto fit = fit_local_deformation(points, .18);
    require(fit.available && fit.fitting_residuals.size() == points.size(),
            "Multi-anchor fitting dropped observations or lost a safe field");
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto value = local_displacement(fit.proposed, points[i].point);
        require(std::abs(std::hypot(value.x - points[i].displacement.x, value.y - points[i].displacement.y) -
                         fit.fitting_residuals[i]) < 1e-15,
                "Reported local fitting residual hides an original observation");
    }
    const std::array<LocalDisplacement, 2> contradictory{{{{.5, .5}, {.01, 0}}, {{.5, .5}, {-.01, 0}}}};
    const auto bad = fit_local_deformation(contradictory, .2);
    require(!bad.available && bad.fitting_residuals.size() == 2,
            "Contradictory controls escaped the global no-fold certificate");
    rejects([&] { (void)deform_local_point(bad.proposed, {.5, .5}); });
    const std::array<LocalDisplacement, 1> first{{{{.2, .2}, {.001, -.001}}}},
        second{{{{.8, .8}, {-.002, .001}}}};
    const auto a = fit_local_deformation(first, .2).proposed;
    const auto b = fit_local_deformation(second, .2).proposed;
    require(interpolate_local_deformations(a, b, 0).coefficients[0].x == a.coefficients[0].x &&
                interpolate_local_deformations(a, b, 1).centres[0].x == b.centres[0].x,
            "Trust-region endpoint changed the original certified model");
    const auto mixed = interpolate_local_deformations(a, b, .25);
    for (std::size_t y = 0; y <= 20; ++y)
        for (std::size_t x = 0; x <= 20; ++x) {
            const Point2d p{double(x) / 20, double(y) / 20};
            const auto va = local_displacement(a, p), vb = local_displacement(b, p),
                       vm = local_displacement(mixed, p);
            require(std::hypot(vm.x - (.75 * va.x + .25 * vb.x), vm.y - (.75 * va.y + .25 * vb.y)) < 1e-15,
                    "Geometric trust-region interpolation moved controls or differs from independent linear "
                    "combination");
        }
    rejects([&] { (void)interpolate_local_deformations(a, b, -.1); });
}
void smooth_basis() {
    const std::array<Point2d, 2> centres{{{.35, .5}, {.65, .5}}};
    std::vector<LocalDisplacement> points;
    for (std::size_t i = 0; i < 31; ++i) {
        const Point2d p{.2 + .02 * i, .4 + .03 * double(i % 7)};
        points.push_back({p, {.001 * std::sin(i * .7), .002 * std::cos(i * .4)}});
    }
    constexpr double radius = .5, lambda = 1e-4;
    const auto fit = fit_local_deformation_basis(points, centres, radius, lambda);
    require(fit.available && fit.fitting_residuals.size() == points.size(),
            "Smooth QR proposal lost observations or injectivity");
    double aa = lambda, bb = lambda, ab = 0;
    Point2d ya{}, yb{};
    for (auto p : points) {
        const auto weight = [&](Point2d centre) {
            const auto rr = std::hypot(p.point.x - centre.x, p.point.y - centre.y) / radius;
            return rr >= 1 ? 0 : std::pow(1 - rr, 4) * (4 * rr + 1);
        };
        const auto a = weight(centres[0]), b = weight(centres[1]);
        aa += a * a;
        bb += b * b;
        ab += a * b;
        ya.x += a * p.displacement.x;
        ya.y += a * p.displacement.y;
        yb.x += b * p.displacement.x;
        yb.y += b * p.displacement.y;
    }
    const auto determinant = aa * bb - ab * ab;
    const std::array<Point2d, 2> expected{
        {{(bb * ya.x - ab * yb.x) / determinant, (bb * ya.y - ab * yb.y) / determinant},
         {(aa * yb.x - ab * ya.x) / determinant, (aa * yb.y - ab * ya.y) / determinant}}};
    for (std::size_t k = 0; k < 2; ++k)
        require(std::hypot(expected[k].x - fit.proposed.coefficients[k].x,
                           expected[k].y - fit.proposed.coefficients[k].y) < 1e-14,
                "Streaming Givens QR disagrees with independent two-variable scalar normal-equation oracle");
    const auto reversed = [&] {
        auto p = points;
        std::reverse(p.begin(), p.end());
        return fit_local_deformation_basis(p, centres, radius, lambda);
    }();
    for (std::size_t i = 0; i < 2; ++i)
        require(std::hypot(reversed.proposed.coefficients[i].x - fit.proposed.coefficients[i].x,
                           reversed.proposed.coefficients[i].y - fit.proposed.coefficients[i].y) < 1e-14,
                "Dense sample order changed smooth geometric proposal");
    points.back().displacement = {.8, .6};
    const auto altered = fit_local_deformation_basis(points, centres, radius, lambda);
    require(altered.fitting_residuals.size() == 31 && altered.fitting_residuals.back() > .1,
            "Smooth fit silently discarded the inconvenient dense observation");
}
void invalid() {
    const std::array<LocalDisplacement, 1> points{{{{.5, .5}, {.001, 0}}}};
    rejects([&] { (void)fit_local_deformation({}, .1); });
    rejects([&] { (void)fit_local_deformation(points, 0); });
    rejects([&] { (void)fit_local_deformation(points, .2, 0); });
    auto bad = points;
    bad[0].point.x = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { (void)fit_local_deformation(bad, .2); });
    bad = points;
    bad[0].point.x = 1.1;
    rejects([&] { (void)fit_local_deformation(bad, .2); });
    const auto fit = fit_local_deformation(points, .2);
    rejects([&] { (void)invert_local_point(fit.proposed, {.5, .5}, 0); });
    rejects([&] { (void)invert_local_point(fit.proposed, {.5, .5}, 1e-10, 0); });
}
} // namespace
int main() {
    try {
        analytic();
        multiple();
        smooth_basis();
        invalid();
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
