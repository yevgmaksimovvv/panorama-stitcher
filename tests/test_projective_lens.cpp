#include "panorama/projective_lens_bundle.hpp"
#include "reference_projective_lens.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>
using namespace panorama;
namespace {
void require(bool v, const char *m) {
    if (!v)
        throw std::runtime_error(m);
}
template <class F> void rejects(F f) {
    bool rejected = false;
    try {
        f();
    } catch (const std::exception &) {
        rejected = true;
    }
    require(rejected, "Invalid plane lens request accepted");
}
void domain() {
    const Homography h{1, 0, 0, 0, 1, 0, .0145, 0, 1 - .0145 * 99.5};
    const ProjectiveLensSource s({200, 200}, h, .8);
    for (Point2d p : std::array<Point2d, 4>{{{-.5, -.5}, {199.5, -.5}, {-.5, 199.5}, {199.5, 199.5}}}) {
        const auto c = s.centre();
        const auto d = 1 + .8 * ((p.x - c.x) * (p.x - c.x) + (p.y - c.y) * (p.y - c.y)) / 20000;
        const auto x = c.x + (p.x - c.x) / d, y = c.y + (p.y - c.y) / d;
        require(h[6] * x + h[7] * y + h[8] > 0, "Pole control is not corner-positive");
    }
    require(!s.certificate().injective && !s.certificate().pole_free && s.certificate().numerator_lower < 0,
            "Whole-source quadratic missed a pole between apparently safe corners");
    rejects([&] { s.original_to_reference({100, 100}); });
    const ProjectiveLensSource mirror({200, 200}, {-1, 0, 199, 0, 1, 0, 0, 0, 1}, .1);
    require(mirror.certificate().injective && mirror.certificate().reverses_orientation,
            "Global reflection was confused with a local fold");
}
void padding() {
    const ProjectiveLensSource lens({200,160},identity_homography,.8);
    require(lens.certificate().injective&&lens.certificate_with_native_padding({1,1}).injective,
        "Safe expanded local lens chart was refused");
    require(!lens.certificate_with_native_padding({100,100}).injective,
        "Expanded local deformation crossed the lens fold without refusal");
    const auto same=lens.certificate_with_native_padding({0,0});
    require(same.numerator_lower==lens.certificate().numerator_lower&&
        same.numerator_upper==lens.certificate().numerator_upper&&same.injective==lens.certificate().injective,
        "Zero-padding chart changed the original source certificate");
    const ProjectiveLensSource pole({200,160},{1,0,0,0,1,0,-.0049,0,1});
    require(pole.certificate().injective&&!pole.certificate_with_native_padding({10,0}).injective,
        "An original-safe projective pole entered the displaced source undetected");
    rejects([&]{(void)lens.certificate_with_native_padding({-1,0});});
}
void inverse() {
    double maximum = 0;
    for (double beta : {-.6, 0., .6}) {
        const ProjectiveLensSource s({401, 301}, {1, .04, 13, -.02, .9, -7, .0002, -.0001, 1}, beta);
        require(s.certificate().injective, "Valid complete source is uncertified");
        for (unsigned y = 0; y <= 12; ++y)
            for (unsigned x = 0; x <= 16; ++x) {
                const Point2d p{-.5 + 401. * x / 16, -.5 + 301. * y / 12};
                const auto world = s.original_to_reference(p),
                           reference = verification::reference_plane_forward(s, p);
                require(world && reference, "Acquired source corner vanished");
                maximum = std::max(maximum, std::hypot(world->x - reference->x, world->y - reference->y));
                const auto back = s.reference_to_original(*world);
                require(back && std::hypot(back->x - p.x, back->y - p.y) < 1e-8,
                        "Certified source failed full-aperture numerical inverse");
            }
    }
    require(maximum < 1e-8, "Plane lens differs from independent polynomial/radius reference");
    std::cout << "Independent forward maximum " << maximum << '\n';
}
// Independent normalized-reference SL(3) perturbation; no production increment.
ProjectiveLensSource perturbed(const ProjectiveLensSource &s, const ProjectiveLensChart &chart, unsigned k,
                               double value) {
    if (k == 8)
        return {{s.width(), s.height()}, s.homography(), s.division_coefficient() + value};
    const auto product = [](const Homography &a, const Homography &b) {
        Homography r{};
        for (unsigned i = 0; i < 3; ++i)
            for (unsigned j = 0; j < 3; ++j)
                for (unsigned q = 0; q < 3; ++q)
                    r[3 * i + j] += a[3 * i + q] * b[3 * q + j];
        return r;
    };
    const auto x = (chart.frame.width - 1) / 2., y = (chart.frame.height - 1) / 2.;
    const Homography n{1 / x, 0, -1, 0, 1 / y, -1, 0, 0, 1};
    const auto common = product(n, verification::inverse_plane(chart.reference_pose));
    auto delta = identity_homography;
    delta[k] += value;
    if (k == 0 || k == 4)
        delta[8] -= value;
    return {{s.width(), s.height()},
            product(verification::inverse_plane(common), product(delta, product(common, s.homography()))),
            s.division_coefficient()};
}
void jacobian() {
    const ProjectiveLensSource a({801, 601}, {1, .03, 17, -.02, .97, 8, .00015, -.0001, 1}, .08),
        b({701, 501}, {.95, -.04, -31, .03, 1.01, 21, -.0001, .0002, 1}, -.04);
    const ProjectiveLensChart chart{{800, 600}, {1, .02, 15, 0, 1, -8, 0, 0, 1}};
    const PointPair points{{210.3, 180.7}, {272.6, 190.1}};
    const auto exact = projective_lens_residual(a, b, points, chart);
    require(exact.valid, "Plane derivative point unobserved");
    double maximum = 0;
    for (unsigned column = 0; column < 18; ++column) {
        const bool source = column < 8 || column == 16;
        const auto k = column < 8 ? column : column < 16 ? column - 8 : 8;
        const auto plus = projective_lens_residual(source ? perturbed(a, chart, k, 1e-6) : a,
                                                   source ? b : perturbed(b, chart, k, 1e-6), points, chart);
        const auto minus =
            projective_lens_residual(source ? perturbed(a, chart, k, -1e-6) : a,
                                     source ? b : perturbed(b, chart, k, -1e-6), points, chart);
        require(plus.valid && minus.valid, "Plane finite-difference step failed");
        for (unsigned row = 0; row < 4; ++row) {
            const auto numerical = (plus.residual[row] - minus.residual[row]) / 2e-6;
            maximum = std::max(maximum, std::abs(numerical - exact.jacobian[row][column]) /
                                            std::max(1., std::abs(numerical)));
        }
    }
    require(maximum < 1e-6, "18-column plane/radial Jacobian differs from independent perturbations");
    std::cout << "Plane Jacobian discrepancy " << maximum << '\n';
}
struct Fixture {
    std::vector<ProjectiveLensSource> truth, initial;
    std::vector<SeriesFitMatch> matches;
};
Fixture fixture(bool radial = true) {
    Fixture out;
    for (unsigned f = 0; f < 5; ++f) {
        const double t = double(f) - 2;
        const Homography h{1 + .02 * t, .015 * t,  40 * t,      -.012 * t, 1 - .01 * t,
                           12 * t,      .0002 * t, -.00015 * t, 1};
        out.truth.emplace_back(SeriesFrame{800, 600}, h, radial ? -.07 + .04 * f : 0);
        auto start = h;
        if (f != 2) {
            start[0] *= 1.01;
            start[2] += 2 * t;
            start[5] -= 1.5 * t;
        }
        out.initial.emplace_back(SeriesFrame{800, 600}, start);
    }
    for (unsigned y = 0; y < 9; ++y)
        for (unsigned x = 0; x < 11; ++x) {
            const Point2d world{90. + 60 * x, 80. + 52 * y};
            std::vector<std::optional<Point2d>> points;
            for (const auto &s : out.truth) {
                auto p = verification::reference_plane_inverse(s, world);
                if (p && (p->x < 1 || p->y < 1 || p->x > 798 || p->y > 598))
                    p.reset();
                points.push_back(p);
            }
            for (unsigned f = 0; f < 5; ++f)
                for (unsigned target = f + 1; target < 5; ++target)
                    if (points[f] && points[target])
                        out.matches.push_back({f, target, {*points[f], *points[target]}, 1});
        }
    return out;
}
void fit(bool radial) {
    const auto data = fixture(radial);
    ProjectiveLensBundleConfig c;
    c.refine_division_lenses = radial;
    const auto result = refine_projective_lens_sources(data.initial, data.matches, 2, c);
    std::cout << result.status << " / cost " << result.initial_cost << " -> " << result.final_cost
              << " / rank " << result.numerical_rank << '/' << result.parameters << '\n';
    require(result.converged && !result.source_domain_limited && !result.numerically_stalled &&
                result.numerical_rank == result.parameters && result.final_cost < 1e-8,
            "Independent plane/lens fixture did not recover");
    double maximum = 0, coefficient = 0;
    for (unsigned f = 0; f < 5; ++f) {
        coefficient = std::max(coefficient, std::abs(result.proposed[f].division_coefficient() -
                                                     data.truth[f].division_coefficient()));
        for (unsigned target = 0; target < 5; ++target)
            if (f != target)
                for (unsigned y = 0; y < 7; ++y)
                    for (unsigned x = 0; x < 8; ++x) {
                        const auto p = verification::reference_plane_inverse(data.truth[f],
                                                                             {111. + 73 * x, 101. + 59 * y});
                        if (!p)
                            continue;
                        const auto expected = verification::reference_plane_pair(data.truth[f],
                                                                                 data.truth[target], *p),
                                   actual = verification::reference_plane_pair(
                                       result.proposed[f], result.proposed[target], *p, false);
                        if (expected) {
                            require(bool(actual), "Fitted plane lost known visibility");
                            maximum = std::max(maximum,
                                               std::hypot(expected->x - actual->x, expected->y - actual->y));
                        }
                    }
    }
    require(maximum < 1e-3 && coefficient < 1e-5, "Recovered plane differs at independent heldout points");
    std::cout << "Heldout pixel error " << maximum << " / lens error " << coefficient << '\n';
}
void degenerate() {
    std::vector<ProjectiveLensSource> sources;
    for (unsigned f = 0; f < 2; ++f)
        sources.emplace_back(SeriesFrame{320, 240}, identity_homography);
    std::vector<SeriesFitMatch> points;
    for (unsigned y = 0; y < 4; ++y)
        for (unsigned x = 0; x < 5; ++x) {
            const Point2d p{30. + 50 * x, 30. + 45 * y};
            points.push_back({0, 1, {p, p}, 1});
        }
    const auto result = refine_projective_lens_sources(sources, points, 0);
    require(!result.converged && result.numerical_rank < result.parameters,
            "Common radial gauge fabricated a calibrated plane");
}
void bounds() {
    const ProjectiveLensSource s({400, 300}, identity_homography, .6);
    const auto b = s.reference_bounds();
    double corner_min = INFINITY;
    for (Point2d p : std::array<Point2d, 4>{{{-.5, -.5}, {399.5, -.5}, {-.5, 299.5}, {399.5, 299.5}}})
        corner_min = std::min(corner_min, s.original_to_reference(p)->x);
    require(b.left < corner_min - 1, "Curved aperture bounds silently used four corners");
    for (unsigned y = 0; y <= 20; ++y)
        for (unsigned x = 0; x <= 24; ++x) {
            const auto q = s.original_to_reference({-.5 + 400. * x / 24, -.5 + 300. * y / 20});
            require(q && q->x >= b.left && q->x <= b.right && q->y >= b.top && q->y <= b.bottom,
                    "Conservative boundary enclosure lost an acquired point");
        }
}
void gauge() {
    const auto data = fixture(true);
    const auto original = refine_projective_lens_sources(data.initial, data.matches, 2);
    const Homography chart{1.3, .08, 71, -.03, .9, -29, 0, 0, 1};
    std::vector<ProjectiveLensSource> changed;
    for (const auto &s : data.initial)
        changed.emplace_back(SeriesFrame{s.width(), s.height()},
                             *multiply_homographies(chart, s.homography()), s.division_coefficient());
    const auto result = refine_projective_lens_sources(changed, data.matches, 2);
    require(original.converged && result.converged, "Affine reference chart change broke planar calibration");
    double maximum = 0;
    for (std::size_t f = 0; f < 5; ++f)
        for (std::size_t target = 0; target < 5; ++target)
            if (f != target) {
                const auto a = verification::reference_plane_pair(
                               original.proposed[f], original.proposed[target], {300, 250}, false),
                           b = verification::reference_plane_pair(result.proposed[f], result.proposed[target],
                                                                  {300, 250}, false);
                require(a && b, "Gauge comparison projection disappeared");
                maximum = std::max(maximum, std::hypot(a->x - b->x, a->y - b->y));
            }
    require(maximum < 1e-5, "Planar/lens fit depends on common affine chart");
}
void budget() {
    auto data = fixture(true);
    ProjectiveLensBundleConfig c;
    c.maximum_iterations = 1;
    const auto result = refine_projective_lens_sources(data.initial, data.matches, 2, c);
    require(!result.converged && result.final_cost >= 0 &&
                result.status == "projective_lens_iteration_budget",
            "One iteration fabricated complete calibration");
    require(result.proposed[2].homography() == data.initial[2].homography(),
            "Reference projective pose was not fixed");
    c.maximum_pose_increment = 0;
    rejects([&] { refine_projective_lens_sources(data.initial, data.matches, 2, c); });
    rejects([] { ProjectiveLensSource s({0, 20}, identity_homography); });
    rejects([] { ProjectiveLensSource s({20, 20}, {1, 0, 0, 0, 0, 0, 0, 0, 1}); });
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Supply projective-lens case");
        const std::string_view name = argv[1];
        if (name == "domain")
            domain();
        else if (name == "padding")
            padding();
        else if (name == "inverse")
            inverse();
        else if (name == "jacobian")
            jacobian();
        else if (name == "fit")
            fit(true);
        else if (name == "plain")
            fit(false);
        else if (name == "degenerate")
            degenerate();
        else if (name == "bounds")
            bounds();
        else if (name == "gauge")
            gauge();
        else if (name == "budget")
            budget();
        else
            throw std::invalid_argument("Unknown projective-lens case");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
