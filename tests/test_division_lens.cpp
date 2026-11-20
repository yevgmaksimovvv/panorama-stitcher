#include "panorama/division_lens.hpp"
#include "panorama/rotation_camera_bundle.hpp"
#include "panorama/rotation_camera_validation.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>

using namespace panorama;
namespace {
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
template <class F> void rejects(F action) {
    bool rejected = false;
    try {
        action();
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "Noninvertible or invalid lens context accepted");
}
Homography multiply(const Homography &a, const Homography &b) {
    Homography out{};
    for (unsigned i = 0; i < 3; ++i)
        for (unsigned j = 0; j < 3; ++j)
            for (unsigned k = 0; k < 3; ++k)
                out[3 * i + j] += a[3 * i + k] * b[3 * k + j];
    return out;
}
Homography axis(unsigned axis, double amount) {
    const auto c = std::cos(amount), s = std::sin(amount);
    if (axis == 0)
        return {1, 0, 0, 0, c, -s, 0, s, c};
    if (axis == 1)
        return {c, 0, s, 0, 1, 0, -s, 0, c};
    return {c, -s, 0, s, c, 0, 0, 0, 1};
}
// Independent long-double radius bisection: no production inverse formula,
// camera projection, camera increment, residual or derivative is used.
Point2d bisect_native(Point2d ideal, long double radius_squared, long double beta) {
    const long double norm = std::hypot((long double)ideal.x, (long double)ideal.y);
    if (norm == 0)
        return {};
    long double left = 0, right = std::sqrt(radius_squared);
    require(norm <= right / (1 + beta), "Reference point outside aperture disk");
    for (unsigned i = 0; i < 100; ++i) {
        const auto middle = (left + right) / 2;
        if (middle / (1 + beta * middle * middle / radius_squared) < norm)
            left = middle;
        else
            right = middle;
    }
    const auto gain = (left + right) / (2 * norm);
    return {double(gain * ideal.x), double(gain * ideal.y)};
}
void inverse() {
    double maximum = 0;
    for (double beta : {-.8, -.2, 0., .2, .8})
        for (int y = -8; y <= 8; ++y)
            for (int x = -8; x <= 8; ++x) {
                const Point2d p{7. * x, 7. * y};
                const long double denominator = 1 + (long double)beta * (p.x * p.x + p.y * p.y) / 10000;
                const Point2d ideal{double(p.x / denominator), double(p.y / denominator)};
                const auto q = division_native_offset(ideal, 10000, beta);
                const auto reference = bisect_native(ideal, 10000, beta);
                require(bool(q), "Invertible radial sample became unknown");
                maximum = std::max(maximum, std::hypot(q->offset.x - reference.x, q->offset.y - reference.y));
                const auto back = division_ideal_offset(q->offset, 10000, beta);
                require(back && std::hypot(back->x - ideal.x, back->y - ideal.y) < 1e-10,
                        "Division inverse does not satisfy original equation");
            }
    require(maximum < 1e-10, "Division analytic inverse differs from independent bisection");
    std::cout << "Independent scalar inverse maximum error " << maximum << '\n';
}
void derivative() {
    double maximum = 0;
    for (double beta : {-.2, 0., .2}) {
        const Point2d p{23, -31};
        const auto exact = division_native_offset(p, 10000, beta);
        require(bool(exact), "Derivative sample unavailable");
        for (unsigned c = 0; c < 3; ++c) {
            auto a = p, b = p;
            double ba = beta, bb = beta;
            const auto h = c == 2 ? 1e-6 : 1e-5;
            if (c == 0) {
                a.x += h;
                b.x -= h;
            } else if (c == 1) {
                a.y += h;
                b.y -= h;
            } else {
                ba += h;
                bb -= h;
            }
            const auto plus = division_native_offset(a, 10000, ba),
                       minus = division_native_offset(b, 10000, bb);
            require(plus && minus, "Derivative perturbation lost monotone branch");
            const Point2d numerical{(plus->offset.x - minus->offset.x) / (2 * h),
                                    (plus->offset.y - minus->offset.y) / (2 * h)};
            const Point2d expected = c == 2 ? exact->coefficient_derivative
                                            : Point2d{exact->jacobian[0][c], exact->jacobian[1][c]};
            maximum =
                std::max({maximum, std::abs(numerical.x - expected.x), std::abs(numerical.y - expected.y)});
        }
    }
    require(maximum < 1e-8, "Division inverse Jacobian differs from finite differences");
    std::cout << "Division derivative maximum discrepancy " << maximum << '\n';
}
void rays() {
    for (double beta : {-.6, 0., .6}) {
        const RotationCamera c({401, 301, 330, 350, 197, 148}, multiply(axis(1, .23), axis(0, -.11)), beta);
        require(c.aperture_radius_squared() == 203.5 * 203.5 + 152.5 * 152.5,
                "Owned division coefficient has the wrong aperture normalization");
        for (unsigned y = 0; y <= 12; ++y)
            for (unsigned x = 0; x <= 16; ++x) {
                const Point2d p{-.5 + 401. * x / 16, -.5 + 301. * y / 12};
                const auto ray = c.original_direction(p);
                const auto q = ray ? c.original_coordinate(*ray) : std::nullopt;
                require(q && std::hypot(q->x - p.x, q->y - p.y) < 1e-9,
                        "Division camera lost an acquired source point or round trip");
            }
        require(!c.original_direction({-.6, 0}) &&
                    !c.original_coordinate({-c.optical_axis().x, -c.optical_axis().y, -c.optical_axis().z}),
                "Distorted camera accepted absent/behind-camera ray");
        const std::array<RotationCamera, 2> rig{c, c};
        NativeImageGeometryAudit context;
        context.original_sizes = {{{401, 301}}, {{401, 301}}};
        const std::array<SeriesFitMatch, 1> correspondence{{{0, 1, {{197, 148}, {197, 148}}, 1}}};
        const auto visibility = assess_rotation_hypothesis_visibility(rig, context, correspondence);
        require(visibility.complete_source_domains && visibility.fitting_observations_positive_depth,
                "Certified division aperture was lost at the pipeline source-domain gate");
    }
}
void scale() {
    const auto r = multiply(axis(1, .23), axis(0, -.11));
    const RotationCamera a({401, 301, 330, 350, 197, 148}, r, .1),
        b({802, 602, 660, 700, 394.5, 296.5}, r, .1);
    require(b.aperture_radius_squared() == 4 * a.aperture_radius_squared(),
            "Resolution scaling changed the normalized lens model");
    for (unsigned y = 0; y <= 8; ++y)
        for (unsigned x = 0; x <= 10; ++x) {
            const Point2d p{-.5 + 401. * x / 10, -.5 + 301. * y / 8};
            const Point2d scaled{2 * (p.x + .5) - .5, 2 * (p.y + .5) - .5};
            const auto u = a.original_direction(p), v = b.original_direction(scaled);
            require(u && v && std::hypot(u->x - v->x, u->y - v->y, u->z - v->z) < 1e-14,
                    "A pixel resolution change altered a world bearing");
        }
}
void observability() {
    const RotationCamera c({320, 240, 250, 250, 159.5, 119.5}, identity_homography);
    const std::array<RotationCamera, 2> cameras{c, c};
    std::vector<SeriesFitMatch> matches;
    for (const auto p : std::array<Point2d, 8>{
             {{30, 40}, {30, -40}, {-30, 40}, {-30, -40}, {40, 30}, {40, -30}, {-40, 30}, {-40, -30}}}) {
        const Point2d q{159.5 + p.x, 119.5 + p.y};
        matches.push_back({0, 1, {q, q}, 1});
    }
    RotationCameraBundleConfig config;
    config.refine_division_lenses = true;
    const auto fit = refine_rotation_cameras(cameras, matches, 0, config);
    require(!fit.converged && fit.numerical_rank < fit.parameters &&
                fit.status == "refused_rank_deficient_camera_fit",
            "Constant-radius zero-residual observations falsely calibrated focal and distortion");
}
RotationCamera changed(const RotationCamera &c, unsigned local, double delta) {
    auto k = c.intrinsics();
    auto r = c.camera_to_world();
    auto beta = c.division_coefficient();
    if (local < 3)
        r = multiply(axis(local, delta), r);
    else if (local == 3) {
        k.fx *= std::exp(delta);
        k.fy *= std::exp(delta);
    } else
        beta += delta;
    return {k, r, beta};
}
void bundle_derivative() {
    const RotationCamera a({321, 257, 270, 250, 160, 128}, multiply(axis(1, .12), axis(0, .03)), .08),
        b({401, 301, 330, 350, 200, 150}, multiply(axis(1, -.09), axis(0, -.02)), -.05);
    const PointPair points{{110.3, 83.8}, {210.5, 141.7}};
    const auto exact = rotation_camera_residual(a, b, points);
    require(exact.valid, "Distorted residual unavailable");
    double maximum = 0;
    for (unsigned p = 0; p < 10; ++p) {
        const auto source = p < 3 || p == 6 || p == 8;
        const auto local = p < 3 ? p : p < 6 ? p - 3 : p < 8 ? 3 : 4;
        const auto plus = rotation_camera_residual(source ? changed(a, local, 1e-6) : a,
                                                   source ? b : changed(b, local, 1e-6), points);
        const auto minus = rotation_camera_residual(source ? changed(a, local, -1e-6) : a,
                                                    source ? b : changed(b, local, -1e-6), points);
        require(plus.valid && minus.valid, "Distorted derivative perturbation unavailable");
        for (unsigned row = 0; row < 4; ++row) {
            const auto numerical = (plus.residual[row] - minus.residual[row]) / 2e-6;
            maximum = std::max(maximum, std::abs(numerical - exact.jacobian[row][p]) /
                                            std::max(1., std::abs(numerical)));
        }
    }
    require(maximum < 1e-6,
            "Ten-column symmetric lens-camera Jacobian differs from independent perturbations");
    std::cout << "Lens/camera residual Jacobian maximum scaled discrepancy " << maximum << '\n';
}
std::optional<Point2d> project_reference(const RotationCamera &c, std::array<long double, 3> world) {
    std::array<long double, 3> q{};
    for (unsigned i = 0; i < 3; ++i)
        for (unsigned j = 0; j < 3; ++j)
            q[i] += (long double)c.camera_to_world()[3 * j + i] * world[j];
    if (q[2] <= 0)
        return {};
    const auto &k = c.intrinsics();
    const Point2d ideal{double(k.fx * q[0] / q[2]), double(k.fy * q[1] / q[2])};
    const auto maximum_radius = std::sqrt((long double)c.aperture_radius_squared());
    if (std::hypot((long double)ideal.x, (long double)ideal.y) >
        maximum_radius / (1 + c.division_coefficient()))
        return {};
    const auto native = bisect_native(ideal, c.aperture_radius_squared(), c.division_coefficient());
    const Point2d pixel{native.x + k.cx, native.y + k.cy};
    if (pixel.x < 0 || pixel.y < 0 || pixel.x > k.width - 1 || pixel.y > k.height - 1)
        return {};
    return pixel;
}
void recovery(bool shared = false) {
    constexpr unsigned n = 5, reference = 2;
    std::vector<RotationCamera> truth, initial;
    for (unsigned f = 0; f < n; ++f) {
        const double t = double(f) - reference;
        const std::size_t size = shared && f % 2 ? 2 : 1;
        const auto focal = shared ? 650. * size : 650. + 40. * f;
        const PinholeIntrinsics k{800 * size, 600 * size, focal, focal,
                                  (800 * size - 1) / 2., (600 * size - 1) / 2.};
        const auto r = multiply(multiply(axis(1, .09 * t), axis(0, .035 * (f % 3))), axis(2, .01 * t));
        truth.emplace_back(k, r, shared ? -.11 : -.08 + .04 * f);
        auto start = k;
        start.fx *= 1.04;
        start.fy *= 1.04;
        initial.emplace_back(start, f == reference ? r : multiply(axis(0, .008), r));
    }
    std::vector<SeriesFitMatch> fitting;
    for (unsigned f = 0; f < n; ++f)
        for (unsigned target = f + 1; target < n; ++target)
            for (unsigned y = 0; y < 9; ++y)
                for (unsigned x = 0; x < 11; ++x) {
                    const std::array<long double, 3> world{-.48L + .096L * x, -.32L + .08L * y, 1};
                    const auto a = project_reference(truth[f], world),
                               b = project_reference(truth[target], world);
                    if (a && b)
                        fitting.push_back({f, target, {*a, *b}, 1});
                }
    RotationCameraBundleConfig config;
    config.refine_division_lenses = true;
    config.shared_normalized_focal = shared;
    config.shared_division_coefficient = shared;
    const auto fit = refine_rotation_cameras(initial, fitting, reference, config);
    std::cout << "Division joint fit " << fit.status << " / " << fitting.size() << " points / cost "
              << fit.initial_cost << " -> " << fit.final_cost << " / rank " << fit.numerical_rank << '/'
              << fit.parameters << '\n';
    require(fit.converged && !fit.focal_domain_limited && !fit.lens_domain_limited &&
                !fit.numerically_stalled && fit.parameters == (shared ? 14 : 22) &&
                fit.numerical_rank == fit.parameters &&
                fit.final_cost < 1e-10,
            "Independent known lens-camera fixture did not recover");
    double maximum = 0, lens_error = 0;
    for (unsigned f = 0; f < n; ++f) {
        lens_error = std::max(
            lens_error, std::abs(fit.proposed[f].division_coefficient() - truth[f].division_coefficient()));
        for (unsigned y = 0; y < 8; ++y)
            for (unsigned x = 0; x < 10; ++x) {
                const std::array<long double, 3> world{-.431L + .089L * x, -.279L + .073L * y, 1};
                const auto expected = project_reference(truth[f], world),
                           actual = project_reference(fit.proposed[f], world);
                if (expected && actual)
                    maximum = std::max(maximum, std::hypot(actual->x - expected->x, actual->y - expected->y));
                else
                    require(bool(expected) == bool(actual), "Recovered lens changed heldout visibility");
            }
    }
    require(maximum < 1e-4 && lens_error < 1e-5, "Recovered camera differs at independent heldout rays");
    if (shared) {
        for (const auto &camera : fit.proposed)
            require(camera.division_coefficient() == fit.proposed.front().division_coefficient(),
                    "Shared division coefficient differs by source");
        auto mixed = initial;
        mixed.back() = changed(mixed.back(), 4, .005);
        rejects([&] { refine_rotation_cameras(mixed, fitting, reference, config); });
        config.refine_division_lenses = false;
        rejects([&] { refine_rotation_cameras(initial, fitting, reference, config); });
    }
    std::cout << "Independent heldout native-pixel maximum " << maximum << " / coefficient error "
              << lens_error << '\n';
}
void invalid() {
    for (auto beta :
         {-1., 1., std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
        rejects([&] { RotationCamera c({321, 257, 270, 270, 160, 128}, identity_homography, beta); });
    rejects([] { validate_division_lens(0, 0); });
    require(!division_native_offset({200, 0}, 10000, .5),
            "Nonreal radial inverse was clamped into a valid ray");
    const RotationCamera c({321, 257, 270, 270, 160, 128}, identity_homography, .9);
    rejects([&] { increment_rotation_camera(c, {0, 0, 0}, 0, .2); });
    rejects([] { validate_division_lens(10000, 1 - 1e-10); });
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Supply division-lens case");
        const std::string_view name = argv[1];
        if (name == "inverse")
            inverse();
        else if (name == "derivative")
            derivative();
        else if (name == "rays")
            rays();
        else if (name == "bundle_derivative")
            bundle_derivative();
        else if (name == "recovery")
            recovery();
        else if (name == "shared_recovery")
            recovery(true);
        else if (name == "scale")
            scale();
        else if (name == "observability")
            observability();
        else if (name == "invalid")
            invalid();
        else
            throw std::invalid_argument("Unknown division-lens case");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
