#include "panorama/detail/bounded_curve_qp.hpp"
#include "panorama/response_curve.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace panorama;
using namespace panorama::response;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
    bool rejected = false;
    try {
        f();
    } catch (const std::exception &) {
        rejected = true;
    }
    require(rejected, "Invalid response request was accepted");
}
void qp() {
    const std::vector<double> identity{1, 0, 0, 0, 1, 0, 0, 0, 1};
    const auto a = detail::solve_knot_qp(identity, std::vector<double>{-.5, .2, 1.5}, .1, 4);
    require(a.converged && std::abs(a.values[0]) < 1e-10 && std::abs(a.values[1] - .2) < 1e-10 &&
                std::abs(a.values[2] - 1) < 1e-10,
            "Box-bound response QP failed known solution");
    const auto b = detail::solve_knot_qp(identity, std::vector<double>{.6, .1, .2}, .1, 4);
    require(b.converged, "Coupled lower-slope QP did not converge");
    for (std::size_t i = 0; i < 3; ++i)
        require(std::abs(b.values[i] - (.25 + .05 * i)) < 1e-10, "QP got stuck on a coordinate-wise slope face");
    const auto c = detail::solve_knot_qp(identity, std::vector<double>{0, 0, 1}, .01, .2);
    require(c.converged, "Upper-slope QP did not converge");
    for (std::size_t i = 0; i < 3; ++i)
        require(std::abs(c.values[i] - (7. / 30 + .1 * i)) < 1e-10, "Upper-slope QP failed known solution");
}
std::vector<double> exhaustive(std::span<const double> h, std::span<const double> b, double low, double high) {
    constexpr std::array<std::array<long double, 3>, 6> g{
        {{1, 0, 0}, {0, 0, -1}, {-1, 1, 0}, {1, -1, 0}, {0, -1, 1}, {0, 1, -1}}};
    const std::array<long double, 6> bound{0, -1, low / 2, -high / 2, low / 2, -high / 2};
    std::vector<double> best;
    long double objective = 1e100L;
    for (unsigned mask = 0; mask < 64; ++mask) {
        std::vector<std::size_t> active;
        for (std::size_t i = 0; i < 6; ++i)
            if (mask & (1U << i))
                active.push_back(i);
        if (active.size() > 3)
            continue;
        const auto n = 3 + active.size();
        std::vector<std::vector<long double>> a(n, std::vector<long double>(n + 1));
        for (std::size_t i = 0; i < 3; ++i) {
            for (std::size_t j = 0; j < 3; ++j)
                a[i][j] = h[3 * i + j];
            a[i][n] = b[i];
            for (std::size_t j = 0; j < active.size(); ++j) {
                a[i][3 + j] = -g[active[j]][i];
                a[3 + j][i] = g[active[j]][i];
                a[3 + j][n] = bound[active[j]];
            }
        }
        bool singular = false;
        for (std::size_t c = 0; c < n; ++c) {
            auto pivot = c;
            for (std::size_t r = c + 1; r < n; ++r)
                if (std::abs(a[r][c]) > std::abs(a[pivot][c]))
                    pivot = r;
            if (std::abs(a[pivot][c]) < 1e-12L) {
                singular = true;
                break;
            }
            std::swap(a[c], a[pivot]);
            const auto divisor = a[c][c];
            for (auto &v : a[c])
                v /= divisor;
            for (std::size_t r = 0; r < n; ++r)
                if (r != c) {
                    const auto factor = a[r][c];
                    for (std::size_t k = 0; k <= n; ++k)
                        a[r][k] -= factor * a[c][k];
                }
        }
        if (singular)
            continue;
        bool valid = true;
        for (std::size_t i = 0; i < 6; ++i) {
            long double value = 0;
            for (std::size_t j = 0; j < 3; ++j)
                value += g[i][j] * a[j][n];
            valid &= value >= bound[i] - 1e-9L;
        }
        for (std::size_t j = 0; j < active.size(); ++j)
            valid &= a[3 + j][n] >= -1e-9L;
        if (!valid)
            continue;
        long double value = 0;
        for (std::size_t i = 0; i < 3; ++i) {
            value -= b[i] * a[i][n];
            for (std::size_t j = 0; j < 3; ++j)
                value += .5L * h[3 * i + j] * a[i][n] * a[j][n];
        }
        if (value < objective) {
            objective = value;
            best = {double(a[0][n]), double(a[1][n]), double(a[2][n])};
        }
    }
    require(best.size() == 3, "Independent exhaustive QP oracle found no solution");
    return best;
}
void oracle() {
    std::mt19937_64 random(948271);
    std::uniform_real_distribution<double> value(-1.5, 2);
    for (std::size_t trial = 0; trial < 120; ++trial) {
        std::vector<double> a(9), h(9), b(3);
        for (auto &v : a)
            v = value(random);
        for (auto &v : b)
            v = value(random);
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j) {
                for (std::size_t k = 0; k < 3; ++k)
                    h[3 * i + j] += a[3 * k + i] * a[3 * k + j];
                if (i == j)
                    h[3 * i + j] += .25;
            }
        const double low = .04, high = trial % 2 ? .8 : 2.;
        const auto expected = exhaustive(h, b, low, high);
        const auto actual = detail::solve_knot_qp(h, b, low, high);
        require(actual.converged, "Own active-set QP did not finish independent random case");
        for (std::size_t i = 0; i < 3; ++i)
            require(std::abs(expected[i] - actual.values[i]) < 1e-7, "QP differs from exhaustive active subsets");
        require(actual.stationarity_error < 1e-8 && actual.primal_error < 1e-9 && actual.dual_error < 1e-8 &&
                    actual.complementarity_error < 1e-8,
                "QP claims unsupported KKT convergence");
    }
}
std::vector<CurveObservation> observations() {
    std::vector<CurveObservation> out;
    for (std::size_t i = 0; i < 1024; ++i) {
        const double x = ((i * 17) % 257) / 256.;
        out.push_back({response_basis(x, 9), .03 + .65 * x, .0002, i % 4 == 0, true});
    }
    return out;
}
void fit() {
    const auto result = fit_response_curve(observations());
    require(result.available && result.supported && result.data_rank_converged && result.data_rank == 9,
            "Known bounded affine response was not recovered or numerically identified");
    require(result.maximum_kkt_error < 1e-8 && result.maximum_roundoff_clamp <= 1e-12, "Unsupported curve numerics");
    for (std::size_t i = 0; i < 9; ++i)
        require(std::abs(result.curve.values[i] - (.03 + .65 * i / 8)) < 2e-5,
                "Curve does not recover known coefficients");
    for (std::size_t i = 0; i <= 1000; ++i) {
        const auto v = evaluate_candidate(result.curve, i / 1000.);
        require(v >= 0 && v <= 1, "Bounded response produced an out-of-range value");
    }
}
void heldout() {
    auto points = observations();
    const auto baseline = fit_response_curve(points);
    for (auto &p : points)
        if (p.validation)
            p.target = .9 - .8 * std::inner_product(
                                     p.basis.begin(), p.basis.begin() + 9,
                                     std::array<double, 9>{0, .125, .25, .375, .5, .625, .75, .875, 1}.begin(), 0.);
    const auto changed = fit_response_curve(points);
    require(changed.available && !changed.supported && changed.curve.values == baseline.curve.values &&
                changed.curve.training_windows == baseline.curve.training_windows,
            "Heldout response values leaked into fitting");
    require(changed.validation == baseline.validation, "Contradictory validation was silently dropped");
    CurveConfig vacuous;
    vacuous.median_limit = .6;
    vacuous.p95_limit = 1.01;
    const auto uninformative = fit_response_curve(observations(), vacuous);
    require(uninformative.available && !uninformative.supported && !uninformative.validation_limits_informative &&
                uninformative.status == "uninformative_validation_limits" && uninformative.correlation > .99,
            "A vacuous bounded-response error limit was certified");
}
void unknown() {
    std::vector<CurveObservation> points;
    for (std::size_t i = 0; i < 512; ++i) {
        const bool val = i % 4 == 0;
        const double x = val ? ((i * 17) % 257) / 256. : .3 + .4 * ((i * 19) % 251) / 250.;
        points.push_back({response_basis(x, 9), .05 + .5 * x, .0002, val, true});
    }
    const auto result = fit_response_curve(points);
    require(result.available && !result.supported && result.unknown_validation > 0 && result.validation == 128,
            "Unknown response domain became a passed or shortened holdout");
    require(!measured_response(result.curve, 0) && !invert_measured_response(result.curve, -.01),
            "Unsupported forward/inverse response silently extrapolated");
    points.clear();
    for (std::size_t row = 0; row < 512; ++row) {
        CurveObservation p;
        const double t = ((row * 19) % 251) / 250.;
        double mean = 0;
        for (std::size_t k = 0; k < 9; ++k) {
            p.basis[k] = ((1 - t) * (9 - k) + t * (k + 1)) / 45.;
            mean += p.basis[k] * k / 8.;
        }
        p.target = .05 + .6 * mean;
        p.native_quantization = .0002;
        p.validation = row % 4 == 0;
        points.push_back(p);
    }
    const auto rank_deficient = fit_response_curve(points);
    require(rank_deficient.available && rank_deficient.correlation > .99 && !rank_deficient.supported &&
                rank_deficient.data_rank_converged && rank_deficient.data_rank == 2 &&
                rank_deficient.unknown_validation == 128,
            "Regularization made a rank-deficient all-knots-observed curve look measured");
}
ResponseCurve toy_curve() {
    ResponseCurve c;
    c.knots = 3;
    c.minimum_slope = .1;
    c.maximum_slope = 2;
    c.values[0] = 0;
    c.values[1] = .25;
    c.values[2] = 1;
    c.measured.fill(true);
    return c;
}
void native() {
    const NativeCurveImage uniform({12, 12, std::vector<std::uint8_t>(12 * 12 * 3, 0)}, 3);
    const auto mass = uniform.window(identity_homography, {5, 5}, 0, 3);
    require(mass && mass->basis[0] == 1, "Uniform native basis lost exact convex mass");
    auto curve = toy_curve();
    RgbImage image{2, 1, {0, 0, 0, 255, 255, 255}};
    const NativeCurveImage original(image, 3);
    image.pixels.assign(6, 127); // The sampler owns original linear pixels.
    const auto prepared = original.prepare_candidates({curve, curve, curve});
    const auto actual = prepared.sample_supported_rgb({.5, 0});
    require(actual && std::abs((*actual)[0] - .5) < 1e-14 && std::abs(evaluate_candidate(curve, .5) - .25) < 1e-14,
            "Nonlinearity was applied after geometric interpolation");
    curve.measured[2] = false;
    const auto uncertain = original.prepare_candidates({curve, curve, curve});
    require(!uncertain.sample_supported_rgb({.5, 0}) && uncertain.sample_candidate({.5, 0})->measured_channels == 0,
            "A candidate colour silently became an evidence-supported RGB");
    require(uncertain.sample_supported_rgb({0, 0}).has_value(), "Zero-weight unknown neighbour erased known RGB");
    require(!prepared.sample_candidate({-1, 0}), "Curve sampler fabricated pixels outside geometry");
    RgbImage ramp{12, 12, std::vector<std::uint8_t>(12 * 12 * 3)};
    for (std::size_t i = 0; i < ramp.pixels.size(); ++i)
        ramp.pixels[i] = std::uint8_t((i * 37) % 256);
    const NativeCurveImage source(ramp, 3);
    const auto mapped = source.prepare_candidates({toy_curve(), toy_curve(), toy_curve()});
    const Homography h{1, 0, .35, 0, 1, .4, 0, 0, 1};
    const auto window = source.window(h, {5, 5}, 0, 3);
    require(bool(window), "Known native response window missing");
    double expected = 0;
    for (int y = 2; y <= 8; ++y)
        for (int x = 2; x <= 8; ++x) {
            const auto p = project(h, {double(x), double(y)});
            expected += mapped.sample_candidate(*p)->value[0] / 49;
        }
    const auto fitted =
        std::inner_product(window->basis.begin(), window->basis.begin() + 3, toy_curve().values.begin(), 0.);
    require(std::abs(expected - fitted) < 1e-13, "Native response moment and renderer describe different pixel paths");
}
void inverse() {
    const auto c = toy_curve();
    for (std::size_t i = 0; i <= 1000; ++i) {
        const double x = i / 1000.;
        const auto back = invert_measured_response(c, evaluate_candidate(c, x));
        require(back && std::abs(*back - x) < 1e-12, "Piecewise response inverse lost its original value");
    }
}
void invalid() {
    auto c = CurveConfig{};
    c.knots = 18;
    rejects([&] { validate_curve_config(c); });
    auto p = observations();
    p[0].basis[0] = -1;
    rejects([&] { (void)fit_response_curve(p); });
    p = observations();
    p[0].target = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { (void)fit_response_curve(p); });
    auto curve = toy_curve();
    curve.values[1] = 1;
    rejects([&] { validate_curve(curve); });
    rejects([&] { (void)NativeCurveImage({2, 2, {1}}, 9); });
    const NativeCurveImage image({2, 1, {0, 0, 0, 255, 255, 255}}, 3);
    rejects([&] { (void)image.window(identity_homography, {0, 0}, 3); });
    const auto bad = std::vector<double>{-1, 0, 0, 0, 1, 0, 0, 0, 1};
    rejects([&] { (void)detail::solve_knot_qp(bad, std::vector<double>{0, 0, 0}, .1, 4); });
}
void budget() {
    auto config = CurveConfig{};
    config.maximum_qp_iterations = 1;
    const auto actual = fit_response_curve(observations(), config);
    require(!actual.available && !actual.supported && actual.status == "qp_iteration_budget",
            "Exhausted QP budget was reported as supported response");
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Expected response curve test name");
        const std::string_view name = argv[1];
        if (name == "qp")
            qp();
        else if (name == "oracle")
            oracle();
        else if (name == "fit")
            fit();
        else if (name == "heldout")
            heldout();
        else if (name == "unknown")
            unknown();
        else if (name == "native")
            native();
        else if (name == "inverse")
            inverse();
        else if (name == "invalid")
            invalid();
        else if (name == "budget")
            budget();
        else
            throw std::invalid_argument("Unknown response curve test");
        std::cout << "response_curve." << name << " passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
