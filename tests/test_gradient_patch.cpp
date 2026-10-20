#include "panorama/detail/gradient_patch.hpp"
#include <algorithm>
#include <cmath>
#include <complex>
#include <iostream>
#include <stdexcept>
namespace {
using namespace panorama;
void require(bool ok, const char *s) {
    if (!ok)
        throw std::runtime_error(s);
}
template <class F> void rejects(F f) {
    bool bad = false;
    try {
        f();
    } catch (const std::invalid_argument &) {
        bad = true;
    }
    require(bad, "Invalid gradient patch accepted");
}
FloatImage rich() {
    FloatImage im(137, 113);
    for (std::size_t y = 0; y < 113; ++y)
        for (std::size_t x = 0; x < 137; ++x)
            im.at(x, y) = float(.45 + .12 * std::sin(.13 * x + .19 * y) + .10 * std::cos(.27 * x - .08 * y) +
                                .06 * std::sin(.51 * x + .37 * y));
    return im;
}
detail::GradientPlanes planes(const FloatImage &im) {
    auto g = sobel(im);
    return {std::move(g.x), std::move(g.y)};
}
std::array<Point2d, 81> locations() {
    std::array<Point2d, 81> p;
    for (std::size_t i = 0; i < 81; ++i)
        p[i] = {2 * (63.37 + 3 * (double(i % 9) - 4)) / 136 - 1,
                2 * (57.23 + 3 * (double(i / 9) - 4)) / 112 - 1};
    return p;
}
long double sample(const FloatImage &im, long double x, long double y) {
    require(x >= 4 && y >= 4 && x <= im.width() - 5 && y <= im.height() - 5,
            "Independent gradient oracle left observed image");
    const auto ix = std::size_t(x), iy = std::size_t(y);
    const auto u = x - ix, v = y - iy;
    const auto p = im.pixels();
    return (1 - u) * (1 - v) * p[iy * im.width() + ix] + u * (1 - v) * p[iy * im.width() + ix + 1] +
           (1 - u) * v * p[(iy + 1) * im.width() + ix] + u * v * p[(iy + 1) * im.width() + ix + 1];
}
// Warp derivatives in this oracle use COMPLEX STEP, not the production
// quotient-rule Jacobian. Cosine/Lagrange identity replaces its cross product.
std::array<long double, 81> reference(const detail::GradientPlanes &g, const std::array<Point2d, 81> &s,
                                      const std::array<Point2d, 81> &points,
                                      std::array<std::size_t, 2> dimensions, const Homography &h) {
    using C = std::complex<long double>;
    std::array<long double, 81> r;
    constexpr long double epsilon = .005L, step = 1e-20L;
    std::array<long double, 9> m;
    for (std::size_t k = 0; k < 9; ++k)
        m[k] = h[k];
    const auto warp = [&](C x, C y) {
        const auto z = m[6] * x + m[7] * y + m[8];
        return std::array<C, 2>{(m[0] * x + m[1] * y + m[2]) / z, (m[3] * x + m[4] * y + m[5]) / z};
    };
    for (std::size_t i = 0; i < 81; ++i) {
        const auto p = points[i];
        const auto q = warp(C(p.x), C(p.y));
        const auto a = warp(C(p.x, 2 * step / (dimensions[0] - 1)), C(p.y)),
                   b = warp(C(p.x), C(p.y, 2 * step / (dimensions[1] - 1)));
        const auto gx = sample(g.x, (q[0].real() + 1) * (g.x.width() - 1) / 2,
                               (q[1].real() + 1) * (g.x.height() - 1) / 2),
                   gy = sample(g.y, (q[0].real() + 1) * (g.x.width() - 1) / 2,
                               (q[1].real() + 1) * (g.x.height() - 1) / 2);
        const auto tx = a[0].imag() / step * (g.x.width() - 1) / 2 * gx +
                        a[1].imag() / step * (g.x.height() - 1) / 2 * gy,
                   ty = b[0].imag() / step * (g.x.width() - 1) / 2 * gx +
                        b[1].imag() / step * (g.x.height() - 1) / 2 * gy;
        const auto dot = s[i].x * tx + s[i].y * ty + epsilon * epsilon,
                   aa = s[i].x * s[i].x + s[i].y * s[i].y + epsilon * epsilon,
                   bb = tx * tx + ty * ty + epsilon * epsilon;
        r[i] = (std::sqrt(std::max(0.L, 1 - dot * dot / (aa * bb)) + 1e-12L) - 1e-6L) / 9;
    }
    return r;
}
void jacobian() {
    const auto im = rich();
    const auto g = planes(im);
    const auto p = locations();
    std::array<Point2d, 81> source;
    for (std::size_t i = 0; i < 81; ++i)
        source[i] = {.04 * std::sin(.37 * i) + .012, .03 * std::cos(.23 * i) - .014};
    const Homography h{1.015, .023, .013, -.017, .975, -.029, .008, -.004, 1};
    std::array<Homography, 8> d{};
    for (std::size_t k = 0; k < 8; ++k) {
        d[k][k] = 1;
        if (k == 0 || k == 4)
            d[k][8] = -1;
    }
    const std::array<std::size_t, 2> dims{191, 159};
    const auto actual = detail::linearize_gradient_direct_patch(im, g, source, p, dims, h, d);
    require(actual.observed, "Angular-gradient derivative case was not observed");
    const auto expected = reference(g, source, p, dims, h);
    for (std::size_t i = 0; i < 81; ++i)
        require(std::abs(actual.residuals[i] - expected[i]) < 1e-9,
                "Angular residual differs from complex-step/cosine oracle");
    constexpr double epsilon = 1e-7;
    for (std::size_t k = 0; k < 8; ++k) {
        auto a = h, b = h;
        for (std::size_t j = 0; j < 9; ++j) {
            a[j] += epsilon * d[k][j];
            b[j] -= epsilon * d[k][j];
        }
        const auto plus = reference(g, source, p, dims, a), minus = reference(g, source, p, dims, b);
        for (std::size_t i = 0; i < 81; ++i) {
            const auto expected_j = (plus[i] - minus[i]) / (2 * epsilon);
            require(std::abs(actual.jacobian[i][k] - expected_j) < 1e-4 * std::max(1.L, std::abs(expected_j)),
                    "Angular Jacobian missed image-Hessian or warp-Jacobian derivatives");
        }
    }
}
void identity() {
    const auto im = rich();
    const auto g = planes(im);
    const auto p = locations();
    const auto s = detail::sample_direct_source_gradients(g, p);
    require(bool(s), "Textured source gradients were unobserved");
    const auto r = detail::linearize_gradient_direct_patch(im, g, *s, p, {137, 113}, identity_homography, {});
    require(r.observed && r.squared_distance < 1e-18, "Identical gradient images did not give zero residual");
    for (auto factor : {1e-120, -1e120}) {
        auto h = identity_homography;
        for (auto &v : h)
            v *= factor;
        const auto scaled = detail::linearize_gradient_direct_patch(im, g, *s, p, {137, 113}, h, {}, false);
        require(scaled.observed && scaled.squared_distance < 1e-18,
                "Angular residual depends on homogeneous scale");
    }
}
void flat_and_contrast() {
    FloatImage im(137, 113, .5F);
    detail::GradientPlanes g{FloatImage(137, 113, .12F), FloatImage(137, 113, .08F)};
    std::array<Point2d, 81> s;
    for (auto &v : s)
        v = {double(.12F), double(.08F)};
    const auto p = locations();
    const auto measured = [&] {
        return detail::linearize_gradient_direct_patch(im, g, s, p, {137, 113}, identity_homography, {},
                                                       false);
    };
    require(measured().squared_distance < 1e-18, "Constant equal gradient directions disagree");
    for (auto &v : g.x.pixels())
        v *= 2;
    for (auto &v : g.y.pixels())
        v *= 2;
    require(measured().squared_distance < .001, "Gradient comparison is dominated by a pure contrast gain");
    std::fill(g.x.pixels().begin(), g.x.pixels().end(), -.08F);
    std::fill(g.y.pixels().begin(), g.y.pixels().end(), .12F);
    require(measured().squared_distance > .98, "Orthogonal edges were accepted as identical");
    std::fill(g.x.pixels().begin(), g.x.pixels().end(), 0);
    std::fill(g.y.pixels().begin(), g.y.pixels().end(), 0);
    const auto flat = measured();
    if (!flat.observed || flat.squared_distance <= .98 || flat.target_stddev != 0)
        std::cerr << "Flat target: observed=" << flat.observed << " distance=" << flat.squared_distance
                  << " stddev=" << flat.target_stddev << '\n';
    require(flat.observed && flat.squared_distance > .98 && flat.target_stddev == 0,
            "Moving a source edge into a flat target erased its loss");
    s.fill({0, 0});
    require(!measured().observed, "Missing source gradients became zero-error evidence");
}
void invalid() {
    const auto im = rich();
    const auto g = planes(im);
    const auto p = locations();
    const auto source = *detail::sample_direct_source_gradients(g, p);
    rejects([&] {
        (void)detail::linearize_gradient_direct_patch(im, g, source, p, {1, 113}, identity_homography, {});
    });
    rejects([&] {
        (void)detail::linearize_gradient_direct_patch(im, g, source, p, {137, 113}, identity_homography, {},
                                                      true, 0);
    });
    auto h = identity_homography;
    h[2] = 3;
    const auto outside = detail::linearize_gradient_direct_patch(im, g, source, p, {137, 113}, h, {}, false);
    require(!outside.observed && outside.squared_distance == -1,
            "Unobserved gradient footprint was reported as zero error");
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Expected gradient patch test");
        const std::string_view name(argv[1]);
        if (name == "identity")
            identity();
        else if (name == "jacobian")
            jacobian();
        else if (name == "flat_and_contrast")
            flat_and_contrast();
        else if (name == "invalid")
            invalid();
        else
            throw std::invalid_argument("Unknown gradient patch test");
        std::cout << "gradient patch " << name << " passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
