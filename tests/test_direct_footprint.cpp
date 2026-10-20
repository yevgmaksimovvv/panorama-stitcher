#include "panorama/detail/direct_patch.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
namespace {
using namespace panorama;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
template <class F> void rejects(F fn) {
    bool bad = false;
    try {
        fn();
    } catch (const std::invalid_argument &) {
        bad = true;
    }
    require(bad, "Invalid matched-footprint input accepted");
}
FloatImage rich() {
    FloatImage im(137, 113);
    for (std::size_t y = 0; y < 113; ++y)
        for (std::size_t x = 0; x < 137; ++x)
            im.at(x, y) = float(.45 + .12 * std::sin(.13 * x + .19 * y) + .10 * std::cos(.27 * x - .08 * y) +
                                .06 * std::sin(.51 * x + .37 * y));
    return im;
}
std::array<Point2d, 81> locations(Point2d p) {
    std::array<Point2d, 81> result;
    for (std::size_t i = 0; i < 81; ++i)
        result[i] = {2 * (p.x + 3 * (double(i % 9) - 4)) / 136 - 1,
                     2 * (p.y + 3 * (double(i / 9) - 4)) / 112 - 1};
    return result;
}
// Independent long-double interpolation/projection/normalization. No sampling
// or geometry kernel from the production library is used by this oracle.
long double sample(const FloatImage &im, long double x, long double y) {
    require(x >= 0 && y >= 0 && x < im.width() - 1 && y < im.height() - 1,
            "Footprint oracle left input image");
    const auto ix = std::size_t(x), iy = std::size_t(y);
    const auto u = x - ix, v = y - iy;
    const auto p = im.pixels();
    return (1 - u) * (1 - v) * p[iy * im.width() + ix] + u * (1 - v) * p[iy * im.width() + ix + 1] +
           (1 - u) * v * p[(iy + 1) * im.width() + ix] + u * v * p[(iy + 1) * im.width() + ix + 1];
}
std::array<long double, 81> residuals(const FloatImage &im, const CanonicalPatch &source,
                                      const std::array<Point2d, 81> &points, Point2d step,
                                      const Homography &h) {
    std::array<long double, 81> values;
    long double mean = 0;
    for (std::size_t i = 0; i < 81; ++i) {
        long double value = 0;
        for (int y = -1; y <= 1; ++y)
            for (int x = -1; x <= 1; ++x) {
                const long double px = points[i].x + x * static_cast<long double>(step.x),
                                  py = points[i].y + y * static_cast<long double>(step.y);
                const auto z = h[6] * px + h[7] * py + h[8], u = (h[0] * px + h[1] * py + h[2]) / z,
                           v = (h[3] * px + h[4] * py + h[5]) / z;
                const long double weight = (x == 0 ? .5L : .25L) * (y == 0 ? .5L : .25L);
                value += weight * sample(im, (u + 1) * (im.width() - 1) / 2, (v + 1) * (im.height() - 1) / 2);
            }
        values[i] = value;
        mean += value / 81;
    }
    long double norm = 0;
    for (auto v : values)
        norm += (v - mean) * (v - mean);
    norm = std::sqrt(norm);
    for (std::size_t i = 0; i < 81; ++i)
        values[i] = (values[i] - mean) / norm - source.values[i];
    return values;
}
void identity() {
    const auto im = rich();
    const Point2d centre{63.37, 57.23};
    const auto source = detail::sample_footprint_direct_source(im, centre, identity_homography);
    require(bool(source), "Matched source identity was unobserved");
    const auto lin = detail::linearize_footprint_direct_patch(im, *source, locations(centre),
                                                              detail::direct_footprint_step(137, 113),
                                                              identity_homography, {}, false);
    require(lin.observed && lin.squared_distance < 1e-12,
            "Matched identity did not compare the same pixel footprint");
    const auto point =
        detail::linearize_direct_patch(im, *source, locations(centre), identity_homography, {}, false);
    require(point.squared_distance > 1e-5, "Footprint kernel accidentally sampled only canonical centres");
    for (auto scale : {1e-120, -1e120}) {
        auto h = identity_homography;
        for (auto &v : h)
            v *= scale;
        const auto other = detail::sample_footprint_direct_source(im, centre, h);
        require(other && other->values == source->values,
                "Source footprint depends on arbitrary homogeneous scale");
    }
}
void jacobian() {
    const auto im = rich();
    const auto points = locations({63.37, 57.23});
    const auto step = detail::direct_footprint_step(137, 113);
    CanonicalPatch source;
    double mean = 0, energy = 0;
    std::array<double, 81> v;
    for (std::size_t i = 0; i < 81; ++i) {
        v[i] = std::sin(i * .73) + .3 * std::cos(i * .19);
        mean += v[i] / 81;
    }
    for (auto x : v)
        energy += (x - mean) * (x - mean);
    for (std::size_t i = 0; i < 81; ++i)
        source.values[i] = float((v[i] - mean) / std::sqrt(energy));
    const Homography h{1.015, .023, .013, -.017, .975, -.029, .008, -.004, 1};
    std::array<Homography, 8> d{};
    for (std::size_t k = 0; k < 8; ++k)
        d[k][k] = 1;
    const auto actual = detail::linearize_footprint_direct_patch(im, source, points, step, h, d);
    const auto reference = residuals(im, source, points, step, h);
    require(actual.observed, "Footprint derivative case was not measured");
    for (std::size_t i = 0; i < 81; ++i)
        require(std::abs(actual.residuals[i] - reference[i]) < 1e-10,
                "Matched residual differs from independent pixel integration");
    constexpr double epsilon = 1e-7;
    for (std::size_t k = 0; k < 8; ++k) {
        auto a = h, b = h;
        a[k] += epsilon;
        b[k] -= epsilon;
        const auto plus = residuals(im, source, points, step, a),
                   minus = residuals(im, source, points, step, b);
        for (std::size_t i = 0; i < 81; ++i) {
            const auto expected = (plus[i] - minus[i]) / (2 * epsilon);
            require(std::abs(actual.jacobian[i][k] - expected) < 1e-5 * std::max(1.L, std::abs(expected)),
                    "Footprint Jacobian missed support/normalization derivatives");
        }
    }
}
void invalid() {
    auto im = rich();
    const auto source = *detail::sample_footprint_direct_source(im, {63.37, 57.23}, identity_homography);
    const auto points = locations({63.37, 57.23});
    const auto step = detail::direct_footprint_step(137, 113);
    rejects([&] {
        (void)detail::linearize_footprint_direct_patch(im, source, points, {}, identity_homography, {});
    });
    require(!detail::sample_footprint_direct_source(im, {12, 12}, identity_homography),
            "Reflected padding became measured source footprint");
    auto outside = identity_homography;
    outside[2] = 20;
    require(!detail::linearize_footprint_direct_patch(im, source, points, step, outside, {}, false).observed,
            "An outside footprint became a measured zero residual");
    std::fill(im.pixels().begin(), im.pixels().end(), .5F);
    require(!detail::sample_footprint_direct_source(im, {63.37, 57.23}, identity_homography) &&
                !detail::linearize_footprint_direct_patch(im, source, points, step, identity_homography, {},
                                                          false)
                     .observed,
            "Flat footprint became valid geometry evidence");
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Expected footprint test");
        const std::string_view name(argv[1]);
        if (name == "identity")
            identity();
        else if (name == "jacobian")
            jacobian();
        else if (name == "invalid")
            invalid();
        else
            throw std::invalid_argument("Unknown footprint test");
        std::cout << "direct footprint " << name << " passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
