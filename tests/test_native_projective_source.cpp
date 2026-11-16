#include "panorama/native_projective_source.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
using namespace panorama;
namespace {
void require(bool v, const char *m) {
    if (!v)
        throw std::runtime_error(m);
}
Point2d reference(const Homography &h, Point2d p) {
    const long double x = p.x, y = p.y, z = static_cast<long double>(h[6]) * x + h[7] * y + h[8];
    return {double((h[0] * x + h[1] * y + h[2]) / z), double((h[3] * x + h[4] * y + h[5]) / z)};
}
const Homography perspective{1.05, .17, 11, -.09, 1.12, -7, .002, -.001, 1};
void dense(const Homography &h) {
    const NativeProjectiveSource model(101, 79, h);
    double forward = 0, backward = 0, proxy_difference = 0;
    for (unsigned y = 0; y <= 24; ++y)
        for (unsigned x = 0; x <= 32; ++x) {
            const Point2d p{-.5 + 101. * x / 32, -.5 + 79. * y / 24};
            const auto expected = reference(h, p);
            const auto actual = model.original_to_reference(p);
            require(actual.has_value(), "Acquired projective point was dropped");
            forward = std::max(forward, std::hypot(actual->x - expected.x, actual->y - expected.y));
            const auto back = model.reference_to_original(*actual);
            require(back.has_value(), "Exact projective inverse dropped acquired boundary data");
            backward = std::max(backward, std::hypot(back->x - p.x, back->y - p.y));
            const auto fake = model.coverage_only_footprint().original_to_reference(p);
            require(fake.has_value(), "Geometry carrier lacks its rectangular domain");
            proxy_difference =
                std::max(proxy_difference, std::hypot(fake->x - actual->x, fake->y - actual->y));
        }
    require(forward < 2e-10 && backward < 2e-8 && proxy_difference > .5,
            "Exact projective map regressed or was replaced by bilinear carrier coordinates");
    std::cout << "Dense source-boundary and interior checks: forward " << forward << " / inverse " << backward
              << " / bilinear proxy differs " << proxy_difference << '\n';
}
void quad() {
    const NativeProjectiveSource model(101, 79, perspective);
    const Point2d centre{31, -8};
    const auto actual = model.native_pixel_relative_quad(23, 41, centre);
    const std::array<Point2d, 4> corners{{{22.5, 40.5}, {23.5, 40.5}, {23.5, 41.5}, {22.5, 41.5}}};
    for (unsigned i = 0; i < 4; ++i) {
        const auto expected = reference(perspective, corners[i]);
        require(std::hypot(actual[i].x - (expected.x - centre.x), actual[i].y - (expected.y - centre.y)) <
                    2e-12,
                "Native projective pixel box is not the exact mapped quadrilateral");
    }
    const Homography shifted{1, 0, 1e8, 0, 1, -1e8, 0, 0, 1};
    const NativeProjectiveSource far(101, 79, shifted);
    const auto local = far.native_pixel_relative_quad(23, 41, {1e8 + 23, -1e8 + 41});
    for (unsigned i = 0; i < 4; ++i)
        require(local[i].x == corners[i].x - 23 && local[i].y == corners[i].y - 41,
                "Relative projective evaluation lost pixel-box precision at a large chart origin");
}
void scale() {
    const NativeProjectiveSource expected(101, 79, perspective);
    for (double amount : {1e-100, -1e-100, 1e100, -1e100}) {
        auto h = perspective;
        for (auto &v : h)
            v *= amount;
        const NativeProjectiveSource actual(101, 79, h);
        for (Point2d p : std::array<Point2d, 3>{{{0, 0}, {50.25, 39.4}, {100, 78}}}) {
            const auto a = expected.original_to_reference(p), b = actual.original_to_reference(p);
            require(a && b && std::hypot(a->x - b->x, a->y - b->y) < 2e-11,
                    "Projective matrix gauge changed source coordinates");
        }
    }
}
void invalid() {
    const auto rejects = [](auto f) {
        bool failed = false;
        try {
            f();
        } catch (const std::exception &) {
            failed = true;
        }
        require(failed, "Invalid projective source was silently accepted");
    };
    rejects([] { (void)NativeProjectiveSource(0, 10, identity_homography); });
    rejects([] { (void)NativeProjectiveSource(101, 79, {1, 0, 0, 0, 1, 0, .02, 0, -1}); });
    rejects([] { (void)NativeProjectiveSource(10, 10, {1, 0, 0, 1, 0, 0, 0, 0, 1}); });
    auto nan = identity_homography;
    nan[3] = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { (void)NativeProjectiveSource(10, 10, nan); });
    const NativeProjectiveSource identity(10, 10, identity_homography);
    require(!identity.original_to_reference({-.5001, 0}) && !identity.reference_to_original({100, 100}),
            "Projective source extrapolated beyond acquired cells");
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Supply native projective source test");
        const std::string_view name(argv[1]);
        if (name == "dense")
            dense(perspective);
        else if (name == "reflection")
            dense({-.9, .15, 12, .11, 1.2, 3, .001, .002, 1});
        else if (name == "quad")
            quad();
        else if (name == "scale")
            scale();
        else if (name == "invalid")
            invalid();
        else
            throw std::invalid_argument("Unknown projective source test");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
