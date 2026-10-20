#include "panorama/codecs.hpp"
#include "panorama/rotation_focal.hpp"
#include "panorama/series_surface.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <random>
#include <sstream>
#include <stdexcept>

namespace {
using namespace panorama;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
    bool bad = false;
    try {
        f();
    } catch (const std::exception &) {
        bad = true;
    }
    require(bad, "Invalid surface/camera request accepted");
}
Homography multiply(const Homography &a, const Homography &b) {
    Homography c{};
    for (std::size_t r = 0; r < 3; ++r)
        for (std::size_t j = 0; j < 3; ++j)
            for (std::size_t k = 0; k < 3; ++k)
                c[3 * r + j] += a[3 * r + k] * b[3 * k + j];
    return c;
}
Homography intrinsic(SeriesFrame frame, double ratio) {
    const auto f = ratio * std::max(frame.width, frame.height);
    return {f, 0, (frame.width - 1) / 2., 0, f, (frame.height - 1) / 2., 0, 0, 1};
}
void roundtrip() {
    const SeriesSurface surface{SeriesSurfaceKind::cylindrical, 400, {320, 240}};
    validate_series_surface(surface);
    for (int y = -1000; y <= 1000; y += 53)
        for (int x = -4000; x <= 4000; x += 47) {
            const auto p = series_surface_point(surface, {double(x), double(y)});
            const auto q = p ? series_reference_point(surface, *p) : std::nullopt;
            require(p && q && std::hypot(q->x - x, q->y - y) < 1e-8,
                    "Cylindrical mapping is not an invertible single original-image warp");
        }
    require(!series_reference_point(surface, {320 + 400 * std::numbers::pi, 240}),
            "Unobserved backside was wrapped into observed coverage");
    require(series_surface_point({}, {12, 35})->x == 12, "Planar projection changed coordinates");
}
void bounds() {
    const SeriesSurface surface{SeriesSurfaceKind::cylindrical, 360, {320, 240}};
    const auto full = series_surface_bounds({641, 481}, identity_homography, surface);
    const auto corner = series_surface_point(surface, {0, 0});
    require(full && corner && corner->y > 40 && std::abs(full->min_y) < 1e-10 && std::abs(full->max_y - 480) < 1e-10,
            "Cylinder bounds used corners alone and cropped the edge-interior extrema");
    std::mt19937_64 random(71938);
    std::uniform_real_distribution<double> value(-1, 1);
    for (std::size_t trial = 0; trial < 80; ++trial) {
        Homography h{1 + .15 * value(random), .1 * value(random),      100 * value(random),
                     .1 * value(random),      1 + .15 * value(random), 70 * value(random),
                     .0004 * value(random),   .0004 * value(random),   1};
        const auto b = series_surface_bounds({641, 481}, h, surface);
        require(bool(b), "Known finite cylindrical footprint was refused");
        for (std::size_t y = 0; y <= 30; ++y)
            for (std::size_t x = 0; x <= 40; ++x) {
                const long double xx = x * 640.L / 40, yy = y * 480.L / 30;
                const long double z = h[6] * xx + h[7] * yy + h[8], px = (h[0] * xx + h[1] * yy + h[2]) / z,
                                  py = (h[3] * xx + h[4] * yy + h[5]) / z;
                const auto a = (px - 320) / 360;
                const auto u = 360 * std::atan(a) + 320, v = (py - 240) / std::sqrt(1 + a * a) + 240;
                require(u >= b->min_x - 1e-8 && u <= b->max_x + 1e-8 && v >= b->min_y - 1e-8 && v <= b->max_y + 1e-8,
                        "Analytic cylinder footprint cropped an independently projected source sample");
            }
    }
    require(!series_surface_bounds({641, 481}, {1, 0, 0, 0, 1, 0, -.01, 0, 1}, surface),
            "Native horizon crossing was silently hidden by projection");
}
void focal() {
    const std::vector<SeriesFrame> frames{{640, 480}, {800, 600}, {960, 720}, {640, 480}, {1280, 960}, {800, 600}};
    std::vector<Homography> poses;
    for (std::size_t i = 0; i < frames.size(); ++i) {
        const auto yaw = .17 * (double(i) - 2), pitch = .05 * std::sin(double(i));
        const Homography ry{std::cos(yaw), 0, std::sin(yaw), 0, 1, 0, -std::sin(yaw), 0, std::cos(yaw)};
        const Homography rx{1, 0, 0, 0, std::cos(pitch), -std::sin(pitch), 0, std::sin(pitch), std::cos(pitch)};
        poses.push_back(multiply(multiply(intrinsic(frames[0], .8), multiply(ry, rx)),
                                 *invert_homography(intrinsic(frames[i], .8))));
    }
    const auto fit = estimate_rotation_focal(frames, poses);
    require(fit.available && fit.rotation_compatible && std::abs(fit.focal_ratio - .8) < 1e-5 &&
                fit.maximum_orthogonality_error < 1e-6,
            "Own focal search failed a known shared-intrinsic camera");
    const Homography chart{1, .03, 45, .01, 1, -17, .0001, -.0002, 1};
    for (auto &h : poses) {
        h = multiply(chart, h);
        for (auto &v : h)
            v *= -7;
    }
    const auto rebased = estimate_rotation_focal(frames, poses);
    require(rebased.available && std::abs(rebased.focal_ratio - fit.focal_ratio) < 1e-6,
            "Arbitrary projective gauge or homogeneous sign changed focal estimation");
    poses[3][0] *= 1.3;
    require(!estimate_rotation_focal(frames, poses).rotation_compatible,
            "Non-rotational deformation was certified as a rigid camera");
}
void unobservable() {
    const std::vector<SeriesFrame> frames(5, {640, 480});
    std::vector<Homography> poses;
    for (std::size_t i = 0; i < 5; ++i)
        poses.push_back({1, 0, 40. * i, 0, 1, 0, 0, 0, 1});
    require(!estimate_rotation_focal(frames, poses).available,
            "Planar translations invented a calibrated focal length");
    poses.clear();
    const auto k = intrinsic(frames[0], .8), inverse = *invert_homography(k);
    for (std::size_t i = 0; i < 5; ++i) {
        const auto a = .1 * i;
        const Homography roll{std::cos(a), -std::sin(a), 0, std::sin(a), std::cos(a), 0, 0, 0, 1};
        poses.push_back(multiply(multiply(k, roll), inverse));
    }
    require(!estimate_rotation_focal(frames, poses).available, "Roll-only camera motion invented focal observability");
}
void invalid() {
    rejects([] { validate_series_surface({SeriesSurfaceKind::cylindrical, 0, {}}); });
    rejects([] { validate_series_surface({static_cast<SeriesSurfaceKind>(9), 100, {}}); });
    const std::vector<SeriesFrame> frames(5, {640, 480});
    const std::vector<Homography> poses(5, identity_homography);
    rejects([&] { estimate_rotation_focal(frames, poses, 5); });
    auto c = RotationFocalConfig{};
    c.grid_samples = 1;
    rejects([&] { estimate_rotation_focal(frames, poses, 0, c); });
}
void probe(const std::filesystem::path &root, std::size_t reference) {
    std::vector<SeriesFrame> frames;
    for (std::size_t i = 0; i < 15; ++i) {
        const auto p = root / ("F" + std::to_string(i) + ".png");
        if (!std::filesystem::exists(p))
            break;
        const auto image = read_rgb8(p);
        frames.push_back({image.width, image.height});
    }
    std::ifstream in(root / "diagnostic-poses.csv");
    require(bool(in), "Missing own diagnostic poses");
    std::string line;
    std::getline(in, line);
    std::vector<Homography> poses;
    while (std::getline(in, line)) {
        std::stringstream row(line);
        std::string cell;
        std::getline(row, cell, ',');
        Homography h;
        for (auto &v : h) {
            require(bool(std::getline(row, cell, ',')), "Malformed own pose CSV");
            v = std::stod(cell);
        }
        poses.push_back(h);
    }
    const auto fit = estimate_rotation_focal(frames, poses, reference);
    std::cout << std::setprecision(17) << "{\"available\":" << fit.available
              << ",\"rotation_compatible\":" << fit.rotation_compatible << ",\"focal_ratio\":" << fit.focal_ratio
              << ",\"curvature\":" << fit.profile_curvature << ",\"rms\":" << fit.rms_orthogonality_error
              << ",\"maximum\":" << fit.maximum_orthogonality_error << ",\"status\":\"" << fit.status << "\"}\n";
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc >= 2, "Supply a surface/camera test");
        const std::string_view name(argv[1]);
        if (name == "--probe") {
            require(argc == 4, "Supply own result folder and reference index");
            probe(argv[2], std::stoul(argv[3]));
        } else {
            require(argc == 2, "Unexpected surface test argument");
            if (name == "roundtrip")
                roundtrip();
            else if (name == "bounds")
                bounds();
            else if (name == "focal")
                focal();
            else if (name == "unobservable")
                unobservable();
            else if (name == "invalid")
                invalid();
            else
                throw std::invalid_argument("Unknown surface/camera test");
            std::cout << "PASS " << name << '\n';
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
