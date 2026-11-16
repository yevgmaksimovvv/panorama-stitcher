#include "panorama/rotation_camera_validation.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
using namespace panorama;
namespace {
void require(bool b, const char *m) {
    if (!b)
        throw std::runtime_error(m);
}
template <class F> void rejects(F f) {
    bool threw = false;
    try {
        f();
    } catch (const std::exception &) {
        threw = true;
    }
    require(threw, "Invalid camera request accepted");
}
Homography product(const Homography &a, const Homography &b) {
    Homography r{};
    for (unsigned i = 0; i < 3; ++i)
        for (unsigned j = 0; j < 3; ++j)
            for (unsigned k = 0; k < 3; ++k)
                r[3 * i + j] += a[3 * i + k] * b[3 * k + j];
    return r;
}
Homography transpose(Homography m) {
    std::swap(m[1], m[3]);
    std::swap(m[2], m[6]);
    std::swap(m[5], m[7]);
    return m;
}
Homography rotation(double yaw, double pitch, double roll) {
    const auto a = std::cos(yaw), b = std::sin(yaw), c = std::cos(pitch), d = std::sin(pitch),
               e = std::cos(roll), f = std::sin(roll);
    return product(product({a, 0, b, 0, 1, 0, -b, 0, a}, {1, 0, 0, 0, c, -d, 0, d, c}),
                   {e, -f, 0, f, e, 0, 0, 0, 1});
}
Homography intrinsic(SeriesFrame f, double ratio) {
    const auto q = ratio * std::max(f.width, f.height);
    return {q, 0, (f.width - 1) / 2., 0, q, (f.height - 1) / 2., 0, 0, 1};
}
struct Fixture {
    std::vector<SeriesFrame> frames;
    std::vector<Homography> rotations, poses;
};
Fixture fixture() {
    Fixture f;
    for (unsigned i = 0; i < 6; ++i) {
        f.frames.push_back({640 + 64 * i, 480 + 32 * i});
        f.rotations.push_back(rotation(.14 * (double(i) - 2), .04 * std::sin(double(i)), .03 * i));
    }
    const auto kr = intrinsic(f.frames[2], .8);
    for (unsigned i = 0; i < 6; ++i)
        f.poses.push_back(product(product(kr, product(transpose(f.rotations[2]), f.rotations[i])),
                                  *invert_homography(intrinsic(f.frames[i], .8))));
    return f;
}
double distance(Direction3d a, Direction3d b) { return std::hypot(a.x - b.x, a.y - b.y, a.z - b.z); }
void fit() {
    const auto f = fixture();
    const auto r = estimate_rotation_cameras(f.frames, f.poses, 2);
    require(r.available && r.rotation_compatible && r.cameras.size() == 6 &&
                std::abs(r.focal.focal_ratio - .8) < 1e-5,
            "Known camera/focal model not recovered");
    double error = 0;
    for (unsigned i = 0; i < 6; ++i) {
        const auto expected = product(transpose(f.rotations[2]), f.rotations[i]);
        for (unsigned c = 0; c < 9; ++c)
            error = std::max(error, std::abs(expected[c] - r.cameras[i].camera_to_world()[c]));
    }
    require(error < 2e-7, "Recovered orientations differ from independent known rotations");
    std::cout << "Known six-camera rotation maximum coefficient error " << error << '\n';
}
void gauge() {
    const auto f = fixture();
    const auto a = estimate_rotation_cameras(f.frames, f.poses, 2);
    for (double scale : {-1e-80, 1e80}) {
        auto poses = f.poses;
        const Homography chart{1, .03, 45, .01, 1, -17, .0001, -.0002, 1};
        for (auto &h : poses) {
            h = product(chart, h);
            for (auto &v : h)
                v *= scale;
        }
        const auto b = estimate_rotation_cameras(f.frames, poses, 2);
        require(b.available && b.rotation_compatible, "Working projective gauge changed camera availability");
        for (unsigned i = 0; i < 6; ++i)
            for (unsigned c = 0; c < 9; ++c)
                require(std::abs(a.cameras[i].camera_to_world()[c] - b.cameras[i].camera_to_world()[c]) <
                            2e-7,
                        "Working chart/homogeneous sign changed physical rays");
    }
}
void roundtrip() {
    const PinholeIntrinsics k{641, 481, 700, 650, 309.2, 247.3};
    const RotationCamera c(k, rotation(.8, -.35, .2));
    double error = 0;
    for (unsigned y = 0; y <= 24; ++y)
        for (unsigned x = 0; x <= 32; ++x) {
            const Point2d p{-.5 + k.width * double(x) / 32, -.5 + k.height * double(y) / 24};
            const auto d = c.original_direction(p);
            const auto q = d ? c.original_coordinate(*d) : std::nullopt;
            require(d && q, "Native sensor edge dropped during physical ray roundtrip");
            error = std::max(error, std::hypot(q->x - p.x, q->y - p.y));
        }
    require(error < 1e-9 && !c.original_direction({-.5001, 0}), "Camera roundtrip/extrapolation failed");
    const auto axis = c.optical_axis();
    require(c.original_coordinate(axis).has_value() && !c.original_coordinate({-axis.x, -axis.y, -axis.z}),
            "Antipodal ray was treated as visible");
    require(distance(angles_direction(direction_angles({1e300, -1e300, 1e300})),
                     angles_direction(direction_angles({1, -1, 1}))) < 1e-15,
            "Direction magnitude changed spherical angles");
}
void sphere() {
    const auto pi = std::numbers::pi;
    double error = 0;
    for (unsigned y = 1; y < 128; ++y)
        for (unsigned x = 0; x <= 256; ++x) {
            const Point2d p{-.5 + x, -.5 + y};
            const auto d = equirectangular_direction(p, 256, 128);
            const auto q = equirectangular_coordinate(d, 256, 128);
            const auto dx = std::abs(q.x - p.x);
            error = std::max(error, std::hypot(std::min(dx, 256 - dx), q.y - p.y));
        }
    require(error < 1e-11, "Equirectangular direction chart failed seam/latitude roundtrip");
    require(direction_angles({0, -1, 0}).x == 0 && angles_direction({pi, pi / 2}).y == -1 &&
                angles_direction({-pi, -pi / 2}).z == 0,
            "Pole convention is not canonical");
    const auto front = equirectangular_coordinate({0, 0, 1}, 256, 128);
    require(front.x == 127.5 && front.y == 63.5, "World forward does not map to chart centre");
    require(direction_angles({0, 0, -1}).x == -pi, "Back seam is not canonically wrapped");
}
void cheirality() {
    const RotationCamera front({101, 81, 90, 90, 50, 40}, identity_homography);
    const RotationCamera back({101, 81, 90, 90, 50, 40}, {1, 0, 0, 0, -1, 0, 0, 0, -1});
    const Point2d source{31, 27};
    const auto ray = front.original_direction(source);
    // The reflected image homography gives an in-bounds point despite negative depth.
    const auto fake = project({-1, 0, 100, 0, 1, 0, 0, 0, 1}, source);
    require(ray && fake && fake->x >= 0 && fake->x < 101 && !back.original_coordinate(*ray),
            "Image-plane homography bypassed positive camera depth");
}
void negative() {
    auto f = fixture();
    f.poses[4][0] *= 1.3;
    const auto r = estimate_rotation_cameras(f.frames, f.poses, 2);
    require(r.available && !r.rotation_compatible && r.cameras.size() == 6,
            "Non-rigid H was accepted or its explicit diagnostic candidate lost");
    double displacement = 0;
    for (const auto &s : r.frames)
        displacement = std::max(displacement, s.maximum_reference_chart_displacement);
    require(displacement > 5, "Polar projection concealed the change to original geometry");
    auto cfg = RotationCameraConfig{};
    cfg.maximum_polar_iterations = 1;
    const auto limited = estimate_rotation_cameras(f.frames, f.poses, 2, cfg);
    require(!limited.available && limited.status == "camera_polar_work_budget_exhausted",
            "Numerical work exhaustion was treated as a camera solution");
    f.poses.assign(6, identity_homography);
    f.frames.assign(6, {640, 480});
    require(!estimate_rotation_cameras(f.frames, f.poses, 2).available,
            "No-motion series invented focal calibration");
}
void zoom() {
    auto f = fixture();
    f.poses.clear();
    const auto kr = intrinsic(f.frames[2], .85);
    for (unsigned i = 0; i < 6; ++i)
        f.poses.push_back(product(product(kr, product(transpose(f.rotations[2]), f.rotations[i])),
                                  *invert_homography(intrinsic(f.frames[i], .65 + .1 * i))));
    const auto result = estimate_rotation_cameras(f.frames, f.poses, 2);
    require(result.available && result.rotation_compatible, "Independent zoom focal model was refused");
    for (unsigned i = 0; i < 6; ++i)
        require(std::abs(result.focal_pixels[i] -
                         (.65 + .1 * i) * std::max(f.frames[i].width, f.frames[i].height)) < 1e-4,
                "A source focal was silently replaced by the reference or image-size scale");
    auto shared = RotationCameraConfig{};
    shared.intrinsics = RotationCameraIntrinsics::shared_normalized_focal;
    require(!estimate_rotation_cameras(f.frames, f.poses, 2, shared).rotation_compatible,
            "Known shared-focal contradiction disappeared");
    f.frames.assign(6, {640, 480});
    f.poses.clear();
    for (unsigned i = 0; i < 6; ++i)
        f.poses.push_back({1, 0, 40. * i, 0, 1, 0, 0, 0, 1});
    require(!estimate_rotation_cameras(f.frames, f.poses, 2).available,
            "Source focal work bounds invented profile curvature for translations");
    f.poses.clear();
    for (unsigned i = 0; i < 6; ++i)
        f.poses.push_back(product(product(intrinsic(f.frames[2], .85), rotation(0, 0, .03 * i)),
                                  *invert_homography(intrinsic(f.frames[i], .65 + .1 * i))));
    require(!estimate_rotation_cameras(f.frames, f.poses, 2).available,
            "Roll/zoom-only motion invented absolute focal observability");
}
void polar_oracle() {
    auto f = fixture();
    f.poses[4][0] *= 1.08;
    f.poses[3][1] += .02;
    const auto result = estimate_rotation_cameras(f.frames, f.poses, 2);
    require(result.available, "No diagnostic polar factor");
    double error = 0;
    for (unsigned i = 0; i < 6; ++i) {
        const auto &ki = result.cameras[i].intrinsics();
        const auto &kr = result.cameras[2].intrinsics();
        const Homography inverse_k{1 / kr.fx, 0, -kr.cx / kr.fx, 0, 1 / kr.fy, -kr.cy / kr.fy, 0, 0, 1};
        auto m = product(product(inverse_k, result.relative_poses[i]),
                         {ki.fx, 0, ki.cx, 0, ki.fy, ki.cy, 0, 0, 1});
        const auto d = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) +
                       m[2] * (m[3] * m[7] - m[4] * m[6]);
        for (auto &v : m)
            v /= std::cbrt(d);
        // Independent symmetric eigendecomposition of M^T M; no Newton inverse iteration.
        auto a = product(transpose(m), m), v = identity_homography;
        for (unsigned step = 0; step < 64; ++step) {
            unsigned p = 0, q = 1;
            for (unsigned x = 0; x < 3; ++x)
                for (unsigned y = x + 1; y < 3; ++y)
                    if (std::abs(a[3 * x + y]) > std::abs(a[3 * p + q])) {
                        p = x;
                        q = y;
                    }
            if (std::abs(a[3 * p + q]) < 1e-20)
                break;
            const auto angle = .5 * std::atan2(2 * a[3 * p + q], a[3 * q + q] - a[3 * p + p]),
                       c = std::cos(angle), s = std::sin(angle);
            auto j = identity_homography;
            j[3 * p + p] = j[3 * q + q] = c;
            j[3 * p + q] = s;
            j[3 * q + p] = -s;
            a = product(product(transpose(j), a), j);
            v = product(v, j);
        }
        Homography diagonal{};
        for (unsigned x = 0; x < 3; ++x) {
            require(a[4 * x] > 0, "Reference polar Gram matrix is not positive definite");
            diagonal[4 * x] = 1 / std::sqrt(a[4 * x]);
        }
        const auto expected = product(m, product(product(v, diagonal), transpose(v)));
        for (unsigned c = 0; c < 9; ++c)
            error = std::max(error, std::abs(expected[c] - result.cameras[i].camera_to_world()[c]));
    }
    require(error < 8e-12,
            "Newton polar factor differs from independent eigenvalue inverse-square-root reference");
    std::cout << "Independent polar oracle maximum coefficient error " << error << '\n';
}
void coverage() {
    std::vector<RotationCamera> cameras;
    for (unsigned i = 0; i < 8; ++i)
        cameras.emplace_back(PinholeIntrinsics{101, 81, 60, 60, 50, 40},
                             rotation(i * std::numbers::pi / 4, 0, 0));
    const auto map = sample_spherical_ray_coverage(cameras, 256, 128);
    for (unsigned x = 0; x < 256; ++x) {
        require(map.source_mask[64 * 256 + x] != 0, "A known full horizontal ring has a seam gap");
        require(map.source_mask[x] == 0 && map.source_mask[127 * 256 + x] == 0,
                "A horizontal ring filled unobserved polar directions");
    }
    require(map.sampled_covered_directions > 0 && map.sampled_covered_directions < 256 * 128,
            "Partial vertical coverage was silently made spherical");
    std::size_t comparisons = 0;
    for (unsigned y = 0; y < 128; ++y)
        for (unsigned x = 0; x < 256; ++x) {
            const long double lon = ((x + .5L) / 256 - .5L) * 2 * std::numbers::pi_v<long double>,
                              lat = (.5L - (y + .5L) / 128) * std::numbers::pi_v<long double>;
            const auto dx = std::cos(lat) * std::sin(lon), dy = -std::sin(lat),
                       dz = std::cos(lat) * std::cos(lon);
            std::uint16_t mask = 0;
            for (unsigned i = 0; i < 8; ++i) {
                const long double yaw = i * std::numbers::pi_v<long double> / 4;
                const auto xx = std::cos(yaw) * dx - std::sin(yaw) * dz,
                           zz = std::sin(yaw) * dx + std::cos(yaw) * dz;
                if (zz > 0) {
                    const auto px = 60 * xx / zz + 50, py = 60 * dy / zz + 40;
                    if (px >= -.5L && px <= 100.5L && py >= -.5L && py <= 80.5L)
                        mask |= std::uint16_t(1U << i);
                }
                ++comparisons;
            }
            require(mask == map.source_mask[y * 256 + x], "Independent analytic yaw/frustum mask differs");
        }
    rejects([&] { sample_spherical_ray_coverage(cameras, 256, 128, 100); });
    std::cout << "Independent full-circle source direction checks " << comparisons << '\n';
}
void horizon() {
    const std::vector<SeriesFrame> frames(8, {640, 480});
    std::vector<Homography> poses;
    const auto k = intrinsic(frames[0], .8), inverse = *invert_homography(k);
    for (unsigned i = 0; i < 8; ++i)
        poses.push_back(product(product(k, rotation(i * std::numbers::pi / 4, 0, 0)), inverse));
    const auto fit = estimate_rotation_cameras(frames, poses, 0);
    require(fit.available && fit.rotation_compatible && std::abs(fit.focal.focal_ratio - .8) < 1e-5,
            "A reference-plane horizon incorrectly prevented a finite physical camera model");
    std::size_t unprojectable = 0;
    for (const auto &f : fit.frames)
        unprojectable += f.unprojectable_chart_samples;
    require(unprojectable > 0, "Camera initialization concealed the flat reference-chart singularity");
    const auto map = sample_spherical_ray_coverage(fit.cameras, 256, 128);
    for (unsigned x = 0; x < 256; ++x)
        require(map.source_mask[64 * 256 + x] != 0, "Recovered full-ring rays have a reference-horizon gap");
}
void invalid() {
    rejects([] { RotationCamera({0, 1, 1, 1, 0, 0}, identity_homography); });
    rejects([] { RotationCamera({100, 80, 90, 90, 50, 40}, {-1, 0, 0, 0, 1, 0, 0, 0, 1}); });
    rejects([] { RotationCamera({100, 80, -1, 90, 50, 40}, identity_homography); });
    rejects([] { direction_angles({0, 0, 0}); });
    rejects([] { angles_direction({0, 2}); });
    rejects([] { equirectangular_direction({0, 0}, 200, 80); });
    rejects([] { equirectangular_direction({300, 0}, 256, 128); });
    rejects([] { direction_angles({std::numeric_limits<double>::infinity(), 0, 1}); });
    auto f = fixture();
    auto cfg = RotationCameraConfig{};
    cfg.maximum_polar_iterations = 0;
    rejects([&] { estimate_rotation_cameras(f.frames, f.poses, 2, cfg); });
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Supply camera test");
        const std::string_view name(argv[1]);
        if (name == "fit")
            fit();
        else if (name == "gauge")
            gauge();
        else if (name == "roundtrip")
            roundtrip();
        else if (name == "sphere")
            sphere();
        else if (name == "cheirality")
            cheirality();
        else if (name == "negative")
            negative();
        else if (name == "zoom")
            zoom();
        else if (name == "polar_oracle")
            polar_oracle();
        else if (name == "coverage")
            coverage();
        else if (name == "horizon")
            horizon();
        else if (name == "invalid")
            invalid();
        else
            throw std::invalid_argument("Unknown camera test");
        std::cout << "PASS " << name << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
