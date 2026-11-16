#include "panorama/rotation_camera_bundle.hpp"
#include "panorama/rotation_camera_validation.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
using namespace panorama;
namespace {
void require(bool ok, const char *m) {
    if (!ok)
        throw std::runtime_error(m);
}
template <class F> void rejects(F f) {
    bool failed = false;
    try {
        f();
    } catch (const std::exception &) {
        failed = true;
    }
    require(failed, "Invalid camera bundle request accepted");
}
Homography mul(const Homography &a, const Homography &b) {
    Homography c{};
    for (unsigned r = 0; r < 3; ++r)
        for (unsigned j = 0; j < 3; ++j)
            for (unsigned k = 0; k < 3; ++k)
                c[3 * r + j] += a[3 * r + k] * b[3 * k + j];
    return c;
}
Homography axis(unsigned i, double t) {
    const auto c = std::cos(t), s = std::sin(t);
    return i == 0   ? Homography{1, 0, 0, 0, c, -s, 0, s, c}
           : i == 1 ? Homography{c, 0, s, 0, 1, 0, -s, 0, c}
                    : Homography{c, -s, 0, s, c, 0, 0, 0, 1};
}
Homography rot(double yaw, double pitch, double roll) {
    return mul(mul(axis(1, yaw), axis(0, pitch)), axis(2, roll));
}
RotationCamera changed(const RotationCamera &c, unsigned column, double amount) {
    auto k = c.intrinsics();
    auto r = c.camera_to_world();
    if (column < 3)
        r = mul(axis(column, amount), r);
    else {
        k.fx *= std::exp(amount);
        k.fy *= std::exp(amount);
    }
    return RotationCamera(k, r);
}
void jacobian() {
    const RotationCamera a({321, 257, 270, 250, 160, 128}, rot(.12, .03, .02)),
        b({401, 301, 330, 350, 200, 150}, rot(-.09, -.02, .01));
    const PointPair points{{130.3, 93.8}, {210.5, 141.7}};
    const auto exact = rotation_camera_residual(a, b, points);
    require(exact.valid, "Valid analytic camera residual refused");
    double error = 0;
    for (unsigned p = 0; p < 8; ++p) {
        const bool source = p < 3 || p == 6;
        const auto local = p < 3 ? p : p < 6 ? p - 3 : 3;
        const auto plus = rotation_camera_residual(source ? changed(a, local, 1e-6) : a,
                                                   source ? b : changed(b, local, 1e-6), points),
                   minus = rotation_camera_residual(source ? changed(a, local, -1e-6) : a,
                                                    source ? b : changed(b, local, -1e-6), points);
        require(plus.valid && minus.valid, "Finite difference camera step lost positive depth");
        for (unsigned row = 0; row < 4; ++row) {
            const auto numerical = (plus.residual[row] - minus.residual[row]) / 2e-6;
            error = std::max(error, std::abs(numerical - exact.jacobian[row][p]) /
                                        std::max(1., std::abs(numerical)));
        }
    }
    require(error < 1e-6,
            "Analytic two-way camera Jacobian differs from independent axis finite differences");
    for (unsigned row = 0; row < 4; ++row)
        for (unsigned p = 0; p < 3; ++p)
            require(exact.jacobian[row][p] + exact.jacobian[row][p + 3] == 0,
                    "Shared world gauge is not a null camera rotation increment");
    std::cout << "Maximum relative/absolute analytic Jacobian discrepancy " << error << '\n';
}
struct Fixture {
    std::vector<RotationCamera> truth, initial;
    std::vector<SeriesFitMatch> matches;
};
Fixture fixture(bool shared = false) {
    Fixture f;
    const double cx = 160, cy = 128;
    std::vector<Homography> rotations;
    for (unsigned i = 0; i < 5; ++i) {
        const auto offset = double(i) - 2, fi = (shared ? .8 : .70 + .08 * i) * 321;
        const auto r = rot(.07 * offset, .02 * std::sin(offset), .015 * offset);
        rotations.push_back(r);
        const PinholeIntrinsics k{321, 257, fi, fi, cx, cy};
        f.truth.emplace_back(k, r);
        auto biased = k;
        biased.fx *= std::exp(shared ? .035 : .035 * std::cos(double(i)));
        biased.fy = biased.fx;
        f.initial.emplace_back(
            biased, i == 2 ? r : mul(rot(.004 * std::sin(i + 1), -.003 * std::cos(i + 1), .002), r));
    }
    for (unsigned a = 0; a < 5; ++a)
        for (unsigned b = a + 1; b < 5; ++b)
            for (unsigned y = 40; y <= 216; y += 16)
                for (unsigned x = 45; x <= 277; x += 16) {
                    const std::array<double, 3> world{(x - cx) / f.truth[2].intrinsics().fx,
                                                      (y - cy) / f.truth[2].intrinsics().fy, 1};
                    const auto projected = [&](unsigned i) -> std::optional<Point2d> {
                        const auto &r = rotations[i];
                        std::array<double, 3> q{};
                        for (unsigned j = 0; j < 3; ++j)
                            for (unsigned k = 0; k < 3; ++k)
                                q[j] += r[3 * k + j] * world[k];
                        if (q[2] <= 0)
                            return {};
                        const auto &k = f.truth[i].intrinsics();
                        const Point2d p{k.fx * q[0] / q[2] + cx, k.fy * q[1] / q[2] + cy};
                        return p.x >= 20 && p.x <= 300 && p.y >= 20 && p.y <= 236 ? std::optional{p}
                                                                                  : std::nullopt;
                    };
                    const auto p = projected(a), q = projected(b);
                    if (p && q)
                        f.matches.push_back({a, b, {*p, *q}, 1});
                }
    return f;
}
void fit() {
    const auto f = fixture();
    const auto result = refine_rotation_cameras(f.initial, f.matches, 2);
    require(result.improved_fit && result.converged && result.numerical_rank == result.parameters &&
                result.parameters == 17 && result.matches.size() == f.matches.size() &&
                result.final_cost < result.initial_cost * 1e-10,
            "Known camera bundle was not recovered");
    require(result.proposed[2].camera_to_world() == f.initial[2].camera_to_world(),
            "Reference camera rotation gauge moved");
    double rotation = 0, focal = 0;
    for (unsigned i = 0; i < 5; ++i) {
        focal = std::max(focal, std::abs(result.proposed[i].intrinsics().fx - f.truth[i].intrinsics().fx));
        for (unsigned j = 0; j < 9; ++j)
            rotation = std::max(rotation, std::abs(result.proposed[i].camera_to_world()[j] -
                                                   f.truth[i].camera_to_world()[j]));
    }
    require(rotation < 2e-7 && focal < 1e-3,
            "Fitted known rotations/focals differ from independent generating model");
    std::cout << "Bundle cost " << result.initial_cost << " -> " << result.final_cost << ", max rotation "
              << rotation << ", focal " << focal << '\n';
}
double median_error(const std::vector<RotationCamera> &c, const std::vector<SeriesFitMatch> &m) {
    std::vector<double> errors;
    for (const auto &p : m) {
        const auto e = rotation_camera_residual(c[p.source], c[p.target], p.points);
        require(e.valid, "Recovered inlier lost camera depth");
        errors.push_back(std::hypot(e.residual[0], e.residual[1]));
    }
    std::sort(errors.begin(), errors.end());
    return errors[errors.size() / 2];
}
void outliers() {
    const auto f = fixture();
    auto observations = f.matches;
    for (std::size_t i = 0; i < observations.size(); i += 7) {
        observations[i].points.right.x += 13;
        observations[i].points.right.y -= 9;
    }
    const auto robust = refine_rotation_cameras(f.initial, observations, 2);
    auto cfg = RotationCameraBundleConfig{};
    cfg.huber_pixels = 10;
    const auto broad = refine_rotation_cameras(f.initial, observations, 2, cfg);
    const auto er = median_error(robust.proposed, f.matches), eb = median_error(broad.proposed, f.matches);
    require(robust.improved_fit && broad.improved_fit && robust.matches.size() == observations.size() &&
                er < eb * .5 && er < .5,
            "Robust camera fit failed known outliers or discarded supplied rows");
    std::cout << "Clean-point median after robust/broad fit " << er << " / " << eb << '\n';
}
void degenerate() {
    auto f = fixture();
    for (auto &m : f.matches) {
        m.points = {{160, 128}, {160, 128}};
    }
    const auto rank = refine_rotation_cameras(f.initial, f.matches, 2);
    std::cout << "Degenerate status " << rank.status << " / rank " << rank.numerical_rank << '/'
              << rank.parameters << '\n';
    require(!rank.improved_fit && (rank.status == "refused_rank_deficient_camera_fit" ||
                                   rank.status == "refused_unobservable_camera_fit" ||
                                   rank.status == "refused_single_bearing_camera_fit"),
            "Damping invented missing camera constraints");
    const auto disconnected = refine_rotation_cameras(f.initial, {}, 2);
    require(disconnected.status == "refused_disconnected_camera_fit_graph",
            "Unconnected camera graph accepted");
    const std::vector<RotationCamera> cams{
        RotationCamera({101, 81, 90, 90, 50, 40}, identity_homography),
        RotationCamera({101, 81, 90, 90, 50, 40}, {1, 0, 0, 0, -1, 0, 0, 0, -1})};
    auto mirrored = std::vector<SeriesFitMatch>(20, {0, 1, {{31, 27}, {69, 27}}, 1});
    mirrored[1].points = {{41, 37}, {59, 37}};
    require(refine_rotation_cameras(cams, mirrored, 0).status ==
                "refused_initial_camera_fit_cheirality_or_numerics",
            "Antipodal correspondences entered camera fitting");
}
void increment() {
    const RotationCamera c({321, 257, 290, 310, 160, 128}, rot(.2, -.1, .03));
    for (unsigned a = 0; a < 3; ++a)
        for (double amount : {1e-12, .1, -.17}) {
            Direction3d d{0, 0, 0};
            if (a == 0)
                d.x = amount;
            else if (a == 1)
                d.y = amount;
            else
                d.z = amount;
            const auto actual = increment_rotation_camera(c, d, .05);
            const auto expected = mul(axis(a, amount), c.camera_to_world());
            for (unsigned j = 0; j < 9; ++j)
                require(std::abs(actual.camera_to_world()[j] - expected[j]) < 2e-14,
                        "Camera Lie increment differs from independent exact axis rotation");
            require(std::abs(actual.intrinsics().fx / c.intrinsics().fx - std::exp(.05)) < 1e-15,
                    "Camera focal increment is not logarithmic");
        }
    auto moved = c;
    for (unsigned i = 0; i < 100; ++i)
        moved = increment_rotation_camera(moved, {.0001, -.0002, .0003}, 0);
    require(moved.original_direction({0, 0}).has_value(),
            "Repeated proper camera increments accumulated invalid orthogonality");
}
void budget() {
    const auto f = fixture();
    auto cfg = RotationCameraBundleConfig{};
    cfg.maximum_iterations = 1;
    const auto r = refine_rotation_cameras(f.initial, f.matches, 2, cfg);
    require(r.improved_fit && !r.converged && r.accepted_steps == 1 && r.proposed.size() == 5,
            "Bounded camera fit fabricated convergence or dropped cameras");
}
void invalid() {
    auto f = fixture();
    rejects([&] { refine_rotation_cameras(f.initial, f.matches, 5); });
    auto cfg = RotationCameraBundleConfig{};
    cfg.maximum_iterations = 0;
    rejects([&] { refine_rotation_cameras(f.initial, f.matches, 2, cfg); });
    f.matches[0].weight = 0;
    rejects([&] { refine_rotation_cameras(f.initial, f.matches, 2); });
    f = fixture();
    f.matches[0].points.left.x = -1;
    rejects([&] { refine_rotation_cameras(f.initial, f.matches, 2); });
}
void protection() {
    const RotationCamera a({101, 81, 90, 90, 50, 40}, identity_homography);
    const std::vector<RotationCamera> visible{a, a};
    NativeImageGeometryAudit before, after;
    before.original_sizes = after.original_sizes = {{101, 81}, {101, 81}};
    NativeGeometryObservation point;
    point.source = 0;
    point.target = 1;
    point.source_point = {31, 27};
    point.matched = {31, 27};
    point.eligible = point.match_valid = true;
    before.observations.push_back(point);
    point.match_valid = false;
    after.observations.push_back(point);
    const auto kept = assess_rotation_bundle_visibility(visible, before, after);
    require(kept.complete_source_domains && kept.frozen_matches_coobservable &&
                kept.eligible_samples_coobservable,
            "A re-search loss erased a physically retained frozen observation");
    const std::vector<RotationCamera> antipodal{
        a, RotationCamera({101, 81, 90, 90, 50, 40}, {1, 0, 0, 0, -1, 0, 0, 0, -1})};
    after.observations[0].eligible = false;
    const auto hidden = assess_rotation_bundle_visibility(antipodal, before, after);
    require(!hidden.frozen_matches_coobservable,
            "An after-only eligibility mask concealed a frozen behind-camera match");
    const std::vector<RotationCamera> cropped{a,
                                              RotationCamera({99, 81, 90, 90, 50, 40}, identity_homography)};
    require(!assess_rotation_bundle_visibility(cropped, before, after).complete_source_domains,
            "A cropped camera model claimed to preserve full original source domains");
}
void observability() {
    std::vector<RotationCamera> cameras;
    for (unsigned i = 0; i < 5; ++i) {
        const auto f = 220. + 25 * i;
        cameras.emplace_back(PinholeIntrinsics{321, 257, f, f, 160, 128}, identity_homography);
    }
    std::vector<SeriesFitMatch> matches;
    for (unsigned i = 0; i < 5; ++i)
        for (unsigned j = i + 1; j < 5; ++j)
            for (int y = -2; y <= 2; ++y)
                for (int x = -3; x <= 3; ++x) {
                    const auto a = cameras[i].intrinsics().fx, b = cameras[j].intrinsics().fx;
                    matches.push_back(
                        {i,
                         j,
                         {{160 + a * .1 * x, 128 + a * .1 * y}, {160 + b * .1 * x, 128 + b * .1 * y}},
                         1});
                }
    const auto unobservable = refine_rotation_cameras(cameras, matches, 2);
    require(!unobservable.improved_fit && unobservable.numerical_rank < unobservable.parameters &&
                (unobservable.status == "refused_rank_deficient_camera_fit" ||
                 unobservable.status == "refused_unobservable_camera_fit"),
            "Zoom-only image correspondences invented an absolute focal calibration");
    const auto known = fixture(true);
    auto cfg = RotationCameraBundleConfig{};
    cfg.shared_normalized_focal = true;
    const auto shared = refine_rotation_cameras(known.initial, known.matches, 2, cfg);
    require(shared.improved_fit && shared.parameters == 13 && shared.numerical_rank == 13,
            "Shared-focal camera bundle did not preserve its declared parameter model");
    for (const auto &c : shared.proposed)
        require(std::abs(c.intrinsics().fx - .8 * 321) < 1e-3, "Shared normalized source focals diverged");
    const auto zoomed = fixture();
    rejects([&] { refine_rotation_cameras(zoomed.initial, zoomed.matches, 2, cfg); });
}
void boundary() {
    const auto f = fixture(true);
    auto cfg = RotationCameraBundleConfig{};
    cfg.shared_normalized_focal = true;
    cfg.minimum_focal_ratio = .81;
    const auto result = refine_rotation_cameras(f.initial, f.matches, 2, cfg);
    require(result.improved_fit && !result.converged && result.focal_domain_limited &&
                result.focal_domain_rejections > 0,
            "Damping at a focal search bound fabricated convergence");
    for (const auto &camera : result.proposed)
        require(camera.intrinsics().fx / 321 >= .81, "A bounded focal step escaped its declared domain");
    std::cout << "Bounded optimizer status " << result.status << " / rejected focal trials "
              << result.focal_domain_rejections << '\n';
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Supply camera bundle test");
        const std::string_view name(argv[1]);
        if (name == "jacobian")
            jacobian();
        else if (name == "fit")
            fit();
        else if (name == "outliers")
            outliers();
        else if (name == "degenerate")
            degenerate();
        else if (name == "increment")
            increment();
        else if (name == "budget")
            budget();
        else if (name == "invalid")
            invalid();
        else if (name == "protection")
            protection();
        else if (name == "observability")
            observability();
        else if (name == "boundary")
            boundary();
        else
            throw std::invalid_argument("Unknown bundle test");
        std::cout << "PASS " << name << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
