#include "panorama/series_grid_matching.hpp"
#include "panorama/series_match_refinement.hpp"
#include "panorama/series_refinement.hpp"
#include "reference_series_refinement.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
namespace {
using namespace panorama;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
struct Fixture {
    std::vector<SeriesFrame> frames;
    std::vector<Homography> initial;
    std::vector<SeriesFitMatch> matches;
};
Fixture fixture(std::size_t n, bool perturbed) {
    Fixture f;
    for (std::size_t i = 0; i < n; ++i) {
        f.frames.push_back({640, 480});
        f.initial.push_back({1, 0, 20. * i + (perturbed && i ? 2.5 * i : 0), 0, 1,
                             3. * i + (perturbed && i ? -1.5 * i : 0), 0, 0, 1});
    }
    for (std::size_t a = 0; a < n; ++a)
        for (std::size_t b = a + 1; b < n; ++b)
            for (std::size_t y = 80; y <= 380; y += 100)
                for (std::size_t x = 180; x <= 500; x += 80)
                    f.matches.push_back(
                        {a,
                         b,
                         {{double(x), double(y)}, {x - 20 * (double(b) - a), y - 3 * (double(b) - a)}},
                         1});
    return f;
}
void truth(const SeriesRefinement &r, double tolerance) {
    require(r.proposed.size() == r.initial.size(), "Refinement lost a frame");
    for (std::size_t i = 0; i < r.proposed.size(); ++i)
        for (const auto p : {Point2d{60, 50}, Point2d{320, 240}, Point2d{580, 430}}) {
            const auto q = project(r.proposed[i], p);
            require(q && std::hypot(q->x - p.x - 20 * (double(i) - r.reference),
                                    q->y - p.y - 3 * (double(i) - r.reference)) < tolerance,
                    "Refinement did not recover known physical frame coordinates");
        }
    require(r.proposed[r.reference] == identity_homography, "The fixed reference moved");
    double previous = r.initial_cost;
    for (const auto &step : r.steps)
        if (step.accepted) {
            require(step.cost < previous, "Accepted LM step increased the fitting objective");
            previous = step.cost;
        }
}
void exact() {
    const auto f = fixture(4, false);
    const auto r = refine_series_projective(f.frames, f.matches, f.initial, 0);
    truth(r, 1e-7);
    require(!r.improved_fit && r.final_cost < 1e-12, "Exact data manufactured a material fitting gain");
}
void convergence() {
    const auto f = fixture(4, true);
    for (auto reference : {std::size_t(0), std::size_t(2)}) {
        const auto r = refine_series_projective(f.frames, f.matches, f.initial, reference);
        require(r.improved_fit && r.final_cost < 1e-8 * r.initial_cost,
                "Joint fitting failed to reduce known pose errors");
        truth(r, 1e-3);
    }
}
void robust() {
    auto f = fixture(4, true);
    for (std::size_t i = 0; i < 6; ++i) {
        auto bad = f.matches[i * 17];
        bad.points.right.x += 40;
        bad.points.right.y -= 25;
        f.matches.push_back(bad);
    }
    const auto r = refine_series_projective(f.frames, f.matches, f.initial, 0);
    require(r.improved_fit && r.final_cost < r.initial_cost, "Robust global fit did not improve");
    truth(r, 1.5);
}
void numerical_oracle() {
    const auto f = fixture(2, true);
    SeriesRefinementConfig c;
    c.maximum_iterations = 1;
    c.initial_damping = .01;
    c.huber_pixels = 10;
    const auto r = refine_series_projective(f.frames, f.matches, f.initial, 0, c);
    require(r.accepted_steps == 1, "Analytic step not exercised");
    std::vector<std::pair<std::size_t, std::size_t>> dimensions;
    for (const auto &frame : f.frames)
        dimensions.emplace_back(frame.width, frame.height);
    std::vector<reference::SeriesFitObservation> observations;
    for (const auto &p : f.matches)
        observations.push_back({p.source, p.target, p.points.left.x, p.points.left.y, p.points.right.x,
                                p.points.right.y, p.weight});
    const auto oracle =
        reference::numerical_series_step(dimensions, observations, f.initial, 0, c.initial_damping);
    require(std::abs(oracle.cost - r.initial_cost) < 1e-7 * std::max(1., r.initial_cost),
            "Original pixel residuals differ from independent reference");
    const Homography t{2. / 639, 0, -1, 0, 2. / 479, -1, 0, 0, 1};
    const auto invt = invert_homography(t);
    const auto initial = multiply_homographies(t, *multiply_homographies(r.initial[1], *invt));
    const auto proposed = multiply_homographies(t, *multiply_homographies(r.proposed[1], *invt));
    const auto relative = multiply_homographies(*proposed, *invert_homography(*initial));
    require(bool(relative), "Cannot inspect the normalized increment");
    const double scale = ((*relative)[0] + (*relative)[4] + (*relative)[8]) / 3;
    for (std::size_t k = 0; k < 8; ++k) {
        const double actual = (*relative)[k] / scale - (k == 0 || k == 4 ? 1 : 0);
        require(std::abs(actual - oracle.step[k]) < 3e-6,
                "Analytic Jacobian/Cholesky step differs from finite differences and pivoted Gauss-Jordan");
    }
}
void projective_oracle() {
    auto f = fixture(3, true);
    f.frames = {{640, 480}, {720, 540}, {800, 600}};
    for (std::size_t i = 0; i < f.initial.size(); ++i) {
        auto &h = f.initial[i];
        h[0] += .0007 * (i + 1);
        h[1] = -.0003 * (i + 1);
        h[3] = .0005 * (i + 1);
        h[4] -= .0004 * (i + 1);
        h[6] = 1e-6 * (i + 1);
        h[7] = -2e-6 * (i + 1);
    }
    for (std::size_t i = 0; i < f.matches.size(); ++i)
        f.matches[i].weight = .3 + .1 * (i % 5);
    constexpr std::size_t fixed = 1;
    SeriesRefinementConfig c;
    c.maximum_iterations = 1;
    c.initial_damping = .01;
    c.huber_pixels = 10;
    const auto r = refine_series_projective(f.frames, f.matches, f.initial, fixed, c);
    require(r.accepted_steps == 1 && r.steps[0].increment < c.maximum_increment,
            "Projective analytic oracle did not exercise an unconstrained accepted step");
    std::vector<std::pair<std::size_t, std::size_t>> dimensions;
    for (const auto &frame : f.frames)
        dimensions.emplace_back(frame.width, frame.height);
    std::vector<reference::SeriesFitObservation> observations;
    for (const auto &p : f.matches)
        observations.push_back({p.source, p.target, p.points.left.x, p.points.left.y, p.points.right.x,
                                p.points.right.y, p.weight});
    const auto oracle =
        reference::numerical_series_step(dimensions, observations, r.initial, fixed, c.initial_damping);
    require(std::abs(oracle.cost - r.initial_cost) < 1e-7 * std::max(1., r.initial_cost),
            "Unequal-image projective residuals differ from independent reference");
    const Homography reference_coordinates{2. / 719, 0, -1, 0, 2. / 539, -1, 0, 0, 1};
    for (std::size_t i = 0; i < f.frames.size(); ++i) {
        if (i == fixed)
            continue;
        const Homography coordinates{
            2. / (f.frames[i].width - 1), 0, -1, 0, 2. / (f.frames[i].height - 1), -1, 0, 0, 1};
        const auto inv = invert_homography(coordinates);
        const auto initial =
            multiply_homographies(reference_coordinates, *multiply_homographies(r.initial[i], *inv));
        const auto proposed =
            multiply_homographies(reference_coordinates, *multiply_homographies(r.proposed[i], *inv));
        const auto relative = multiply_homographies(*proposed, *invert_homography(*initial));
        require(bool(relative), "Cannot inspect the unequal-image projective increment");
        const double scale = ((*relative)[0] + (*relative)[4] + (*relative)[8]) / 3;
        const auto offset = (i < fixed ? i : i - 1) * 8;
        for (std::size_t k = 0; k < 8; ++k) {
            const double actual = (*relative)[k] / scale - (k == 0 || k == 4 ? 1 : 0);
            require(
                std::abs(actual - oracle.step[offset + k]) < 3e-6,
                "Cross-frame analytic projective derivatives disagree with independent finite differences");
        }
    }
}
template <class F> void rejects(F f) {
    bool rejected = false;
    try {
        f();
    } catch (const std::exception &) {
        rejected = true;
    }
    require(rejected, "Invalid joint fitting input accepted");
}
void invalid() {
    auto f = fixture(3, true);
    rejects([&] { (void)refine_series_projective(f.frames, f.matches, f.initial, 3); });
    f.matches[0].weight = 0;
    rejects([&] { (void)refine_series_projective(f.frames, f.matches, f.initial, 0); });
    f = fixture(3, true);
    f.matches[0].points.left.x = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { (void)refine_series_projective(f.frames, f.matches, f.initial, 0); });
    f = fixture(3, true);
    f.matches.erase(
        std::remove_if(f.matches.begin(), f.matches.end(), [](const auto &p) { return p.target == 2; }),
        f.matches.end());
    const auto r = refine_series_projective(f.frames, f.matches, f.initial, 0);
    require(!r.improved_fit && r.status == "rejected_disconnected_fitting_graph" && r.proposed.size() == 3,
            "An unobserved frame was silently optimized or dropped");
}
void budget() {
    const auto f = fixture(4, true);
    SeriesRefinementConfig c;
    c.maximum_iterations = 1;
    c.maximum_damping_trials = 2;
    const auto r = refine_series_projective(f.frames, f.matches, f.initial, 0, c);
    require(r.steps.size() <= 2 && r.accepted_steps <= 1 && r.proposed.size() == 4, "LM budget was exceeded");
    auto native = fixture(2, true);
    native.frames = {{3888, 2592}, {3888, 2592}};
    rejects([&] { (void)refine_series_projective(native.frames, native.matches, native.initial, 0); });
    c = {};
    c.maximum_image_pixels = 32'000'000;
    c.maximum_total_pixels = 32'000'000;
    const auto full = refine_series_projective(native.frames, native.matches, native.initial, 0, c);
    require(full.improved_fit && full.final_cost < 1e-8 * full.initial_cost,
            "Explicit native point-fit budget did not recover known coordinates");
    c.maximum_total_pixels = 20'000'000;
    rejects([&] { (void)refine_series_projective(native.frames, native.matches, native.initial, 0, c); });
    c.maximum_total_pixels = 256'000'001;
    rejects([&] { (void)refine_series_projective(native.frames, native.matches, native.initial, 0, c); });
    c.maximum_total_pixels = 32'000'000;
    c.maximum_image_pixels = 0;
    rejects([&] { (void)refine_series_projective(native.frames, native.matches, native.initial, 0, c); });
}
std::vector<RgbImage> crops() {
    std::vector<RgbImage> out(2, RgbImage{128, 96, std::vector<std::uint8_t>(128 * 96 * 3)});
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t y = 0; y < 96; ++y)
            for (std::size_t x = 0; x < 128; ++x) {
                const auto gx = x + 8 * i;
                const double value = 128 + 37 * std::sin(gx * .37 + y * .13) +
                                     29 * std::cos(gx * .17 - y * .43) + 22 * std::sin(gx * .71 + y * .29);
                for (std::size_t c = 0; c < 3; ++c)
                    out[i].pixels[3 * (y * 128 + x) + c] = static_cast<std::uint8_t>(std::lround(value));
            }
    return out;
}
void image_centres() {
    const auto images = crops();
    const std::vector<Homography> poses{identity_homography, {1, 0, 10.5, 0, 1, -1.25, 0, 0, 1}};
    std::vector<SeriesFitMatch> matches;
    for (double y : {32., 56.})
        for (double x : {48., 72., 96.})
            matches.push_back({0, 1, {{x, y}, {x - 8 + 2.5, y - 1.25}}, .4});
    const auto r = refine_series_match_centres(images, poses, matches);
    require(r.measured == matches.size() && r.changed == matches.size(),
            "Image-driven search did not measure all patches");
    for (std::size_t i = 0; i < matches.size(); ++i) {
        const auto &p = r.proposed[i];
        require(std::hypot(p.points.right.x - p.points.left.x + 8, p.points.right.y - p.points.left.y) < .2,
                "Repeated bounded patch search did not recover the known image translation");
        require(r.displacement[i] > std::sqrt(2.) * 1.875 && r.displacement[i] <= 4 &&
                    r.distance_after[i] < .1 * r.distance_before[i],
                "Search did not exceed the former displacement ceiling or failed to improve actual image "
                "agreement");
        require(p.weight == matches[i].weight && p.source == matches[i].source &&
                    p.target == matches[i].target && p.points.left.x == matches[i].points.left.x &&
                    p.points.left.y == matches[i].points.left.y,
                "Image refinement changed correspondence identity, source centre or fitting weight");
    }
    require(matches[0].points.right.x == 42.5, "Image refinement mutated the original fitting pool");
}
void image_bounds() {
    auto images = crops();
    const std::vector<Homography> poses{identity_homography, {1, 0, 8, 0, 1, 0, 0, 0, 1}};
    const std::vector<SeriesFitMatch> matches{{0, 1, {{60, 44}, {54.5, 42.75}}, .3}};
    const auto zero = refine_series_match_centres(images, poses, matches, 0);
    require(zero.measured == 1 && zero.changed == 0 && zero.proposed[0].points.right.x == 54.5 &&
                zero.proposed[0].points.right.y == 42.75,
            "Zero search budget snapped a point onto the guiding pose");
    const auto bounded = refine_series_match_centres(images, poses, matches, 1);
    require(bounded.displacement[0] <= 1 && bounded.distance_after[0] <= bounded.distance_before[0],
            "Patch search exceeded its original-centre radius or increased measured patch distance");
    std::fill(images[0].pixels.begin(), images[0].pixels.end(), 128);
    const auto flat = refine_series_match_centres(images, poses, matches);
    require(flat.proposed.size() == 1 && flat.measured == 0 && flat.distance_before[0] == -1 &&
                flat.distance_after[0] == -1 && flat.proposed[0].points.right.x == 54.5 &&
                flat.proposed[0].weight == .3,
            "Unobservable texture was converted to a zero error, discarded, or silently modified");
    rejects([&] { (void)refine_series_match_centres(images, poses, matches, 4.01); });
    auto bad = poses;
    bad[1] = {};
    rejects([&] { (void)refine_series_match_centres(images, bad, matches); });
    auto outside = matches;
    outside[0].points.right.y = -1;
    rejects([&] { (void)refine_series_match_centres(images, poses, outside); });
}
void grid_matching() {
    const auto images = crops();
    const std::vector<Homography> poses{identity_homography, {1, 0, 10.5, 0, 1, -1.25, 0, 0, 1}};
    SeriesEdge edge;
    edge.source = 0;
    edge.target = 1;
    edge.mandatory_pair_gates_passed = true;
    const std::vector<SeriesEdge> edges{edge};
    const std::vector<std::uint8_t> eligible{1};
    const auto r = match_series_grid(images, poses, edges, eligible);
    require(r.observations.size() == 2 * 17 * 13 && r.matches.size() >= 64,
            "Grid matching lost observations or did not find textured correspondences");
    for (const auto &p : r.matches) {
        const auto expected = p.source == 0 ? -8. : 8.;
        require(std::hypot(p.points.right.x - p.points.left.x - expected,
                           p.points.right.y - p.points.left.y) < .3,
                "Image-derived grid failed a known translation with a biased guiding pose");
        require(p.weight > 0 && p.weight < 1, "Dense fitting weights are not pair-normalized");
    }
    for (const auto &o : r.observations)
        if (o.accepted)
            require(o.distance >= 0 && o.distance <= .45 && o.backward_distance >= 0 &&
                        o.backward_distance <= .45 && o.roundtrip >= 0 && o.roundtrip <= .75 &&
                        o.displacement <= 4,
                    "Accepted dense correspondence bypassed image or roundtrip constraints");
    require(poses[1][2] == 10.5 && edges[0].claims.empty(),
            "Grid search mutated its original pose or audit evidence");
    SeriesGridConfig robust;
    robust.check_pair_geometry = true;
    const auto checked = match_series_grid(images, poses, edges, eligible, robust);
    require(checked.geometry.size() == 1 && checked.geometry[0].accepted && checked.matches.size() >= 64,
            "Own pair-geometry checks rejected a known consistent bidirectional grid");
    for (const auto &o : checked.observations)
        if (o.accepted)
            require(o.image_accepted && o.decision == "geometry_checked_fitting_proposal",
                    "Geometry filtering invented an image-unsupported match");
}
void grid_unknown() {
    auto images = crops();
    const std::vector<Homography> poses{identity_homography, identity_homography};
    SeriesEdge edge;
    edge.source = 0;
    edge.target = 1;
    edge.mandatory_pair_gates_passed = true;
    std::vector<SeriesEdge> edges{edge};
    const std::vector<std::uint8_t> eligible{1};
    for (auto &image : images)
        std::fill(image.pixels.begin(), image.pixels.end(), 128);
    const auto flat = match_series_grid(images, poses, edges, eligible);
    require(flat.matches.empty() && flat.observations.size() == 442,
            "Flat image grid invented geometric support");
    for (const auto &o : flat.observations)
        require(!o.accepted && o.distance == -1 && o.roundtrip == -1,
                "Unknown grid evidence was reported as zero error");
    for (auto &image : images)
        for (std::size_t y = 0; y < image.height; ++y)
            for (std::size_t x = 0; x < image.width; ++x)
                for (std::size_t c = 0; c < 3; ++c)
                    image.pixels[3 * (y * image.width + x) + c] = std::uint8_t(128 + 90 * std::sin(x * .2));
    const auto aperture = match_series_grid(images, poses, edges, eligible);
    require(aperture.matches.empty(),
            "One-dimensional stripe texture manufactured two-dimensional localization");
    edges[0].mandatory_pair_gates_passed = false;
    rejects([&] { (void)match_series_grid(images, poses, edges, eligible); });
    SeriesGridConfig bad;
    bad.maximum_roundtrip = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { (void)match_series_grid(images, poses, edges, eligible, bad); });
    edges[0].mandatory_pair_gates_passed = true;
    edges.push_back(edges[0]);
    rejects([&] { (void)match_series_grid(images, poses, edges, std::vector<std::uint8_t>{1, 1}); });
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Expected joint refinement test name");
        const std::string_view n = argv[1];
        if (n == "exact")
            exact();
        else if (n == "convergence")
            convergence();
        else if (n == "robust")
            robust();
        else if (n == "oracle")
            numerical_oracle();
        else if (n == "projective_oracle")
            projective_oracle();
        else if (n == "invalid")
            invalid();
        else if (n == "budget")
            budget();
        else if (n == "image_centres")
            image_centres();
        else if (n == "image_bounds")
            image_bounds();
        else if (n == "grid_matching")
            grid_matching();
        else if (n == "grid_unknown")
            grid_unknown();
        else
            throw std::invalid_argument("Unknown refinement test");
        std::cout << "series_refinement." << n << " passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
