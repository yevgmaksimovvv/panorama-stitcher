#include "panorama/series_update_guard.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
namespace {
using namespace panorama;
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
    bool rejected = false;
    try {
        f();
    } catch (const std::exception &) {
        rejected = true;
    }
    require(rejected, "Invalid guard input was accepted");
}
bool has(const SeriesUpdateEdgeAudit &r, std::string_view reason) {
    return std::find(r.rejection_reasons.begin(), r.rejection_reasons.end(), reason) !=
           r.rejection_reasons.end();
}
struct Fixture {
    std::vector<SeriesFrame> frames{{640, 480}, {640, 480}};
    std::vector<SeriesEdge> edges{SeriesEdge{}};
    std::vector<std::uint8_t> eligible{1}, protected_edges{1};
    std::vector<Homography> before{identity_homography, {1, 0, .4, 0, 1, 0, 0, 0, 1}},
        after{identity_homography, identity_homography};
    SeriesImageEvidence pixels;
    Fixture() {
        edges[0].source = 0;
        edges[0].target = 1;
        edges[0].mandatory_pair_gates_passed = true;
        for (double y : {60., 160., 260., 360.})
            for (double x : {80., 180., 280., 380., 480.})
                edges[0].claims.push_back({{{x, y}, {x, y}}, 1});
        pixels.hypotheses.resize(2, std::vector<SeriesEdgeImageEvidence>(1));
        pixels.hypotheses[0][0].errors.assign(216, .6);
        pixels.hypotheses[1][0].errors.assign(216, .2);
        pixels.hypotheses[0][0].measured = 0;
        pixels.hypotheses[1][0].p95 = 0;
    }
    SeriesUpdateGuard run() const {
        return assess_series_update(frames, edges, eligible, protected_edges, before, after, pixels);
    }
};
void positive() {
    const Fixture f;
    const auto r = f.run();
    require(r.safe_update && r.material_gain && r.adoptable_update,
            "A supported improving update was rejected");
    require(r.edges[0].paired_patches == 216 && r.edges[0].patch_median_before == .6 &&
                r.edges[0].patch_p95_after == .2,
            "Guard trusted forged cached image statistics");
    require(f.edges[0].claims.size() == 20 && f.before[1][2] == .4,
            "Guard mutated its audit evidence or baseline");
}
void no_gain() {
    Fixture f;
    f.before = f.after;
    f.pixels.hypotheses[0] = f.pixels.hypotheses[1];
    const auto r = f.run();
    require(r.safe_update && !r.material_gain && !r.adoptable_update && r.status == "no_material_gain",
            "An unchanged result manufactured an improvement or permission to adopt");
    f.pixels.hypotheses[0][0].errors.assign(216, 1e-7);
    f.pixels.hypotheses[1][0].errors.assign(216, 0);
    const auto rounding = f.run();
    require(rounding.safe_update && !rounding.material_gain && !rounding.adoptable_update,
            "Floating-point patch rounding was promoted to material image improvement");
}
void local_image() {
    Fixture f;
    for (auto i : {52, 53, 54})
        f.pixels.hypotheses[1][0].errors[i] = 1.4;
    const auto r = f.run();
    const auto &e = r.edges[0];
    require(e.patch_median_after < e.patch_median_before && e.patch_p95_after < e.patch_p95_before,
            "The compensating-global-gain case did not improve global median and p95");
    require(!r.adoptable_update && !r.safe_update && e.largest_regression_cluster == 3 &&
                has(e, "local_image_regression"),
            "Large global gains hid three connected local regressions");
    f = Fixture{};
    for (auto i : {52, 65, 78})
        f.pixels.hypotheses[1][0].errors[i] = 1.4;
    const auto diagonal = f.run();
    require(!diagonal.safe_update && diagonal.edges[0].largest_regression_cluster == 3,
            "A diagonal local regression disappeared between grid rows");
}
void coverage() {
    Fixture f;
    f.pixels.hypotheses[1][0].errors[52] = f.pixels.hypotheses[1][0].errors[53] = -1;
    const auto r = f.run();
    const auto &e = r.edges[0];
    require(!r.safe_update && e.lost_patches == 2 && e.largest_lost_cluster == 2 &&
                has(e, "lost_local_image_region"),
            "A proposal hid an old region by marking its observations unavailable");
    require(!has(e, "lost_fixed_image_coverage"),
            "The local-coverage case exceeded the global loss allowance");
}
void raw_support() {
    Fixture f;
    f.after[1][2] = 30;
    auto r = f.run();
    require(!r.safe_update && has(r.edges[0], "lost_common_support") &&
                has(r.edges[0], "excessive_incremental_model_drift"),
            "Improving image summaries compensated for losing the raw common pool");
    f = Fixture{};
    f.before = f.after;
    f.edges[0].claims.clear();
    for (double y : {60., 130., 200., 270., 340.})
        for (double x : {40., 80., 120., 160., 200., 240., 280., 320., 360.})
            f.edges[0].claims.push_back({{{x, y}, {x, y}}, 255});
    for (double y : {240., 241., 242.})
        f.edges[0].claims.push_back({{{620, y}, {620, y}}, 0});
    f.after[1][0] = 1 / 1.005;
    r = f.run();
    require(r.edges[0].before.inliers - r.edges[0].after.inliers == 3 && !r.safe_update &&
                has(r.edges[0], "lost_local_raw_support"),
            "A coherent raw support loss was hidden by global allowance or low-priority metadata");
}
void footprints() {
    Fixture f;
    const auto expected = f.run();
    const Homography gauge{1.1, .03, 25, -.02, .9, 17, 1e-5, -2e-5, 1};
    for (auto &h : f.before)
        h = *multiply_homographies(gauge, h);
    for (auto &h : f.after)
        h = *multiply_homographies(gauge, h);
    require(f.run().adoptable_update == expected.adoptable_update,
            "A global gauge changed pairwise update safety");
    f.after[1] = {};
    require(!f.run().safe_update, "A singular pose passed the update guard");
    f = Fixture{};
    f.after[1] = {1, 0, 0, 0, 1, 0, -.003, 0, 1};
    const auto horizon = f.run();
    require(!horizon.safe_update &&
                std::find(horizon.rejection_reasons.begin(), horizon.rejection_reasons.end(),
                          "invalid_proposal_footprint") != horizon.rejection_reasons.end(),
            "A horizon through a retained image passed the guard");
}
void directions() {
    Fixture f;
    for (auto i : {107, 108, 109})
        f.pixels.hypotheses[1][0].errors[i] = 1.4;
    auto r = f.run();
    require(r.safe_update && r.edges[0].largest_regression_cluster == 2,
            "Patch clusters leaked across opposite directions");
    f = Fixture{};
    for (auto i : {11, 12, 13})
        f.pixels.hypotheses[1][0].errors[i] = 1.4;
    r = f.run();
    require(r.safe_update && r.edges[0].largest_regression_cluster == 2,
            "Patch clusters wrapped across image rows");
}
void invalid() {
    Fixture f;
    f.pixels.hypotheses[1][0].errors[0] = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { (void)f.run(); });
    f = Fixture{};
    f.pixels.hypotheses[1][0].errors.pop_back();
    rejects([&] { (void)f.run(); });
    f = Fixture{};
    f.eligible[0] = 0;
    rejects([&] { (void)f.run(); });
    f = Fixture{};
    f.edges[0].mandatory_pair_gates_passed = false;
    rejects([&] { (void)f.run(); });
    f = Fixture{};
    f.after.pop_back();
    rejects([&] { (void)f.run(); });
    f = Fixture{};
    f.protected_edges[0] = 0;
    require(!f.run().safe_update, "Disconnected protected frames were silently discarded");
}
void images() {
    RgbImage texture{128, 96, std::vector<std::uint8_t>(128 * 96 * 3)};
    for (std::size_t y = 0; y < 96; ++y)
        for (std::size_t x = 0; x < 128; ++x) {
            const auto value =
                std::uint8_t(128 + 37 * std::sin(x * .37 + y * .13) + 29 * std::cos(x * .17 - y * .43) +
                             22 * std::sin(x * .71 + y * .29));
            for (std::size_t c = 0; c < 3; ++c)
                texture.pixels[3 * (y * 128 + x) + c] = value;
        }
    std::vector<RgbImage> input{texture, texture};
    Fixture f;
    f.edges[0].claims.clear();
    for (double y : {24., 40., 56., 72.})
        for (double x : {24., 40., 56., 72., 88., 104.})
            f.edges[0].claims.push_back({{{x, y}, {x, y}}, 1});
    const auto r = guard_series_update(input, f.edges, f.eligible, f.protected_edges, f.before, f.after);
    require(r.safe_update && r.adoptable_update && r.edges[0].paired_patches >= 8,
            "The actual image wrapper rejected a known beneficial correction");
    for (auto &image : input)
        std::fill(image.pixels.begin(), image.pixels.end(), 128);
    const auto flat = guard_series_update(input, f.edges, f.eligible, f.protected_edges, f.before, f.after);
    require(!flat.safe_update && has(flat.edges[0], "insufficient_paired_image_evidence"),
            "Flat images were declared independently verified");
}
void nonlinear() {
    Fixture f;
    f.before = f.after;
    LocalDeformation d;
    d.radius = .4;
    d.centres = {{.5, .5}};
    d.coefficients = {{3. / 640, 1. / 480}};
    d.lipschitz_bound = 2.109375 / d.radius * std::hypot(3. / 640, 1. / 480);
    d.displacement_bound = {3. / 640, 1. / 480};
    f.edges[0].claims.clear();
    for (double y : {60., 130., 200., 270., 340., 410.})
        for (double x : {80., 160., 240., 320., 400., 480., 560.}) {
            const double r = std::hypot((x + .5) / 640 - .5, (y + .5) / 480 - .5) / .4;
            const auto phi = r >= 1 ? 0 : std::pow(1 - r, 4) * (4 * r + 1);
            f.edges[0].claims.push_back({{{x + 3 * phi, y + phi}, {x, y}}, 1});
        }
    std::vector<std::optional<LocalDeformation>> fields{std::nullopt, d};
    const auto r = assess_series_update(f.frames, f.edges, f.eligible, f.protected_edges, f.before, f.after,
                                        f.pixels, 0, {}, {}, fields);
    require(r.safe_update && r.adoptable_update && r.edges[0].after.inliers == 42,
            "Same frozen guard rejected an independently known compact correction");
    for (auto error : r.edges[0].after.errors)
        require(error < 1e-6, "Guard audited only the centre homography, not the field");
    Fixture bad;
    bad.before = bad.after;
    const auto rejected = assess_series_update(bad.frames, bad.edges, bad.eligible, bad.protected_edges,
                                               bad.before, bad.after, bad.pixels, 0, {}, {}, fields);
    require(!rejected.safe_update,
            "Better cached pixel summaries concealed a nonlinear raw-claim regression");
    fields[1]->lipschitz_bound = 0;
    rejects([&] {
        (void)assess_series_update(f.frames, f.edges, f.eligible, f.protected_edges, f.before, f.after,
                                   f.pixels, 0, {}, {}, fields);
    });
    fields = {d, std::nullopt};
    rejects([&] {
        (void)assess_series_update(f.frames, f.edges, f.eligible, f.protected_edges, f.before, f.after,
                                   f.pixels, 0, {}, {}, fields);
    });
}
void mapped_patch() {
    FloatImage image(128, 96);
    for (std::size_t y = 0; y < 96; ++y)
        for (std::size_t x = 0; x < 128; ++x)
            image.at(x, y) = float(.5 + .15 * std::sin(x * .2 + y * .3) + .1 * std::cos(x * .43 - y * .17));
    const auto mapping = [](Point2d p) -> std::optional<Point2d> {
        return Point2d{p.x + .004 * (p.y - 48) * (p.y - 48), p.y + .002 * (p.x - 64) * (p.x - 64)};
    };
    const auto actual = sample_mapped_patch(image, mapping, {64, 48}, {64, 48});
    require(bool(actual), "Known nonlinear patch was unavailable");
    std::array<double, 81> values;
    double mean = 0, energy = 0;
    for (int iy = -4; iy <= 4; ++iy)
        for (int ix = -4; ix <= 4; ++ix) {
            const double px = 64 + 3 * ix + .004 * 9 * iy * iy, py = 48 + 3 * iy + .002 * 9 * ix * ix;
            const auto x = std::size_t(std::floor(px)), y = std::size_t(std::floor(py));
            const double u = px - x, v = py - y;
            const double value =
                std::lerp(std::lerp(double(image.at(x, y)), double(image.at(x + 1, y)), u),
                          std::lerp(double(image.at(x, y + 1)), double(image.at(x + 1, y + 1)), u), v);
            values[std::size_t((iy + 4) * 9 + ix + 4)] = value;
            mean += value / 81;
        }
    for (auto x : values)
        energy += (x - mean) * (x - mean);
    for (std::size_t i = 0; i < 81; ++i)
        require(std::abs(actual->values[i] - (values[i] - mean) / std::sqrt(energy)) < 2e-7,
                "Independent curved-coordinate bilinear quadrature disagrees with the validation patch");
    const auto plain = sample_projective_patch(image, identity_homography, {64, 48}, {64, 48});
    const auto callback =
        sample_mapped_patch(image, [](Point2d p) -> std::optional<Point2d> { return p; }, {64, 48}, {64, 48});
    require(plain && callback && plain->values == callback->values,
            "General map changed legacy projective arithmetic");
}
void quantiles() {
    Fixture f;
    auto &before = f.pixels.hypotheses[0][0].errors;
    auto &after = f.pixels.hypotheses[1][0].errors;
    before.assign(216, -1);
    after.assign(216, -1);
    const auto empty = f.run();
    require(!empty.safe_update && empty.edges[0].patch_median_before == -1 && empty.edges[0].patch_p95_after == -1,
            "Missing patch evidence acquired a score");
    std::fill_n(before.begin(), 8, .5);
    // For eight pairs the lower ranks are 3 and 6. Both limits are inclusive.
    const auto check = [&](double median, double tail, bool reject_median, bool reject_tail) {
        const double errors[]{.75, .2, .53, tail, .2, median, .58, .2};
        std::copy_n(errors, 8, after.begin());
        const auto result = f.run();
        const auto &edge = result.edges[0];
        require(edge.paired_patches == 8 && edge.patch_median_after == median && edge.patch_p95_after == tail,
                "Guard changed the lower patch ranks");
        require(has(edge, "worse_paired_image_median") == reject_median &&
                    has(edge, "worse_paired_image_tail") == reject_tail &&
                    result.safe_update == !(reject_median || reject_tail),
                "Guard changed the decision at a patch limit");
    };
    check(std::nextafter(.525, 0.), std::nextafter(.625, 0.), false, false);
    check(.525, .625, false, false);
    check(std::nextafter(.525, 1.), .625, true, false);
    check(.525, std::nextafter(.625, 1.), false, true);
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Expected series update test name");
        const std::string_view n = argv[1];
        if (n == "positive")
            positive();
        else if (n == "quantiles")
            quantiles();
        else if (n == "no_gain")
            no_gain();
        else if (n == "local_image")
            local_image();
        else if (n == "coverage")
            coverage();
        else if (n == "raw_support")
            raw_support();
        else if (n == "footprints")
            footprints();
        else if (n == "directions")
            directions();
        else if (n == "invalid")
            invalid();
        else if (n == "images")
            images();
        else if (n == "nonlinear")
            nonlinear();
        else if (n == "mapped_patch")
            mapped_patch();
        else
            throw std::invalid_argument("Unknown update guard test");
        std::cout << "series_update." << n << " passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
