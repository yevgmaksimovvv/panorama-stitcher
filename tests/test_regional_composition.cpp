#include "panorama/regional_composition.hpp"
#include "panorama/seam.hpp"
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
template <class F> void rejects(F f) {
    bool caught = false;
    try {
        f();
    } catch (const std::exception &) {
        caught = true;
    }
    require(caught, "Invalid regional composition was accepted");
}
Homography shift(double x, double y = 0) { return {1, 0, x, 0, 1, y, 0, 0, 1}; }
double scene(double x, double y, std::size_t c) {
    return .4 + .15 * std::sin(.13 * x + .21 * y + .2 * c) + .1 * std::cos(.19 * x - .11 * y);
}
RgbImage texture(std::size_t w = 128, std::size_t h = 96, double ox = 0, double oy = 0, double gain = 1,
                 double bias = 0, int lower_shift = 0) {
    RgbImage out{w, h, std::vector<std::uint8_t>(3 * w * h)};
    for (std::size_t y = 0; y < h; ++y)
        for (std::size_t x = 0; x < w; ++x)
            for (std::size_t c = 0; c < 3; ++c) {
                const double xx = double(x) + ox - (y >= 3 * h / 4 ? lower_shift : 0);
                const double value = gain * scene(xx, double(y) + oy, c) + bias;
                out.pixels[3 * (y * w + x) + c] = std::uint8_t(std::lround(255 * linear_to_srgb(value)));
            }
    return out;
}
RegionalMotionMap motion(const RgbImage &a, const RgbImage &b, const Homography &first = identity_homography,
                         const Homography &second = identity_homography, bool target = false) {
    RegionalGeometrySplit s;
    s.full_models = {first, second};
    s.partition = 3;
    s.target_partition = target;
    const auto m = make_regional_motion(s, a.width, a.height, b.width, b.height);
    require(bool(m), "Controlled composition motion invalid");
    return *m;
}
void mapped() {
    const auto a = texture();
    const auto b = texture(128, 96, -20, 4);
    const auto h = shift(-20, 4);
    const auto inverse = invert_homography(h);
    require(bool(inverse), "Controlled mapped model singular");
    const auto old = compose_pair(a, b, h);
    CompositionMapping mapping;
    mapping.origin_x = -20;
    mapping.origin_y = 0;
    mapping.width = 148;
    mapping.height = 100;
    mapping.world_to_source = [inverse](Point2d q) { return project(*inverse, q); };
    const auto next = compose_mapped_pair(a, b, mapping);
    require(old.panorama.pixels == next.panorama.pixels && old.coverage.pixels == next.coverage.pixels &&
                old.source_weight.pixels().size() == next.source_weight.pixels().size() &&
                std::equal(old.source_weight.pixels().begin(), old.source_weight.pixels().end(),
                           next.source_weight.pixels().begin()) &&
                old.gain == next.gain && old.bias == next.bias,
            "Mapped backend changed ordinary single-H composition");
}
void two_motion() {
    const auto a = texture(320, 256);
    const auto b = texture(320, 256, 0, 0, 1, 0, 4);
    const auto r = compose_regional_pair(a, b, motion(a, b, identity_homography, shift(4)));
    std::cout << "two motion status " << r.status << " ref=" << r.reference_guard_pixels
              << " missing=" << r.missing_reference_pixels;
    for (auto reason : r.reasons)
        std::cout << ' ' << reason;
    std::cout << '\n';
    require(r.accepted && r.composition && r.canvas.source_only == 256 && r.reference_guard_pixels > 0 &&
                r.missing_reference_pixels == 0,
            "Known two-motion scene did not produce a constrained original-RGB panorama");
    require(r.composition->source_pixels >= 256 && r.composition->covered_pixels == r.canvas.covered_pixels,
            "Unique source area or full union disappeared");
    for (std::size_t i = 0; i < r.reference_only.size(); ++i)
        if (r.reference_only[i])
            require(r.composition->source_weight.pixels()[i] == 0,
                    "Reference-only geometry was blended with a source branch");
    (void)renderable_regional_panorama(r);
}
void collision() {
    const auto a = texture();
    auto b = texture();
    // Target sees the upper surface in the collision band; below it the
    // translated lower surface is visible. This is image-consistent geometry,
    // unlike assigning a second H to two otherwise identical pictures.
    for (std::size_t y = 72; y < 88; ++y)
        for (std::size_t x = 0; x < 128; ++x)
            for (std::size_t c = 0; c < 3; ++c)
                b.pixels[3 * (y * 128 + x) + c] = a.pixels[3 * ((y + 8) * 128 + x) + c];
    const auto r = compose_regional_pair(a, b, motion(a, b, identity_homography, shift(0, -8)));
    std::cout << "collision status " << r.status;
    for (auto reason : r.reasons)
        std::cout << ' ' << reason;
    std::cout << '\n';
    require(r.accepted && r.canvas.ambiguous_inverse_pixels > 0 && r.composition &&
                r.ambiguous_reference_pixels == r.canvas.ambiguous_inverse_pixels,
            "Reference-covered inverse collision was not handled explicitly");
    for (std::size_t i = 0; i < r.canvas.source_multiplicity.size(); ++i)
        if (r.canvas.source_multiplicity[i] == 2)
            require(r.reference_only[i] && r.composition->source_weight.pixels()[i] == 0 &&
                        r.canvas.layers[0].valid[i] && r.canvas.layers[1].valid[i],
                    "An ambiguous branch was selected or its raw observation removed");
}
void missing() {
    const auto a = texture(128, 128);
    const auto b = texture(96, 96);
    const auto r = compose_regional_pair(a, b, motion(a, b, identity_homography, shift(0, -16)));
    require(!r.accepted && r.canvas.available && r.missing_reference_pixels > 0 && !r.composition &&
                r.status == "refused_unresolved_source_visibility",
            "Unsupported source-only inverse collision silently selected one branch");
    rejects([&] { (void)renderable_regional_panorama(r); });
    const auto small = texture(64, 64);
    const auto boundary = compose_regional_pair(a, small, motion(a, small, identity_homography, shift(4)));
    require(!boundary.accepted && boundary.missing_reference_pixels > 0,
            "A discontinuous source-only component boundary was hidden");
}
void critical() {
    auto a = texture();
    auto b = a;
    std::fill(a.pixels.begin(), a.pixels.end(), 40);
    std::fill(b.pixels.begin(), b.pixels.end(), 220);
    RegionalCompositionConfig c;
    c.colour.region_aware = false;
    c.colour.quality_aware = false;
    const auto r = compose_regional_pair(a, b, motion(a, b, shift(-32), shift(-32)), c);
    require(!r.accepted && r.composition && !r.composition->seam_constraints_satisfied &&
                r.composition->protected_conflict_edges > 0 && r.canvas.source_only > 0 &&
                r.canvas.target_only > 0,
            "Incompatible source/target-only anchors were averaged into an accepted seam");
    rejects([&] { (void)renderable_regional_panorama(r); });
    rejects([&] { (void)renderable_panorama(*r.composition); });
}
double decode(std::uint8_t value) {
    const double v = value / 255.;
    return v <= .04045 ? v / 12.92 : std::pow((v + .055) / 1.055, 2.4);
}
int encode(double value) {
    value = std::clamp(value, 0., 1.);
    return int(
        std::lround(255 * (value <= .0031308 ? 12.92 * value : 1.055 * std::pow(value, 1 / 2.4) - .055)));
}
void one_pass() {
    const auto a = texture(128, 96, -32.5, 7.25);
    const auto b = texture(128, 96, 0, 0, .6, .04);
    const auto r = compose_regional_pair(a, b, motion(a, b, shift(-32.5, 7.25), shift(-32.5, 7.25)));
    std::cout << "one pass status " << r.status;
    for (auto reason : r.reasons)
        std::cout << ' ' << reason;
    std::cout << '\n';
    require(r.accepted && r.composition, "Known affine-exposure one-pass control refused");
    const auto &out = *r.composition;
    std::size_t distinct = 0, once_correct = 0;
    for (std::size_t y = 0; y < out.panorama.height; ++y)
        for (std::size_t x = 0; x < out.panorama.width; ++x) {
            const auto i = y * out.panorama.width + x;
            if (!(r.canvas.coverage_bits[i] & 3) || (r.canvas.coverage_bits[i] & 4))
                continue;
            const double sx = double(out.origin_x) + x + 32.5;
            const double sy = double(out.origin_y) + y - 7.25;
            if (sx < 0 || sy < 0 || sx > 127 || sy > 95)
                continue;
            const auto x0 = std::size_t(sx);
            const auto y0 = std::size_t(sy);
            const double u = sx - x0, v = sy - y0;
            for (std::size_t c = 0; c < 3; ++c) {
                double linear = 0;
                for (std::size_t yy = 0; yy < 2; ++yy)
                    for (std::size_t xx = 0; xx < 2; ++xx)
                        linear += (xx ? u : 1 - u) * (yy ? v : 1 - v) *
                                  float(decode(a.pixels[3 * (std::min(y0 + yy, std::size_t(95)) * 128 +
                                                             std::min(x0 + xx, std::size_t(127))) +
                                                        c]));
                linear = float(linear);
                const int expected = encode(out.gain[c] * linear + out.bias[c]);
                const int quantized =
                    encode(out.gain[c] * decode(std::uint8_t(encode(linear))) + out.bias[c]);
                const int actual = out.panorama.pixels[3 * i + c];
                require(std::abs(actual - expected) <= 1,
                        "Original RGB one-pass value differs from independent interpolation/radiometry");
                if (expected != quantized) {
                    ++distinct;
                    once_correct += actual == expected;
                }
            }
        }
    std::cout << "one-pass distinguishable channels=" << distinct << " exact=" << once_correct << '\n';
    require(distinct >= 32 && once_correct >= .98 * distinct,
            "Composition went through a quantized RGB8 warp instead of original linear RGB");
}
void invalid() {
    const auto a = texture();
    CompositionMapping mapping;
    mapping.width = 128;
    mapping.height = 96;
    mapping.world_to_source = [](Point2d q) -> std::optional<Point2d> { return q; };
    auto bad = mapping;
    bad.world_to_source = [](Point2d) -> std::optional<Point2d> { return Point2d{NAN, 0}; };
    rejects([&] { (void)compose_mapped_pair(a, a, bad); });
    bad = mapping;
    bad.width = 127;
    rejects([&] { (void)compose_mapped_pair(a, a, bad); });
    std::vector<std::uint8_t> mask(128 * 96, 2);
    bad = mapping;
    bad.source_allowed = mask;
    rejects([&] { (void)compose_mapped_pair(a, a, bad); });
    RegionalCompositionConfig c;
    c.visibility_guard_radius = 17;
    rejects([&] { (void)compose_regional_pair(a, a, motion(a, a), c); });
    c = {};
    c.colour.coarse_step = 0;
    rejects([&] { (void)compose_regional_pair(a, a, motion(a, a), c); });
}
void ablation() {
    const auto a = texture(128, 96, -32, 0);
    const auto b = texture(128, 96, 0, 0, .02, 0);
    RegionalCompositionConfig config;
    config.colour.adaptive_photometry = false;
    config.colour.region_aware = false;
    config.colour.quality_aware = false;
    const auto r = compose_regional_pair(a, b, motion(a, b, shift(-32), shift(-32)), config);
    require(!r.accepted && std::find(r.reasons.begin(), r.reasons.end(), "photometric_validation_disabled") !=
                               r.reasons.end(),
            "Disabling the adaptive photometry check made a boundary-clamped mapping publishable");
    require(r.composition && !r.composition->radiometry.allow_render,
            "A nested diagnostic result bypassed the regional photometry gate");
}
void inconsistent() {
    const auto a = texture();
    const auto b = texture();
    const auto r = compose_regional_pair(a, b, motion(a, b, identity_homography, shift(0, -8)));
    require(!r.accepted && r.composition && !r.composition->radiometry.allow_render,
            "An image-inconsistent second motion bypassed the mandatory photometric relationship check");
}
void review_contract() {
    const auto a = texture(256, 192);
    auto b = a;
    // Inconsistent colour observations inside a common footprint: no forced unsafe join.
    for (std::size_t y = 0; y < b.height; ++y)
        for (std::size_t x = 0; x < b.width; ++x)
            for (std::size_t c = 0; c < 3; ++c)
                b.pixels[3 * (y * b.width + x) + c] = a.pixels[3 * (((y + 43) % a.height) * a.width + x) + c];
    const auto m = motion(a, b);
    const auto strict = compose_regional_pair(a, b, m);
    require(!strict.accepted && !strict.reviewable, "Strict mode silently became risk review");
    rejects([&] { (void)reviewable_regional_panorama(strict); });
    RegionalCompositionConfig config;
    config.permit_uncalibrated_review = true;
    auto review = compose_regional_pair(a, b, m, config);
    require(review.reviewable && !review.accepted && review.composition &&
                !review.composition->radiometry.allow_render &&
                review.composition->seam_constraints_satisfied,
            "Explicit risk review falsified strict colour acceptance or lost the safe output");
    require(review.composition->panorama.pixels == strict.composition->panorama.pixels &&
                review.composition->linear_rgb == strict.composition->linear_rgb,
            "Review policy changed source pixels instead of changing only the output contract");
    (void)reviewable_regional_panorama(review);
    rejects([&] { (void)renderable_regional_panorama(review); });
    for (auto bits : review.review_risk)
        require((bits & 10) == 10, "Unsupported colour or local geometry risk was hidden");
    auto corrupt = review;
    corrupt.review_risk.clear();
    rejects([&] { (void)reviewable_regional_panorama(corrupt); });
    corrupt = review;
    corrupt.review_risk[0] = 0;
    rejects([&] { (void)reviewable_regional_panorama(corrupt); });
    corrupt = review;
    corrupt.composition->gain[0] = 2;
    rejects([&] { (void)reviewable_regional_panorama(corrupt); });
    corrupt = review;
    corrupt.composition->seam_constraints_satisfied = false;
    rejects([&] { (void)reviewable_regional_panorama(corrupt); });
    corrupt = review;
    --corrupt.composition->covered_pixels;
    rejects([&] { (void)reviewable_regional_panorama(corrupt); });
    config.colour.adaptive_photometry = false;
    const auto disabled = compose_regional_pair(a, b, m, config);
    require(!disabled.accepted && !disabled.reviewable,
            "Disabling evidence collection bypassed review safety");
}
void sampling() {
    const auto input = texture();
    const auto r = compose_regional_pair(input, input, motion(input, input));
    require(r.accepted && r.composition, "Identical-image photometry sampling control refused");
    const auto &photo = r.composition->radiometry;
    require(photo.observation_radius == 3 && photo.observations.size() == 588 &&
                photo.raw_observations.size() == 588 && photo.all_raw_observations.size() == 768 &&
                photo.sampling_attempts.size() == 768,
            "Patch means pruned raw centres or failed to retain explicit unavailable attempts");
    for (std::size_t i = 0; i < photo.observations.size(); ++i) {
        const auto &s = photo.observations[i];
        const auto &raw = photo.raw_observations[i];
        const auto x = s.pixel % 128;
        const auto y = s.pixel / 128;
        require(s.pixel == raw.pixel && s.validation == raw.validation && (x - 3) / 32 == x / 32 &&
                    (x + 3) / 32 == x / 32 && (y - 3) / 32 == y / 32 && (y + 3) / 32 == y / 32,
                "Photometry means crossed a target holdout-cell boundary or changed the paired raw cohort");
        for (std::size_t c = 0; c < 3; ++c) {
            double sum = 0;
            for (std::size_t yy = y - 3; yy <= y + 3; ++yy)
                for (std::size_t xx = x - 3; xx <= x + 3; ++xx)
                    sum += float(decode(input.pixels[3 * (yy * 128 + xx) + c]));
            require(std::abs(s.source[c] - float(sum / 49)) < 1e-7 && s.source[c] == s.target[c],
                    "Photometry representative differs from independent linear-light patch mean");
        }
    }
}
void directed_cut() {
    std::uint64_t state = 3812947;
    const auto random = [&]() {
        state = state * 6364136223846793005ULL + 1;
        return std::uint32_t(state >> 32);
    };
    for (int trial = 0; trial < 60; ++trial) {
        std::vector<double> a(9), b(9);
        std::vector<std::uint32_t> groups(9);
        std::vector<std::uint8_t> allowed(9);
        for (std::size_t i = 0; i < 9; ++i) {
            a[i] = (random() % 31) / 10.;
            b[i] = (random() % 31) / 10.;
            allowed[i] = std::uint8_t(1 + random() % 3);
        }
        if (trial % 3 == 0)
            groups[0] = groups[3] = 1;
        std::vector<DirectedSeamEdge> edges;
        for (std::size_t y = 0; y < 3; ++y)
            for (std::size_t x = 0; x < 3; ++x) {
                const auto i = y * 3 + x;
                for (const auto j : {x + 1 < 3 ? i + 1 : 9, y + 1 < 3 ? i + 3 : 9})
                    if (j < 9)
                        edges.push_back({i, j, (random() % 31) / 10., (random() % 31) / 10.,
                                         random() % 5 != 0, random() % 5 != 0});
            }
        double best = std::numeric_limits<double>::infinity();
        for (std::size_t mask = 0; mask < 512; ++mask) {
            bool feasible = true;
            double energy = 0;
            for (std::size_t i = 0; i < 9; ++i) {
                const auto label = std::uint8_t((mask >> i) & 1 ? 1 : 2);
                feasible &= (allowed[i] & label) != 0;
                energy += label == 1 ? a[i] : b[i];
                for (std::size_t j = 0; j < i; ++j)
                    if (groups[i] && groups[i] == groups[j])
                        feasible &= ((mask >> i) & 1) == ((mask >> j) & 1);
            }
            for (const auto &e : edges) {
                const bool left = (mask >> e.a) & 1, right = (mask >> e.b) & 1;
                if (left && !right) {
                    energy += e.cost_ab;
                    feasible &= e.allow_ab;
                } else if (!left && right) {
                    energy += e.cost_ba;
                    feasible &= e.allow_ba;
                }
            }
            if (feasible)
                best = std::min(best, energy);
        }
        const auto cut = grouped_directed_binary_cut(a, b, edges, groups, allowed);
        require(cut.constraints_satisfied == std::isfinite(best),
                "Directed seam feasibility differs from exhaustive enumeration");
        if (cut.constraints_satisfied)
            require(std::abs(cut.energy - best) < 1e-8 && std::abs(cut.flow - best) < 1e-8,
                    "Directed min-cut differs from exhaustive optimal energy");
    }
}
void edge_join() {
    auto a = texture(256, 128, -24, 0);
    auto b = texture(256, 128);
    for (std::size_t y = 0; y < 128; ++y)
        for (std::size_t x = 0; x < 256; ++x)
            for (std::size_t c = 0; c < 3; ++c) {
                const double source =
                    .15 + .6 * (y >= 63) + .04 * std::sin(.09 * (double(x) - 24) + .13 * y + .2 * c);
                const double target = .15 + .6 * (y >= 64) + .04 * std::sin(.09 * x + .13 * y + .2 * c);
                a.pixels[3 * (y * 256 + x) + c] = std::uint8_t(std::lround(255 * linear_to_srgb(source)));
                b.pixels[3 * (y * 256 + x) + c] = std::uint8_t(std::lround(255 * linear_to_srgb(target)));
            }
    const auto r = compose_regional_pair(a, b, motion(a, b, shift(-24), shift(-24)));
    std::cout << "edge join " << r.status;
    for (auto reason : r.reasons)
        std::cout << ' ' << reason;
    std::cout << '\n';
    require(r.accepted && r.composition && r.composition->conflict_pixels > 0 &&
                r.composition->unexplained_protected_seam_edges == 0 && r.composition->source_only > 0 &&
                r.composition->target_only > 0,
            "A locally supported one-pixel contour join was rejected as an arbitrary RGB conflict");
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Expected regional composition test");
        const std::string_view n = argv[1];
        if (n == "mapped")
            mapped();
        else if (n == "two_motion")
            two_motion();
        else if (n == "collision")
            collision();
        else if (n == "missing")
            missing();
        else if (n == "critical")
            critical();
        else if (n == "one_pass")
            one_pass();
        else if (n == "invalid")
            invalid();
        else if (n == "ablation")
            ablation();
        else if (n == "inconsistent")
            inconsistent();
        else if (n == "review_contract")
            review_contract();
        else if (n == "sampling")
            sampling();
        else if (n == "directed_cut")
            directed_cut();
        else if (n == "edge_join")
            edge_join();
        else
            throw std::invalid_argument("Unknown regional composition test");
        std::cout << "regional_composition." << n << " passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
