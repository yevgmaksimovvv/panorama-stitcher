#include "panorama/adaptive_alignment.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
using namespace panorama;
void require(bool v, const char *m) {
    if (!v)
        throw std::runtime_error(m);
}
template <class F> void rejects(F f) {
    bool caught = false;
    try {
        f();
    } catch (const std::exception &) {
        caught = true;
    }
    require(caught, "Invalid adaptive input accepted");
}
std::vector<PointPair> grid(double shift = 0) {
    std::vector<PointPair> out;
    for (int y = 0; y < 6; ++y)
        for (int x = 0; x < 8; ++x) {
            Point2d p{40. + 70 * x, 40. + 65 * y};
            out.push_back({p, {p.x + shift, p.y}});
        }
    return out;
}
AdaptiveAlignmentAttempt attempt(std::span<const PointPair> points) {
    AdaptiveAlignmentAttempt out;
    out.config = AdaptiveAlignmentConfig{}.base;
    AlignmentStage stage;
    stage.name = "controlled";
    for (std::size_t i = 0; i < points.size(); ++i)
        stage.matches.push_back({i, i, points[i], 0, 1});
    stage.geometry = estimate_pair_geometry(points, 640, 480, 640, 480);
    out.alignment.accepted = stage.geometry.accepted;
    out.alignment.rejection_reasons = stage.geometry.rejection_reasons;
    out.alignment.stages.push_back(std::move(stage));
    require(out.alignment.accepted, "Controlled policy attempt not geometrically valid");
    return out;
}
void ambiguous() {
    AdaptivePairAlignment r;
    r.attempts = {attempt(grid()), attempt(grid(30))};
    decide_adaptive_alignment(r, 640, 480, 640, 480);
    require(!r.accepted && r.status == "rejected_ambiguous" && r.audit_points.size() == 96,
            "Competing equally supported models silently selected");
    const auto view = selected_alignment_view(r);
    require(!view.accepted && !view.rejection_reasons.empty(), "Refused adaptive result escaped through selected view");
    rejects([&] { (void)accepted_adaptive_alignment(r); });
}
void duplicate() {
    AdaptivePairAlignment r;
    r.attempts = {attempt(grid()), attempt(grid())};
    decide_adaptive_alignment(r, 640, 480, 640, 480);
    require(r.accepted && r.selected_attempt == 0 && r.audit_points.size() == 48,
            "Duplicate attempts manufactured new evidence");
    for (const auto &p : r.audit_points)
        require(p.seen_attempts == 3, "Common claim lost its provenance");
    require(r.attempts[0].audit.inliers == 48 && r.attempts[1].audit.inliers == 48,
            "Identical models compared on different claims");
}
void retained() {
    auto p = grid();
    for (std::size_t i = 0; i < 6; ++i)
        p[i].right = {p[i].right.x + 40, p[i].right.y + 100};
    AdaptivePairAlignment r;
    r.attempts = {attempt(p)};
    for (std::size_t i = 0; i < 6; ++i)
        r.attempts[0].alignment.stages[0].matches[i].sampling_priority = 0;
    decide_adaptive_alignment(r, 640, 480, 640, 480);
    require(r.audit_points.size() == 48 && r.attempts[0].audit.inliers == 42 && r.attempts[0].audit.errors.size() == 48,
            "Common audit hid low-priority rejected claims");
}
void image_policy() {
    AdaptivePairAlignment r;
    r.attempts = {attempt(grid()), attempt(grid(1))};
    for (std::size_t i = 0; i < 12; ++i)
        r.validation_locations.push_back({{50. + i * 20, 100}, false});
    r.attempts[0].patches.errors.assign(12, .6);
    r.attempts[1].patches.errors.assign(12, .2);
    decide_adaptive_alignment(r, 640, 480, 640, 480);
    require(r.accepted && r.selected_attempt == 1 && r.attempts[1].decision == "improved_fixed_patch_validation",
            "Policy ignored a consistent fixed-grid image improvement");
    r.attempts[0].patches.errors.assign(12, .2);
    r.attempts[1].patches.errors.assign(12, .8);
    decide_adaptive_alignment(r, 640, 480, 640, 480);
    require(r.accepted && r.selected_attempt == 0 && r.attempts[1].decision == "worse_fixed_patch_validation",
            "Policy bought worse image agreement with another score");
}
void cumulative() {
    auto a = grid(), b = grid(2.6), d = grid(5.2);
    for (int i = 0; i < 8; ++i) {
        const Point2d p{80. + 60 * i, 245. + (i % 2) * 10};
        if (i < 4)
            b.push_back({p, {p.x + 2.6, p.y}});
        d.push_back({p, {p.x + 5.2, p.y}});
    }
    AdaptivePairAlignment r;
    r.attempts = {attempt(a), attempt(b), attempt(d)};
    for (std::size_t i = 0; i < 12; ++i)
        r.validation_locations.push_back({{50. + i * 20, 100}, false});
    r.attempts[0].patches.errors.assign(12, .2);
    r.attempts[1].patches.errors.assign(12, .209);
    r.attempts[2].patches.errors.assign(12, .218);
    decide_adaptive_alignment(r, 640, 480, 640, 480);
    require(r.attempts[2].decision == "worse_fixed_patch_validation" && r.selected_attempt != 2,
            "Two individually small regressions bypassed the first-supported-model guard");
}
void quality() {
    RgbImage gray{96, 96, std::vector<std::uint8_t>(96 * 96 * 3, 128)}, white = gray;
    std::fill(white.pixels.begin(), white.pixels.end(), 255);
    const std::array points{PhysicalFeature{48, 48, 1, 1}, PhysicalFeature{1, 1, 1, 1}};
    const auto g = sample_anchor_quality(analyze_anchor_frame(gray), points),
               w = sample_anchor_quality(analyze_anchor_frame(white), points);
    require(g[0].measured && g[0].sampling_priority == .1 && !g[1].measured && g[1].sampling_priority == .5,
            "Unknown quality confused with flat supported data");
    require(w[0].clipped_fraction == 1 && w[0].sampling_priority == .1, "Saturated anchors given high prior");
    rejects([&] { (void)sample_anchor_quality(analyze_anchor_frame(gray), std::array{PhysicalFeature{-1, 5, 1, 1}}); });
}
void refusal() {
    const RgbImage blank{96, 96, std::vector<std::uint8_t>(96 * 96 * 3, 100)};
    const auto r = align_pair_adaptive(blank, blank);
    require(!r.accepted && r.attempts.size() == 1 && r.stop_reason == "insufficient_descriptor_contrast",
            "Constant images consumed retries or invented geometry");
    rejects([&] { (void)accepted_adaptive_alignment(r); });
    RgbImage tiny{20, 20, std::vector<std::uint8_t>(20 * 20 * 3)};
    for (std::size_t i = 0; i < tiny.pixels.size(); ++i)
        tiny.pixels[i] = static_cast<std::uint8_t>((i * 73) % 256);
    const auto small = align_pair_adaptive(tiny, tiny);
    require(!small.accepted && small.attempts.size() == 1 && small.stop_reason == "insufficient_descriptor_support",
            "Impossible descriptor support consumed retries");
}
void budget() {
    const RgbImage blank{96, 96, std::vector<std::uint8_t>(96 * 96 * 3, 100)};
    AdaptiveAlignmentConfig c;
    c.maximum_attempts = 4;
    rejects([&] { (void)align_pair_adaptive(blank, blank, c); });
    c.maximum_attempts = 3;
    c.base.guided.ratio = 1;
    rejects([&] { (void)align_pair_adaptive(blank, blank, c); });
    AdaptivePairAlignment r;
    r.attempts = {attempt(grid()), attempt(grid())};
    r.attempts[1].config.geometry.inlier_threshold = 3;
    rejects([&] { decide_adaptive_alignment(r, 640, 480, 640, 480); });
    r.attempts[1].config = r.attempts[0].config;
    r.attempts[1].config.robust_geometric_refinement = !r.attempts[0].config.robust_geometric_refinement;
    rejects([&] { decide_adaptive_alignment(r, 640, 480, 640, 480); });
    r.attempts[1].config = r.attempts[0].config;
    r.attempts[0].patches.errors = {NAN};
    r.validation_locations = {{{100, 100}, false}};
    r.attempts[1].patches.errors = {.2};
    rejects([&] { decide_adaptive_alignment(r, 640, 480, 640, 480); });
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc != 2)
            throw std::invalid_argument("Expected adaptive alignment test");
        const std::string_view n = argv[1];
        if (n == "ambiguous")
            ambiguous();
        else if (n == "duplicate")
            duplicate();
        else if (n == "retained")
            retained();
        else if (n == "image_policy")
            image_policy();
        else if (n == "cumulative")
            cumulative();
        else if (n == "quality")
            quality();
        else if (n == "refusal")
            refusal();
        else if (n == "budget")
            budget();
        else
            throw std::invalid_argument("Unknown adaptive alignment test");
        std::cout << "adaptive_alignment." << n << " passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
