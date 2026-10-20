#include "panorama/reliability_visualization.hpp"
#include "reference_geometry.hpp"
#include "reference_reliability.hpp"
#include "reliability_fixture.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace {
using namespace panorama;
using namespace verification;
void require(bool v, const char *m) {
    if (!v)
        throw std::runtime_error(m);
}
template <class F> void rejects(F f) {
    bool rejected = false;
    try {
        f();
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "Invalid reliability input accepted");
}
void close(double a, double b) { require(std::abs(a - b) <= 2e-7, "Independent reliability numeric mismatch"); }
void oracle(const PairReliability &r, std::size_t aw = 256, std::size_t ah = 256) {
    std::vector<reference::ReliabilitySample> p;
    for (const auto &v : r.points)
        p.push_back({v.points.left.x, v.points.left.y, v.points.right.x, v.points.right.y, v.error, v.inlier});
    reference::ReliabilitySettings s{aw, ah, r.width, r.height};
    s.cell_size = r.cell_size;
    s.gates = r.mandatory_gates_passed;
    s.radius = r.support_radius;
    const auto ref = reference::reliability_oracle(r.model, r.bootstrap_models, p, s);
    require(ref.mask == r.overlap_mask, "Independent overlap differs");
    for (std::size_t i = 0; i < r.cells.size(); ++i) {
        const auto &a = r.cells[i];
        const auto &b = ref.cells[i];
        require(a.overlap_pixels == b.pixels && a.inliers == b.inliers && a.outliers == b.outliers &&
                    a.inside_support == b.inside && a.coherent_conflict == b.conflict && unsigned(a.level) == b.level,
                "Independent cell decision differs");
        close(a.query.x, b.x);
        close(a.query.y, b.y);
        close(a.residual_p95, b.residual);
        close(a.drift_p95, b.drift);
        close(a.spread, b.spread);
        close(a.index, b.index);
    }
}
void gates() {
    auto a = grid_alignment();
    require(a.accepted, "Distributed fixture rejected");
    auto r = assess_pair_reliability(a, 256, 256, 256, 256);
    require(r.mandatory_gates_passed && r.geometric_index && *r.geometric_index >= 0 && *r.geometric_index <= 1 &&
                r.level != ReliabilityLevel::Low,
            "Supported grid not reliable");
    oracle(r);
    for (const auto reason : {"competing_geometry", "unstable_support", "unstable_extrapolation"}) {
        auto bad = a;
        bad.accepted = false;
        bad.rejection_reasons = {reason};
        const auto q = assess_pair_reliability(bad, 256, 256, 256, 256);
        require(!q.mandatory_gates_passed && !q.geometric_index && q.level == ReliabilityLevel::Low &&
                    q.level_pixels[3] == 0,
                "Weighted score rescued failed gate");
        oracle(q);
    }
    auto bad = a;
    bad.stages[0].geometry.rejection_reasons = {"localized_support"};
    const auto q = assess_pair_reliability(bad, 256, 256, 256, 256);
    require(!q.mandatory_gates_passed && q.level == ReliabilityLevel::Unknown, "Inner rejection reason ignored");
    AlignmentConfig all;
    all.geometry.minimum_inlier_ratio = 1;
    const auto exact = assess_pair_reliability(a, 256, 256, 256, 256, all);
    require(exact.geometric_index && std::isfinite(*exact.geometric_index), "100% inlier threshold divided by zero");
    auto unstable = a;
    unstable.stages[0].geometry.support_drift_p95 = 5;
    const auto rejected = assess_pair_reliability(unstable, 256, 256, 256, 256);
    require(!rejected.mandatory_gates_passed && !rejected.geometric_index && rejected.level_pixels[3] == 0,
            "Cached accepted flag bypassed explicit stability gate");
}
void spatial() {
    auto a = grid_alignment(256, 256, 0, true);
    require(!a.accepted, "Localized fixture unexpectedly accepted");
    auto r = assess_pair_reliability(a, 256, 256, 256, 256);
    require(r.level == ReliabilityLevel::Unknown && r.level_pixels[3] == 0, "Localized support certified image");
    oracle(r);
    r = assess_pair_reliability(grid_alignment(), 256, 256, 256, 256);
    require(r.level_pixels[0] > 0 && r.level_pixels[3] > 10000,
            "Outside hull must stay unknown, interior must be supported");
    std::size_t n = 0;
    for (auto v : r.level_pixels)
        n += v;
    require(n == r.overlap_pixels, "State histogram incomplete");
    ReliabilityConfig c;
    c.cell_size = 16;
    const auto partial = assess_pair_reliability(grid_alignment(251, 243), 251, 243, 251, 243, {}, c);
    require(partial.columns == 16 && partial.rows == 16, "Partial edge cells lost");
    oracle(partial, 251, 243);
}
void empty() {
    PairAlignment a;
    a.stages.emplace_back();
    auto r = assess_pair_reliability(a, 256, 256, 256, 256);
    require(r.level == ReliabilityLevel::Unknown && !r.geometric_index && !r.overlap_pixels,
            "No model manufactured evidence");
    oracle(r);
    // Deliberately inconsistent upstream metadata: the independent subset gate
    // must still refuse a rank-deficient support pool rather than manufacture stability.
    auto degenerate = grid_alignment();
    for (std::size_t i = 0; i < degenerate.stages[0].matches.size(); ++i)
        degenerate.stages[0].matches[i].points = {{16. + i, 64}, {16. + i, 64}};
    const auto missing = assess_pair_reliability(degenerate, 256, 256, 256, 256);
    require(!missing.mandatory_gates_passed && missing.bootstrap_models.empty() &&
                missing.level == ReliabilityLevel::Unknown && !missing.geometric_index,
            "Rank-deficient subsets became confidence");
}
void degradation() {
    const auto good = assess_pair_reliability(grid_alignment(), 256, 256, 256, 256);
    const auto noisy = assess_pair_reliability(grid_alignment(256, 256, 1.6), 256, 256, 256, 256);
    require(noisy.mandatory_gates_passed && *noisy.geometric_index < *good.geometric_index &&
                noisy.level_pixels[3] < good.level_pixels[3],
            "Noise did not reduce evidence");
    oracle(noisy);
}
void conflict() {
    const auto r = assess_pair_reliability(grid_alignment(256, 256, 0, false, true), 256, 256, 256, 256);
    require(r.mandatory_gates_passed && r.geometric_index && *r.geometric_index > .8 && r.critical_local_conflict &&
                r.level == ReliabilityLevel::Low && r.level_pixels[1] > 0,
            "Local conflict averaged away by good index");
    oracle(r);
}
void bootstrap() {
    const auto a = grid_alignment(256, 256, .25);
    const auto r = assess_pair_reliability(a, 256, 256, 256, 256);
    const auto &g = a.stages[0].geometry;
    std::vector<reference::PlanarPair> support;
    for (std::size_t i = 0; i < g.inliers.size(); ++i)
        if (g.inliers[i]) {
            const auto &p = a.stages[0].matches[i].points;
            support.push_back({p.left.x, p.left.y, p.right.x, p.right.y});
        }
    std::mt19937_64 rng(ReliabilityConfig{}.seed);
    std::vector<std::size_t> ids(support.size());
    std::iota(ids.begin(), ids.end(), 0);
    require(r.bootstrap_models.size() == 16, "Missing valid subset models");
    for (const auto &actual : r.bootstrap_models) {
        std::shuffle(ids.begin(), ids.end(), rng);
        std::vector<reference::PlanarPair> subset;
        for (std::size_t j = 0; j < support.size() * 4 / 5; ++j)
            subset.push_back(support[ids[j]]);
        const auto expected = reference::qr_homography(subset);
        require(expected.has_value(), "QR subset fit rejected");
        // DLT and inhomogeneous QR minimize different noisy objectives; compare prediction,
        // not coefficients. The fixture has small noise and broad support.
        for (const Point2d p : {Point2d{32, 32}, Point2d{128, 128}, Point2d{224, 224}}) {
            const auto x = *project(actual, p), y = *project(*expected, p);
            require(std::hypot(x.x - y.x, x.y - y.y) < .02, "Subset DLT disagrees with independent QR prediction");
        }
    }
    oracle(r);
}
void repeatability() {
    const auto a = grid_alignment(256, 256, .5);
    const auto x = assess_pair_reliability(a, 256, 256, 256, 256), y = assess_pair_reliability(a, 256, 256, 256, 256);
    require(x.bootstrap_models == y.bootstrap_models && x.level_pixels == y.level_pixels &&
                x.geometric_index == y.geometric_index,
            "Reliability not deterministic");
    ReliabilityConfig c;
    c.seed++;
    const auto z = assess_pair_reliability(a, 256, 256, 256, 256, {}, c);
    require(x.bootstrap_models != z.bootstrap_models, "Seed has no effect on subsets");
}
void render() {
    const RgbImage image{256, 256, std::vector<std::uint8_t>(256 * 256 * 3, 100)};
    auto r = assess_pair_reliability(grid_alignment(), 256, 256, 256, 256);
    const auto before = r.level_pixels;
    const auto rgb = reliability_overlay(image, r);
    const std::array<std::array<int, 3>, 4> colours{{{145, 150, 160}, {245, 65, 70}, {255, 190, 35}, {35, 215, 110}}};
    for (std::size_t y = 0; y < 256; ++y)
        for (std::size_t x = 0; x < 256; ++x)
            for (std::size_t k = 0; k < 3; ++k) {
                const auto i = y * 256 + x;
                auto v = r.overlap_mask[i]
                             ? int(.55 * 100 + .45 * colours[unsigned(r.cells[y / 32 * r.columns + x / 32].level)][k])
                             : 25;
                if (r.overlap_mask[i] && (x % 32 == 0 || y % 32 == 0))
                    v = int(v * .65);
                require(rgb.pixels[3 * i + k] == v, "Overlay colour misrepresents state");
            }
    require(r.level_pixels == before, "Renderer mutated assessment");
    r.cells.pop_back();
    rejects([&] { (void)reliability_overlay(image, r); });
}
void invalid() {
    const auto a = grid_alignment();
    for (const auto n : {0U, 7U, 129U}) {
        ReliabilityConfig c;
        c.cell_size = n;
        rejects([&] { (void)assess_pair_reliability(a, 256, 256, 256, 256, {}, c); });
    }
    rejects([&] { (void)assess_pair_reliability(a, 0, 256, 256, 256); });
    for (int mode = 0; mode < 6; ++mode) {
        auto bad = a;
        if (mode == 0)
            bad.final_stage = 2;
        if (mode == 1)
            bad.stages[0].geometry.inliers.pop_back();
        if (mode == 2)
            bad.stages[0].geometry.inlier_count++;
        if (mode == 3)
            bad.stages[0].matches[0].points.right.x = NAN;
        if (mode == 4)
            bad.stages[0].geometry.inlier_ratio = .1;
        if (mode == 5)
            bad.stages[0].geometry.p95_error = INFINITY;
        rejects([&] { (void)assess_pair_reliability(bad, 256, 256, 256, 256); });
    }
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc != 2)
            throw std::invalid_argument("Expected reliability test name");
        const std::string_view n = argv[1];
        if (n == "gates")
            gates();
        else if (n == "spatial")
            spatial();
        else if (n == "empty")
            empty();
        else if (n == "degradation")
            degradation();
        else if (n == "conflict")
            conflict();
        else if (n == "bootstrap")
            bootstrap();
        else if (n == "repeatability")
            repeatability();
        else if (n == "render")
            render();
        else if (n == "invalid")
            invalid();
        else
            throw std::invalid_argument("Unknown reliability test");
        std::cout << "reliability." << n << " passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
