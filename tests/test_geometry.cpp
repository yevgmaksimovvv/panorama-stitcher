#include "oriented_support.hpp"
#include "panorama/geometry.hpp"
#include "panorama/guided_matching.hpp"
#include "panorama/robust_homography.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
using namespace panorama;
void require(bool v, const char *message) {
    if (!v)
        throw std::runtime_error(message);
}
Point2d truth(const Homography &h, Point2d p) {
    const auto z = h[6] * p.x + h[7] * p.y + h[8];
    return {(h[0] * p.x + h[1] * p.y + h[2]) / z, (h[3] * p.x + h[4] * p.y + h[5]) / z};
}
double distance(Point2d a, Point2d b) { return std::hypot(a.x - b.x, a.y - b.y); }
constexpr Homography known{1.01, .1, 35, -.05, .95, 21, .0003, -.0002, 1};
std::vector<PointPair> grid(const Homography &h = known) {
    std::vector<PointPair> out;
    for (int y = 0; y < 6; ++y)
        for (int x = 0; x < 8; ++x) {
            const Point2d p{40. + 75 * x, 40. + 65 * y};
            out.push_back({p, truth(h, p)});
        }
    return out;
}
void fit_test() {
    auto pairs = grid();
    const auto h = fit_homography(pairs);
    require(h.has_value(), "Exact homography not recovered");
    for (const auto &p : pairs)
        require(distance(*project(*h, p.left), p.right) < 1e-8, "DLT exact correspondence mismatch");
    const std::array minimal{pairs[0], pairs[7], pairs[40], pairs[47]};
    const auto four = fit_homography(minimal);
    require(four.has_value(), "Nondegenerate four-point homography rejected");
    for (const Point2d p : {Point2d{211, 170}, Point2d{600, 460}})
        require(distance(*project(*four, p), truth(known, p)) < 1e-8, "DLT held-out exact position mismatch");
    const Homography zero{1, .2, 4, .1, 1, 3, .005, .002, 0};
    pairs = grid(zero);
    const auto hz = fit_homography(pairs);
    require(hz.has_value(), "Homogeneous DLT incorrectly requires h33 nonzero");
    for (const auto &p : pairs)
        require(distance(*project(*hz, p.left), p.right) < 1e-7, "h33=0 model mismatch");
    const Homography translation{1, 0, 15, 0, 1, -10, 0, 0, 1};
    pairs = grid(translation);
    for (auto &p : pairs) {
        p.left.x += 1e7;
        p.left.y -= 1e7;
        p.right.x += 1e7;
        p.right.y -= 1e7;
    }
    const auto large = fit_homography(pairs);
    require(large.has_value(), "Normalized DLT failed large offsets");
    for (const auto &p : pairs)
        require(distance(*project(*large, p.left), p.right) < 1e-5,
                "Normalized large-offset model inaccurate");
    const auto exact = grid();
    std::vector<double> weights(exact.size(), 1);
    require(fit_weighted_homography(exact, weights) == fit_homography(exact),
            "Unit-weight DLT changed the original estimator");
    for (std::size_t i = 0; i < weights.size(); ++i)
        weights[i] = .02 + .98 * (i % 7) / 6;
    const auto weighted = fit_weighted_homography(exact, weights);
    require(bool(weighted), "Weighted exact DLT failed");
    for (const Point2d p : {Point2d{211, 170}, Point2d{600, 460}})
        require(distance(*project(*weighted, p), truth(known, p)) < 1e-7,
                "Weighted DLT lost exact held-out geometry");
    const auto rejects = [](auto action) {
        bool caught = false;
        try {
            action();
        } catch (const std::invalid_argument &) {
            caught = true;
        }
        require(caught, "Invalid weighted or robust homography input was accepted");
    };
    auto bad_weights = weights;
    bad_weights.pop_back();
    rejects([&] { (void)fit_weighted_homography(exact, bad_weights); });
    for (const auto invalid :
         {-1., 1.1, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        bad_weights = weights;
        bad_weights[0] = invalid;
        rejects([&] { (void)fit_weighted_homography(exact, bad_weights); });
    }
    require(!fit_weighted_homography(exact, std::vector<double>(exact.size(), 0)),
            "All-zero fitting weights produced a model");
    rejects([&] { (void)refine_homography_robust(std::span(exact).first(7), known); });
    rejects([&] { (void)refine_homography_robust(exact, Homography{}); });
    auto invalid_points = exact;
    invalid_points[0].left.x = NAN;
    rejects([&] { (void)refine_homography_robust(invalid_points, known); });
    auto contaminated = grid(identity_homography);
    for (std::size_t i = 0; i < contaminated.size(); ++i) {
        contaminated[i].right.x += .02 * std::sin(1.7 * i) + (i % 5 == 0 ? 2.2 : 0);
        contaminated[i].right.y += .02 * std::cos(2.1 * i);
    }
    const auto initial = *fit_homography(contaminated);
    const auto robust = refine_homography_robust(contaminated, initial);
    require(robust.improved && robust.cost_after < robust.cost_before &&
                robust.errors_before.size() == contaminated.size() &&
                robust.errors_after.size() == contaminated.size() &&
                robust.weights.size() == contaminated.size(),
            "Robust refinement did not retain and evaluate all frozen fitting points");
    double previous = robust.cost_before;
    for (auto cost : robust.accepted_costs) {
        require(cost < previous, "Robust geometric objective is not monotone");
        previous = cost;
    }
    for (auto w : robust.weights)
        require(std::isfinite(w) && w > 0 && w <= 1, "Robust fitting silently discarded an observation");
    for (const Point2d p : {Point2d{50, 50}, Point2d{320, 240}, Point2d{600, 450}})
        require(distance(*project(robust.proposed, p), p) < .1,
                "Robust estimator did not recover held-out primary geometry from a coherent contaminant");
}
void proposal_test() {
    const auto points = grid();
    auto proposed = known;
    proposed[2] += .5;
    const auto r = assess_pair_geometry_candidate(points, proposed, 800, 600, 800, 600);
    require(r.accepted && r.candidate && *r.candidate == proposed && r.sampling_mode == "provided" &&
                r.iterations == 0 && r.uniform_trials == 0 && r.ranked_trials == 0,
            "Proposal assessor refit the model or invented sampling trials");
    require(r.support_drift_p95 > .1 && r.valid_stability_trials == 16,
            "Proposal did not run original subset stability");
    GeometryConfig strict;
    strict.maximum_support_drift = .1;
    const auto unstable = assess_pair_geometry_candidate(points, proposed, 800, 600, 800, 600, strict);
    require(!unstable.accepted &&
                std::find(unstable.rejection_reasons.begin(), unstable.rejection_reasons.end(),
                          "unstable_support") != unstable.rejection_reasons.end(),
            "Provided-model wrapper bypassed unchanged stability gates");
    const auto singular = assess_pair_geometry_candidate(points, Homography{}, 800, 600, 800, 600);
    require(!singular.accepted && !singular.candidate, "Singular proposal became usable diagnostic geometry");
    const auto empty = assess_pair_geometry_candidate({}, known, 800, 600, 800, 600);
    require(!empty.accepted && empty.inlier_count == 0 && empty.inlier_ratio == 0,
            "Empty input accepted a supplied model");
    std::vector<PointPair> localized;
    for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 4; ++x) {
            const Point2d p{300. + 3 * x, 250. + 3 * y};
            localized.push_back({p, truth(known, p)});
        }
    const auto small = assess_pair_geometry_candidate(localized, known, 800, 600, 800, 600);
    require(!small.accepted && std::find(small.rejection_reasons.begin(), small.rejection_reasons.end(),
                                         "localized_support") != small.rejection_reasons.end(),
            "Provided-model wrapper bypassed spatial coverage");
}
void proposal_parity_test() {
    auto points = grid();
    for (std::size_t i = 0; i < points.size(); ++i) {
        points[i].right.x += .25 * std::sin(1.7 * i);
        points[i].right.y += .25 * std::cos(2.1 * i);
    }
    for (std::size_t i = 0; i < 30; ++i)
        points.push_back({{20. + (i * 137) % 700, 20. + (i * 59) % 500},
                          {20. + (i * 79 + 271) % 700, 20. + (i * 113 + 37) % 500}});
    const auto sampled = estimate_pair_geometry(points, 800, 600, 800, 600);
    require(bool(sampled.candidate), "No candidate for proposal parity");
    const auto assessed = assess_pair_geometry_candidate(points, *sampled.candidate, 800, 600, 800, 600);
    require(
        sampled.accepted == assessed.accepted && sampled.inliers == assessed.inliers &&
            sampled.errors == assessed.errors && sampled.rejection_reasons == assessed.rejection_reasons &&
            sampled.inlier_count == assessed.inlier_count && sampled.inlier_ratio == assessed.inlier_ratio &&
            sampled.hull_fraction_left == assessed.hull_fraction_left &&
            sampled.hull_fraction_right == assessed.hull_fraction_right &&
            sampled.support_drift_p95 == assessed.support_drift_p95 &&
            sampled.corner_drift_p95 == assessed.corner_drift_p95 &&
            sampled.valid_stability_trials == assessed.valid_stability_trials &&
            sampled.secondary_inliers == assessed.secondary_inliers,
        "RANSAC and proposal verification gates diverged");
}
void inverse_test() {
    const auto inverse = invert_homography(known);
    require(inverse.has_value(), "Invertible model rejected");
    for (const auto &p : grid())
        require(distance(*project(*inverse, p.right), p.left) < 1e-9, "Inverse projection mismatch");
    require(!invert_homography(Homography{1, 2, 3, 2, 4, 6, 0, 0, 1}), "Singular matrix inverted");
    const Homography horizon{1, 0, 0, 0, 1, 0, 1, 0, -40};
    require(!project(horizon, {40, 25}), "Horizon projection must be undefined");
    auto scaled = known;
    for (auto &v : scaled)
        v *= 1e-12;
    const auto back = invert_homography(scaled);
    require(back.has_value() && distance(*project(*back, truth(known, {50, 60})), {50, 60}) < 1e-9,
            "Inverse depends on matrix scale");
}
void degenerate_test() {
    std::vector<PointPair> line;
    for (int i = 0; i < 20; ++i)
        line.push_back({{20. + 10 * i, 40. + 20 * i}, {30. + 12 * i, 60. + 24 * i}});
    require(!fit_homography(line), "Collinear data yielded a homography");
    const std::array repeated{line[0], line[0], line[1], line[2]};
    require(!fit_homography(repeated), "Duplicate minimal sample accepted");
    auto result = estimate_pair_geometry(line, 800, 600, 800, 600);
    require(!result.accepted && !result.candidate, "Degenerate points yielded an accepted transform");
    auto p = grid();
    p.resize(4);
    result = estimate_pair_geometry(p, 800, 600, 800, 600);
    require(!result.accepted && result.rejection_reasons[0] == "insufficient_correspondences",
            "Four points claimed reliable geometry");
}
void ransac_test() {
    auto p = grid();
    const auto count = p.size();
    for (std::size_t i = 0; i < count; ++i) {
        p[i].right.x += .25 * std::sin(1.7 * i);
        p[i].right.y += .25 * std::cos(2.1 * i);
    }
    for (std::size_t i = 0; i < 30; ++i)
        p.push_back({{20. + (i * 137) % 700, 20. + (i * 59) % 500},
                     {20. + (i * 79 + 271) % 700, 20. + (i * 113 + 37) % 500}});
    const auto result = estimate_pair_geometry(p, 800, 600, 800, 600),
               again = estimate_pair_geometry(p, 800, 600, 800, 600);
    require(result.accepted && result.inlier_count == count,
            "RANSAC failed noisy data contaminated by outliers");
    require(result.candidate == again.candidate && result.inliers == again.inliers &&
                result.iterations == again.iterations,
            "Seeded RANSAC is not deterministic");
    for (std::size_t i = 0; i < p.size(); ++i)
        require(bool(result.inliers[i]) == (i < count), "RANSAC kept an outlier or lost an inlier");
    for (const Point2d q : {Point2d{211, 170}, Point2d{600, 460}})
        require(distance(*project(*result.candidate, q), truth(known, q)) < .7,
                "RANSAC held-out model inaccurate");
}
void stability_test() {
    auto p = grid();
    for (auto &pair : p) {
        pair.left.x = 100 + .01 * pair.left.x;
        pair.left.y = 100 + .01 * pair.left.y;
        pair.right = truth(known, pair.left);
    }
    const auto narrow = estimate_pair_geometry(p, 800, 600, 800, 600);
    require(!narrow.accepted && std::ranges::find(narrow.rejection_reasons, "localized_support") !=
                                    narrow.rejection_reasons.end(),
            "Tiny support cluster claimed full-frame reliability");
    p = grid();
    for (std::size_t i = 0; i < p.size(); ++i)
        p[i].right.x += .35 * std::sin(i);
    GeometryConfig config;
    config.maximum_support_drift = .0001;
    const auto unstable = estimate_pair_geometry(p, 800, 600, 800, 600, config);
    require(!unstable.accepted && std::ranges::find(unstable.rejection_reasons, "unstable_support") !=
                                      unstable.rejection_reasons.end(),
            "Subset instability gate was not applied");
}
void random_test() {
    std::vector<PointPair> p;
    std::uint64_t state = 0x12345678;
    const auto coordinate = [&](std::size_t size) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return 20. + double((state >> 32) % size);
    };
    for (int i = 0; i < 80; ++i)
        p.push_back({{coordinate(700), coordinate(500)}, {coordinate(700), coordinate(500)}});
    const auto r = estimate_pair_geometry(p, 800, 600, 800, 600);
    require(!r.accepted, "Random correspondences claimed reliable geometry");
}
void competing_test() {
    auto p = grid();
    const Homography other{1.01, .1, 95, -.05, .95, 61, .0003, -.0002, 1};
    for (std::size_t i = 0; i < p.size(); ++i)
        if (i % 2)
            p[i].right = truth(other, p[i].left);
    const auto r = estimate_pair_geometry(p, 800, 600, 800, 600);
    require(!r.accepted && r.secondary_inliers >= 20 &&
                std::ranges::find(r.rejection_reasons, "competing_geometry") != r.rejection_reasons.end(),
            "Two strong incompatible transforms were accepted as one scene plane");
}
template <class F> void rejects(F function) {
    bool rejected = false;
    try {
        function();
    } catch (const std::exception &) {
        rejected = true;
    }
    require(rejected, "Invalid geometry request accepted");
}
void invalid_test() {
    auto p = grid();
    p[0].left.x = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { (void)fit_homography(p); });
    GeometryConfig config;
    config.minimum_inliers = 4;
    rejects([&] { validate_geometry_config(config); });
    config = {};
    config.inlier_threshold = 0;
    rejects([&] { validate_geometry_config(config); });
    config = {};
    config.maximum_iterations = 10001;
    rejects([&] { validate_geometry_config(config); });
    p = grid();
    rejects([&] { (void)estimate_pair_geometry(p, 20, 20, 20, 20); });
    p.resize(1001);
    rejects([&] { (void)fit_homography(p); });
}
void probe(const std::filesystem::path &root) {
    for (const auto id :
         {"controlled-overlap", "controlled-exposure", "repeated-pattern", "unrelated-scenes",
          "controlled-rotation-90", "controlled-scale-half", "graf-1-2", "graf-1-4-hard", "leuven-1-2"}) {
        const auto folder = root / id / "oriented";
        const auto a = verification::read_oriented_features(folder, "left"),
                   b = verification::read_oriented_features(folder, "right");
        const auto matches = verification::read_oriented_proposals(folder / "matches.csv");
        const auto ai = read_rgb8(folder / "left.png"), bi = read_rgb8(folder / "right.png");
        std::vector<PointPair> pairs;
        for (const auto &m : matches) {
            const auto &x = a.descriptors.at(m.left_descriptor);
            const auto &y = b.descriptors.at(m.right_descriptor);
            pairs.push_back({{x.x, x.y}, {y.x, y.y}});
        }
        const auto r = estimate_pair_geometry(pairs, ai.width, ai.height, bi.width, bi.height);
        std::cout << id << ": " << pairs.size() << " -> " << r.inlier_count << " accepted=" << r.accepted
                  << " hull=" << r.hull_fraction_left << '/' << r.hull_fraction_right
                  << " residual=" << r.median_error << '/' << r.p95_error << " drift=" << r.support_drift_p95
                  << " corners=" << r.corner_drift_p95 << " reasons=";
        for (const auto reason : r.rejection_reasons)
            std::cout << reason << ',';
        std::cout << std::endl;
        if (r.accepted) {
            auto current = r;
            for (int round = 0; round < 2; ++round) {
                const auto guided = guided_patch_matches(to_grayscale(ai), to_grayscale(bi), a.groups,
                                                         b.groups, *current.candidate);
                std::vector<PointPair> next;
                for (const auto &m : guided)
                    next.push_back(m.points);
                const auto updated = estimate_pair_geometry(next, ai.width, ai.height, bi.width, bi.height);
                std::cout << "  guided round " << round << ": " << next.size() << " -> "
                          << updated.inlier_count << " accepted=" << updated.accepted
                          << " hull=" << updated.hull_fraction_left << '/' << updated.hull_fraction_right
                          << " residual=" << updated.median_error << '/' << updated.p95_error
                          << " drift=" << updated.support_drift_p95 << " corners=" << updated.corner_drift_p95
                          << " reasons=";
                for (const auto reason : updated.rejection_reasons)
                    std::cout << reason << ',';
                std::cout << std::endl;
                if (!updated.accepted)
                    break;
                current = updated;
            }
        }
    }
}
void quantiles() {
    const auto check = [](const std::vector<double> &errors, double median, double p95) {
        std::vector<PointPair> pairs;
        for (double error : errors)
            pairs.push_back({{1, 1}, {1 + error, 1}});
        const auto result = assess_pair_geometry_candidate(pairs, identity_homography, 16, 16, 16, 16);
        require(result.errors == errors && result.median_error == median && result.p95_error == p95,
                "Geometry changed the upper ranks or reordered the original errors");
        require(!result.accepted, "Insufficient or collinear evidence passed the geometry guard");
        return result;
    };
    check({}, 0, 0);
    check({.5}, .5, .5);
    check({2, 1}, 2, 2);
    check({1, .5, 2}, 1, 2);
    check({.25, 2, .5, 1}, 1, 2);
    const auto degenerate = check(std::vector<double>(8, 0), 0, 0);
    require(degenerate.support_drift_p95 == std::numeric_limits<double>::infinity() &&
                degenerate.corner_drift_p95 == std::numeric_limits<double>::infinity(),
            "No valid stability trials must yield infinite drift");
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc == 3 && std::string_view(argv[1]) == "--probe") {
            probe(argv[2]);
            return 0;
        }
        if (argc != 2)
            throw std::invalid_argument("Expected geometry test name");
        const std::string_view name = argv[1];
        if (name == "fit")
            fit_test();
        else if (name == "quantiles")
            quantiles();
        else if (name == "inverse")
            inverse_test();
        else if (name == "proposal")
            proposal_test();
        else if (name == "proposal_parity")
            proposal_parity_test();
        else if (name == "degenerate")
            degenerate_test();
        else if (name == "ransac")
            ransac_test();
        else if (name == "stability")
            stability_test();
        else if (name == "random")
            random_test();
        else if (name == "competing")
            competing_test();
        else if (name == "invalid")
            invalid_test();
        else
            throw std::invalid_argument("Unknown geometry test");
        std::cout << "geometry." << name << " passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
