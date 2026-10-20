#include "panorama/detail/series_gauge.hpp"
#include "panorama/series_pipeline.hpp"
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
    require(caught, "Invalid pipeline state accepted");
}
struct Fixture {
    std::vector<RgbImage> images;
    SeriesAlignment alignment;
    Fixture() {
        for (std::size_t i = 0; i < 5; ++i) {
            RgbImage image{128, 96, std::vector<std::uint8_t>(128 * 96 * 3)};
            for (std::size_t y = 0; y < 96; ++y)
                for (std::size_t x = 0; x < 128; ++x) {
                    const double xx = x + 20 * i;
                    const auto value =
                        std::uint8_t(128 + 37 * std::sin(xx * .37 + y * .13) +
                                     29 * std::cos(xx * .17 - y * .43) + 22 * std::sin(xx * .71 + y * .29));
                    for (std::size_t c = 0; c < 3; ++c)
                        image.pixels[3 * (y * 128 + x) + c] = value;
                }
            images.push_back(std::move(image));
            alignment.frames.push_back({128, 96});
        }
        for (std::size_t a = 0; a < 5; ++a)
            for (std::size_t b = a + 1; b < 5; ++b) {
                SeriesEdge e;
                e.source = a;
                e.target = b;
                e.mandatory_pair_gates_passed = true;
                e.proposal_priority = .6;
                const double delta = 20 * (b - a);
                e.model = Homography{1, 0, -20.4 * (b - a), 0, 1, 0, 0, 0, 1};
                AdaptivePairAlignment pair;
                pair.accepted = true;
                pair.attempts.resize(1);
                auto &p = pair.attempts[0].alignment;
                p.accepted = true;
                p.stages.resize(1);
                p.stages[0].geometry.accepted = true;
                p.stages[0].geometry.candidate = e.model;
                for (double y = 24; y <= 72; y += 16)
                    for (double x = delta + 16; x <= 112; x += 8) {
                        const PointPair points{{x, y}, {x - delta, y}};
                        e.claims.push_back({points, 1});
                        const auto id = p.stages[0].matches.size();
                        p.stages[0].matches.push_back({id, id, points, .1, 1});
                        p.stages[0].geometry.inliers.push_back(1);
                    }
                alignment.edges.push_back(std::move(e));
                alignment.pairs.push_back(std::move(pair));
            }
        // This fixture deliberately injects pose error to exercise the LATER
        // image/raw update guard. Do not let the new graph initializer repair
        // that injected fault before the component under test receives it.
        SeriesGraphConfig initializer;
        initializer.relaxation_iterations = 0;
        alignment.graph = build_series_graph(alignment.frames, alignment.edges, initializer);
        require(alignment.graph.accepted, "Pipeline fixture graph was not supported");
    }
};
void resume() {
    const Fixture f;
    SeriesPipelineConfig c;
    c.maximum_refinement_attempts = 1;
    const auto r = refine_series_alignment(f.images, f.alignment, c);
    require(r.geometry_supported && r.attempts.size() == 1 && r.attempts[0].adopted &&
                r.selected_attempt == 0,
            "Image/raw guarded point proposal did not become the selected geometry");
    for (std::size_t i = 0; i < 5; ++i)
        for (auto p : {Point2d{20, 20}, Point2d{80, 60}, Point2d{110, 80}}) {
            const auto q = project(r.diagnostic_poses[i], p);
            require(q && std::hypot(q->x - p.x - 20 * (double(i) - r.initial.graph.reference), q->y - p.y) <
                             .01,
                    "Pipeline failed the known frame transforms");
        }
    require(f.alignment.edges[0].claims.size() == r.initial.edges[0].claims.size() &&
                f.alignment.graph.hypotheses[f.alignment.graph.selected_hypothesis].to_reference ==
                    r.origin_poses,
            "Pipeline mutated caller evidence or initial poses");
    require(r.attempts[0].against_origin.adoptable_update && r.attempts[0].against_selected.adoptable_update,
            "An update bypassed one of the two mandatory guards");
}
void budget() {
    const Fixture f;
    SeriesPipelineConfig c;
    c.maximum_refinement_attempts = 0;
    const auto disabled = refine_series_alignment(f.images, f.alignment, c);
    require(disabled.geometry_supported && disabled.attempts.empty() &&
                disabled.diagnostic_poses == disabled.origin_poses,
            "Zero refinement budget still ran or changed a proposal");
    c.maximum_refinement_attempts = 3;
    c.grid_rounds = 1;
    c.enable_experimental_direct = true;
    const auto all = refine_series_alignment(f.images, f.alignment, c);
    require(all.attempts.size() == 3 && all.attempts[1].grids.size() == 1 &&
                all.attempts[2].strategy == "direct_pixels_experimental",
            "Pipeline exceeded or silently changed its candidate/round budgets");
    c.enable_experimental_direct = false;
    const auto ordinary = refine_series_alignment(f.images, f.alignment, c);
    require(ordinary.attempts.size() == 2, "Experimental direct optimizer ran by default");
    c.maximum_refinement_attempts = 4;
    rejects([&] { (void)refine_series_alignment(f.images, f.alignment, c); });
}
void cumulative() {
    SeriesUpdateGuard yes;
    yes.safe_update = yes.material_gain = yes.adoptable_update = true;
    yes.edges.resize(1);
    auto bad = yes;
    bad.safe_update = false;
    bad.adoptable_update = false;
    bad.rejection_reasons = {"cumulative_loss"};
    require(!may_adopt_series_update(bad, yes) && !may_adopt_series_update(yes, bad),
            "Origin or incremental rejection was averaged away");
    require(may_adopt_series_update(yes, yes), "Two valid material updates could not pass the reducer");
    bad = yes;
    bad.edges[0].rejection_reasons = {"hidden_local_conflict"};
    require(!may_adopt_series_update(bad, yes), "A forged positive summary hid a rejected local edge");
    bad = yes;
    bad.material_gain = false;
    require(!may_adopt_series_update(yes, bad), "A cached adoption flag bypassed absence of material gain");
}
void refused() {
    Fixture f;
    for (auto &e : f.alignment.edges)
        e.mandatory_pair_gates_passed = false;
    f.alignment.graph = build_series_graph(f.alignment.frames, f.alignment.edges);
    const auto disconnected = refine_series_alignment(f.images, f.alignment);
    require(!disconnected.geometry_supported && disconnected.attempts.empty() &&
                disconnected.status == "rejected_initial_graph",
            "A hard graph refusal was overruled by refinement attempts");
    f = Fixture{};
    for (auto &image : f.images)
        std::fill(image.pixels.begin(), image.pixels.end(), 128);
    const auto flat = refine_series_alignment(f.images, f.alignment);
    require(!flat.geometry_supported && flat.attempts.empty() &&
                flat.status == "rejected_baseline_validation",
            "Missing baseline image evidence was silently accepted");
}
void invalid() {
    Fixture f;
    SeriesPipelineConfig c;
    c.graph.inlier_threshold = 3;
    rejects([&] { (void)refine_series_alignment(f.images, f.alignment, c); });
    c = {};
    c.update.minimum_hull_fraction = .005;
    rejects([&] { (void)validate_series_pipeline_config(c); });
    c = {};
    c.update.maximum_model_drift = 5;
    rejects([&] { (void)validate_series_pipeline_config(c); });
    c = {};
    f.alignment.frames[0].width = 127;
    rejects([&] { (void)refine_series_alignment(f.images, f.alignment, c); });
    f = Fixture{};
    f.alignment.pairs.pop_back();
    rejects([&] { (void)refine_series_alignment(f.images, f.alignment, c); });
}
void gauge() {
    const std::vector<SeriesFrame> frames(5, {160, 120});
    const Homography k{120, 0, 79.5, 0, 120, 59.5, 0, 0, 1};
    const auto inverse_k = invert_homography(k);
    const auto make = [&](double step) {
        std::vector<Homography> poses;
        for (std::size_t i = 0; i < 5; ++i) {
            const auto angle = step * i;
            const Homography rotation{std::cos(angle),  0, std::sin(angle), 0, 1, 0,
                                      -std::sin(angle), 0, std::cos(angle)};
            poses.push_back(*multiply_homographies(*multiply_homographies(k, rotation), *inverse_k));
        }
        return poses;
    };
    const auto poses = make(.4);
    const auto candidates = detail::finite_series_planar_gauges(frames, poses);
    require(
        std::none_of(candidates.begin(), candidates.end(), [](const auto &c) { return c.reference == 0; }),
        "Horizon-crossing edge reference was accepted");
    const auto middle =
        std::find_if(candidates.begin(), candidates.end(), [](const auto &c) { return c.reference == 2; });
    require(middle != candidates.end() && middle->poses[2] == identity_homography,
            "Finite central original-frame chart was not found");
    for (std::size_t a = 0; a < 5; ++a)
        for (std::size_t b = 0; b < 5; ++b) {
            const auto before = *multiply_homographies(*invert_homography(poses[b]), poses[a]);
            const auto after = *multiply_homographies(*invert_homography(middle->poses[b]), middle->poses[a]);
            for (const auto point : {Point2d{40, 30}, Point2d{80, 60}, Point2d{110, 75}}) {
                const auto p = project(before, point), q = project(after, point);
                require(p && q && std::hypot(p->x - q->x, p->y - q->y) < 1e-7,
                        "Reference rebasing changed native pair geometry");
            }
        }
    require(detail::finite_series_planar_gauges(frames, make(.7)).empty(),
            "A panorama wider than all finite original-frame charts was silently cropped");
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Expected pipeline test name");
        const std::string_view n = argv[1];
        if (n == "resume")
            resume();
        else if (n == "budget")
            budget();
        else if (n == "cumulative")
            cumulative();
        else if (n == "refused")
            refused();
        else if (n == "invalid")
            invalid();
        else if (n == "gauge")
            gauge();
        else
            throw std::invalid_argument("Unknown pipeline test");
        std::cout << "series_pipeline." << n << " passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
