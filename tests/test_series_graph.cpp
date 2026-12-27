#include "panorama/series_graph.hpp"
#include "panorama/detail/adaptive_feature_cache.hpp"
#include "panorama/series_validation.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
using namespace panorama;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
std::vector<SeriesFrame> frames(std::size_t n) { return std::vector<SeriesFrame>(n, {640, 480}); }
SeriesEdge edge(std::size_t a, std::size_t b, double extra = 0) {
    SeriesEdge e;
    e.source = a;
    e.target = b;
    e.mandatory_pair_gates_passed = true;
    e.proposal_priority = .6;
    const double dx = -20 * (double(b) - double(a)) + extra;
    e.model = Homography{1, 0, dx, 0, 1, 0, 0, 0, 1};
    for (std::size_t y = 60; y <= 360; y += 100)
        for (std::size_t x = 160; x <= 480; x += 80)
            e.claims.push_back({{{double(x), double(y)}, {x + dx, double(y)}}, 1});
    return e;
}
std::vector<SeriesEdge> complete(std::size_t n) {
    std::vector<SeriesEdge> edges;
    for (std::size_t a = 0; a < n; ++a)
        for (std::size_t b = a + 1; b < n; ++b)
            edges.push_back(edge(a, b));
    return edges;
}
void pose_truth(const SeriesGraph &g) {
    const auto poses = accepted_series_poses(g);
    for (std::size_t i = 0; i < poses.size(); ++i)
        for (const auto point : {Point2d{180, 80}, Point2d{360, 240}, Point2d{480, 380}}) {
            const auto p = project(poses[i], point);
            const double dx = 20 * (double(i) - double(g.reference));
            require(p && std::hypot(p->x - point.x - dx, p->y - point.y) < 1e-8,
                    "Global tree composition does not recover known frame coordinates");
        }
}
template <class F> void rejects(F f) {
    bool rejected = false;
    try {
        f();
    } catch (const std::exception &) {
        rejected = true;
    }
    require(rejected, "Invalid graph input accepted");
}
void consistent() {
    auto edges = complete(6);
    const auto g = build_series_graph(frames(6), edges);
    require(g.accepted && g.cycle_rank == 10 && g.bridge_edges.empty(),
            "Complete consistent graph not accepted");
    pose_truth(g);
    std::reverse(edges.begin(), edges.end());
    const auto reordered = build_series_graph(frames(6), edges);
    require(reordered.accepted && reordered.cycle_rank == 10,
            "Edge input order changed consistent connectivity");
    pose_truth(reordered);
    const auto product = multiply_homographies(Homography{1e200, 0, 2e201, 0, 1e200, 0, 0, 0, 1e200},
                                               Homography{1e-200, 0, -2e-199, 0, 1e-200, 0, 0, 0, 1e-200});
    require(product && project(*product, {12, 23}) &&
                std::hypot(project(*product, {12, 23})->x - 12, project(*product, {12, 23})->y - 23) < 1e-10,
            "Scale-normalized projective multiplication lost its physical transform");
    auto noisy = complete(6);
    const auto original = noisy;
    for (std::size_t i = 0; i < noisy.size(); ++i)
        (*noisy[i].model)[2] += .65 * std::sin(1.7 * (i + 1));
    SeriesGraphConfig cfg;
    cfg.maximum_cycle_drift = .8;
    cfg.relaxation_iterations = 0;
    const auto unrelaxed = build_series_graph(frames(6), noisy, cfg);
    cfg.relaxation_iterations = 30;
    const auto relaxed = build_series_graph(frames(6), noisy, cfg);
    require(relaxed.accepted && std::any_of(relaxed.hypotheses.begin(), relaxed.hypotheses.end(),
                                            [](const auto &h) { return h.relaxation_adopted; }),
            "Noisy tree initializations were not reconciled using their unchanged image correspondences");
    const auto &selected = relaxed.hypotheses.at(relaxed.selected_hypothesis);
    require(selected.tree_initial_poses.size() == 6 &&
                selected.relaxation_final_cost < selected.relaxation_initial_cost,
            "Graph relaxation erased its initial tree or fitting evidence");
    for (std::size_t i = 0; i < 6; ++i) {
        const auto p = project(selected.to_reference[i], {320, 240});
        require(p && std::hypot(p->x - 320 - 20 * (double(i) - relaxed.reference), p->y - 240) < 1e-4,
                "Joint tree relaxation did not recover known original frame geometry");
    }
    for (std::size_t i = 0; i < noisy.size(); ++i)
        require(noisy[i].claims.size() == original[i].claims.size() &&
                    noisy[i].claims[0].points.left.x == original[i].claims[0].points.left.x,
                "Graph relaxation rewrote raw observations");
    // Diversity proposals depend on which links remain disputed after fitting;
    // their total can differ. Zero budget must retain the same initial seed
    // and must never invoke the continuous optimizer.
    require(unrelaxed.hypotheses.front().tree_edges == relaxed.hypotheses.front().tree_edges &&
                std::none_of(unrelaxed.hypotheses.begin(), unrelaxed.hypotheses.end(),
                             [](const auto &h) { return h.relaxation_attempted; }),
            "Zero relaxation budget changed the initial tree or ran the optimizer");
}
void wrong_edge() {
    auto edges = complete(6);
    edges[0] = edge(0, 1, 35);
    edges[0].proposal_priority = 1;
    const auto g = build_series_graph(frames(6), edges);
    require(g.accepted, "Redundant consistent links could not resolve one locally supported wrong edge");
    const auto &best = g.hypotheses[g.selected_hypothesis];
    require(std::find(g.hypotheses.front().tree_edges.begin(), g.hypotheses.front().tree_edges.end(), 0) !=
                g.hypotheses.front().tree_edges.end(),
            "The high-priority conflicting edge was not actually exercised by the first proposal");
    require(!best.edge_audits[0].compatible && best.compatible_edges == 14 && g.cycle_rank == 9,
            "High priority allowed an inconsistent edge through the common audit");
    pose_truth(g);
}
void budget() {
    auto edges = complete(6);
    edges[0] = edge(0, 1, 35);
    edges[0].proposal_priority = 1;
    SeriesGraphConfig config;
    config.maximum_hypotheses = 1;
    const auto result = build_series_graph(frames(6), edges, config);
    require(!result.accepted && result.hypothesis_budget_reached &&
                result.status == "rejected_budget_limited_conflict",
            "Insufficient search budget converted unresolved cycle conflicts into an accepted weighted tree");
    rejects([&] { (void)accepted_series_poses(result); });
}
void ambiguous() {
    auto edges = complete(3);
    edges[1] = edge(0, 2, 30);
    const auto g = build_series_graph(frames(3), edges);
    require(!g.accepted && g.status == "rejected_ambiguous",
            "Equal incompatible cycle explanations were forced into a winner");
    rejects([&] { (void)accepted_series_poses(g); });
    // Two redundant internally consistent three-frame groups, with four
    // cross-links supporting each of two incompatible relative placements.
    // A global optimizer must not average these explanations into a winner.
    std::vector<SeriesEdge> two_modes;
    for (std::size_t a = 0; a < 6; ++a)
        for (std::size_t b = a + 1; b < 6; ++b) {
            if (a == 0 && b == 5)
                continue;
            const double shift = a < 3 && b >= 3 ? ((a + b) % 2 ? 30 : -30) : 0;
            two_modes.push_back(edge(a, b, shift));
        }
    const auto redundant = build_series_graph(frames(6), two_modes);
    require(!redundant.accepted,
            "Joint graph relaxation hid two equally supported redundant motion explanations");
    rejects([&] { (void)accepted_series_poses(redundant); });
    for (std::size_t offset = 1; offset < 6; ++offset) {
        auto relabelled = two_modes;
        for (auto &e : relabelled) {
            e.source = (e.source + offset) % 6;
            e.target = (e.target + offset) % 6;
        }
        if (offset % 2)
            std::reverse(relabelled.begin(), relabelled.end());
        const auto permuted = build_series_graph(frames(6), relabelled);
        require(!permuted.accepted,
                "Relabelling frames or reordering links hid a redundant motion ambiguity");
    }
}
void disconnected() {
    const std::vector<SeriesEdge> edges{edge(0, 1), edge(2, 3)};
    const auto g = build_series_graph(frames(4), edges);
    require(!g.accepted && g.status == "rejected_disconnected" && g.components.size() == 4 &&
                g.components[0] == g.components[1] && g.components[0] != g.components[2],
            "Disconnected frames were silently discarded");
}
void tree_only() {
    std::vector<SeriesEdge> edges;
    for (std::size_t i = 0; i < 5; ++i)
        edges.push_back(edge(i, i + 1));
    const auto g = build_series_graph(frames(6), edges);
    require(g.accepted && g.status == "accepted_with_warnings" && g.cycle_rank == 0 &&
                g.bridge_edges.size() == 5,
            "A tree with no independent cycle evidence was called fully verified");
    pose_truth(g);
}
void invalid() {
    auto edges = complete(3);
    auto duplicated = edges;
    duplicated[1] = duplicated[0];
    rejects([&] { (void)build_series_graph(frames(3), duplicated); });
    edges[0].proposal_priority = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { (void)build_series_graph(frames(3), edges); });
    edges = complete(3);
    edges[0].mandatory_pair_gates_passed = false;
    edges[0].proposal_priority = 1;
    const auto g = build_series_graph(frames(3), edges);
    require(g.accepted && !g.eligible_edges[0] && g.bridge_edges.size() == 2,
            "A weighted score bypassed a pair hard gate");
    auto bad = frames(3);
    bad[0].width = 0;
    rejects([&] { (void)build_series_graph(bad, edges); });
    SeriesGraphConfig c;
    c.maximum_hypotheses = 0;
    rejects([&] { (void)build_series_graph(frames(3), edges, c); });
    c = {};
    c.relaxation_iterations = 31;
    rejects([&] { (void)build_series_graph(frames(3), edges, c); });
}
void same_pair(const AdaptivePairAlignment &expected, const AdaptivePairAlignment &actual) {
    require(expected.status == actual.status && expected.selected_attempt == actual.selected_attempt &&
                expected.stop_reason == actual.stop_reason && expected.rejection_reasons == actual.rejection_reasons &&
                expected.warnings == actual.warnings && expected.attempts.size() == actual.attempts.size(),
            "Feature reuse changed adaptive selection");
    const auto descriptor = [](const OrientedPatch &a, const OrientedPatch &b) {
        return a.group == b.group && a.detection == b.detection && a.x == b.x && a.y == b.y && a.scale == b.scale &&
               a.angle == b.angle && a.patch.mean == b.patch.mean && a.patch.stddev == b.patch.stddev &&
               a.patch.values == b.patch.values && a.gradient.values == b.gradient.values;
    };
    const auto proposal = [](const OrientedProposal &a, const OrientedProposal &b) {
        return a.query_group == b.query_group && a.train_group == b.train_group &&
               a.left_descriptor == b.left_descriptor && a.right_descriptor == b.right_descriptor &&
               a.distance == b.distance && a.second_distance == b.second_distance && a.ratio == b.ratio &&
               a.decision == b.decision;
    };
    for (std::size_t i = 0; i < expected.attempts.size(); ++i) {
        const auto &a = expected.attempts[i].alignment, &b = actual.attempts[i].alignment;
        require(std::ranges::equal(a.left.descriptors, b.left.descriptors, descriptor) &&
                    std::ranges::equal(a.right.descriptors, b.right.descriptors, descriptor) &&
                    std::ranges::equal(a.descriptor_matches.proposals, b.descriptor_matches.proposals, proposal) &&
                    std::ranges::equal(a.descriptor_matches.matches, b.descriptor_matches.matches, proposal) &&
                    a.rejection_reasons == b.rejection_reasons && a.final_stage == b.final_stage &&
                    expected.attempts[i].decision == actual.attempts[i].decision,
                "Feature reuse changed descriptors, matches or decisions");
    }
}
void same_snapshot(const AlignmentFeatures &a, const AlignmentFeatures &b) {
    const OrientedFeatures &full = a;
    require(&full == &b.get() && a.groups.data() == full.groups.data() &&
                a.detections.data() == full.detections.data() && a.descriptors.data() == full.descriptors.data() &&
                a.rejected.data() == full.rejected.data() && a.pyramid.data() == full.pyramid.data() &&
                a.descriptor == full.descriptor && a.selection == full.selection,
            "Feature snapshot was duplicated or its fields disagree with its owner");
}
void imported_reasons() {
    const auto make = [] {
        PairAlignment pair;
        std::string local(128, 'a');
        OrientedFeatures edited;
        edited.rejected.push_back({0, 0, local});
        edited.rejected.push_back({1, 0, std::string(128, 'b')});
        edited.rejected.push_back({2, 0, "no_orientation"});
        edited.rejected[2].reason = local;
        pair.left = edited;
        local.front() = 'x';
        require(pair.left.rejected[0].reason.front() == 'a' && pair.left.rejected[2].reason.front() == 'a',
                "Editing an external string changed a rejection in an imported snapshot");
        return pair;
    };
    const auto rejected = make().left.rejected;
    const auto copy = make().left.copy();
    const auto single = make().left.rejected.back();
    const std::vector<VariantRejection> detached = make().left.copy().rejected;
    static_assert(std::is_same_v<decltype(*rejected.rbegin()), const VariantRejection &>);
    require(rejected.cend() - rejected.cbegin() == 3 && rejected.rend() - rejected.rbegin() == 3 &&
                rejected.crend() - rejected.crbegin() == 3 && rejected.crbegin()->reason == std::string(128, 'a') &&
                copy.rejected[0].reason == std::string(128, 'a') && single.reason == std::string(128, 'a') &&
                detached.at(1).reason == std::string(128, 'b'),
            "Detached feature records lost the imported rejection text");
}
void feature_lifetime(const RgbImage &a, const RgbImage &b, const AdaptiveAlignmentConfig &config,
                      const AdaptivePairAlignment &direct) {
    using Side = decltype(PairAlignment::left);
    using Descriptors = decltype(Side::descriptors);
    static_assert(std::is_same_v<decltype(std::declval<Side &>().descriptors[0]), const OrientedPatch &>);
    static_assert(!std::is_assignable_v<Descriptors &, Descriptors>);
    static_assert(!std::is_assignable_v<decltype(Side::selection) &, OrientedSelection>);
    static_assert(!std::is_assignable_v<decltype(Side::descriptor) &, decltype(Side::descriptor)>);
    static_assert(!std::is_convertible_v<Side &&, const OrientedFeatures &>);

    const auto &base = direct.attempts[0].alignment;
    const auto &mixed = direct.attempts[1].alignment;
    same_snapshot(base.left, mixed.left);
    same_snapshot(base.right, mixed.right);
    require(&base.left.get() != &direct.attempts[2].alignment.left.get() &&
                !base.descriptor_matches.proposals.empty() &&
                base.descriptor_matches.proposals.data() != mixed.descriptor_matches.proposals.data() &&
                base.left_anchor_quality.empty() && !mixed.left_anchor_quality.empty(),
            "Retry features or per-strategy diagnostics were conflated");

    auto series = [&] {
        std::vector<RgbImage> inputs{a, b, a, b, b};
        return align_series_geometry(inputs, {}, config);
    }();
    const auto *original = series.pairs[0].attempts[0].alignment.left.descriptors.data();
    auto moved = std::move(series);
    same_pair(direct, moved.pairs[0]);
    for (std::size_t i = 0; i < direct.attempts.size(); ++i) {
        const auto &pair = moved.pairs[0].attempts[i].alignment;
        same_snapshot(pair.left, moved.pairs[2].attempts.at(i).alignment.left);
        same_snapshot(pair.right, moved.pairs[4].attempts.at(i).alignment.left);
    }
    auto pair = moved.pairs[0];
    moved = {};
    auto view = selected_alignment_view(pair);
    same_snapshot(view.left, pair.attempts[pair.selected_attempt].alignment.left);
    auto attempt = pair.attempts[0];
    attempt.alignment.stages[0].decision = "local_edit";
    attempt.alignment.descriptor_matches.proposals.clear();
    same_pair(direct, pair);
    require(pair.attempts[0].alignment.stages[0].decision != "local_edit",
            "Editing a copied stage changed the source attempt");
    pair = {};
    view = {};
    auto side = attempt.alignment.left;
    attempt = {};
    require(side.descriptors.data() == original && side.descriptors.front().gradient.values ==
                base.left.descriptors.front().gradient.values,
            "A detached attempt lost its feature buffers");

    const auto descriptors = side.descriptors;
    auto editable = side.copy();
    side = mixed.right;
    same_snapshot(side, mixed.right);
    side = std::move(editable);
    editable.descriptors.clear();
    require(side.descriptors.size() == descriptors.size() && side.descriptors.data() != original,
            "An external writable buffer was adopted into an immutable snapshot");
    side = AlignmentFeatures{};
    require(side.groups.empty() && descriptors.data() == original &&
                descriptors.at(0).gradient.values == base.left.descriptors.front().gradient.values,
            "An individually copied field was invalidated by reassignment");

    const auto standalone = align_pair(a, b, config.base).left.descriptors;
    require(standalone.size() == descriptors.size() && standalone.front().x == descriptors.front().x,
            "Standalone pair features depend on the lifetime of a temporary result");
}
void feature_reuse() {
    RgbImage a{96, 72, std::vector<std::uint8_t>(96 * 72 * 3)}, b = a;
    std::uint32_t seed = 7;
    for (auto *frame : {&a, &b})
        for (auto &byte : frame->pixels) {
            seed = 1664525u * seed + 1013904223u;
            byte = seed >> 24;
        }
    auto config = default_series_pair_config();
    const auto direct = align_pair_adaptive(a, b, config);
    require(direct.attempts.size() == 3 && !direct.attempts.front().alignment.left.descriptors.empty(),
            "Need a textured pair with a richer retry");
    feature_lifetime(a, b, config, direct);
    detail::AdaptiveFeatureCache disabled(0);
    const auto uncached = disabled.align(a, b, config);
    same_pair(direct, uncached);
    same_snapshot(uncached.attempts[0].alignment.left, uncached.attempts[1].alignment.left);
    require(!disabled.size() && !disabled.retained_bytes(), "Disabled cache retained features");
    detail::AdaptiveFeatureCache cache;
    same_pair(direct, cache.align(a, b, config));
    const auto bytes = cache.retained_bytes();
    same_pair(align_pair_adaptive(b, a, config), cache.align(b, a, config));
    require(cache.size() == 4 && bytes && cache.retained_bytes() == bytes, "Retry profiles were not reused");
    detail::AdaptiveFeatureCache limited(bytes - 1);
    const auto first_limited = limited.align(a, b, config), next_limited = limited.align(a, b, config);
    same_pair(direct, first_limited);
    same_pair(direct, next_limited);
    same_snapshot(first_limited.attempts[0].alignment.left, next_limited.attempts[1].alignment.left);
    require(&first_limited.attempts.back().alignment.right.get() != &next_limited.attempts.back().alignment.right.get(),
            "An uncached retry was retained across pairs");
    require(limited.size() == 3 && limited.retained_bytes() < bytes, "Cache exceeded its storage budget");

    auto two = config;
    two.maximum_attempts = 2;
    two.base.features = direct.attempts.back().config.features;
    same_pair(align_pair_adaptive(a, b, two), cache.align(a, b, two));
    require(cache.size() == 6, "Base pass reused the retry profile despite a different role");
    config.maximum_attempts = 1;
    config.base.features.minimum_stddev *= 2;
    same_pair(align_pair_adaptive(a, b, config), cache.align(a, b, config));
    require(cache.size() == 8, "Contrast change reused stale features or computed a retry");
    config.base.features.descriptor = OrientedDescriptor::intensity_patch;
    same_pair(align_pair_adaptive(a, b, config), cache.align(a, b, config));
    require(cache.size() == 10, "Descriptor kind was ignored");
    std::fill(a.pixels.begin(), a.pixels.end(), 127);
    same_pair(align_pair_adaptive(a, b, config), cache.align(a, b, config));
    require(cache.size() == 11, "Frame replacement reused stale features");

    std::vector<RgbImage> frames(5, a);
    frames[0] = b;
    const auto first = align_series_geometry(frames, {}, config);
    std::swap(frames.front(), frames.back());
    const auto second = align_series_geometry(frames, {}, config);
    require(first.pairs.size() == 10 && second.pairs.size() == 10 &&
                !first.pairs.front().attempts.front().alignment.left.descriptors.empty() &&
                second.pairs.front().attempts.front().alignment.left.descriptors.empty(),
            "Series shared features after the frame order changed");
}
void images() {
    imported_reasons();
    feature_reuse();
    RgbImage texture{128, 96, std::vector<std::uint8_t>(128 * 96 * 3)};
    for (std::size_t y = 0; y < 96; ++y)
        for (std::size_t x = 0; x < 128; ++x) {
            std::uint64_t value = (x + 13) * 0x9e3779b185ebca87ULL ^ (y + 97) * 0xc2b2ae3d27d4eb4fULL;
            value ^= value >> 29;
            const auto byte = static_cast<std::uint8_t>(40 + value % 180);
            for (std::size_t c = 0; c < 3; ++c)
                texture.pixels[3 * (y * 128 + x) + c] = byte;
        }
    std::vector<RgbImage> input{texture, texture};
    SeriesGraph graph;
    graph.eligible_edges = {1};
    SeriesPoseHypothesis correct, wrong;
    correct.to_reference = {identity_homography, identity_homography};
    wrong.to_reference = {identity_homography, Homography{1, 0, 5, 0, 1, 0, 0, 0, 1}};
    graph.hypotheses = {correct, wrong};
    const std::vector<SeriesEdge> edges{edge(0, 1)};
    const auto evidence = evaluate_series_images(input, edges, graph);
    require(evidence.hypotheses[0][0].measured > 8 && evidence.hypotheses[0][0].median < 1e-6 &&
                evidence.hypotheses[1][0].median > .05,
            "Fixed image validation followed feature shifts instead of exposing wrong geometry");
    for (auto &image : input)
        std::fill(image.pixels.begin(), image.pixels.end(), 137);
    const auto flat = evaluate_series_images(input, edges, graph);
    require(flat.hypotheses[0][0].measured == 0 && flat.hypotheses[0][0].median == -1 &&
                std::all_of(flat.hypotheses[0][0].errors.begin(), flat.hypotheses[0][0].errors.end(),
                            [](auto v) { return v == -1; }),
            "Missing patch evidence was represented as perfect image agreement");
    rejects([&] { (void)evaluate_series_images(input, edges, graph, {}, 0, 9); });
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Expected series graph test name");
        const std::string_view name = argv[1];
        if (name == "consistent")
            consistent();
        else if (name == "wrong_edge")
            wrong_edge();
        else if (name == "ambiguous")
            ambiguous();
        else if (name == "disconnected")
            disconnected();
        else if (name == "tree_only")
            tree_only();
        else if (name == "invalid")
            invalid();
        else if (name == "budget")
            budget();
        else if (name == "images")
            images();
        else
            throw std::invalid_argument("Unknown series graph test");
        std::cout << "series_graph." << name << " passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
