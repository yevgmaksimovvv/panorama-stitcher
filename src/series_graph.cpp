#include "panorama/series_graph.hpp"
#include "panorama/detail/adaptive_feature_cache.hpp"
#include "panorama/series_refinement.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace panorama {
namespace {
void validate(const SeriesGraphConfig &c) {
    if (c.maximum_hypotheses < 1 || c.maximum_hypotheses > 64 || c.minimum_support < 8 ||
        c.minimum_support > 1000 || !std::isfinite(c.inlier_threshold) || c.inlier_threshold <= 0 ||
        c.inlier_threshold > 10 || !std::isfinite(c.maximum_cycle_drift) || c.maximum_cycle_drift <= 0 ||
        c.maximum_cycle_drift > 20 || c.relaxation_iterations > 30)
        throw std::invalid_argument("Invalid series graph configuration");
}
double quantile(std::vector<double> values, double fraction) {
    if (values.empty())
        return -1;
    std::sort(values.begin(), values.end());
    return values[static_cast<std::size_t>(std::floor(fraction * (values.size() - 1)))];
}
struct DisjointSets {
    std::vector<std::size_t> parent, size;
    explicit DisjointSets(std::size_t n) : parent(n), size(n, 1) {
        std::iota(parent.begin(), parent.end(), 0);
    }
    std::size_t find(std::size_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }
    bool join(std::size_t a, std::size_t b) {
        a = find(a);
        b = find(b);
        if (a == b)
            return false;
        if (size[a] < size[b] || (size[a] == size[b] && a > b))
            std::swap(a, b);
        parent[b] = a;
        size[a] += size[b];
        return true;
    }
};
std::vector<std::size_t> components(std::size_t n, std::span<const SeriesEdge> edges,
                                    std::span<const std::uint8_t> use, std::size_t except = std::size_t(-1)) {
    DisjointSets sets(n);
    for (std::size_t i = 0; i < edges.size(); ++i)
        if (use[i] && i != except)
            sets.join(edges[i].source, edges[i].target);
    std::vector<std::size_t> result(n), ids(n, n);
    std::size_t next = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const auto root = sets.find(i);
        if (ids[root] == n)
            ids[root] = next++;
        result[i] = ids[root];
    }
    return result;
}
std::vector<std::size_t> spanning_tree(std::size_t n, std::span<const SeriesEdge> edges,
                                       std::span<const std::size_t> order,
                                       std::size_t excluded = std::size_t(-1),
                                       std::size_t forced = std::size_t(-1),
                                       std::span<const std::size_t> anchor = {}) {
    DisjointSets sets(n);
    std::vector<std::size_t> result;
    if (forced != std::size_t(-1) && forced != excluded) {
        sets.join(edges[forced].source, edges[forced].target);
        result.push_back(forced);
    }
    for (auto i : anchor)
        if (i != excluded && sets.join(edges[i].source, edges[i].target))
            result.push_back(i);
    for (auto i : order)
        if (i != excluded && i != forced && sets.join(edges[i].source, edges[i].target))
            result.push_back(i);
    if (result.size() != n - 1)
        result.clear();
    std::sort(result.begin(), result.end());
    return result;
}
std::optional<std::vector<Homography>> poses(std::size_t n, std::size_t reference,
                                             std::span<const SeriesEdge> edges,
                                             std::span<const std::size_t> tree) {
    std::vector<Homography> result(n, identity_homography);
    std::vector<std::uint8_t> seen(n);
    seen[reference] = 1;
    for (std::size_t pass = 0; pass < n; ++pass)
        for (auto i : tree) {
            const auto &edge = edges[i];
            const auto a = edge.source, b = edge.target;
            if (seen[a] == seen[b])
                continue;
            const auto step = seen[b] ? edge.model : invert_homography(*edge.model);
            const auto next = step ? multiply_homographies(result[seen[b] ? b : a], *step) : std::nullopt;
            if (!next)
                return std::nullopt;
            result[seen[b] ? a : b] = *next;
            seen[seen[b] ? a : b] = 1;
        }
    if (std::find(seen.begin(), seen.end(), 0) != seen.end())
        return std::nullopt;
    return result;
}
double disagreement(const Homography &a, const Homography &b, std::span<const AlignmentAuditPoint> claims,
                    std::span<const double> errors_a, std::span<const double> errors_b, double threshold) {
    const auto ia = invert_homography(a), ib = invert_homography(b);
    if (!ia || !ib)
        return std::numeric_limits<double>::infinity();
    std::vector<double> errors;
    for (std::size_t i = 0; i < claims.size(); ++i)
        if (errors_a[i] <= threshold || errors_b[i] <= threshold) {
            const auto &p = claims[i].points;
            const auto x = project(a, p.left), y = project(b, p.left), u = project(*ia, p.right),
                       v = project(*ib, p.right);
            errors.push_back(x && y && u && v ? std::max(std::hypot(x->x - y->x, x->y - y->y),
                                                         std::hypot(u->x - v->x, u->y - v->y))
                                              : std::numeric_limits<double>::infinity());
        }
    return errors.empty() ? std::numeric_limits<double>::infinity() : quantile(errors, .95);
}
double pose_difference(const SeriesPoseHypothesis &a, const SeriesPoseHypothesis &b,
                       std::span<const SeriesEdge> edges, std::span<const std::uint8_t> eligible) {
    double worst = 0;
    for (std::size_t frame = 0; frame < a.to_reference.size(); ++frame) {
        const auto back = invert_homography(b.to_reference[frame]);
        const auto relative = back ? multiply_homographies(*back, a.to_reference[frame]) : std::nullopt;
        if (!relative)
            return std::numeric_limits<double>::infinity();
        std::vector<double> errors;
        for (std::size_t j = 0; j < edges.size(); ++j)
            if (eligible[j] && (edges[j].source == frame || edges[j].target == frame))
                for (const auto &claim : edges[j].claims) {
                    const auto p = edges[j].source == frame ? claim.points.left : claim.points.right;
                    const auto q = project(*relative, p);
                    errors.push_back(q ? std::hypot(q->x - p.x, q->y - p.y)
                                       : std::numeric_limits<double>::infinity());
                }
        if (!errors.empty())
            worst = std::max(worst, quantile(errors, .95));
    }
    return worst;
}
void audit_pose(SeriesPoseHypothesis &h, std::span<const SeriesFrame> frames,
                std::span<const SeriesEdge> edges, std::span<const std::uint8_t> eligible,
                std::span<const AlignmentAudit> direct_audits, const SeriesGraphConfig &c) {
    h.compatible_edges = 0;
    h.proposal_score = 0;
    h.edge_audits.clear();
    h.edge_audits.resize(edges.size());
    for (std::size_t i = 0; i < edges.size(); ++i) {
        const auto &e = edges[i];
        auto &r = h.edge_audits[i];
        if (!eligible[i]) {
            r.decision = "pair_not_eligible";
            continue;
        }
        const auto inverse = invert_homography(h.to_reference[e.target]);
        const auto derived =
            inverse ? multiply_homographies(*inverse, h.to_reference[e.source]) : std::nullopt;
        const auto &a = frames[e.source], &b = frames[e.target];
        const auto &direct = direct_audits[i];
        r.evidence = audit_alignment_model(e.claims, derived, a.width, a.height, b.width, b.height,
                                           c.inlier_threshold);
        if (!derived || !r.evidence.model_available) {
            r.decision = "invalid_path_model";
            continue;
        }
        r.cycle_drift_p95 =
            disagreement(*e.model, *derived, e.claims, direct.errors, r.evidence.errors, c.inlier_threshold);
        const auto allowance = std::max<std::size_t>(2, std::size_t(std::ceil(.05 * direct.inliers)));
        r.compatible = r.evidence.inliers >= c.minimum_support &&
                       r.evidence.inliers + allowance >= direct.inliers &&
                       std::min(r.evidence.hull_left, r.evidence.hull_right) >=
                           .9 * std::min(direct.hull_left, direct.hull_right) &&
                       r.evidence.p95_error <= std::max(1., 1.5 * direct.p95_error) &&
                       r.cycle_drift_p95 <= c.maximum_cycle_drift &&
                       r.evidence.conflict_centres.size() <= direct.conflict_centres.size();
        r.decision = r.compatible ? "consistent_with_global_pose" : "cycle_or_support_conflict";
        if (r.compatible) {
            ++h.compatible_edges;
            h.proposal_score += e.proposal_priority;
        }
    }
}
void relax_pose(SeriesPoseHypothesis &h, std::span<const SeriesFrame> frames,
                std::span<const SeriesEdge> edges, std::span<const std::uint8_t> eligible,
                std::span<const AlignmentAudit> direct, std::size_t reference, const SeriesGraphConfig &c) {
    if (!c.relaxation_iterations || h.compatible_edges < frames.size())
        return; // No independently closed loop: do not invent additional support.
    std::vector<SeriesFitMatch> fitting;
    for (std::size_t i = 0; i < edges.size(); ++i) {
        if (!h.edge_audits[i].compatible)
            continue;
        std::size_t count = 0;
        const auto selected = [&](std::size_t k) {
            return direct[i].errors[k] <= c.inlier_threshold &&
                   h.edge_audits[i].evidence.errors[k] <= c.inlier_threshold;
        };
        for (std::size_t k = 0; k < edges[i].claims.size(); ++k)
            count += selected(k);
        if (!count)
            continue;
        if (fitting.size() + count > 200'000)
            return; // Whole bounded fit or none; never silently truncate claims.
        for (std::size_t k = 0; k < edges[i].claims.size(); ++k)
            if (selected(k))
                fitting.push_back({edges[i].source, edges[i].target, edges[i].claims[k].points,
                                   1 / std::sqrt(double(count))});
    }
    SeriesRefinementConfig cfg;
    cfg.maximum_matches = 200'000;
    cfg.maximum_iterations = c.relaxation_iterations;
    const auto fit = refine_series_projective(frames, fitting, h.to_reference, reference, cfg);
    h.relaxation_attempted = true;
    h.relaxation_initial_cost = fit.initial_cost;
    h.relaxation_final_cost = fit.final_cost;
    h.relaxation_matches = fitting.size();
    if (!fit.improved_fit || !fit.converged)
        return;
    auto candidate = h;
    candidate.to_reference = fit.proposed;
    audit_pose(candidate, frames, edges, eligible, direct, c);
    for (std::size_t i = 0; i < edges.size(); ++i)
        if (h.edge_audits[i].compatible && !candidate.edge_audits[i].compatible)
            return; // Every old supported link survives the SAME unweighted gates.
    candidate.relaxation_adopted = true;
    h = std::move(candidate);
}
} // namespace
std::optional<Homography> multiply_homographies(const Homography &a, const Homography &b) {
    auto normalize = [](const Homography &input) -> std::optional<Homography> {
        double scale = 0;
        for (const auto v : input) {
            if (!std::isfinite(v))
                return std::nullopt;
            scale = std::max(scale, std::abs(v));
        }
        if (scale == 0)
            return std::nullopt;
        auto output = input;
        for (auto &v : output)
            v /= scale;
        return output;
    };
    const auto left = normalize(a), right = normalize(b);
    if (!left || !right)
        return std::nullopt;
    Homography out{};
    for (std::size_t r = 0; r < 3; ++r)
        for (std::size_t c = 0; c < 3; ++c)
            for (std::size_t k = 0; k < 3; ++k)
                out[3 * r + c] += (*left)[3 * r + k] * (*right)[3 * k + c];
    return normalize(out);
}
void validate_series_graph_config(const SeriesGraphConfig &config) { validate(config); }
AdaptiveAlignmentConfig default_series_pair_config() {
    AdaptiveAlignmentConfig config;
    config.base.robust_geometric_refinement = false;
    config.base.features.selection = OrientedSelection::adaptive_spatial;
    config.base.features.descriptor = OrientedDescriptor::gradient_histogram;
    return config;
}
SeriesGraph build_series_graph(std::span<const SeriesFrame> frames, std::span<const SeriesEdge> edges,
                               const SeriesGraphConfig &c) {
    validate(c);
    if (frames.size() < 2 || frames.size() > 15 || edges.size() > frames.size() * (frames.size() - 1) / 2)
        throw std::invalid_argument("Invalid series graph dimensions or budget");
    for (const auto &f : frames)
        if (f.width < 2 || f.height < 2 || checked_area(f.width, f.height) > 8'000'000)
            throw std::invalid_argument("Invalid series frame dimensions");
    SeriesGraph result;
    result.direct_audits.resize(edges.size());
    result.eligible_edges.resize(edges.size());
    std::vector<std::size_t> order, degree(frames.size());
    std::vector<double> priorities(frames.size());
    std::vector<std::pair<std::size_t, std::size_t>> pairs;
    for (std::size_t i = 0; i < edges.size(); ++i) {
        const auto &e = edges[i];
        if (e.source >= frames.size() || e.target >= frames.size() || e.source == e.target ||
            !std::isfinite(e.proposal_priority) || e.proposal_priority < 0 || e.proposal_priority > 1)
            throw std::invalid_argument("Invalid series edge");
        const std::pair<std::size_t, std::size_t> pair = std::minmax(e.source, e.target);
        if (std::find(pairs.begin(), pairs.end(), pair) != pairs.end())
            throw std::invalid_argument("Duplicate series edge");
        pairs.emplace_back(pair);
        const auto &a = frames[e.source], &b = frames[e.target];
        auto &audit = result.direct_audits[i];
        audit = audit_alignment_model(e.claims, e.model, a.width, a.height, b.width, b.height,
                                      c.inlier_threshold);
        if (e.mandatory_pair_gates_passed && (!audit.model_available || !e.model))
            throw std::invalid_argument("Accepted edge has no invertible model");
        if (!e.mandatory_pair_gates_passed || audit.inliers < c.minimum_support || audit.hull_left < .01 ||
            audit.hull_right < .01)
            continue;
        result.eligible_edges[i] = 1;
        order.push_back(i);
        ++degree[e.source];
        ++degree[e.target];
        priorities[e.source] += e.proposal_priority;
        priorities[e.target] += e.proposal_priority;
    }
    result.components = components(frames.size(), edges, result.eligible_edges);
    if (*std::max_element(result.components.begin(), result.components.end()) != 0) {
        result.status = "rejected_disconnected";
        result.rejection_reasons = {"unsupported_frame_connectivity"};
        return result;
    }
    for (std::size_t i = 1; i < frames.size(); ++i)
        if (std::tie(degree[i], priorities[i]) >
            std::tie(degree[result.reference], priorities[result.reference]))
            result.reference = i;
    std::stable_sort(order.begin(), order.end(),
                     [&](auto a, auto b) { return edges[a].proposal_priority > edges[b].proposal_priority; });
    std::vector<std::vector<std::size_t>> trees;
    const auto add = [&](std::vector<std::size_t> tree) {
        if (tree.empty() || std::find(trees.begin(), trees.end(), tree) != trees.end())
            return;
        if (trees.size() == c.maximum_hypotheses) {
            result.hypothesis_budget_reached = true;
            return;
        }
        trees.push_back(std::move(tree));
    };
    const auto base = spanning_tree(frames.size(), edges, order);
    add(base);
    for (auto e : base)
        add(spanning_tree(frames.size(), edges, order, e));
    for (auto e : order)
        add(spanning_tree(frames.size(), edges, order, std::size_t(-1), e));
    const auto evaluate_tree = [&](const std::vector<std::size_t> &tree) {
        const auto transforms = poses(frames.size(), result.reference, edges, tree);
        if (!transforms)
            return;
        SeriesPoseHypothesis h;
        h.tree_edges = tree;
        h.to_reference = *transforms;
        h.tree_initial_poses = *transforms;
        audit_pose(h, frames, edges, result.eligible_edges, result.direct_audits, c);
        relax_pose(h, frames, edges, result.eligible_edges, result.direct_audits, result.reference, c);
        result.hypotheses.push_back(std::move(h));
    };
    for (const auto &tree : trees)
        evaluate_tree(tree);
    if (result.hypotheses.empty()) {
        result.status = "rejected";
        result.rejection_reasons = {"no_bounded_pose_hypothesis"};
        return result;
    }
    const auto select_best = [&] {
        result.selected_hypothesis = 0;
        for (std::size_t i = 1; i < result.hypotheses.size(); ++i)
            if (std::tie(result.hypotheses[i].compatible_edges, result.hypotheses[i].proposal_score) >
                std::tie(result.hypotheses[result.selected_hypothesis].compatible_edges,
                         result.hypotheses[result.selected_hypothesis].proposal_score))
                result.selected_hypothesis = i;
    };
    select_best();
    // Reusing the same greedy order with only one forced edge can repeatedly
    // mix coherent groups. For each disputed edge add at most two triangle-
    // anchored trees, one per endpoint. The anchor score is a proposal
    // heuristic ONLY. All raw audit gates and the total tree budget stay fixed.
    const auto initial_best = result.hypotheses[result.selected_hypothesis];
    const auto count = frames.size(), absent = std::size_t(-1);
    std::vector<std::size_t> links(count * count, absent);
    std::vector<double> anchor_score(edges.size(), std::numeric_limits<double>::infinity());
    for (auto i : order) {
        const auto &e = edges[i];
        links[e.source * count + e.target] = links[e.target * count + e.source] = i;
        const auto p = project(
            *e.model, {double(frames[e.source].width - 1) / 2, double(frames[e.source].height - 1) / 2});
        if (p)
            anchor_score[i] = std::hypot(p->x - double(frames[e.target].width - 1) / 2,
                                         p->y - double(frames[e.target].height - 1) / 2) /
                              std::hypot(double(frames[e.target].width), double(frames[e.target].height));
    }
    for (auto disputed : order) {
        if (initial_best.edge_audits[disputed].compatible)
            continue;
        const auto &e = edges[disputed];
        for (auto [endpoint, other] : {std::pair{e.source, e.target}, std::pair{e.target, e.source}}) {
            double score = std::numeric_limits<double>::infinity();
            std::optional<std::array<std::size_t, 2>> selected;
            for (std::size_t a = 0; a < count; ++a)
                for (std::size_t b = a + 1; b < count; ++b) {
                    if (a == endpoint || b == endpoint || a == other || b == other)
                        continue;
                    const auto x = links[endpoint * count + a], y = links[endpoint * count + b],
                               z = links[a * count + b];
                    if (x == absent || y == absent || z == absent ||
                        !initial_best.edge_audits[x].compatible || !initial_best.edge_audits[y].compatible ||
                        !initial_best.edge_audits[z].compatible)
                        continue;
                    const auto proposed_score = anchor_score[x] + anchor_score[y] + anchor_score[z];
                    if (proposed_score < score) {
                        score = proposed_score;
                        selected = {{x, y}};
                    }
                }
            if (selected) {
                const auto old_size = trees.size();
                add(spanning_tree(count, edges, order, absent, disputed, *selected));
                if (trees.size() != old_size)
                    evaluate_tree(trees.back());
            }
        }
    }
    select_best();
    const auto &best = result.hypotheses[result.selected_hypothesis];
    std::vector<std::uint8_t> consistent(edges.size());
    for (std::size_t i = 0; i < edges.size(); ++i)
        consistent[i] = best.edge_audits[i].compatible ? 1 : 0;
    const auto supported_components = components(frames.size(), edges, consistent);
    if (*std::max_element(supported_components.begin(), supported_components.end()) != 0) {
        result.status = "rejected";
        result.rejection_reasons = {"global_support_does_not_connect_every_frame"};
        return result;
    }
    result.cycle_rank = best.compatible_edges - frames.size() + 1;
    if (result.hypothesis_budget_reached && best.compatible_edges < order.size()) {
        result.status = "rejected_budget_limited_conflict";
        result.rejection_reasons = {"unexplored_alternative_trees_with_cycle_conflicts"};
        return result;
    }
    for (std::size_t i = 0; i < result.hypotheses.size(); ++i)
        if (i != result.selected_hypothesis &&
            result.hypotheses[i].compatible_edges == best.compatible_edges &&
            pose_difference(best, result.hypotheses[i], edges, result.eligible_edges) >
                c.maximum_cycle_drift) {
            result.status = "rejected_ambiguous";
            result.rejection_reasons = {"incompatible_equally_supported_pose_hypotheses"};
            return result;
        }
    for (std::size_t i = 0; i < edges.size(); ++i)
        if (consistent[i]) {
            const auto without = components(frames.size(), edges, consistent, i);
            if (*std::max_element(without.begin(), without.end()) != 0)
                result.bridge_edges.push_back(i);
        }
    if (!result.bridge_edges.empty())
        result.warnings.push_back("bridges_without_independent_cycle_support");
    if (best.compatible_edges < order.size())
        result.warnings.push_back("inconsistent_pair_links_excluded");
    if (result.hypothesis_budget_reached)
        result.warnings.push_back("pose_hypothesis_budget_reached");
    for (std::size_t i = 0; i < result.hypotheses.size(); ++i)
        if (i != result.selected_hypothesis &&
            result.hypotheses[i].compatible_edges + 1 == best.compatible_edges &&
            pose_difference(best, result.hypotheses[i], edges, result.eligible_edges) >
                c.maximum_cycle_drift) {
            result.warnings.push_back("small_global_consensus_margin");
            break;
        }
    result.accepted = true;
    result.status = result.warnings.empty() ? "accepted" : "accepted_with_warnings";
    return result;
}
std::span<const Homography> accepted_series_poses(const SeriesGraph &r) {
    if (!r.accepted || r.selected_hypothesis >= r.hypotheses.size())
        throw std::logic_error("Cannot publish rejected series geometry");
    return r.hypotheses[r.selected_hypothesis].to_reference;
}
SeriesAlignment
align_series_geometry(std::span<const RgbImage> images, const SeriesGraphConfig &graph_config,
                      const AdaptiveAlignmentConfig &pair_config,
                      const std::function<void(std::size_t, std::size_t, const SeriesEdge &)> &progress) {
    validate(graph_config);
    validate_alignment_config(pair_config.base);
    if (images.size() < 5 || images.size() > 15)
        throw std::invalid_argument("Series geometry requires 5..15 images");
    SeriesAlignment out;
    std::size_t total_pixels = 0;
    for (const auto &image : images) {
        const auto area = checked_area(image.width, image.height);
        if (area > 8'000'000 || image.pixels.size() != 3 * area || total_pixels + area > 32'000'000)
            throw std::invalid_argument("Series image memory budget exceeded");
        total_pixels += area;
        out.frames.push_back({image.width, image.height});
    }
    const auto total = images.size() * (images.size() - 1) / 2;
    out.pairs.reserve(total);
    out.edges.reserve(total);
    detail::AdaptiveFeatureCache features;
    for (std::size_t a = 0; a < images.size(); ++a)
        for (std::size_t b = a + 1; b < images.size(); ++b) {
            auto pair = features.align(images[a], images[b], pair_config);
            const auto &selected = pair.attempts.at(pair.selected_attempt);
            const auto &stage = selected.alignment.stages.at(selected.alignment.final_stage);
            SeriesEdge edge;
            edge.source = a;
            edge.target = b;
            edge.mandatory_pair_gates_passed = pair.accepted && selected.reliability.mandatory_gates_passed;
            edge.proposal_priority = selected.reliability.geometric_index.value_or(0);
            edge.model = stage.geometry.candidate;
            edge.claims = pair.audit_points;
            out.total_model_samples += pair.total_model_samples;
            out.edges.push_back(std::move(edge));
            out.pairs.push_back(std::move(pair));
            if (progress)
                progress(out.edges.size(), total, out.edges.back());
        }
    out.graph = build_series_graph(out.frames, out.edges, graph_config);
    if (out.graph.accepted) {
        const auto &selected = out.graph.hypotheses[out.graph.selected_hypothesis];
        for (std::size_t i = 0; i < out.edges.size(); ++i)
            if (selected.edge_audits[i].compatible &&
                out.pairs[i].attempts[out.pairs[i].selected_attempt].reliability.level !=
                    ReliabilityLevel::High) {
                out.graph.warnings.push_back("limited_pair_geometric_reliability");
                out.graph.status = "accepted_with_warnings";
                break;
            }
    }
    return out;
}
} // namespace panorama
