#include "panorama/series_update_guard.hpp"
#include "panorama/series_surface.hpp"
#include "panorama/detail/sorted_sample.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
namespace panorama {
namespace {
void add(std::vector<std::string_view> &reasons, std::string_view reason) {
    if (std::find(reasons.begin(), reasons.end(), reason) == reasons.end())
        reasons.push_back(reason);
}
bool range(double v, double low, double high) { return std::isfinite(v) && v >= low && v <= high; }
void validate(const SeriesUpdateConfig &c) {
    if (c.minimum_support < 8 || c.minimum_support > 1000 || c.minimum_patches < 8 ||
        c.minimum_patches > 2048 || c.local_support_minimum < 2 || c.local_support_minimum > 100 ||
        c.regression_cluster_minimum < 2 || c.regression_cluster_minimum > 64 || c.lost_cluster_minimum < 2 ||
        c.lost_cluster_minimum > 64 || !range(c.inlier_threshold, .01, 10) ||
        !range(c.support_loss_fraction, 0, .1) || !range(c.hull_retention, .8, 1) ||
        !range(c.minimum_hull_fraction, 1e-9, 1) || !range(c.claim_tail_floor, 0, c.inlier_threshold) ||
        !range(c.claim_tail_ratio, 1, 1.5) || !range(c.maximum_model_drift, .01, 8) ||
        !range(c.patch_loss_fraction, 0, .1) || !range(c.patch_median_ratio, 1, 1.2) ||
        !range(c.patch_median_slack, 0, .05) || !range(c.patch_tail_ratio, 1, 1.5) ||
        !range(c.patch_tail_slack, 0, .05) || !range(c.local_patch_slack, .01, .25) ||
        !range(c.local_patch_relative, 0, .5) || !range(c.minimum_patch_median_gain, 1e-6, .05))
        throw std::invalid_argument("Invalid incremental series guard configuration");
}
bool footprint(std::span<const SeriesFrame> frames, std::span<const Homography> poses, std::size_t reference,
               std::span<const std::optional<LocalDeformation>> fields) {
    const auto inverse = invert_homography(poses[reference]);
    if (!inverse)
        return false;
    for (std::size_t i = 0; i < frames.size(); ++i) {
        const auto h = multiply_homographies(*inverse, poses[i]);
        if (!h || !invert_homography(*h))
            return false;
        if (!fields.empty() && fields[i] && !deformed_series_surface_bounds(frames[i], *h, {}, &*fields[i]))
            return false;
        double sign = 0;
        for (const auto p : {Point2d{0, 0}, Point2d{double(frames[i].width - 1), 0},
                             Point2d{double(frames[i].width - 1), double(frames[i].height - 1)},
                             Point2d{0, double(frames[i].height - 1)}}) {
            const double w = (*h)[6] * p.x + (*h)[7] * p.y + (*h)[8];
            const auto q = project(*h, p);
            if (!q || (sign && sign * w <= 0) || std::abs(q->x) > 200000 || std::abs(q->y) > 200000)
                return false;
            sign = w;
        }
    }
    return true;
}
std::optional<Homography> pair_model(std::span<const Homography> poses, const SeriesEdge &e) {
    const auto inverse = invert_homography(poses[e.target]);
    return inverse ? multiply_homographies(*inverse, poses[e.source]) : std::nullopt;
}
std::size_t cell(Point2d p, SeriesFrame f, std::size_t columns, std::size_t rows) {
    return std::min(rows - 1, std::size_t(p.y * rows / f.height)) * columns +
           std::min(columns - 1, std::size_t(p.x * columns / f.width));
}
std::size_t largest_cluster(std::span<const SeriesPatchChange> values, std::size_t columns, std::size_t rows,
                            SeriesPatchChange wanted) {
    std::vector<std::uint8_t> seen(values.size());
    std::size_t largest = 0;
    const auto area = columns * rows;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (seen[i] || values[i] != wanted)
            continue;
        std::vector<std::size_t> queue{i};
        seen[i] = 1;
        for (std::size_t head = 0; head < queue.size(); ++head) {
            const auto k = queue[head], local = k % area, x = local % columns, y = local / columns;
            const auto visit = [&](std::size_t next) {
                if (!seen[next] && values[next] == wanted) {
                    seen[next] = 1;
                    queue.push_back(next);
                }
            };
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const auto nx = int(x) + dx, ny = int(y) + dy;
                    if (nx >= 0 && ny >= 0 && nx < int(columns) && ny < int(rows))
                        visit(k - local + std::size_t(ny) * columns + std::size_t(nx));
                }
        }
        largest = std::max(largest, queue.size());
    }
    return largest;
}
void inspect_pixels(SeriesUpdateEdgeAudit &audit, std::span<const double> before,
                    std::span<const double> after, std::size_t columns, std::size_t rows,
                    const SeriesUpdateConfig &c) {
    std::vector<double> a, b;
    for (std::size_t i = 0; i < before.size(); ++i) {
        const auto old = before[i], next = after[i];
        audit.patches_before += old >= 0;
        audit.patches_after += next >= 0;
        SeriesPatchChange change = SeriesPatchChange::unavailable;
        if (old < 0 && next >= 0)
            change = SeriesPatchChange::newly_observed;
        if (old >= 0 && next < 0) {
            change = SeriesPatchChange::lost;
            ++audit.lost_patches;
        }
        if (old >= 0 && next >= 0) {
            a.push_back(old);
            b.push_back(next);
            change = next > old + std::max(c.local_patch_slack, c.local_patch_relative * old)
                         ? SeriesPatchChange::regressed
                     : next + std::max(c.local_patch_slack, c.local_patch_relative * old) < old
                         ? SeriesPatchChange::improved
                         : SeriesPatchChange::stable;
        }
        audit.patch_changes.push_back(change);
    }
    const detail::SortedSample old_patches(std::move(a)), new_patches(std::move(b));
    audit.paired_patches = old_patches.size();
    audit.patch_median_before = old_patches.lower(.5, -1);
    audit.patch_median_after = new_patches.lower(.5, -1);
    audit.patch_p95_before = old_patches.lower(.95, -1);
    audit.patch_p95_after = new_patches.lower(.95, -1);
    if (audit.patches_before < c.minimum_patches || audit.paired_patches < c.minimum_patches)
        add(audit.rejection_reasons, "insufficient_paired_image_evidence");
    if (audit.lost_patches > std::size_t(std::floor(c.patch_loss_fraction * audit.patches_before)))
        add(audit.rejection_reasons, "lost_fixed_image_coverage");
    audit.largest_lost_cluster = largest_cluster(audit.patch_changes, columns, rows, SeriesPatchChange::lost);
    audit.largest_regression_cluster =
        largest_cluster(audit.patch_changes, columns, rows, SeriesPatchChange::regressed);
    if (audit.largest_lost_cluster >= c.lost_cluster_minimum)
        add(audit.rejection_reasons, "lost_local_image_region");
    if (audit.largest_regression_cluster >= c.regression_cluster_minimum)
        add(audit.rejection_reasons, "local_image_regression");
    if (audit.paired_patches < c.minimum_patches)
        return;
    if (audit.patch_median_after > std::max(c.patch_median_ratio * audit.patch_median_before,
                                            audit.patch_median_before + c.patch_median_slack))
        add(audit.rejection_reasons, "worse_paired_image_median");
    if (audit.patch_p95_after >
        std::max(c.patch_tail_ratio * audit.patch_p95_before, audit.patch_p95_before + c.patch_tail_slack))
        add(audit.rejection_reasons, "worse_paired_image_tail");
    audit.material_gain =
        audit.patch_median_after + c.minimum_patch_median_gain < .9 * audit.patch_median_before &&
        audit.patch_p95_after <= std::max(1.05 * audit.patch_p95_before, audit.patch_p95_before + .01);
}
} // namespace
void validate_series_update_config(const SeriesUpdateConfig &config) { validate(config); }
SeriesUpdateGuard
assess_series_update(std::span<const SeriesFrame> frames, std::span<const SeriesEdge> edges,
                     std::span<const std::uint8_t> eligible, std::span<const std::uint8_t> protected_edges,
                     std::span<const Homography> baseline, std::span<const Homography> proposal,
                     const SeriesImageEvidence &pixels, std::size_t reference, const SeriesUpdateConfig &c,
                     std::span<const std::optional<LocalDeformation>> baseline_fields,
                     std::span<const std::optional<LocalDeformation>> proposal_fields) {
    validate(c);
    const auto n = frames.size(), columns = pixels.columns, rows = pixels.rows;
    if (n < 2 || n > 15 || baseline.size() != n || proposal.size() != n || reference >= n ||
        edges.size() > n * (n - 1) / 2 || eligible.size() != edges.size() ||
        protected_edges.size() != edges.size() || columns < 2 || columns > 32 || rows < 2 || rows > 32 ||
        pixels.hypotheses.size() != 2 || pixels.hypotheses[0].size() != edges.size() ||
        pixels.hypotheses[1].size() != edges.size() ||
        (!baseline_fields.empty() && baseline_fields.size() != n) ||
        (!proposal_fields.empty() && proposal_fields.size() != n))
        throw std::invalid_argument("Invalid series update guard dimensions/budget");
    for (const auto fields : {baseline_fields, proposal_fields}) {
        if (fields.empty())
            continue;
        if (fields[reference])
            throw std::invalid_argument("Update guard reference field must be identity");
        for (const auto &field : fields)
            if (field)
                (void)local_displacement(*field, {.5, .5});
    }
    for (const auto &f : frames)
        if (f.width < 2 || f.height < 2 || checked_area(f.width, f.height) > 8000000)
            throw std::invalid_argument("Invalid guarded frame");
    std::size_t total_claims = 0;
    std::vector<std::pair<std::size_t, std::size_t>> pairs;
    std::vector<std::uint8_t> connected(n);
    connected[reference] = 1;
    for (std::size_t i = 0; i < edges.size(); ++i) {
        const auto &e = edges[i];
        if (e.source >= n || e.target >= n || e.source == e.target || eligible[i] > 1 ||
            protected_edges[i] > eligible[i] || (eligible[i] && !e.mandatory_pair_gates_passed) ||
            e.claims.size() > 3000)
            throw std::invalid_argument("Invalid guarded edge or mask");
        const std::pair<std::size_t, std::size_t> pair = std::minmax(e.source, e.target);
        if (std::find(pairs.begin(), pairs.end(), pair) != pairs.end())
            throw std::invalid_argument("Duplicate guarded edge");
        pairs.push_back(pair);
        total_claims += e.claims.size();
        if (total_claims > 100000)
            throw std::invalid_argument("Guard common-pool budget exceeded");
        // Validate even ignored claims. No weighted or metadata-based pruning.
        (void)audit_alignment_model(e.claims, std::nullopt, frames[e.source].width, frames[e.source].height,
                                    frames[e.target].width, frames[e.target].height, c.inlier_threshold);
        for (const auto &hypothesis : pixels.hypotheses) {
            const auto &values = hypothesis[i].errors;
            if (values.size() != 2 * columns * rows)
                throw std::invalid_argument("Guard image locations differ");
            for (auto v : values)
                if (!std::isfinite(v) || (v != -1 && (v < 0 || v > 2.000001)))
                    throw std::invalid_argument("Invalid fixed image distance");
        }
    }
    SeriesUpdateGuard out;
    out.columns = columns;
    out.rows = rows;
    out.edges.resize(edges.size());
    for (std::size_t pass = 0; pass < n; ++pass)
        for (std::size_t i = 0; i < edges.size(); ++i)
            if (protected_edges[i] && (connected[edges[i].source] || connected[edges[i].target]))
                connected[edges[i].source] = connected[edges[i].target] = 1;
    if (std::find(connected.begin(), connected.end(), 0) != connected.end())
        add(out.rejection_reasons, "protected_graph_disconnected");
    if (!footprint(frames, baseline, reference, baseline_fields))
        add(out.rejection_reasons, "invalid_baseline_footprint");
    if (!footprint(frames, proposal, reference, proposal_fields))
        add(out.rejection_reasons, "invalid_proposal_footprint");
    if (std::find(out.rejection_reasons.begin(), out.rejection_reasons.end(), "invalid_baseline_footprint") !=
            out.rejection_reasons.end() ||
        std::find(out.rejection_reasons.begin(), out.rejection_reasons.end(), "invalid_proposal_footprint") !=
            out.rejection_reasons.end()) {
        out.status = "rejected_incremental_update";
        return out;
    }
    for (std::size_t i = 0; i < edges.size(); ++i) {
        auto &r = out.edges[i];
        const auto &e = edges[i];
        const auto a = pair_model(baseline, e), b = pair_model(proposal, e);
        const auto ia = a ? invert_homography(*a) : std::nullopt,
                   ib = b ? invert_homography(*b) : std::nullopt;
        const auto mapping =
            [&](const std::optional<Homography> &h, std::size_t from, std::size_t to,
                std::span<const std::optional<LocalDeformation>> fields) -> AlignmentPointMapping {
            if (!h)
                return {};
            const auto field = [&](std::size_t f) {
                return !fields.empty() && fields[f] ? &*fields[f] : nullptr;
            };
            return [h = *h, source = DeformedImageMap{frames[from].width, frames[from].height, field(from)},
                    target = DeformedImageMap{frames[to].width, frames[to].height, field(to)}](Point2d p) {
                return map_deformed_pair(h, source, target, p);
            };
        };
        const auto af = mapping(a, e.source, e.target, baseline_fields),
                   ar = mapping(ia, e.target, e.source, baseline_fields),
                   bf = mapping(b, e.source, e.target, proposal_fields),
                   br = mapping(ib, e.target, e.source, proposal_fields);
        r.before =
            audit_alignment_mapping(e.claims, af, ar, frames[e.source].width, frames[e.source].height,
                                    frames[e.target].width, frames[e.target].height, c.inlier_threshold);
        r.after =
            audit_alignment_mapping(e.claims, bf, br, frames[e.source].width, frames[e.source].height,
                                    frames[e.target].width, frames[e.target].height, c.inlier_threshold);
        if (eligible[i])
            inspect_pixels(r, pixels.hypotheses[0][i].errors, pixels.hypotheses[1][i].errors, columns, rows,
                           c);
        if (protected_edges[i]) {
            if (!r.before.model_available || r.before.inliers < c.minimum_support ||
                r.before.hull_left < c.minimum_hull_fraction || r.before.hull_right < c.minimum_hull_fraction)
                add(r.rejection_reasons, "insufficient_baseline_raw_support");
            const auto allowance =
                c.support_loss_fraction == 0
                    ? 0
                    : std::max<std::size_t>(
                          2, std::size_t(std::ceil(c.support_loss_fraction * r.before.inliers)));
            if (!r.after.model_available || r.after.inliers < c.minimum_support ||
                r.after.inliers + allowance < r.before.inliers)
                add(r.rejection_reasons, "lost_common_support");
            if (r.after.hull_left <
                    std::max(c.minimum_hull_fraction, c.hull_retention * r.before.hull_left) ||
                r.after.hull_right <
                    std::max(c.minimum_hull_fraction, c.hull_retention * r.before.hull_right))
                add(r.rejection_reasons, "lost_common_spatial_coverage");
            std::vector<double> old_errors, new_errors, drifts;
            r.local_support_before.resize(2 * columns * rows);
            r.local_support_after.resize(2 * columns * rows);
            for (std::size_t j = 0; j < e.claims.size(); ++j) {
                const auto &p = e.claims[j].points;
                if (r.before.errors[j] <= c.inlier_threshold) {
                    old_errors.push_back(r.before.errors[j]);
                    new_errors.push_back(r.after.errors[j]);
                    for (auto k : {cell(p.left, frames[e.source], columns, rows),
                                   columns * rows + cell(p.right, frames[e.target], columns, rows)}) {
                        ++r.local_support_before[k];
                        r.local_support_after[k] += r.after.errors[j] <= c.inlier_threshold;
                    }
                }
                if (r.before.errors[j] <= c.inlier_threshold || r.after.errors[j] <= c.inlier_threshold) {
                    const auto ap = af ? af(p.left) : std::nullopt, bp = bf ? bf(p.left) : std::nullopt;
                    const auto aq = ar ? ar(p.right) : std::nullopt, bq = br ? br(p.right) : std::nullopt;
                    drifts.push_back(ap && bp && aq && bq ? std::max(std::hypot(ap->x - bp->x, ap->y - bp->y),
                                                                     std::hypot(aq->x - bq->x, aq->y - bq->y))
                                                          : std::numeric_limits<double>::infinity());
                }
            }
            const bool has_old_support = !old_errors.empty();
            r.old_support_p95_before = detail::SortedSample(std::move(old_errors)).lower(.95, -1);
            r.old_support_p95_after = detail::SortedSample(std::move(new_errors)).lower(.95, -1);
            r.model_drift_p95 = detail::SortedSample(std::move(drifts)).lower(.95, -1);
            if (has_old_support &&
                r.old_support_p95_after >
                    std::max(c.claim_tail_floor, c.claim_tail_ratio * r.old_support_p95_before))
                add(r.rejection_reasons, "worse_residual_on_original_support");
            if (r.model_drift_p95 < 0 || r.model_drift_p95 > c.maximum_model_drift)
                add(r.rejection_reasons, "excessive_incremental_model_drift");
            for (std::size_t k = 0; k < r.local_support_before.size(); ++k)
                if (r.local_support_before[k] >= c.local_support_minimum &&
                    2 * r.local_support_after[k] < r.local_support_before[k])
                    add(r.rejection_reasons, "lost_local_raw_support");
            for (const auto centre : r.after.conflict_centres)
                if (std::none_of(r.before.conflict_centres.begin(), r.before.conflict_centres.end(),
                                 [&](auto p) { return std::hypot(p.x - centre.x, p.y - centre.y) <= 16; })) {
                    r.new_conflict_centres.push_back(centre);
                    add(r.rejection_reasons, "new_local_raw_conflict");
                }
            r.material_gain =
                r.material_gain || r.after.inliers >= r.before.inliers + 4 ||
                std::min(r.after.hull_left, r.after.hull_right) >
                    1.05 * std::min(r.before.hull_left, r.before.hull_right) ||
                (has_old_support && r.old_support_p95_after + .05 < .8 * r.old_support_p95_before) ||
                r.after.conflict_centres.size() < r.before.conflict_centres.size();
        }
        if (!r.rejection_reasons.empty())
            add(out.rejection_reasons, "edge_update_rejected");
        out.material_gain = out.material_gain || r.material_gain;
    }
    out.safe_update = out.rejection_reasons.empty();
    out.adoptable_update = out.safe_update && out.material_gain;
    out.status = !out.safe_update    ? "rejected_incremental_update"
                 : out.material_gain ? "guarded_update_proposal"
                                     : "no_material_gain";
    return out;
}
SeriesUpdateGuard guard_series_update(std::span<const RgbImage> images, std::span<const SeriesEdge> edges,
                                      std::span<const std::uint8_t> eligible,
                                      std::span<const std::uint8_t> protected_edges,
                                      std::span<const Homography> baseline,
                                      std::span<const Homography> proposal, std::size_t reference,
                                      const SeriesUpdateConfig &config, const AlignmentConfig &patches,
                                      std::size_t columns, std::size_t rows,
                                      std::span<const std::optional<LocalDeformation>> baseline_fields,
                                      std::span<const std::optional<LocalDeformation>> proposal_fields) {
    validate(config);
    SeriesGraph graph;
    graph.eligible_edges.assign(eligible.begin(), eligible.end());
    SeriesPoseHypothesis a, b;
    a.to_reference.assign(baseline.begin(), baseline.end());
    b.to_reference.assign(proposal.begin(), proposal.end());
    graph.hypotheses = {a, b};
    std::vector<std::optional<LocalDeformation>> fields;
    if (!baseline_fields.empty() || !proposal_fields.empty()) {
        if ((!baseline_fields.empty() && baseline_fields.size() != images.size()) ||
            (!proposal_fields.empty() && proposal_fields.size() != images.size()))
            throw std::invalid_argument("Guard source deformation dimensions differ");
        fields.resize(2 * images.size());
        if (!baseline_fields.empty())
            std::copy(baseline_fields.begin(), baseline_fields.end(), fields.begin());
        if (!proposal_fields.empty())
            std::copy(proposal_fields.begin(), proposal_fields.end(), fields.begin() + images.size());
    }
    const auto pixels = evaluate_series_images(images, edges, graph, patches, columns, rows, fields);
    std::vector<SeriesFrame> frames;
    for (const auto &image : images)
        frames.push_back({image.width, image.height});
    return assess_series_update(frames, edges, eligible, protected_edges, baseline, proposal, pixels,
                                reference, config, baseline_fields, proposal_fields);
}
} // namespace panorama
