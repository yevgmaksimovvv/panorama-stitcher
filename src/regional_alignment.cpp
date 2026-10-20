#include "panorama/regional_alignment.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace panorama {
namespace {
void merge(std::vector<AlignmentAuditPoint> &out, const AlignmentAuditPoint &p) {
    for (auto &old : out)
        if (std::hypot(old.points.left.x - p.points.left.x, old.points.left.y - p.points.left.y) <= 1e-9 &&
            std::hypot(old.points.right.x - p.points.right.x, old.points.right.y - p.points.right.y) <=
                1e-9) {
            old.seen_attempts |= p.seen_attempts;
            return;
        }
    out.push_back(p);
}
double separation(const RegionalPairCandidate &first, const RegionalPairCandidate &second,
                  std::span<const AlignmentAuditPoint> claims, double threshold) {
    const auto &a = *first.motion, &b = *second.motion;
    std::vector<double> values;
    for (std::size_t i = 0; i < claims.size(); ++i) {
        if (first.update->common_after.errors[i] > threshold &&
            second.update->common_after.errors[i] > threshold)
            continue;
        const auto &p = claims[i];
        const auto ap = map_regional_point(a, p.points.left), bp = map_regional_point(b, p.points.left);
        const auto aq = map_regional_point(a, p.points.right, true),
                   bq = map_regional_point(b, p.points.right, true);
        if (!ap || !bp || !aq || !bq) {
            values.push_back(std::numeric_limits<double>::infinity());
            continue;
        }
        values.push_back(
            std::max(std::hypot(ap->x - bp->x, ap->y - bp->y), std::hypot(aq->x - bq->x, aq->y - bq->y)));
    }
    if (values.size() < 8)
        return std::numeric_limits<double>::infinity();
    std::sort(values.begin(), values.end());
    return values[std::size_t(.95 * (values.size() - 1))];
}
} // namespace
void validate_regional_pair_config(const RegionalPairConfig &c, const AlignmentConfig &base) {
    validate_alignment_config(base);
    validate_series_update_config(c.update);
    if (c.maximum_candidates < 1 || c.maximum_candidates > 64 || c.validation_columns < 2 ||
        c.validation_columns > 32 || c.validation_rows < 2 || c.validation_rows > 32 ||
        c.comparison.columns != c.spatial.columns || c.comparison.rows != c.spatial.rows ||
        c.comparison.geometric_error_threshold != base.geometry.inlier_threshold ||
        c.update.inlier_threshold != base.geometry.inlier_threshold ||
        c.update.minimum_support < base.geometry.minimum_inliers ||
        c.update.minimum_hull_fraction < base.geometry.minimum_hull_fraction ||
        c.update.maximum_model_drift > base.geometry.maximum_support_drift)
        throw std::invalid_argument("Regional pair controller budgets or geometry gates differ");
    // Invoke the modules' input-independent validators without inventing data.
    (void)audit_spatial_geometry({}, {}, 64, 64, 64, 64, c.spatial);
    (void)audit_regional_geometry({}, {}, 64, 64, 64, 64, c.comparison);
}
RegionalPairAlignment refine_pair_regional(const RgbImage &a, const RgbImage &b, PairAlignment baseline,
                                           const AlignmentConfig &base, const RegionalPairConfig &config,
                                           std::span<const AlignmentAuditPoint> additional) {
    validate_regional_pair_config(config, base);
    for (const auto *image : {&a, &b}) {
        const auto area = checked_area(image->width, image->height);
        if (image->width < 2 || image->height < 2 || area > 8000000 || image->pixels.size() != 3 * area)
            throw std::invalid_argument("Regional pair image dimensions/buffer invalid");
    }
    if (baseline.stages.empty() || baseline.final_stage >= baseline.stages.size() || additional.size() > 3000)
        throw std::invalid_argument("Regional pair baseline or common pool invalid");
    RegionalPairAlignment out;
    out.baseline = std::move(baseline);
    out.baseline_config = base;
    if (out.baseline.stages.front().matches.size() > 1000)
        throw std::invalid_argument("Regional pair initial descriptor budget exceeded");
    for (const auto &p : out.baseline.stages.front().matches)
        merge(out.common, {p.points, 1});
    for (const auto &p : additional)
        merge(out.common, p);
    // Validate all coordinates, even when the initial alignment was refused.
    (void)audit_alignment_model(out.common, std::nullopt, a.width, a.height, b.width, b.height);
    if (!out.baseline.accepted) {
        out.status = "rejected_global_baseline";
        return out;
    }
    const auto &selected = out.baseline.stages[out.baseline.final_stage];
    if (!selected.geometry.accepted || !selected.geometry.candidate ||
        selected.geometry.inliers.size() != selected.matches.size() ||
        selected.geometry.errors.size() != selected.matches.size())
        throw std::invalid_argument("Malformed accepted regional baseline");
    const auto reliability =
        assess_pair_reliability(out.baseline, a.width, a.height, b.width, b.height, base);
    if (!reliability.mandatory_gates_passed) {
        out.status = "rejected_baseline_geometry_gates";
        return out;
    }
    out.geometry_supported = true;
    for (std::size_t i = 0; i < reliability.points.size(); ++i) {
        const auto &p = reliability.points[i];
        out.points.push_back(p.points);
        bool previous_support = false;
        if (selected.robust_fit && selected.parent_stage) {
            const auto &parent = out.baseline.stages.at(*selected.parent_stage);
            if (parent.matches.size() != selected.matches.size() ||
                parent.matches.size() > reliability.points.size())
                throw std::logic_error("Robust regional discovery lost inherited observations");
            if (i < parent.matches.size())
                previous_support = parent.geometry.inliers.at(i);
        }
        // Robust dominant-plane fitting must not hide a competing local motion.
        out.original_support.push_back(p.inlier || previous_support);
    }
    out.spatial = audit_spatial_geometry(out.points, out.original_support, a.width, a.height, b.width,
                                         b.height, config.spatial);
    for (std::size_t i = 0; i < out.spatial.folds.size(); ++i) {
        const auto &f = out.spatial.folds[i];
        if (f.measured && f.heldout_indices.size() >= 8 && f.training_p95 <= base.geometry.inlier_threshold &&
            f.heldout_fit_p95 > base.geometry.inlier_threshold && f.heldout_fit_p95 > f.heldout_full_p95 + .5)
            out.triggers.push_back(i);
    }
    if (out.triggers.empty()) {
        out.status = "global_geometry_no_spatial_trigger";
        return out;
    }
    out.comparison = audit_regional_geometry(out.points, out.original_support, a.width, a.height, b.width,
                                             b.height, config.comparison);
    std::vector<std::pair<double, std::size_t>> ranked;
    for (std::size_t i = 0; i < out.comparison.splits.size(); ++i) {
        const auto &s = out.comparison.splits[i];
        if (!s.conditional_gain || !s.dominant_region || !s.full_models[*s.dominant_region] ||
            !s.full_footprint_supported[0] || !s.full_footprint_supported[1])
            continue;
        double score = 0;
        for (std::size_t region = 0; region < 2; ++region) {
            if (!std::all_of(s.crossfit.begin(), s.crossfit.end(),
                             [&](const auto &f) { return f.material_gain[region]; }))
                continue;
            double minimum = 1;
            for (const auto &f : s.crossfit)
                minimum = std::min(minimum, 1 - f.regional_stats[region].mean_huber_cost /
                                                    f.global_stats[region].mean_huber_cost);
            score = std::max(score, minimum);
        }
        ranked.push_back({score, i});
    }
    std::stable_sort(ranked.begin(), ranked.end(),
                     [](const auto &x, const auto &y) { return x.first > y.first; });
    out.ranked_candidates = ranked.size();
    std::vector<PointPair> stage_points;
    for (const auto &m : selected.matches)
        stage_points.push_back(m.points);
    for (std::size_t trial = 0; trial < std::min(config.maximum_candidates, ranked.size()); ++trial) {
        RegionalPairCandidate candidate;
        candidate.split = ranked[trial].second;
        const auto &split = out.comparison.splits[candidate.split];
        candidate.primary_region = *split.dominant_region;
        candidate.primary_geometry =
            assess_pair_geometry_candidate(stage_points, *split.full_models[candidate.primary_region],
                                           a.width, a.height, b.width, b.height, base.geometry);
        const auto &g = candidate.primary_geometry;
        out.native_secondary_samples += g.secondary_iterations;
        if (!g.accepted || g.corner_drift_p95 > base.maximum_corner_drift)
            candidate.decision = "native_geometry_failed";
        else if (g.support_drift_p95 > std::max(.5, 1.5 * selected.geometry.support_drift_p95) ||
                 g.corner_drift_p95 > std::max(1., 1.5 * selected.geometry.corner_drift_p95))
            candidate.decision = "worse_relative_native_stability";
        else {
            candidate.motion = make_regional_motion(split, a.width, a.height, b.width, b.height,
                                                    config.comparison.columns, config.comparison.rows);
            if (!candidate.motion)
                candidate.decision = "invalid_motion_domain";
            else {
                candidate.update = guard_regional_update(a, b, out.common, *selected.geometry.candidate,
                                                         *candidate.motion, base, config.update,
                                                         config.validation_columns, config.validation_rows);
                candidate.supported = candidate.update->safe_update && candidate.update->material_gain &&
                                      candidate.update->adoptable_update && candidate.update->reasons.empty();
                candidate.decision =
                    candidate.supported ? "supported_typed_motion" : "relative_common_or_image_guard_failed";
            }
        }
        out.candidates.push_back(std::move(candidate));
    }
    if (ranked.size() > config.maximum_candidates) {
        out.geometry_supported = false;
        out.status = "rejected_regional_budget_incomplete";
        out.warnings.push_back("unassessed_conditionally_supported_regional_candidates");
        return out;
    }
    for (std::size_t i = 0; i < out.candidates.size(); ++i)
        if (out.candidates[i].supported) {
            for (std::size_t j = 0; j < i; ++j)
                if (out.candidates[j].supported &&
                    separation(out.candidates[j], out.candidates[i], out.common,
                               base.geometry.inlier_threshold) > config.update.maximum_model_drift) {
                    out.selected_candidate.reset();
                    out.geometry_supported = false;
                    out.status = "rejected_regional_ambiguity";
                    out.warnings.push_back("incompatible_supported_regional_models");
                    return out;
                }
            // All candidates first pass the same noncompensating baseline
            // gates. Among mutually compatible survivors use image evidence,
            // then original-support residual; no reference/fixture ID enters.
            if (!out.selected_candidate ||
                out.candidates[i].update->median_after <
                    out.candidates[*out.selected_candidate].update->median_after ||
                (out.candidates[i].update->median_after ==
                     out.candidates[*out.selected_candidate].update->median_after &&
                 out.candidates[i].update->old_support_p95_after <
                     out.candidates[*out.selected_candidate].update->old_support_p95_after))
                out.selected_candidate = i;
        }
    out.status = out.selected_candidate ? "geometry_supported_multiple_motions"
                                        : "global_geometry_no_guarded_regional_gain";
    if (out.selected_candidate)
        out.warnings.push_back("single_homography_composition_and_series_pose_export_forbidden");
    return out;
}
RegionalPairAlignment align_pair_regional(const RgbImage &a, const RgbImage &b, const AlignmentConfig &base,
                                          const RegionalPairConfig &config) {
    validate_regional_pair_config(config, base);
    return refine_pair_regional(a, b, align_pair(a, b, base), base, config);
}
const RegionalMotionMap &accepted_regional_motion(const RegionalPairAlignment &r) {
    if (!r.geometry_supported || !r.selected_candidate || *r.selected_candidate >= r.candidates.size() ||
        r.ranked_candidates != r.candidates.size())
        throw std::logic_error("No accepted multiple-motion pair geometry");
    const auto &c = r.candidates[*r.selected_candidate];
    if (!c.supported || !c.motion || !c.update || !c.primary_geometry.accepted ||
        !c.update->adoptable_update || !c.update->safe_update || !c.update->reasons.empty())
        throw std::logic_error("Unvalidated regional motion cannot be used for registration");
    return *c.motion;
}
const Homography &accepted_regional_global(const RegionalPairAlignment &r) {
    if (!r.geometry_supported || r.selected_candidate)
        throw std::logic_error("A refused or multiple-motion result cannot escape as one H");
    return accepted_alignment(r.baseline);
}
RegistrationViews regional_registration_views(const RgbImage &a, const RgbImage &b,
                                              const RegionalPairAlignment &r) {
    if (!r.selected_candidate)
        return registration_views(a, b, accepted_regional_global(r));
    const auto &m = accepted_regional_motion(r);
    if (m.source_width != a.width || m.source_height != a.height || m.target_width != b.width ||
        m.target_height != b.height)
        throw std::invalid_argument("Regional registration image dimensions differ");
    return registration_views_mapping(a, b, [&m](Point2d p) { return map_regional_point(m, p, true); });
}
} // namespace panorama
