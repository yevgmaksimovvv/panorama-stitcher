#include "panorama/adaptive_alignment.hpp"
#include "panorama/detail/adaptive_feature_cache.hpp"
#include "alignment_engine.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace panorama {
namespace {
void validate(const AdaptiveAlignmentConfig &c) {
    validate_alignment_config(c.base);
    validate_source_quality_config(c.anchor_quality);
    if (c.maximum_attempts < 1 || c.maximum_attempts > 3 || c.richer_detections < 4 || c.richer_detections > 1000 ||
        c.validation_columns < 2 || c.validation_rows < 2 || c.validation_columns > 32 || c.validation_rows > 32)
        throw std::invalid_argument("Invalid adaptive alignment budget");
}
double quantile(std::vector<double> v, double q) {
    if (v.empty())
        return -1;
    std::sort(v.begin(), v.end());
    return v[static_cast<std::size_t>(std::floor(q * (v.size() - 1)))];
}
const GeometryResult &final_geometry(const AdaptiveAlignmentAttempt &a) {
    if (a.alignment.stages.empty() || a.alignment.final_stage >= a.alignment.stages.size())
        throw std::invalid_argument("Invalid adaptive attempt stages");
    return a.alignment.stages[a.alignment.final_stage].geometry;
}
bool eligible(const AdaptiveAlignmentAttempt &a) {
    return a.alignment.accepted && final_geometry(a).accepted && a.reliability.mandatory_gates_passed;
}
std::string_view improvement(const AdaptiveAlignmentAttempt &old, const AdaptiveAlignmentAttempt &next) {
    const auto &a = old.audit;
    const auto &b = next.audit;
    const auto &ga = final_geometry(old);
    const auto &gb = final_geometry(next);
    bool image_gain = false;
    if (old.patches.measured >= 8) {
        if (next.patches.measured * 10 < old.patches.measured * 9)
            return "lost_fixed_patch_validation";
        std::vector<double> before, after;
        for (std::size_t i = 0; i < old.patches.errors.size(); ++i)
            if (old.patches.errors[i] >= 0 && next.patches.errors[i] >= 0) {
                before.push_back(old.patches.errors[i]);
                after.push_back(next.patches.errors[i]);
            }
        if (before.size() >= 8) {
            const double bm = quantile(before, .5), am = quantile(after, .5), bp = quantile(before, .95),
                         ap = quantile(after, .95);
            if (am > std::max(bm * 1.05, bm + .01) || ap > std::max(bp * 1.25, bp + .02))
                return "worse_fixed_patch_validation";
            image_gain = am < .9 * bm && ap <= std::max(bp * 1.05, bp + .01);
        }
    }
    if (b.conflict_centres.size() > a.conflict_centres.size())
        return "more_common_local_conflicts";
    const bool fewer_conflicts = b.conflict_centres.size() < a.conflict_centres.size();
    const auto loss_allowance = (fewer_conflicts || image_gain)
                                    ? std::max<std::size_t>(2, static_cast<std::size_t>(std::ceil(.05 * a.inliers)))
                                    : 0;
    if (b.inliers + loss_allowance < a.inliers)
        return "lost_common_support";
    if (std::min(b.hull_left, b.hull_right) < .9 * std::min(a.hull_left, a.hull_right))
        return "lost_common_coverage";
    if (a.inliers && b.p95_error > std::max({1., 1.25 * a.p95_error, a.p95_error + (image_gain ? .75 : 0.)}))
        return "worse_common_residual";
    if (gb.support_drift_p95 > std::max(.5, 1.5 * ga.support_drift_p95) ||
        gb.corner_drift_p95 > std::max(1., 1.5 * ga.corner_drift_p95))
        return "worse_model_stability";
    if (fewer_conflicts)
        return "fewer_common_local_conflicts";
    if (b.inliers >= a.inliers + 4)
        return "expanded_common_support";
    if (std::min(b.hull_left, b.hull_right) > 1.05 * std::min(a.hull_left, a.hull_right))
        return "expanded_common_coverage";
    if (a.inliers && b.p95_error + .05 < .8 * a.p95_error)
        return "improved_common_residual";
    if (image_gain)
        return "improved_fixed_patch_validation";
    return "no_material_gain";
}
bool improves(std::string_view d) {
    return d == "fewer_common_local_conflicts" || d == "expanded_common_support" || d == "expanded_common_coverage" ||
           d == "improved_common_residual" || d == "improved_fixed_patch_validation";
}
double disagreement(const AdaptiveAlignmentAttempt &a, const AdaptiveAlignmentAttempt &b,
                    std::span<const AlignmentAuditPoint> points, double threshold) {
    const auto &ha = final_geometry(a).candidate, &hb = final_geometry(b).candidate;
    if (!ha || !hb)
        return 0;
    const auto ia = invert_homography(*ha), ib = invert_homography(*hb);
    if (!ia || !ib)
        return std::numeric_limits<double>::infinity();
    std::vector<double> values;
    for (std::size_t i = 0; i < points.size(); ++i)
        if (a.audit.errors[i] <= threshold || b.audit.errors[i] <= threshold) {
            const auto &p = points[i].points;
            const auto pa = project(*ha, p.left), pb = project(*hb, p.left), qa = project(*ia, p.right),
                       qb = project(*ib, p.right);
            values.push_back(pa && pb && qa && qb ? std::max(std::hypot(pa->x - pb->x, pa->y - pb->y),
                                                             std::hypot(qa->x - qb->x, qa->y - qb->y))
                                                  : std::numeric_limits<double>::infinity());
        }
    return quantile(values, .95);
}
AlignmentPatchEvidence patch_evidence(const FloatImage &a, const FloatImage &b,
                                      std::span<const AlignmentValidationLocation> locations,
                                      const std::optional<Homography> &h,
                                      std::span<const std::optional<CanonicalPatch>> source_patches,
                                      const AlignmentConfig &c) {
    AlignmentPatchEvidence out;
    out.errors.resize(locations.size(), -1);
    if (!h)
        return out;
    const auto inverse = invert_homography(*h);
    if (!inverse)
        return out;
    std::vector<double> valid;
    for (std::size_t i = 0; i < locations.size(); ++i) {
        if (!source_patches[i])
            continue;
        const auto &location = locations[i];
        const auto &model = location.reverse ? *inverse : *h;
        const auto predicted = project(model, location.centre);
        if (!predicted)
            continue;
        const auto target = sample_projective_patch(location.reverse ? a : b, model, location.centre, *predicted,
                                                    c.guided.patch_radius, c.guided.minimum_stddev);
        if (!target)
            continue;
        double squared = 0;
        for (std::size_t k = 0; k < 81; ++k) {
            const double d = double(source_patches[i]->values[k]) - target->values[k];
            squared += d * d;
        }
        out.errors[i] = std::sqrt(squared);
        valid.push_back(out.errors[i]);
    }
    out.measured = valid.size();
    out.median_error = quantile(valid, .5);
    out.p95_error = quantile(valid, .95);
    return out;
}
} // namespace
void validate_adaptive_alignment_config(const AdaptiveAlignmentConfig &config) { validate(config); }
void decide_adaptive_alignment(AdaptivePairAlignment &out, std::size_t aw, std::size_t ah, std::size_t bw,
                               std::size_t bh, const AdaptiveAlignmentConfig &c) {
    out.accepted = false;
    out.status = "not_processed";
    validate(c);
    if (out.attempts.empty() || out.attempts.size() > c.maximum_attempts)
        throw std::invalid_argument("Adaptive attempt count exceeded");
    if (out.validation_locations.size() > 2 * c.validation_columns * c.validation_rows)
        throw std::invalid_argument("Adaptive validation grid budget exceeded");
    for (const auto &v : out.validation_locations) {
        const auto w = v.reverse ? bw : aw, h = v.reverse ? bh : ah;
        if (!std::isfinite(v.centre.x) || !std::isfinite(v.centre.y) || v.centre.x < 0 || v.centre.y < 0 ||
            v.centre.x > w - 1 || v.centre.y > h - 1)
            throw std::invalid_argument("Adaptive validation location outside image");
    }
    out.audit_points.clear();
    out.rejection_reasons.clear();
    out.warnings.clear();
    out.total_model_samples = 0;
    out.worst_case_model_samples =
        c.maximum_attempts * (1 + c.base.maximum_guided_rounds + std::size_t(c.base.robust_geometric_refinement)) *
        2 * c.base.geometry.maximum_iterations;
    for (std::size_t i = 0; i < out.attempts.size(); ++i) {
        auto &a = out.attempts[i];
        validate_alignment_config(a.config);
        if (a.config.geometry != c.base.geometry || a.config.maximum_corner_drift != c.base.maximum_corner_drift ||
            a.config.maximum_guided_rounds != c.base.maximum_guided_rounds ||
            a.config.robust_geometric_refinement != c.base.robust_geometric_refinement)
            throw std::invalid_argument("Adaptive profiles may not alter geometric gates or budgets");
        (void)final_geometry(a);
        if (a.alignment.stages.size() > 1 + c.base.maximum_guided_rounds +
                                            std::size_t(c.base.robust_geometric_refinement))
            throw std::invalid_argument("Adaptive geometry-stage budget exceeded");
        if (a.patches.errors.size() != out.validation_locations.size())
            throw std::invalid_argument("Adaptive patch evidence dimensions differ");
        std::vector<double> patch_values;
        for (auto e : a.patches.errors) {
            if (!std::isfinite(e) || (e < 0 && e != -1))
                throw std::invalid_argument("Invalid adaptive patch evidence");
            if (e >= 0)
                patch_values.push_back(e);
        }
        a.patches.measured = patch_values.size();
        a.patches.median_error = quantile(patch_values, .5);
        a.patches.p95_error = quantile(patch_values, .95);
        if (a.alignment.stages.front().matches.size() > 1000)
            throw std::invalid_argument("Adaptive initial-match budget exceeded");
        for (const auto &s : a.alignment.stages)
            out.total_model_samples += s.geometry.iterations + s.geometry.secondary_iterations;
        for (const auto &m : a.alignment.stages.front().matches) {
            auto found = out.audit_points.end();
            for (auto it = out.audit_points.begin(); it != out.audit_points.end(); ++it)
                if (std::hypot(it->points.left.x - m.points.left.x, it->points.left.y - m.points.left.y) <= 1e-9 &&
                    std::hypot(it->points.right.x - m.points.right.x, it->points.right.y - m.points.right.y) <= 1e-9) {
                    found = it;
                    break;
                }
            if (found == out.audit_points.end())
                out.audit_points.push_back({m.points, static_cast<std::uint8_t>(1U << i)});
            else
                found->seen_attempts |= static_cast<std::uint8_t>(1U << i);
        }
    }
    if (out.audit_points.size() > 3000 || out.total_model_samples > out.worst_case_model_samples)
        throw std::invalid_argument("Adaptive work budget exceeded");
    std::vector<std::size_t> candidates;
    for (std::size_t i = 0; i < out.attempts.size(); ++i) {
        auto &a = out.attempts[i];
        a.reliability = assess_pair_reliability(a.alignment, aw, ah, bw, bh, a.config, c.reliability);
        a.audit = audit_alignment_model(out.audit_points, final_geometry(a).candidate, aw, ah, bw, bh,
                                        c.base.geometry.inlier_threshold);
        a.decision = eligible(a) ? "eligible" : "mandatory_geometry_failed";
        if (eligible(a))
            candidates.push_back(i);
    }
    out.selected_attempt = 0;
    out.accepted = !candidates.empty();
    if (candidates.empty()) {
        for (std::size_t i = 1; i < out.attempts.size(); ++i)
            if (out.attempts[i].audit.inliers > out.attempts[out.selected_attempt].audit.inliers)
                out.selected_attempt = i;
        out.status = "rejected";
        out.rejection_reasons = {"no_supported_attempt"};
        return;
    }
    out.selected_attempt = candidates.front();
    const auto first_supported = out.selected_attempt;
    out.attempts[out.selected_attempt].decision = "first_supported_attempt";
    for (auto index : candidates)
        if (index != out.selected_attempt) {
            auto &next = out.attempts[index];
            const auto relative_to_first = improvement(out.attempts[first_supported], next);
            if (!improves(relative_to_first)) {
                next.decision = relative_to_first;
                continue;
            }
            next.decision = improvement(out.attempts[out.selected_attempt], next);
            if (improves(next.decision))
                out.selected_attempt = index;
        }
    const auto &selected = out.attempts[out.selected_attempt];
    for (auto index : candidates)
        if (index != out.selected_attempt) {
            const auto &other = out.attempts[index];
            if (other.audit.inliers < .85 * selected.audit.inliers)
                continue;
            const bool clearly_worse_image = selected.patches.measured >= 8 && other.patches.measured >= 8 &&
                                             other.patches.median_error > std::max(selected.patches.median_error * 1.15,
                                                                                   selected.patches.median_error + .02);
            if (!clearly_worse_image &&
                disagreement(selected, other, out.audit_points, c.base.geometry.inlier_threshold) > 4) {
                out.accepted = false;
                out.status = "rejected_ambiguous";
                out.rejection_reasons = {"incompatible_supported_models"};
                return;
            }
        }
    if (!selected.audit.conflict_centres.empty())
        out.warnings.push_back("common_local_model_conflict");
    if (selected.audit.inlier_ratio < c.base.geometry.minimum_inlier_ratio)
        out.warnings.push_back("low_common_claim_agreement");
    if (selected.reliability.level != ReliabilityLevel::High)
        out.warnings.push_back("limited_geometric_reliability");
    if (selected.patches.measured < 8)
        out.warnings.push_back("insufficient_fixed_patch_validation");
    else if (selected.patches.median_error > c.base.guided.maximum_distance)
        out.warnings.push_back("weak_fixed_patch_agreement");
    const auto &g = final_geometry(selected);
    if (g.uniform_stop_target && !g.uniform_stop_quota_met)
        out.warnings.push_back("uniform_stop_quota_unmet");
    out.status = out.warnings.empty() ? "accepted" : "accepted_with_warnings";
}
const OrientedFeatures &detail::AdaptiveFeatureCache::get(const RgbImage &frame, const FloatImage &gray, Pass pass,
                                                           const OrientedConfig &config, OrientedFeatures &scratch) {
    // The address distinguishes separate slots, even for identical frames.
    // Recheck the contents in case a progress callback replaced a frame.
    const auto fingerprint = limit_ ? rgb8_fingerprint(frame) : 0;
    for (const auto &entry : entries_)
        if (entry.frame == &frame && entry.pass == pass && entry.fingerprint == fingerprint && entry.config == config)
            return entry.features;

    scratch = extract_oriented_features(gray, config);
    // At most two profiles for each of the 15 supported series frames.
    if (!limit_ || entries_.size() == 30)
        return scratch;
    const auto storage = []<class T>(const std::vector<T> &v) { return v.capacity() * sizeof(T); };
    Entry candidate{&frame, fingerprint, pass, config, {}};
    const auto bytes = sizeof(Entry) + storage(candidate.config.scales) + storage(scratch.groups) +
                       storage(scratch.detections) + storage(scratch.descriptors) + storage(scratch.rejected) +
                       storage(scratch.pyramid);
    if (bytes > limit_ - retained_)
        return scratch;
    candidate.features = std::move(scratch);
    entries_.push_back(std::move(candidate));
    retained_ += bytes;
    return entries_.back().features;
}
AdaptivePairAlignment align_pair_adaptive(const RgbImage &a, const RgbImage &b, const AdaptiveAlignmentConfig &c) {
    return detail::AdaptiveFeatureCache(0).align(a, b, c);
}
AdaptivePairAlignment detail::AdaptiveFeatureCache::align(const RgbImage &a, const RgbImage &b,
                                                          const AdaptiveAlignmentConfig &c) {
    validate(c);
    if (checked_area(a.width, a.height) > 8'000'000 || checked_area(b.width, b.height) > 8'000'000)
        throw std::invalid_argument("Adaptive input pixel budget exceeded");
    const auto gray_a = to_grayscale(a), gray_b = to_grayscale(b), smooth_a = gaussian_blur(gray_a, 1),
               smooth_b = gaussian_blur(gray_b, 1);
    AdaptivePairAlignment out;
    for (bool reverse : {false, true}) {
        const auto w = reverse ? b.width : a.width, h = reverse ? b.height : a.height;
        for (std::size_t y = 1; y <= c.validation_rows; ++y)
            for (std::size_t x = 1; x <= c.validation_columns; ++x)
                out.validation_locations.push_back(
                    {{double(x) * (w - 1) / (c.validation_columns + 1), double(y) * (h - 1) / (c.validation_rows + 1)},
                     reverse});
    }
    std::vector<std::optional<CanonicalPatch>> source_patches;
    for (const auto &v : out.validation_locations)
        source_patches.push_back(sample_canonical_patch(v.reverse ? smooth_b : smooth_a, v.centre.x, v.centre.y, 0,
                                                        c.base.guided.patch_radius, c.base.guided.minimum_stddev));
    OrientedFeatures base_a, base_b;
    const auto &left = get(a, gray_a, Pass::base, c.base.features, base_a);
    const auto &right = get(b, gray_b, Pass::base, c.base.features, base_b);
    auto matches = match_oriented_features(left, right, c.base.descriptors);
    const auto add = [&](std::string_view strategy, const AlignmentConfig &config, const OrientedFeatures &l,
                         const OrientedFeatures &r, const OrientedMatches &m, std::span<const AnchorQuality> qa = {},
                         std::span<const AnchorQuality> qb = {}) {
        AdaptiveAlignmentAttempt attempt;
        attempt.strategy = strategy;
        attempt.config = config;
        attempt.alignment = detail::align_features(a, b, gray_a, gray_b, l, r, m, config, qa, qb);
        attempt.patches = patch_evidence(smooth_a, smooth_b, out.validation_locations,
                                         final_geometry(attempt).candidate, source_patches, c.base);
        out.attempts.push_back(std::move(attempt));
    };
    add("legacy", c.base, left, right, matches);
    const auto sufficient_range = [&](const FloatImage &f) {
        const auto [lo, hi] = std::minmax_element(f.pixels().begin(), f.pixels().end());
        return *hi - *lo >= c.base.features.minimum_stddev;
    };
    const auto minimum_side = 2 * c.base.features.patch_radius + 1;
    const bool support_missing = std::min({a.width, a.height, b.width, b.height}) < minimum_side;
    if (c.maximum_attempts == 1 || support_missing || !sufficient_range(gray_a) || !sufficient_range(gray_b)) {
        out.stop_reason = c.maximum_attempts == 1 ? "attempt_budget_exhausted"
                                                  : (support_missing ? "insufficient_descriptor_support"
                                                                     : "insufficient_descriptor_contrast");
        decide_adaptive_alignment(out, a.width, a.height, b.width, b.height, c);
        return out;
    }
    const auto qa = analyze_anchor_frame(a, c.anchor_quality), qb = analyze_anchor_frame(b, c.anchor_quality);
    auto pa = sample_anchor_quality(qa, left.groups), pb = sample_anchor_quality(qb, right.groups);
    add("quality_mixed", c.base, left, right, matches, pa, pb);
    decide_adaptive_alignment(out, a.width, a.height, b.width, b.height, c);
    if (c.maximum_attempts == 2 || (out.accepted && out.warnings.empty())) {
        out.stop_reason = c.maximum_attempts == 2 ? "attempt_budget_exhausted" : "no_richer_retry_needed";
        return out;
    }
    auto richer = c.base;
    richer.features.maximum_detections = std::max(c.richer_detections, c.base.features.maximum_detections);
    richer.features.minimum_stddev =
        std::max(richer.features.minimum_stddev * .5, std::numeric_limits<double>::denorm_min());
    richer.guided.minimum_stddev = std::min(richer.guided.minimum_stddev, richer.features.minimum_stddev);
    if (richer.features.scales.size() < 4 && richer.features.scales.back() < 2.8284271247461903)
        richer.features.scales.push_back(2.8284271247461903);
    OrientedFeatures retry_a, retry_b;
    const auto &rl = get(a, gray_a, Pass::richer, richer.features, retry_a);
    const auto &rr = get(b, gray_b, Pass::richer, richer.features, retry_b);
    auto rm = match_oriented_features(rl, rr, richer.descriptors);
    pa = sample_anchor_quality(qa, rl.groups);
    pb = sample_anchor_quality(qb, rr.groups);
    add("richer_quality", richer, rl, rr, rm, pa, pb);
    out.stop_reason = "attempt_budget_exhausted";
    decide_adaptive_alignment(out, a.width, a.height, b.width, b.height, c);
    return out;
}
PairAlignment selected_alignment_view(const AdaptivePairAlignment &r) {
    if (r.attempts.empty() || r.selected_attempt >= r.attempts.size())
        throw std::invalid_argument("Invalid adaptive selection");
    auto selected = r.attempts[r.selected_attempt].alignment;
    if (!r.accepted) {
        selected.accepted = false;
        for (auto reason : r.rejection_reasons)
            selected.rejection_reasons.push_back(reason);
    }
    return selected;
}
const Homography &accepted_adaptive_alignment(const AdaptivePairAlignment &r) {
    if (!r.accepted || r.selected_attempt >= r.attempts.size())
        throw std::logic_error("Cannot compose a rejected adaptive alignment");
    return accepted_alignment(r.attempts[r.selected_attempt].alignment);
}
} // namespace panorama
