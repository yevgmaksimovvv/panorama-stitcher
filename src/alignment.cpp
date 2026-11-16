#include "panorama/alignment.hpp"
#include "alignment_engine.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace panorama {
namespace {
GeometryResult geometry(std::span<const AlignmentMatch> matches, const RgbImage &a, const RgbImage &b,
                        const GeometryConfig &config, bool ranked = false) {
    std::vector<PointPair> points;
    std::vector<double> priorities;
    for (const auto &m : matches)
        points.push_back(m.points);
    if (ranked) {
        for (const auto &m : matches)
            priorities.push_back(m.sampling_priority);
        return estimate_pair_geometry_ranked(points, priorities, a.width, a.height, b.width, b.height, config);
    }
    return estimate_pair_geometry(points, a.width, a.height, b.width, b.height, config);
}
std::string_view improvement(const GeometryResult &old, const GeometryResult &next) {
    if (!next.accepted)
        return "geometric_gates_failed";
    if (next.inlier_count < old.inlier_count)
        return "fewer_inliers";
    const auto old_hull = std::min(old.hull_fraction_left, old.hull_fraction_right);
    const auto new_hull = std::min(next.hull_fraction_left, next.hull_fraction_right);
    if (new_hull < .9 * old_hull)
        return "lost_spatial_support";
    if (next.corner_drift_p95 > std::max(.5, 1.25 * old.corner_drift_p95))
        return "worse_corner_stability";
    if (next.support_drift_p95 > std::max(.25, 1.25 * old.support_drift_p95))
        return "worse_support_stability";
    if (next.inlier_count > old.inlier_count || new_hull > 1.05 * old_hull)
        return "expanded_support";
    if (next.corner_drift_p95 < .8 * old.corner_drift_p95 && next.support_drift_p95 < .8 * old.support_drift_p95)
        return "improved_stability";
    return "no_new_support";
}
} // namespace
void validate_alignment_config(const AlignmentConfig &c) {
    validate_oriented_config(c.features);
    validate_match_config(c.descriptors);
    validate_geometry_config(c.geometry);
    validate_guided_config(c.guided);
    if (c.maximum_guided_rounds > 3 || !std::isfinite(c.maximum_corner_drift) || c.maximum_corner_drift <= 0 ||
        c.maximum_corner_drift > 32)
        throw std::invalid_argument("Invalid adaptive alignment limits");
}
PairAlignment align_pair(const RgbImage &a, const RgbImage &b, const AlignmentConfig &c) {
    validate_alignment_config(c);
    if (checked_area(a.width, a.height) > 8'000'000 || checked_area(b.width, b.height) > 8'000'000)
        throw std::invalid_argument("Alignment exceeds input pixel budget");
    const auto gray_a = to_grayscale(a), gray_b = to_grayscale(b);
    auto left = extract_oriented_features(gray_a, c.features), right = extract_oriented_features(gray_b, c.features);
    auto matches = match_oriented_features(left, right, c.descriptors);
    return detail::align_features(a, b, gray_a, gray_b, std::move(left), std::move(right), std::move(matches), c);
}
PairAlignment detail::align_features(const RgbImage &a, const RgbImage &b, const FloatImage &gray_a,
                                     const FloatImage &gray_b, OrientedFeatures left, OrientedFeatures right,
                                     OrientedMatches matches, const AlignmentConfig &c,
                                     std::span<const AnchorQuality> quality_a,
                                     std::span<const AnchorQuality> quality_b) {
    validate_alignment_config(c);
    const bool ranked = !quality_a.empty() || !quality_b.empty();
    if (left.descriptor != c.features.descriptor || right.descriptor != c.features.descriptor)
        throw std::invalid_argument("Alignment features differ from the declared descriptor operator");
    if (ranked && (quality_a.size() != left.groups.size() || quality_b.size() != right.groups.size()))
        throw std::invalid_argument("Anchor-quality count differs from feature groups");
    PairAlignment result;
    result.left = std::move(left);
    result.right = std::move(right);
    result.descriptor_matches = std::move(matches);
    result.left_anchor_quality.assign(quality_a.begin(), quality_a.end());
    result.right_anchor_quality.assign(quality_b.begin(), quality_b.end());
    const auto prior = [&](std::size_t i, std::size_t j) {
        return ranked ? std::sqrt(quality_a[i].sampling_priority * quality_b[j].sampling_priority) : 1.;
    };
    AlignmentStage initial;
    initial.name = "initial_oriented";
    for (const auto &m : result.descriptor_matches.matches) {
        const auto &p = result.left.descriptors[m.left_descriptor];
        const auto &q = result.right.descriptors[m.right_descriptor];
        initial.matches.push_back(
            {m.query_group,
             m.train_group,
             {{p.x, p.y}, {q.x, q.y}},
             m.distance,
             prior(m.query_group, m.train_group) * (ranked ? std::clamp(1 - m.ratio, 0., 1.) : 1.)});
    }
    initial.geometry = geometry(initial.matches, a, b, c.geometry, ranked);
    initial.adopted = initial.geometry.accepted;
    initial.decision = initial.adopted ? "initial_supported_model" : "geometric_gates_failed";
    result.stages.push_back(std::move(initial));
    if (result.stages[0].geometry.accepted)
        for (std::size_t round = 0; round < c.maximum_guided_rounds; ++round) {
            const auto &previous = result.stages[result.final_stage].geometry;
            const auto matches = guided_patch_matches(gray_a, gray_b, result.left.groups, result.right.groups,
                                                      *previous.candidate, c.guided);
            AlignmentStage stage;
            stage.name = "guided_projective";
            for (const auto &m : matches)
                stage.matches.push_back(
                    {m.left_group, m.right_group, m.points, m.distance,
                     prior(m.left_group, m.right_group) *
                         (ranked ? std::clamp(1 - m.distance / c.guided.maximum_distance, .1, 1.) : 1.)});
            stage.geometry = geometry(stage.matches, a, b, c.geometry, ranked);
            stage.decision = improvement(previous, stage.geometry);
            stage.adopted = stage.decision == "expanded_support" || stage.decision == "improved_stability";
            const bool adopted = stage.adopted;
            result.stages.push_back(std::move(stage));
            if (!adopted)
                break;
            result.final_stage = result.stages.size() - 1;
        }
    if (c.robust_geometric_refinement) {
        const auto &previous = result.stages[result.final_stage];
        if (previous.geometry.accepted && previous.geometry.candidate) {
            std::vector<PointPair> frozen, all;
            AlignmentStage proposal;
            proposal.name = "robust_geometric";
            proposal.parent_stage = result.final_stage;
            proposal.matches = previous.matches; // EVERY old match remains, unchanged.
            for (std::size_t i = 0; i < previous.matches.size(); ++i) {
                all.push_back(previous.matches[i].points);
                if (previous.geometry.inliers[i]) {
                    frozen.push_back(previous.matches[i].points);
                    proposal.frozen_fitting_indices.push_back(i);
                }
            }
            if (frozen.size() >= 8) {
                proposal.robust_fit = refine_homography_robust(frozen, *previous.geometry.candidate);
                const auto &fit = *proposal.robust_fit;
                proposal.geometry = assess_pair_geometry_candidate(all, fit.proposed, a.width, a.height,
                                                                     b.width, b.height, c.geometry);
                proposal.adopted = fit.improved && proposal.geometry.accepted &&
                                   proposal.geometry.corner_drift_p95 <= c.maximum_corner_drift;
                proposal.decision = proposal.adopted ? "robust_primary_proposal_all_rows_retained"
                                      : !fit.improved ? "no_robust_fitting_gain"
                                                      : "robust_geometric_gates_failed";
                const auto adopted = proposal.adopted;
                result.stages.push_back(std::move(proposal));
                if (adopted)
                    result.final_stage = result.stages.size() - 1;
            }
        }
    }
    const auto &final = result.stages[result.final_stage].geometry;
    result.rejection_reasons = final.rejection_reasons;
    if (final.accepted && final.corner_drift_p95 > c.maximum_corner_drift)
        result.rejection_reasons.push_back("unstable_extrapolation");
    result.accepted = final.accepted && result.rejection_reasons.empty();
    return result;
}
const Homography &accepted_alignment(const PairAlignment &result) {
    if (!result.accepted || result.final_stage >= result.stages.size() ||
        !result.stages[result.final_stage].geometry.accepted || !result.stages[result.final_stage].geometry.candidate)
        throw std::logic_error("Cannot use rejected alignment as image geometry");
    return *result.stages[result.final_stage].geometry.candidate;
}
} // namespace panorama
