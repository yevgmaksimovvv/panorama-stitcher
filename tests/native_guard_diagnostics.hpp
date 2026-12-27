#pragma once
#include "panorama/native_refinement_guard.hpp"
#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace verification::native_guard {
struct Pair {
    std::size_t missing_eligible = 0, missing_matches = 0, lost_projections = 0, exceeded = 0;
    bool median_regressed = false, tail_regressed = false, median_gain = false, tail_gain = false;
};
struct Report {
    std::vector<Pair> pairs;
    std::string first_failure;
    std::string first_frozen_failure;
};

// Independent accounting for the unsupplemented guards used by series registration.
// Mirror the numerical tolerances here and check the totals against the real guard.
// Losing a frozen projection is not a measured displacement.
inline Report inspect(const panorama::NativeImageGeometryAudit &base,
                      const panorama::NativeImageGeometryAudit &after,
                      const panorama::NativeRefinementGuard &guard) {
    constexpr double epsilon = 1e-8, gain = 1e-6;
    Report result;
    result.pairs.resize(guard.pairs.size());
    for (std::size_t i = 0; i < base.observations.size(); ++i) {
        const auto &a = base.observations[i], &b = after.observations.at(i);
        auto &pair = result.pairs.at(a.pair);
        pair.missing_eligible += a.eligible && !b.eligible;
        pair.missing_matches += a.match_valid && !b.match_valid;
    }
    for (const auto &point : guard.points) {
        auto &pair = result.pairs.at(base.observations.at(point.observation).pair);
        if (point.error_after < 0) ++pair.lost_projections;
        else pair.exceeded += point.error_after >
                              std::max(point.error_before, base.configuration.maximum_p95_drift) + epsilon;
    }
    std::size_t eligible = 0, matches = 0, exceeded = 0, regressed = 0;
    bool gained = false;
    std::string projection, support, match, regression, limit;
    const auto note = [](std::string &reason, bool failed, std::string_view gate, std::size_t pair) {
        if (failed && reason.empty()) reason = std::string(gate) + ":" + std::to_string(pair);
    };
    for (const auto &p : guard.pairs) {
        auto &pair = result.pairs.at(p.pair);
        eligible += pair.missing_eligible;
        matches += pair.missing_matches;
        exceeded += pair.exceeded;
        pair.median_regressed = p.points && p.median_after > p.median_before + epsilon;
        pair.tail_regressed = p.points && p.p95_after > p.p95_before + epsilon;
        // A missing projection may leave -1 in both after statistics. Retain the
        // raw decision for parity but never label that sentinel as a measured gain.
        const bool median_gain = p.points && p.median_after < p.median_before - gain;
        const bool tail_gain = p.points && p.p95_after < p.p95_before - gain;
        gained |= median_gain || tail_gain;
        pair.median_gain = p.median_after >= 0 && median_gain;
        pair.tail_gain = p.p95_after >= 0 && tail_gain;
        if (p.regressed != (pair.lost_projections || pair.median_regressed || pair.tail_regressed))
            throw std::logic_error("Native pair diagnostics disagree with guard");
        regressed += p.regressed;
        note(projection, pair.lost_projections, "lost_projection", p.pair);
        note(support, pair.missing_eligible, "missing_eligible", p.pair);
        note(match, pair.missing_matches, "missing_matches", p.pair);
        note(regression, p.regressed, "regression", p.pair);
        note(limit, pair.exceeded, "frozen_point_exceeded", p.pair);
    }
    // Guard clause order, then pair order within each clause.
    if (guard.points.empty()) projection = "no_observation";
    for (const auto &reason : {projection, support, match, regression, limit})
        if (result.first_failure.empty()) result.first_failure = reason;
    for (const auto &reason : {projection, regression, limit})
        if (result.first_frozen_failure.empty()) result.first_frozen_failure = reason;
    if (eligible != guard.missing_eligible || matches != guard.missing_matches ||
        exceeded != guard.newly_exceeded_frozen_points || regressed != guard.regressed_pairs ||
        gained != guard.material_gain || result.first_failure.empty() != guard.nonregressing ||
        result.first_frozen_failure.empty() != guard.frozen_targets_nonregressing)
        throw std::logic_error("Native diagnostics disagree with guard totals");
    if (result.first_failure.empty() && !gained) result.first_failure = "no_material_gain";
    return result;
}
} // namespace verification::native_guard
