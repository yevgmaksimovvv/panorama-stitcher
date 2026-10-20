#include "panorama/native_refinement_guard.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace panorama {
namespace {
void require(bool ok) {
    if (!ok)
        throw std::invalid_argument("Native refinement guard evidence binding/schema changed");
}
double quantile(std::vector<double> v, unsigned percent) {
    if (v.empty())
        return -1;
    std::sort(v.begin(), v.end());
    return v[(v.size() - 1) * percent / 100];
}
double error(const NativeGeometryObservation &o, std::span<const Homography> poses) {
    const auto inverse = invert_homography(poses[o.target]);
    const auto h = inverse ? multiply_homographies(*inverse, poses[o.source]) : std::nullopt;
    const auto back = h ? invert_homography(*h) : std::nullopt;
    const auto a = h ? project(*h, o.source_point) : std::nullopt,
               b = back ? project(*back, o.matched) : std::nullopt;
    if (!a || !b)
        return -1;
    return std::max(std::hypot(a->x - o.matched.x, a->y - o.matched.y),
                    std::hypot(b->x - o.source_point.x, b->y - o.source_point.y));
}
} // namespace
NativeRefinementGuard assess_native_refinement(const NativeImageGeometryAudit &base,
                                               const NativeImageGeometryAudit &after) {
    require(base.processing_completed && after.processing_completed &&
            base.configuration == after.configuration && base.columns == after.columns &&
            base.rows == after.rows && base.columns >= 4 && base.rows >= 4 && base.columns <= 32 &&
            base.rows <= 32 && base.columns == base.configuration.columns &&
            base.rows == base.configuration.rows && base.original_pixels == after.original_pixels &&
            base.original_fingerprints == after.original_fingerprints &&
            base.original_fingerprints.size() >= 2 && base.original_fingerprints.size() <= 15 &&
            base.original_poses.size() == base.original_fingerprints.size() &&
            after.original_poses.size() == base.original_poses.size() && !base.pairs.empty() &&
            base.pairs.size() == after.pairs.size() &&
            base.observations.size() == base.pairs.size() * 2 * base.columns * base.rows &&
            base.observations.size() == after.observations.size());
    const auto grid = base.columns * base.rows;
    NativeRefinementGuard out;
    bool lost_projection = false;
    for (std::size_t pair = 0; pair < base.pairs.size(); ++pair) {
        const auto &a = base.pairs[pair], &b = after.pairs[pair];
        require(a.first < a.second && a.second < base.original_poses.size() && a.first == b.first &&
                a.second == b.second && a.required == b.required);
        std::vector<double> old_errors, new_errors;
        for (std::size_t offset = 0; offset < 2 * grid; ++offset) {
            const auto i = pair * 2 * grid + offset;
            const auto &o = base.observations[i], &p = after.observations[i];
            const bool reverse = offset >= grid;
            require(
                o.pair == pair && p.pair == pair && o.reverse == reverse && p.reverse == reverse &&
                o.cell == offset % grid && p.cell == o.cell && o.source == (reverse ? a.second : a.first) &&
                o.target == (reverse ? a.first : a.second) && o.source == p.source && o.target == p.target &&
                o.source_point.x == p.source_point.x && o.source_point.y == p.source_point.y &&
                o.source_stddev == p.source_stddev && o.corner_fraction == p.corner_fraction);
            out.missing_eligible += o.eligible && !p.eligible;
            out.missing_matches += o.match_valid && !p.match_valid;
            if (!o.match_valid)
                continue;
            require(o.eligible && std::isfinite(o.matched.x) && std::isfinite(o.matched.y) &&
                    o.best_distance >= 0 && o.backward_distance >= 0 && o.roundtrip >= 0);
            const auto before = error(o, base.original_poses), proposed = error(o, after.original_poses);
            require(before >= 0);
            lost_projection |= proposed < 0;
            out.points.push_back({i, before, proposed});
            old_errors.push_back(before);
            if (proposed >= 0)
                new_errors.push_back(proposed);
        }
        NativeFrozenPair p;
        p.pair = pair;
        p.points = old_errors.size();
        p.median_before = quantile(old_errors, 50);
        p.median_after = quantile(new_errors, 50);
        p.p95_before = quantile(old_errors, 95);
        p.p95_after = quantile(new_errors, 95);
        // Strict numerical equality allowance, not a pixel-quality slack.
        p.regressed =
            p.points && (new_errors.size() != old_errors.size() || p.median_after > p.median_before + 1e-8 ||
                         p.p95_after > p.p95_before + 1e-8);
        out.regressed_pairs += p.regressed;
        out.material_gain |=
            p.points && (p.median_after < p.median_before - 1e-6 || p.p95_after < p.p95_before - 1e-6);
        out.pairs.push_back(p);
    }
    out.nonregressing = !out.points.empty() && !lost_projection && !out.missing_eligible &&
                        !out.missing_matches && !out.regressed_pairs;
    return out;
}
} // namespace panorama
