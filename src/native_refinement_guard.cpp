#include "panorama/native_refinement_guard.hpp"
#include "panorama/native_window_mean_supplement.hpp"
#include "panorama/rotation_sensor_map.hpp"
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
double error(const NativeGeometryObservation &o, const NativeImageGeometryAudit &audit) {
    const auto &poses = audit.original_poses;
    const auto inverse = invert_homography(poses[o.target]);
    const auto h = inverse ? multiply_homographies(*inverse, poses[o.source]) : std::nullopt;
    const auto back = h ? invert_homography(*h) : std::nullopt;
    const auto map = [&](const Homography &model, std::size_t from, std::size_t to, Point2d p) {
        if(!audit.source_projective_lenses.empty())
            return map_projective_lens_pair(audit.source_projective_lenses[from],audit.source_projective_lenses[to],p);
        if (!audit.source_cameras.empty()) {
            if (!audit.source_deformations.empty()) {
                const auto &source_field = audit.source_deformations[from], &target_field = audit.source_deformations[to];
                return map_rotation_sensor_pair(audit.source_cameras[from], audit.source_cameras[to],
                                                source_field ? &*source_field : nullptr,
                                                target_field ? &*target_field : nullptr, p,
                                                audit.configuration.maximum_inverse_iterations);
            }
            const auto ray = audit.source_cameras[from].original_direction(p);
            return ray ? audit.source_cameras[to].original_coordinate(*ray) : std::nullopt;
        }
        if (!audit.source_meshes.empty()) {
            const auto r = audit.source_meshes[from].original_to_reference(p);
            return r?audit.source_meshes[to].query_reference(*r,audit.configuration.maximum_inverse_iterations).point:std::nullopt;
        }
        if (audit.source_deformations.empty())
            return project(model, p);
        const auto &fields = audit.source_deformations;
        return map_deformed_pair(
            model,
            {audit.original_sizes[from][0], audit.original_sizes[from][1],
             fields[from] ? &*fields[from] : nullptr},
            {audit.original_sizes[to][0], audit.original_sizes[to][1], fields[to] ? &*fields[to] : nullptr,audit.configuration.maximum_inverse_iterations},
            p);
    };
    const auto a = h ? map(*h, o.source, o.target, o.source_point) : std::nullopt,
               b = back ? map(*back, o.target, o.source, o.matched) : std::nullopt;
    if (!a || !b)
        return -1;
    return std::max(std::hypot(a->x - o.matched.x, a->y - o.matched.y),
                    std::hypot(b->x - o.source_point.x, b->y - o.source_point.y));
}
class WindowWitnesses {
  public:
    WindowWitnesses(const NativeImageGeometryAudit &primary, const NativeWindowMeanSupplement *supplement) {
        if (!supplement)
            return;
        entries_ = supplement->attempts;
        std::size_t next = 0;
        for (const auto &e : entries_) {
            require(e.primary_row >= next && e.primary_row < primary.observations.size());
            next = e.primary_row + 1;
            const auto &a = primary.observations[e.primary_row];
            const auto &b = e.observation;
            require(a.eligible && !a.match_valid && a.source == b.source && a.target == b.target &&
                    a.pair == b.pair && a.cell == b.cell && a.reverse == b.reverse &&
                    a.source_point.x == b.source_point.x && a.source_point.y == b.source_point.y &&
                    (!b.match_valid || b.eligible));
        }
    }
    const NativeGeometryObservation &pick(std::size_t index, const NativeGeometryObservation &primary) {
        if (current_ == entries_.size() || entries_[current_].primary_row != index)
            return primary;
        const auto &supplement = entries_[current_++].observation;
        return supplement.match_valid ? supplement : primary;
    }
  private:
    std::span<const NativeWindowMeanMeasurement> entries_;
    std::size_t current_ = 0;
};
} // namespace
NativeRefinementGuard assess_native_refinement(const NativeImageGeometryAudit &base,
                                               const NativeImageGeometryAudit &after,
                                               const NativeWindowMeanSupplement *baseline_supplement,
                                               const NativeWindowMeanSupplement *proposal_supplement) {
    require(base.processing_completed && after.processing_completed &&
            base.configuration == after.configuration && base.columns == after.columns &&
            base.sampling_reference_poses==after.sampling_reference_poses &&
            base.rows == after.rows && base.columns >= 4 && base.rows >= 4 && base.columns <= 32 &&
            base.rows <= 32 && base.columns == base.configuration.columns &&
            base.rows == base.configuration.rows && base.original_pixels == after.original_pixels &&
            base.original_fingerprints == after.original_fingerprints &&
            base.original_sizes == after.original_sizes &&
            base.original_sizes.size() == base.original_fingerprints.size() &&
            base.original_fingerprints.size() >= 2 && base.original_fingerprints.size() <= 15 &&
            base.original_poses.size() == base.original_fingerprints.size() &&
            after.original_poses.size() == base.original_poses.size() && !base.pairs.empty() &&
            base.pairs.size() == after.pairs.size() &&
            base.observations.size() == base.pairs.size() * 2 * base.columns * base.rows &&
            base.observations.size() == after.observations.size());
    for (const auto *audit : {&base, &after}) {
        require(native_camera_snapshot_matches(*audit));
        require(native_projective_lens_snapshot_matches(*audit));
        if(!audit->source_projective_lenses.empty()) {
            require(audit->source_projective_lenses.size()==audit->original_sizes.size()&&audit->source_cameras.empty()&&audit->source_meshes.empty()&&audit->source_deformations.empty());
            for(std::size_t f=0;f<audit->source_projective_lenses.size();++f) {
                const auto &s=audit->source_projective_lenses[f];
                require(s.certificate().injective&&s.homography()==audit->original_poses[f]&&
                        audit->original_sizes[f]==std::array{s.width(),s.height()});
            }
        }
        require(audit->source_cameras.empty() ||
                (audit->source_meshes.empty() &&
                 rotation_camera_pose_context_matches(audit->source_cameras, audit->original_poses)));
        for (std::size_t f = 0; f < audit->source_cameras.size(); ++f) {
            const auto &k = audit->source_cameras[f].intrinsics();
            require(audit->original_sizes[f] == std::array{k.width, k.height});
        }
        require(audit->configuration.sampling == NativePatchSampling::common_footprint
                    ? audit->sampling_reference_poses.size() == audit->original_sizes.size()
                    : audit->sampling_reference_poses.empty());
        require(audit->source_meshes.empty() || (audit->source_meshes.size()==audit->original_sizes.size() && audit->source_deformations.empty()));
        for(std::size_t f=0;f<audit->source_meshes.size();++f)
            require(audit->source_meshes[f].certificate().injective &&
                audit->source_meshes[f].width()==audit->original_sizes[f][0] &&
                audit->source_meshes[f].height()==audit->original_sizes[f][1]);
        require(audit->source_deformations.empty() ||
                audit->source_deformations.size() == audit->original_sizes.size());
        for (const auto &field : audit->source_deformations) {
            if (field && !audit->source_cameras.empty())
                require(certify_rotation_sensor_field(*field));
            else if (field)
                (void)local_displacement(*field, {.5, .5});
        }
    }
    const auto grid = base.columns * base.rows;
    WindowWitnesses baseline_witnesses(base, baseline_supplement), proposal_witnesses(after, proposal_supplement);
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
            const auto &old = baseline_witnesses.pick(i, o);
            const auto &measured = proposal_witnesses.pick(i, p);
            out.missing_matches += old.match_valid && !measured.match_valid;
            if (!old.match_valid)
                continue;
            require(old.eligible && std::isfinite(old.matched.x) && std::isfinite(old.matched.y) &&
                    old.best_distance >= 0 && old.backward_distance >= 0 && old.roundtrip >= 0);
            const auto before = error(old, base), proposed = error(old, after);
            require(before >= 0);
            lost_projection |= proposed < 0;
            out.points.push_back({i, before, proposed});
            out.newly_exceeded_frozen_points += proposed >= 0 &&
                proposed > std::max(before, base.configuration.maximum_p95_drift) + 1e-8;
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
                        !out.missing_matches && !out.regressed_pairs && !out.newly_exceeded_frozen_points;
    out.frozen_targets_nonregressing = !out.points.empty() && !lost_projection &&
        !out.regressed_pairs && !out.newly_exceeded_frozen_points;
    return out;
}
} // namespace panorama
