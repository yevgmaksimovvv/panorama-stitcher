#include "panorama/regional_validation.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace panorama {
namespace {
bool inside(Point2d p, std::size_t w, std::size_t h) {
    return std::isfinite(p.x) && std::isfinite(p.y) && p.x >= 0 && p.y >= 0 && p.x <= w - 1 && p.y <= h - 1;
}
bool shape(const RegionalMotionMap &m) {
    return m.source_width >= 2 && m.source_height >= 2 && m.target_width >= 2 && m.target_height >= 2 &&
           m.columns >= 2 && m.columns <= 16 && m.rows >= 2 && m.rows <= 16 &&
           ((m.omission == SpatialOmission::row && m.partition < m.rows) ||
            (m.omission == SpatialOmission::column && m.partition < m.columns) ||
            (m.omission == SpatialOmission::cell && m.partition < m.rows * m.columns));
}
std::size_t region(const RegionalMotionMap &m, Point2d p) {
    const auto w = m.target_partition ? m.target_width : m.source_width;
    const auto h = m.target_partition ? m.target_height : m.source_height;
    const auto index = [](double value, std::size_t count, std::size_t extent) {
        double scaled = value * count / extent;
        const double nearest = std::round(scaled);
        // Deterministic half-open domains: roundoff at a known grid boundary
        // must not make an exact inverse select both pieces. Only the domain
        // predicate is stabilized, never the returned/projected coordinate.
        if (nearest > 0 && nearest < count && std::abs(value - nearest * extent / count) <= 1e-9)
            scaled = nearest;
        return std::min(count - 1, std::size_t(scaled));
    };
    const auto x = index(p.x, m.columns, w), y = index(p.y, m.rows, h);
    return (m.omission == SpatialOmission::row      ? y
            : m.omission == SpatialOmission::column ? x
                                                    : y * m.columns + x) == m.partition;
}
double quantile(std::vector<double> values, double q) {
    if (values.empty())
        return -1;
    std::sort(values.begin(), values.end());
    return values[std::size_t(std::floor(q * (values.size() - 1)))];
}
void add(RegionalUpdateAudit &out, std::string_view reason) {
    if (std::find(out.reasons.begin(), out.reasons.end(), reason) == out.reasons.end())
        out.reasons.push_back(reason);
}
bool footprint(const Homography &h, std::size_t w, std::size_t height) {
    double sign = 0;
    for (const auto p : {Point2d{0, 0}, Point2d{double(w - 1), 0}, Point2d{double(w - 1), double(height - 1)},
                         Point2d{0, double(height - 1)}}) {
        const auto q = project(h, p);
        const double z = h[6] * p.x + h[7] * p.y + h[8];
        if (!q || (sign && sign * z <= 0) || std::abs(q->x) > 200000 || std::abs(q->y) > 200000)
            return false;
        sign = z;
    }
    return true;
}
std::optional<double> sample(const FloatImage &image, Point2d p) {
    if (!inside(p, image.width(), image.height()))
        return std::nullopt;
    const auto x = std::size_t(p.x), y = std::size_t(p.y);
    const auto xx = std::min(x + 1, image.width() - 1), yy = std::min(y + 1, image.height() - 1);
    return std::lerp(std::lerp(double(image.at(x, y)), double(image.at(xx, y)), p.x - x),
                     std::lerp(double(image.at(x, yy)), double(image.at(xx, yy)), p.x - x), p.y - y);
}
std::optional<CanonicalPatch> mapped_patch(const FloatImage &image, Point2d centre, const AlignmentPointMapping &map,
                                           std::size_t radius, double floor) {
    std::array<double, 81> values{};
    double mean = 0, squared = 0;
    for (std::size_t y = 0; y < 9; ++y)
        for (std::size_t x = 0; x < 9; ++x) {
            const auto q = map({centre.x + (double(x) - 4) * radius / 4, centre.y + (double(y) - 4) * radius / 4});
            const auto value = q ? sample(image, *q) : std::nullopt;
            if (!value)
                return std::nullopt;
            values[9 * y + x] = *value;
            mean += *value;
        }
    mean /= 81;
    for (auto v : values)
        squared += (v - mean) * (v - mean);
    const auto stddev = std::sqrt(squared / 81);
    if (stddev < floor)
        return std::nullopt;
    CanonicalPatch out;
    out.mean = mean;
    out.stddev = stddev;
    for (std::size_t k = 0; k < 81; ++k)
        out.values[k] = float((values[k] - mean) / std::sqrt(squared));
    return out;
}
std::size_t cluster(std::span<const SeriesPatchChange> changes, std::size_t columns, std::size_t rows,
                    SeriesPatchChange wanted) {
    std::vector<std::uint8_t> seen(changes.size());
    std::size_t maximum = 0;
    const auto area = columns * rows;
    for (std::size_t k = 0; k < changes.size(); ++k) {
        if (seen[k] || changes[k] != wanted)
            continue;
        std::vector<std::size_t> queue{k};
        seen[k] = 1;
        for (std::size_t i = 0; i < queue.size(); ++i) {
            const auto n = queue[i], local = n % area;
            const auto x = int(local % columns), y = int(local / columns);
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const auto nx = x + dx, ny = y + dy;
                    if (nx < 0 || ny < 0 || nx >= int(columns) || ny >= int(rows))
                        continue;
                    const auto next = n - local + std::size_t(ny) * columns + std::size_t(nx);
                    if (!seen[next] && changes[next] == wanted) {
                        seen[next] = 1;
                        queue.push_back(next);
                    }
                }
        }
        maximum = std::max(maximum, queue.size());
    }
    return maximum;
}
std::size_t cell(Point2d p, std::size_t w, std::size_t h, std::size_t columns, std::size_t rows) {
    return std::min(rows - 1, std::size_t(p.y * rows / h)) * columns +
           std::min(columns - 1, std::size_t(p.x * columns / w));
}
} // namespace
std::optional<RegionalMotionMap> make_regional_motion(const RegionalGeometrySplit &split, std::size_t aw,
                                                      std::size_t ah, std::size_t bw, std::size_t bh,
                                                      std::size_t columns, std::size_t rows) {
    RegionalMotionMap out;
    out.source_width = aw;
    out.source_height = ah;
    out.target_width = bw;
    out.target_height = bh;
    out.columns = columns;
    out.rows = rows;
    out.omission = split.omission;
    out.partition = split.partition;
    out.target_partition = split.target_partition;
    if (!shape(out) || checked_area(aw, ah) > 8000000 || checked_area(bw, bh) > 8000000)
        return std::nullopt;
    for (std::size_t k = 0; k < 2; ++k) {
        if (!split.full_models[k])
            return std::nullopt;
        for (auto value : *split.full_models[k])
            if (!std::isfinite(value))
                return std::nullopt;
        const auto inverse = invert_homography(*split.full_models[k]);
        if (!inverse || !footprint(*split.full_models[k], aw, ah))
            return std::nullopt;
        out.forward[k] = *split.full_models[k];
        out.inverse[k] = *inverse;
    }
    return out;
}
std::optional<std::size_t> regional_domain_component(const RegionalMotionMap &m, Point2d p) {
    if (!shape(m) || !inside(p, m.target_partition ? m.target_width : m.source_width,
                             m.target_partition ? m.target_height : m.source_height))
        return std::nullopt;
    return region(m, p);
}
std::optional<Point2d> map_regional_point(const RegionalMotionMap &m, Point2d p, bool reverse) {
    if (!shape(m) || !inside(p, reverse ? m.target_width : m.source_width, reverse ? m.target_height : m.source_height))
        return std::nullopt;
    const auto &models = reverse ? m.inverse : m.forward;
    if (reverse == m.target_partition)
        return project(models[region(m, p)], p);
    std::optional<Point2d> answer;
    for (std::size_t k = 0; k < 2; ++k) {
        const auto q = project(models[k], p);
        if (!q || !inside(*q, reverse ? m.source_width : m.target_width, reverse ? m.source_height : m.target_height) ||
            region(m, *q) != k)
            continue;
        if (answer && std::hypot(answer->x - q->x, answer->y - q->y) > 1e-7)
            return std::nullopt;
        answer = q;
    }
    return answer;
}
RegionalUpdateAudit guard_regional_update(const RgbImage &a, const RgbImage &b,
                                          std::span<const AlignmentAuditPoint> common, const Homography &baseline,
                                          const RegionalMotionMap &proposal, const AlignmentConfig &patches,
                                          const SeriesUpdateConfig &c, std::size_t columns, std::size_t rows) {
    validate_alignment_config(patches);
    validate_series_update_config(c);
    if (!shape(proposal) || proposal.source_width != a.width || proposal.source_height != a.height ||
        proposal.target_width != b.width || proposal.target_height != b.height || columns < 2 || columns > 32 ||
        rows < 2 || rows > 32 || a.pixels.size() != 3 * checked_area(a.width, a.height) ||
        b.pixels.size() != 3 * checked_area(b.width, b.height) || checked_area(a.width, a.height) > 8000000 ||
        checked_area(b.width, b.height) > 8000000)
        throw std::invalid_argument("Invalid regional image guard dimensions/budget");
    RegionalUpdateAudit out;
    out.columns = columns;
    out.rows = rows;
    const auto inverse = invert_homography(baseline);
    if (!inverse || !footprint(baseline, a.width, a.height)) {
        out.status = "rejected_regional_update";
        add(out, "invalid_baseline_footprint");
        return out;
    }
    for (std::size_t k = 0; k < 2; ++k) {
        const auto expected = invert_homography(proposal.forward[k]);
        if (!expected || *expected != proposal.inverse[k] || !footprint(proposal.forward[k], a.width, a.height))
            throw std::invalid_argument("Regional map bypassed validated construction");
    }
    const AlignmentPointMapping before_forward = [baseline](Point2d p) { return project(baseline, p); };
    const AlignmentPointMapping before_backward = [inverse](Point2d p) { return project(*inverse, p); };
    const AlignmentPointMapping after_forward = [&proposal](Point2d p) { return map_regional_point(proposal, p); };
    const AlignmentPointMapping after_backward = [&proposal](Point2d p) {
        return map_regional_point(proposal, p, true);
    };
    out.common_before = audit_alignment_mapping(common, before_forward, before_backward, a.width, a.height, b.width,
                                                b.height, c.inlier_threshold);
    out.common_after = audit_alignment_mapping(common, after_forward, after_backward, a.width, a.height, b.width,
                                               b.height, c.inlier_threshold);
    const auto &old = out.common_before, &next = out.common_after;
    if (old.inliers < c.minimum_support || old.hull_left < c.minimum_hull_fraction ||
        old.hull_right < c.minimum_hull_fraction)
        add(out, "insufficient_baseline_raw_support");
    const auto allowance =
        c.support_loss_fraction == 0
            ? 0
            : std::max<std::size_t>(2, std::size_t(std::ceil(c.support_loss_fraction * old.inliers)));
    if (next.inliers < c.minimum_support || next.inliers + allowance < old.inliers)
        add(out, "lost_common_support");
    if (next.hull_left < std::max(c.minimum_hull_fraction, c.hull_retention * old.hull_left) ||
        next.hull_right < std::max(c.minimum_hull_fraction, c.hull_retention * old.hull_right))
        add(out, "lost_common_spatial_coverage");
    std::vector<double> previous, updated, drifts;
    const auto area = columns * rows;
    std::vector<std::size_t> local_old(2 * area), local_new(2 * area);
    for (std::size_t i = 0; i < common.size(); ++i) {
        const auto &p = common[i].points;
        if (old.errors[i] <= c.inlier_threshold) {
            previous.push_back(old.errors[i]);
            updated.push_back(next.errors[i]);
            for (auto k : {cell(p.left, a.width, a.height, columns, rows),
                           area + cell(p.right, b.width, b.height, columns, rows)}) {
                ++local_old[k];
                local_new[k] += next.errors[i] <= c.inlier_threshold;
            }
        }
        if (old.errors[i] <= c.inlier_threshold || next.errors[i] <= c.inlier_threshold) {
            const auto ap = before_forward(p.left), bp = after_forward(p.left);
            const auto aq = before_backward(p.right), bq = after_backward(p.right);
            drifts.push_back(ap && bp && aq && bq ? std::max(std::hypot(ap->x - bp->x, ap->y - bp->y),
                                                             std::hypot(aq->x - bq->x, aq->y - bq->y))
                                                  : std::numeric_limits<double>::infinity());
        }
    }
    out.old_support_p95_before = quantile(previous, .95);
    out.old_support_p95_after = quantile(updated, .95);
    out.model_drift_p95 = quantile(drifts, .95);
    if (!updated.empty() &&
        out.old_support_p95_after > std::max(c.claim_tail_floor, c.claim_tail_ratio * out.old_support_p95_before))
        add(out, "worse_residual_on_original_support");
    if (out.model_drift_p95 < 0 || out.model_drift_p95 > c.maximum_model_drift)
        add(out, "excessive_incremental_model_drift");
    for (std::size_t k = 0; k < local_old.size(); ++k)
        if (local_old[k] >= c.local_support_minimum && 2 * local_new[k] < local_old[k])
            add(out, "lost_local_raw_support");
    for (const auto centre : next.conflict_centres)
        if (std::none_of(old.conflict_centres.begin(), old.conflict_centres.end(),
                         [&](auto p) { return std::hypot(p.x - centre.x, p.y - centre.y) <= 16; }))
            add(out, "new_local_raw_conflict");
    const std::array<FloatImage, 2> gray{gaussian_blur(to_grayscale(a), 1), gaussian_blur(to_grayscale(b), 1)};
    // Group medians/tails by BOTH direction and regional domain. No secondary
    // region can be compensated for by improving a larger primary region.
    std::array<std::vector<double>, 4> group_before, group_after;
    std::array<std::size_t, 4> group_old{}, group_lost{};
    std::vector<double> paired_before, paired_after;
    for (bool reverse : {false, true})
        for (std::size_t y = 1; y <= rows; ++y)
            for (std::size_t x = 1; x <= columns; ++x) {
                const auto &source = gray[reverse ? 1 : 0], &target = gray[reverse ? 0 : 1];
                const Point2d p{double(x) * (source.width() - 1) / (columns + 1),
                                double(y) * (source.height() - 1) / (rows + 1)};
                const auto original = sample_canonical_patch(source, p.x, p.y, 0, patches.guided.patch_radius,
                                                             patches.guided.minimum_stddev);
                const auto mapped_before =
                    original ? mapped_patch(target, p, reverse ? before_backward : before_forward,
                                            patches.guided.patch_radius, patches.guided.minimum_stddev)
                             : std::nullopt;
                const auto mapped_after = original
                                              ? mapped_patch(target, p, reverse ? after_backward : after_forward,
                                                             patches.guided.patch_radius, patches.guided.minimum_stddev)
                                              : std::nullopt;
                const auto distance = [&](const std::optional<CanonicalPatch> &patch) {
                    if (!original || !patch)
                        return -1.;
                    double squared = 0;
                    for (std::size_t k = 0; k < 81; ++k) {
                        const auto d = double(original->values[k]) - patch->values[k];
                        squared += d * d;
                    }
                    return std::sqrt(squared);
                };
                const double before = distance(mapped_before), after = distance(mapped_after);
                out.pixels_before.errors.push_back(before);
                out.pixels_after.errors.push_back(after);
                out.pixels_before.measured += before >= 0;
                out.pixels_after.measured += after >= 0;
                const auto domain = reverse == proposal.target_partition
                                        ? std::optional<Point2d>{p}
                                        : (reverse ? before_backward(p) : before_forward(p));
                const auto dw = proposal.target_partition ? b.width : a.width,
                           dh = proposal.target_partition ? b.height : a.height;
                const auto group =
                    domain && inside(*domain, dw, dh)
                        ? std::optional<std::size_t>{2 * std::size_t(reverse) + region(proposal, *domain)}
                        : std::nullopt;
                SeriesPatchChange change = SeriesPatchChange::unavailable;
                if (before < 0 && after >= 0)
                    change = SeriesPatchChange::newly_observed;
                if (before >= 0) {
                    if (!group)
                        add(out, "unavailable_fixed_regional_domain");
                    else
                        ++group_old[*group];
                    if (after < 0) {
                        change = SeriesPatchChange::lost;
                        ++out.lost_patches;
                        if (group)
                            ++group_lost[*group];
                    } else {
                        paired_before.push_back(before);
                        paired_after.push_back(after);
                        if (group) {
                            group_before[*group].push_back(before);
                            group_after[*group].push_back(after);
                        }
                        change = after > before + std::max(c.local_patch_slack, c.local_patch_relative * before)
                                     ? SeriesPatchChange::regressed
                                 : after + std::max(c.local_patch_slack, c.local_patch_relative * before) < before
                                     ? SeriesPatchChange::improved
                                     : SeriesPatchChange::stable;
                    }
                }
                out.patch_changes.push_back(change);
            }
    out.paired_patches = paired_before.size();
    out.median_before = quantile(paired_before, .5);
    out.median_after = quantile(paired_after, .5);
    out.p95_before = quantile(paired_before, .95);
    out.p95_after = quantile(paired_after, .95);
    const auto image_stats = [&](const std::vector<double> &before, const std::vector<double> &after,
                                 std::size_t old_count, std::size_t lost, bool regional) {
        if (old_count < c.minimum_patches || after.size() < c.minimum_patches)
            add(out, regional ? "insufficient_paired_regional_image_evidence" : "insufficient_paired_image_evidence");
        if (lost > std::size_t(std::floor(c.patch_loss_fraction * old_count)))
            add(out, regional ? "lost_fixed_regional_image_coverage" : "lost_fixed_image_coverage");
        if (after.size() < c.minimum_patches)
            return;
        const auto ma = quantile(before, .5), mb = quantile(after, .5), ta = quantile(before, .95),
                   tb = quantile(after, .95);
        if (mb > std::max(c.patch_median_ratio * ma, ma + c.patch_median_slack))
            add(out, regional ? "worse_regional_image_median" : "worse_paired_image_median");
        if (tb > std::max(c.patch_tail_ratio * ta, ta + c.patch_tail_slack))
            add(out, regional ? "worse_regional_image_tail" : "worse_paired_image_tail");
    };
    image_stats(paired_before, paired_after, out.pixels_before.measured, out.lost_patches, false);
    for (std::size_t g = 0; g < 4; ++g)
        image_stats(group_before[g], group_after[g], group_old[g], group_lost[g], true);
    out.largest_regression_cluster = cluster(out.patch_changes, columns, rows, SeriesPatchChange::regressed);
    out.largest_lost_cluster = cluster(out.patch_changes, columns, rows, SeriesPatchChange::lost);
    if (out.largest_regression_cluster >= c.regression_cluster_minimum)
        add(out, "local_image_regression");
    if (out.largest_lost_cluster >= c.lost_cluster_minimum)
        add(out, "lost_local_image_region");
    out.material_gain = (out.median_after + c.minimum_patch_median_gain < .9 * out.median_before &&
                         out.p95_after <= std::max(1.05 * out.p95_before, out.p95_before + .01)) ||
                        next.inliers >= old.inliers + 4 ||
                        std::min(next.hull_left, next.hull_right) > 1.05 * std::min(old.hull_left, old.hull_right) ||
                        (!previous.empty() && out.old_support_p95_after + .05 < .8 * out.old_support_p95_before) ||
                        next.conflict_centres.size() < old.conflict_centres.size();
    for (auto *evidence : {&out.pixels_before, &out.pixels_after}) {
        std::vector<double> measured;
        for (auto e : evidence->errors)
            if (e >= 0)
                measured.push_back(e);
        evidence->median_error = quantile(measured, .5);
        evidence->p95_error = quantile(measured, .95);
    }
    out.safe_update = out.reasons.empty();
    out.adoptable_update = out.safe_update && out.material_gain;
    out.status = !out.safe_update    ? "rejected_regional_update"
                 : out.material_gain ? "guarded_regional_proposal"
                                     : "no_material_gain";
    return out;
}
} // namespace panorama
