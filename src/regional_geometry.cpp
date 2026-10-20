#include "panorama/regional_geometry.hpp"
#include "panorama/image.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>
#include <utility>
namespace panorama {
namespace {
double hull(std::vector<Point2d> p, std::size_t w, std::size_t h) {
    std::sort(p.begin(), p.end(), [](auto a, auto b) { return std::tie(a.x, a.y) < std::tie(b.x, b.y); });
    p.erase(std::unique(p.begin(), p.end(), [](auto a, auto b) { return a.x == b.x && a.y == b.y; }), p.end());
    if (p.size() < 3)
        return 0;
    const auto cross = [](auto a, auto b, auto c) { return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x); };
    std::vector<Point2d> boundary;
    for (auto q : p) {
        while (boundary.size() > 1 && cross(boundary[boundary.size() - 2], boundary.back(), q) <= 0)
            boundary.pop_back();
        boundary.push_back(q);
    }
    const auto lower = boundary.size();
    for (auto i = p.rbegin() + 1; i != p.rend(); ++i) {
        while (boundary.size() > lower && cross(boundary[boundary.size() - 2], boundary.back(), *i) <= 0)
            boundary.pop_back();
        boundary.push_back(*i);
    }
    boundary.pop_back();
    long double area = 0;
    for (std::size_t i = 0; i < boundary.size(); ++i) {
        const auto a = boundary[i], b = boundary[(i + 1) % boundary.size()];
        area += static_cast<long double>(a.x) * b.y - static_cast<long double>(a.y) * b.x;
    }
    return double(std::abs(area) / (2.L * w * h));
}
bool footprint(const Homography &h, std::size_t w, std::size_t height) {
    double sign = 0;
    for (auto p : {Point2d{0, 0}, Point2d{double(w - 1), 0}, Point2d{double(w - 1), double(height - 1)},
                   Point2d{0, double(height - 1)}}) {
        const auto q = project(h, p);
        const double divisor = h[6] * p.x + h[7] * p.y + h[8];
        if (!q || (sign && sign * divisor <= 0) || std::abs(q->x) > 200000 || std::abs(q->y) > 200000)
            return false;
        sign = divisor;
    }
    return true;
}
RegionalErrorStats statistics(const std::vector<double> &errors, double huber) {
    RegionalErrorStats s;
    if (errors.empty() ||
        std::any_of(errors.begin(), errors.end(), [](double e) { return !std::isfinite(e) || e < 0; }))
        return s;
    auto sorted = errors;
    std::sort(sorted.begin(), sorted.end());
    s.samples = errors.size();
    s.median = sorted[std::size_t(.5 * (sorted.size() - 1))];
    s.p95 = sorted[std::size_t(.95 * (sorted.size() - 1))];
    double sum = 0;
    for (auto e : errors)
        sum += e <= huber ? .5 * e * e : huber * (e - .5 * huber);
    s.mean_huber_cost = sum / errors.size();
    return s;
}
std::size_t cluster(std::span<const PointPair> points, std::span<const std::size_t> regressed, bool target,
                    std::size_t w, std::size_t h, std::size_t columns, std::size_t rows) {
    std::vector<std::size_t> counts(columns * rows);
    for (auto i : regressed) {
        const auto p = target ? points[i].right : points[i].left;
        const auto x = std::min(columns - 1, std::size_t(p.x * columns / w)),
                   y = std::min(rows - 1, std::size_t(p.y * rows / h));
        ++counts[y * columns + x];
    }
    std::vector<std::uint8_t> visited(counts.size());
    std::size_t largest = 0;
    for (std::size_t start = 0; start < counts.size(); ++start) {
        if (!counts[start] || visited[start])
            continue;
        std::vector<std::size_t> pending{start};
        visited[start] = 1;
        std::size_t size = 0;
        for (std::size_t k = 0; k < pending.size(); ++k) {
            const auto id = pending[k];
            size += counts[id];
            const auto x = int(id % columns), y = int(id / columns);
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const int xx = x + dx, yy = y + dy;
                    if (xx < 0 || yy < 0 || xx >= int(columns) || yy >= int(rows))
                        continue;
                    const auto next = std::size_t(yy) * columns + std::size_t(xx);
                    if (counts[next] && !visited[next]) {
                        visited[next] = 1;
                        pending.push_back(next);
                    }
                }
        }
        largest = std::max(largest, size);
    }
    return largest;
}
} // namespace
RegionalGeometryAudit audit_regional_geometry(std::span<const PointPair> points, std::span<const std::uint8_t> support,
                                              std::size_t aw, std::size_t ah, std::size_t bw, std::size_t bh,
                                              const RegionalGeometryConfig &c) {
    if (c.columns < 2 || c.columns > 8 || c.rows < 2 || c.rows > 8 || c.cv_columns < 2 || c.cv_columns > 32 ||
        c.cv_rows < 2 || c.cv_rows > 32 || c.maximum_partitions < 1 || c.maximum_partitions > 64 ||
        c.maximum_fits > 1024 || c.maximum_points < 32 || c.maximum_points > 5000 || c.maximum_selected_points < 32 ||
        c.maximum_selected_points > 1000 || c.minimum_training < 8 || c.minimum_validation < 8 ||
        c.regression_cluster_minimum < 2 || c.regression_cluster_minimum > 64 ||
        (c.point_policy != RegionalPointPolicy::strict_observation &&
         c.point_policy != RegionalPointPolicy::geometry_and_spatial) ||
        c.minimum_training > std::min(c.maximum_points, c.maximum_selected_points) / 2 ||
        c.minimum_validation > std::min(c.maximum_points, c.maximum_selected_points) / 2 ||
        c.minimum_training + c.minimum_validation > std::min(c.maximum_points, c.maximum_selected_points) / 2 ||
        points.size() > c.maximum_points || support.size() != points.size() || aw < 2 || ah < 2 || bw < 2 || bh < 2 ||
        checked_area(aw, ah) > 8000000 || checked_area(bw, bh) > 8000000)
        throw std::invalid_argument("Invalid regional geometry dimensions/budget");
    for (double v : {c.minimum_hull, c.huber_pixels, c.minimum_relative_gain, c.minimum_cost_gain, c.median_slack,
                     c.tail_slack, c.cost_slack, c.maximum_stat_ratio, c.local_error_floor, c.local_error_slack,
                     c.local_error_ratio, c.count_dominance, c.hull_dominance, c.geometric_error_threshold})
        if (!std::isfinite(v))
            throw std::invalid_argument("Nonfinite regional geometry configuration");
    if (c.minimum_hull <= 0 || c.minimum_hull > .5 || c.huber_pixels <= 0 || c.huber_pixels > 10 ||
        c.minimum_relative_gain <= 0 || c.minimum_relative_gain >= 1 || c.minimum_cost_gain <= 0 ||
        c.median_slack < 0 || c.tail_slack < 0 || c.cost_slack < 0 || c.maximum_stat_ratio < 1 ||
        c.maximum_stat_ratio > 2 || c.local_error_floor < 0 || c.local_error_slack < 0 || c.local_error_ratio < 1 ||
        c.local_error_ratio > 2 || c.count_dominance <= 1 || c.count_dominance > 10 || c.hull_dominance < 1 ||
        c.hull_dominance > 10 || c.geometric_error_threshold <= 0 || c.geometric_error_threshold > 10)
        throw std::invalid_argument("Invalid regional comparison thresholds");
    RegionalGeometryAudit out;
    out.point_policy = c.point_policy;
    out.planned_partitions = 2 * (c.rows + c.columns + c.rows * c.columns);
    if (out.planned_partitions > c.maximum_partitions || 5 + 10 * out.planned_partitions > c.maximum_fits)
        throw std::invalid_argument("Regional geometry budget cannot cover every planned partition");
    std::vector<std::size_t> selected;
    std::array<std::vector<std::uint8_t>, 2> phase;
    for (auto &values : phase)
        values.resize(points.size());
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto &p = points[i];
        if (support[i] > 1)
            throw std::invalid_argument("Invalid regional support mask");
        for (auto [q, w, h] : {std::tuple{p.left, aw, ah}, std::tuple{p.right, bw, bh}})
            if (!std::isfinite(q.x) || !std::isfinite(q.y) || q.x < 0 || q.y < 0 || q.x > w - 1 || q.y > h - 1)
                throw std::invalid_argument("Regional correspondence outside its image");
        for (std::size_t view = 0; view < 2; ++view) {
            const auto q = view ? p.right : p.left;
            const auto x = std::min(c.cv_columns - 1, std::size_t(q.x * c.cv_columns / (view ? bw : aw))),
                       y = std::min(c.cv_rows - 1, std::size_t(q.y * c.cv_rows / (view ? bh : ah)));
            phase[view][i] = std::uint8_t((x + y) % 2);
        }
        if (support[i])
            selected.push_back(i);
    }
    out.selected_points = selected.size();
    if (selected.size() > c.maximum_selected_points) {
        out.status = "selected_support_budget_exceeded";
        return out;
    }
    if (selected.size() < c.minimum_training) {
        out.status = "insufficient_support";
        return out;
    }
    const auto coverage = [&](std::span<const std::size_t> indices) {
        std::vector<Point2d> a, b;
        for (auto i : indices) {
            a.push_back(points[i].left);
            b.push_back(points[i].right);
        }
        return std::array{hull(std::move(a), aw, ah), hull(std::move(b), bw, bh)};
    };
    const auto fit = [&](std::span<const std::size_t> indices) -> std::optional<Homography> {
        if (indices.size() < c.minimum_training)
            return std::nullopt;
        const auto areas = coverage(indices);
        if (std::min(areas[0], areas[1]) < c.minimum_hull)
            return std::nullopt;
        if (out.fit_attempts >= c.maximum_fits)
            throw std::logic_error("Regional fit budget invariant failed");
        ++out.fit_attempts;
        std::vector<PointPair> values;
        for (auto i : indices)
            values.push_back(points[i]);
        const auto h = fit_homography(values);
        return h && invert_homography(*h) ? h : std::nullopt;
    };
    const auto supported_footprint = [&](const std::optional<Homography> &h) {
        const auto inverse = h ? invert_homography(*h) : std::nullopt;
        return inverse && footprint(*h, aw, ah) && footprint(*inverse, bw, bh);
    };
    out.full_model = fit(selected);
    if (!supported_footprint(out.full_model)) {
        out.status = "full_baseline_unavailable";
        return out;
    }
    std::array<std::optional<Homography>, 4> global_inverse;
    for (std::size_t test_phase = 0; test_phase < 4; ++test_phase) {
        for (auto i : selected)
            (phase[test_phase / 2][i] == test_phase % 2 ? out.global_validation[test_phase]
                                                        : out.global_training[test_phase])
                .push_back(i);
        if (out.global_validation[test_phase].size() < 2 * c.minimum_validation) {
            out.status = "insufficient_global_validation";
            return out;
        }
        out.global_cv_models[test_phase] = fit(out.global_training[test_phase]);
        if (!supported_footprint(out.global_cv_models[test_phase])) {
            out.status = "global_crossfit_unavailable";
            return out;
        }
        global_inverse[test_phase] = invert_homography(*out.global_cv_models[test_phase]);
    }
    for (bool target : {false, true})
        for (auto omission : {SpatialOmission::row, SpatialOmission::column, SpatialOmission::cell}) {
            const auto blocks = omission == SpatialOmission::row      ? c.rows
                                : omission == SpatialOmission::column ? c.columns
                                                                      : c.rows * c.columns;
            for (std::size_t block = 0; block < blocks; ++block) {
                RegionalGeometrySplit split;
                split.target_partition = target;
                split.omission = omission;
                split.partition = block;
                for (auto i : selected) {
                    const auto p = target ? points[i].right : points[i].left;
                    const auto x = std::min(c.columns - 1, std::size_t(p.x * c.columns / (target ? bw : aw))),
                               y = std::min(c.rows - 1, std::size_t(p.y * c.rows / (target ? bh : ah)));
                    const auto group = omission == SpatialOmission::row      ? y
                                       : omission == SpatialOmission::column ? x
                                                                             : y * c.columns + x;
                    split.members[group == block ? 1 : 0].push_back(i);
                }
                for (std::size_t region = 0; region < 2; ++region) {
                    const auto areas = coverage(split.members[region]);
                    split.full_source_hull[region] = areas[0];
                    split.full_target_hull[region] = areas[1];
                    split.full_models[region] = fit(split.members[region]);
                    split.full_footprint_supported[region] = supported_footprint(split.full_models[region]);
                }
                for (std::size_t test_phase = 0; test_phase < 4; ++test_phase) {
                    auto &fold = split.crossfit[test_phase];
                    fold.target_checkerboard = test_phase >= 2;
                    fold.test_phase = test_phase % 2;
                    for (std::size_t region = 0; region < 2; ++region)
                        for (auto i : split.members[region])
                            (phase[test_phase / 2][i] == test_phase % 2 ? fold.validation[region]
                                                                        : fold.training[region])
                                .push_back(i);
                    fold.status = "insufficient_regional_validation";
                    if (fold.validation[0].size() < c.minimum_validation ||
                        fold.validation[1].size() < c.minimum_validation)
                        continue;
                    for (std::size_t region = 0; region < 2; ++region)
                        fold.models[region] = fit(fold.training[region]);
                    fold.status = "regional_training_fit_unavailable";
                    if (!fold.models[0] || !fold.models[1])
                        continue;
                    bool finite = true;
                    std::vector<std::size_t> regressed;
                    for (std::size_t region = 0; region < 2; ++region) {
                        const auto back = invert_homography(*fold.models[region]);
                        for (auto i : fold.validation[region]) {
                            const double before = symmetric_transfer_error(*out.global_cv_models[test_phase],
                                                                           *global_inverse[test_phase], points[i]),
                                         after = symmetric_transfer_error(*fold.models[region], *back, points[i]);
                            fold.global_errors[region].push_back(before);
                            fold.regional_errors[region].push_back(after);
                            finite = finite && std::isfinite(before) && std::isfinite(after);
                            const bool increase =
                                after > std::max(before + c.local_error_slack, before * c.local_error_ratio);
                            if (after > c.local_error_floor && increase) {
                                ++fold.large_point_regressions[region];
                                regressed.push_back(i);
                            }
                            if (after > c.geometric_error_threshold &&
                                (before <= c.geometric_error_threshold || increase))
                                ++fold.critical_point_regressions[region];
                        }
                        fold.global_stats[region] = statistics(fold.global_errors[region], c.huber_pixels);
                        fold.regional_stats[region] = statistics(fold.regional_errors[region], c.huber_pixels);
                    }
                    fold.status = "invalid_regional_validation_projection";
                    if (!finite)
                        continue;
                    fold.measured = true;
                    fold.safe = true;
                    fold.largest_regression_cluster =
                        std::max(cluster(points, regressed, false, aw, ah, c.cv_columns, c.cv_rows),
                                 cluster(points, regressed, true, bw, bh, c.cv_columns, c.cv_rows));
                    for (std::size_t region = 0; region < 2; ++region) {
                        const auto &a = fold.global_stats[region], &b = fold.regional_stats[region];
                        const bool safe =
                            b.samples == a.samples &&
                            b.median <= std::max(a.median * c.maximum_stat_ratio, a.median + c.median_slack) &&
                            b.p95 <= std::max(a.p95 * c.maximum_stat_ratio, a.p95 + c.tail_slack) &&
                            b.mean_huber_cost <=
                                std::max(a.mean_huber_cost * c.maximum_stat_ratio, a.mean_huber_cost + c.cost_slack) &&
                            fold.critical_point_regressions[region] == 0 &&
                            (c.point_policy != RegionalPointPolicy::strict_observation ||
                             fold.large_point_regressions[region] == 0);
                        fold.safe = fold.safe && safe;
                        fold.material_gain[region] =
                            safe && b.mean_huber_cost <= a.mean_huber_cost * (1 - c.minimum_relative_gain) &&
                            a.mean_huber_cost - b.mean_huber_cost >= c.minimum_cost_gain;
                    }
                    if (c.point_policy == RegionalPointPolicy::geometry_and_spatial &&
                        fold.largest_regression_cluster >= c.regression_cluster_minimum)
                        fold.safe = false;
                    fold.status = fold.safe ? "measured_no_regional_regression" : "regional_validation_regression";
                }
                split.measured =
                    std::all_of(split.crossfit.begin(), split.crossfit.end(), [](const auto &f) { return f.measured; });
                split.status = "insufficient_conditional_crossfit";
                if (split.measured) {
                    ++out.measured_partitions;
                    const auto gain_in_both_views = [&](std::size_t region) {
                        return std::all_of(split.crossfit.begin(), split.crossfit.end(),
                                           [&](const auto &f) { return f.material_gain[region]; });
                    };
                    const bool material = gain_in_both_views(0) || gain_in_both_views(1);
                    split.conditional_gain = std::all_of(split.crossfit.begin(), split.crossfit.end(),
                                                         [](const auto &f) { return f.safe; }) &&
                                             material && split.full_models[0] && split.full_models[1];
                    split.status =
                        split.conditional_gain ? "conditional_regional_gain_only" : "no_supported_regional_gain";
                    if (split.conditional_gain)
                        ++out.conditional_gains;
                    for (std::size_t region = 0; region < 2; ++region) {
                        const auto other = 1 - region;
                        if (split.members[region].size() >= c.count_dominance * split.members[other].size() &&
                            std::min(split.full_source_hull[region], split.full_target_hull[region]) >=
                                c.hull_dominance *
                                    std::min(split.full_source_hull[other], split.full_target_hull[other]))
                            split.dominant_region = region;
                    }
                }
                out.splits.push_back(std::move(split));
            }
        }
    out.measured = out.measured_partitions > 0;
    out.status = out.measured ? "conditional_regional_comparison_only" : "insufficient_regional_crossfit";
    return out;
}
} // namespace panorama
