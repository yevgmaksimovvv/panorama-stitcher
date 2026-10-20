#include "panorama/reliability.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>

namespace panorama {
namespace {
double cross(Point2d a, Point2d b, Point2d c) { return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x); }
std::vector<Point2d> hull(std::vector<Point2d> points) {
    std::sort(points.begin(), points.end(), [](auto a, auto b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
    points.erase(std::unique(points.begin(), points.end(), [](auto a, auto b) { return a.x == b.x && a.y == b.y; }),
                 points.end());
    if (points.size() < 3)
        return points;
    std::vector<Point2d> result;
    for (auto p : points) {
        while (result.size() >= 2 && cross(result[result.size() - 2], result.back(), p) <= 0)
            result.pop_back();
        result.push_back(p);
    }
    const auto lower = result.size();
    for (std::size_t i = points.size() - 1; i > 0; --i) {
        const auto p = points[i - 1];
        while (result.size() > lower && cross(result[result.size() - 2], result.back(), p) <= 0)
            result.pop_back();
        result.push_back(p);
    }
    result.pop_back();
    return result;
}
bool inside(std::span<const Point2d> polygon, Point2d p) {
    if (polygon.size() < 3)
        return false;
    for (std::size_t i = 0; i < polygon.size(); ++i)
        if (cross(polygon[i], polygon[(i + 1) % polygon.size()], p) < -1e-7)
            return false;
    return true;
}
double quantile(std::vector<double> values, double q) {
    if (values.empty())
        return -1;
    std::sort(values.begin(), values.end());
    return values[static_cast<std::size_t>(std::floor(q * (values.size() - 1)))];
}
bool image_point(Point2d p, std::size_t w, std::size_t h) {
    return std::isfinite(p.x) && std::isfinite(p.y) && p.x >= -1e-9 && p.y >= -1e-9 && p.x <= double(w - 1) + 1e-9 &&
           p.y <= double(h - 1) + 1e-9;
}
double condition_spread(std::span<const Point2d> points) {
    if (points.size() < 3)
        return 0;
    double x = 0, y = 0;
    for (auto p : points) {
        x += p.x;
        y += p.y;
    }
    x /= points.size();
    y /= points.size();
    double xx = 0, xy = 0, yy = 0;
    for (auto p : points) {
        xx += (p.x - x) * (p.x - x);
        xy += (p.x - x) * (p.y - y);
        yy += (p.y - y) * (p.y - y);
    }
    const double root = std::hypot(xx - yy, 2 * xy), maximum = (xx + yy + root) / 2,
                 minimum = std::max(0., (xx + yy - root) / 2);
    return minimum / (maximum + 1e-12);
}
void validate_config(const ReliabilityConfig &c) {
    if (c.cell_size < 8 || c.cell_size > 128 || c.bootstrap_trials < 1 || c.bootstrap_trials > 64 ||
        c.minimum_bootstrap_models < 1 || c.minimum_bootstrap_models > c.bootstrap_trials ||
        c.minimum_local_support < 3 || c.high_local_support < c.minimum_local_support || c.high_local_support > 100 ||
        !std::isfinite(c.support_radius_fraction) || c.support_radius_fraction <= 0 || c.support_radius_fraction > .5 ||
        !std::isfinite(c.high_error_px) || c.high_error_px <= 0 || !std::isfinite(c.high_drift_px) ||
        c.high_drift_px <= 0 || !std::isfinite(c.maximum_drift_px) || c.maximum_drift_px < c.high_drift_px ||
        !std::isfinite(c.high_index) || !std::isfinite(c.medium_index) || c.medium_index < 0 || c.high_index > 1 ||
        c.medium_index >= c.high_index)
        throw std::invalid_argument("Invalid geometric reliability configuration");
}
} // namespace
std::string_view reliability_name(ReliabilityLevel level) {
    switch (level) {
    case ReliabilityLevel::Unknown:
        return "insufficient_data";
    case ReliabilityLevel::Low:
        return "low";
    case ReliabilityLevel::Medium:
        return "medium";
    case ReliabilityLevel::High:
        return "high";
    }
    throw std::invalid_argument("Unknown reliability level");
}
PairReliability assess_pair_reliability(const PairAlignment &alignment, std::size_t aw, std::size_t ah, std::size_t bw,
                                        std::size_t bh, const AlignmentConfig &ac, const ReliabilityConfig &c) {
    validate_config(c);
    validate_geometry_config(ac.geometry);
    if (checked_area(aw, ah) > 8'000'000 || checked_area(bw, bh) > 8'000'000 || alignment.stages.empty() ||
        alignment.final_stage >= alignment.stages.size())
        throw std::invalid_argument("Invalid reliability image/alignment budget");
    const auto &stage = alignment.stages[alignment.final_stage];
    const auto &g = stage.geometry;
    if (stage.matches.size() > 10000 || g.inliers.size() != stage.matches.size() ||
        g.errors.size() != stage.matches.size())
        throw std::invalid_argument("Reliability geometry/match arrays differ");
    PairReliability out;
    out.width = bw;
    out.height = bh;
    out.cell_size = c.cell_size;
    out.columns = (bw + c.cell_size - 1) / c.cell_size;
    out.rows = (bh + c.cell_size - 1) / c.cell_size;
    out.cells.resize(out.columns * out.rows);
    out.overlap_mask.resize(bw * bh);
    out.reasons = alignment.rejection_reasons;
    for (const auto reason : g.rejection_reasons)
        if (std::find(out.reasons.begin(), out.reasons.end(), reason) == out.reasons.end())
            out.reasons.push_back(reason);
    if (alignment.stages.front().matches.size() > 10000 ||
        (stage.matches.size() + alignment.stages.front().matches.size()) * out.cells.size() > 100'000'000)
        throw std::invalid_argument("Reliability neighbourhood work budget exceeded");
    out.support_radius = std::max(24., c.support_radius_fraction * std::sqrt(double(bw) * bh));
    out.model = g.candidate;
    const auto inverse = g.candidate ? invert_homography(*g.candidate) : std::nullopt;
    std::vector<PointPair> support;
    std::vector<Point2d> support_target;
    std::set<std::size_t> final_queries;
    const auto add = [&](const AlignmentMatch &m, bool final_inlier) {
        if (!image_point(m.points.left, aw, ah) || !image_point(m.points.right, bw, bh))
            throw std::invalid_argument("Reliability correspondence outside source image");
        if (final_inlier && !g.candidate)
            throw std::invalid_argument("Reliability inlier without a model");
        const double error = g.candidate ? symmetric_transfer_error(*g.candidate, *inverse, m.points)
                                         : std::numeric_limits<double>::infinity();
        out.points.push_back({m.points, error, final_inlier});
        if (final_inlier) {
            support.push_back(m.points);
            support_target.push_back(m.points.right);
        }
    };
    if (g.candidate && !inverse)
        throw std::invalid_argument("Reliability candidate is singular");
    for (std::size_t i = 0; i < stage.matches.size(); ++i) {
        final_queries.insert(stage.matches[i].left_group);
        add(stage.matches[i], g.inliers[i] != 0);
    }
    if (alignment.final_stage != 0)
        for (const auto &m : alignment.stages.front().matches)
            if (!final_queries.contains(m.left_group))
                add(m, false);
    if (support.size() != g.inlier_count)
        throw std::invalid_argument("Reliability inlier count disagrees with mask");
    if (g.accepted) {
        for (const double v : {g.inlier_ratio, g.hull_fraction_left, g.hull_fraction_right, g.p95_error,
                               g.support_drift_p95, g.corner_drift_p95})
            if (!std::isfinite(v) || v < 0)
                throw std::invalid_argument("Invalid accepted reliability evidence");
        if (stage.matches.empty() || std::abs(g.inlier_ratio - double(support.size()) / stage.matches.size()) > 1e-10 ||
            g.hull_fraction_left > 1 || g.hull_fraction_right > 1)
            throw std::invalid_argument("Inconsistent accepted reliability evidence");
        for (const auto &p : out.points)
            if (p.inlier && (!std::isfinite(p.error) || p.error > ac.geometry.inlier_threshold + 1e-7))
                throw std::invalid_argument("Reliability inlier exceeds geometry threshold");
    }
    out.support_hull = hull(support_target);
    out.mandatory_gates_passed =
        alignment.accepted && g.accepted && out.reasons.empty() && inverse.has_value() &&
        support.size() >= ac.geometry.minimum_inliers && g.inlier_ratio >= ac.geometry.minimum_inlier_ratio &&
        std::min(g.hull_fraction_left, g.hull_fraction_right) >= ac.geometry.minimum_hull_fraction &&
        g.support_drift_p95 <= ac.geometry.maximum_support_drift && g.corner_drift_p95 <= ac.maximum_corner_drift;
    if (out.mandatory_gates_passed) {
        std::mt19937_64 rng(c.seed);
        std::vector<std::size_t> order(support.size());
        std::iota(order.begin(), order.end(), 0);
        const auto n = std::max(std::size_t(4), support.size() * 4 / 5);
        for (std::size_t trial = 0; trial < c.bootstrap_trials; ++trial) {
            std::shuffle(order.begin(), order.end(), rng);
            std::vector<PointPair> subset;
            subset.reserve(n);
            for (std::size_t i = 0; i < n; ++i)
                subset.push_back(support[order[i]]);
            if (const auto h = fit_homography(subset); h && invert_homography(*h))
                out.bootstrap_models.push_back(*h);
        }
        if (out.bootstrap_models.size() < c.minimum_bootstrap_models) {
            out.mandatory_gates_passed = false;
            out.reasons.push_back("insufficient_resampled_models");
        }
    }
    std::vector<Homography> inverses;
    for (const auto &h : out.bootstrap_models)
        inverses.push_back(*invert_homography(h));
    if (inverse)
        for (std::size_t y = 0; y < bh; ++y)
            for (std::size_t x = 0; x < bw; ++x) {
                const auto p = project(*inverse, {double(x), double(y)});
                if (!p || !image_point(*p, aw, ah))
                    continue;
                out.overlap_mask[y * bw + x] = 1;
                ++out.overlap_pixels;
                auto &cell = out.cells[(y / c.cell_size) * out.columns + x / c.cell_size];
                ++cell.overlap_pixels;
                cell.query.x += x;
                cell.query.y += y;
            }
    if (!out.overlap_pixels) {
        out.mandatory_gates_passed = false;
        out.reasons.push_back("no_overlap");
    }
    for (auto &cell : out.cells) {
        if (!cell.overlap_pixels)
            continue;
        cell.query.x /= cell.overlap_pixels;
        cell.query.y /= cell.overlap_pixels;
        cell.inside_support = inside(out.support_hull, cell.query);
        std::vector<double> errors, drifts;
        std::vector<Point2d> nearby, outlier_vectors;
        for (const auto &point : out.points) {
            if (std::hypot(point.points.right.x - cell.query.x, point.points.right.y - cell.query.y) >
                out.support_radius)
                continue;
            if (point.inlier) {
                ++cell.inliers;
                nearby.push_back(point.points.right);
                errors.push_back(point.error);
            } else {
                ++cell.outliers;
                if (out.model && point.error > ac.geometry.inlier_threshold && point.error < .1 * std::hypot(bw, bh)) {
                    if (const auto p = project(*out.model, point.points.left))
                        outlier_vectors.push_back({point.points.right.x - p->x, point.points.right.y - p->y});
                }
            }
        }
        cell.residual_p95 = quantile(errors, .95);
        cell.spread = condition_spread(nearby);
        if (inverse && !out.bootstrap_models.empty())
            if (const auto p = project(*inverse, cell.query))
                for (std::size_t i = 0; i < out.bootstrap_models.size(); ++i) {
                    const auto q = project(out.bootstrap_models[i], *p), back = project(inverses[i], cell.query);
                    drifts.push_back(q && back ? std::max(std::hypot(q->x - cell.query.x, q->y - cell.query.y),
                                                          std::hypot(back->x - p->x, back->y - p->y))
                                               : std::numeric_limits<double>::infinity());
                }
        const double drift = quantile(drifts, .95);
        cell.drift_p95 = std::isfinite(drift) ? drift : -1;
        if (outlier_vectors.size() >= 3 && outlier_vectors.size() > cell.inliers) {
            Point2d mean{};
            for (auto v : outlier_vectors) {
                mean.x += v.x;
                mean.y += v.y;
            }
            mean.x /= outlier_vectors.size();
            mean.y /= outlier_vectors.size();
            double variance = 0;
            for (auto v : outlier_vectors)
                variance += (v.x - mean.x) * (v.x - mean.x) + (v.y - mean.y) * (v.y - mean.y);
            variance /= outlier_vectors.size();
            const double length = std::hypot(mean.x, mean.y);
            cell.coherent_conflict =
                length > ac.geometry.inlier_threshold && std::sqrt(variance) <= std::max(1., .35 * length);
        }
        if (!out.mandatory_gates_passed)
            continue;
        if (cell.coherent_conflict) {
            cell.level = ReliabilityLevel::Low;
            out.critical_local_conflict = true;
            continue;
        }
        if (!cell.inside_support || cell.inliers < c.minimum_local_support || cell.spread < .02 || cell.drift_p95 < 0)
            continue;
        const double support_score = std::min(1., double(cell.inliers) / c.high_local_support),
                     error_score = 1 / (1 + std::pow(cell.residual_p95 / ac.geometry.inlier_threshold, 2)),
                     stability_score = 1 / (1 + cell.drift_p95);
        cell.index = .3 * support_score + .35 * error_score + .35 * stability_score;
        if (cell.drift_p95 > c.maximum_drift_px) {
            cell.level = ReliabilityLevel::Low;
            continue;
        }
        cell.level = cell.inliers >= c.high_local_support && cell.residual_p95 <= c.high_error_px &&
                             cell.drift_p95 <= c.high_drift_px
                         ? ReliabilityLevel::High
                         : ReliabilityLevel::Medium;
    }
    for (const auto &cell : out.cells)
        out.level_pixels[static_cast<std::size_t>(cell.level)] += cell.overlap_pixels;
    if (out.mandatory_gates_passed) {
        std::vector<double> ambiguity;
        for (const auto &m : alignment.descriptor_matches.matches)
            if (std::isfinite(m.ratio))
                ambiguity.push_back(m.ratio);
        const double ratio = quantile(ambiguity, .5);
        out.metrics = {std::min(1., g.inlier_count / 80.),
                       ac.geometry.minimum_inlier_ratio == 1
                           ? 1.
                           : std::clamp((g.inlier_ratio - ac.geometry.minimum_inlier_ratio) /
                                            (1 - ac.geometry.minimum_inlier_ratio),
                                        0., 1.),
                       std::clamp(std::min(g.hull_fraction_left, g.hull_fraction_right) / .35, 0., 1.),
                       1 / (1 + std::pow(g.p95_error / ac.geometry.inlier_threshold, 2)),
                       1 / (1 + std::max(g.support_drift_p95, g.corner_drift_p95 / 3)),
                       ratio < 0 ? 0 : std::clamp(1 - ratio, 0., 1.)};
        double index = 0;
        for (std::size_t i = 0; i < out.metrics.size(); ++i) {
            if (!std::isfinite(out.metrics[i]))
                throw std::invalid_argument("Nonfinite accepted geometry reliability metric");
            index += out.metrics[i] * out.weights[i];
        }
        out.geometric_index = index;
        out.level = index >= c.high_index
                        ? ReliabilityLevel::High
                        : (index >= c.medium_index ? ReliabilityLevel::Medium : ReliabilityLevel::Low);
        if (out.critical_local_conflict) {
            out.level = ReliabilityLevel::Low;
            out.reasons.push_back("coherent_local_model_conflict");
        }
        if (out.level == ReliabilityLevel::High && out.level_pixels[0] * 2 > out.overlap_pixels) {
            out.level = ReliabilityLevel::Medium;
            out.reasons.push_back("limited_local_support");
        }
    } else if (g.candidate && support.size() >= ac.geometry.minimum_inliers &&
               std::find(out.reasons.begin(), out.reasons.end(), "localized_support") == out.reasons.end() &&
               std::find(out.reasons.begin(), out.reasons.end(), "insufficient_resampled_models") == out.reasons.end())
        out.level = ReliabilityLevel::Low;
    else {
        out.level = ReliabilityLevel::Unknown;
        if (out.reasons.empty())
            out.reasons.push_back("insufficient_geometric_evidence");
    }
    return out;
}
} // namespace panorama
