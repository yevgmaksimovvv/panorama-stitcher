#include "panorama/geometry.hpp"
#include "panorama/detail/jacobi9.hpp"
#include "panorama/image.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace panorama {
namespace {
constexpr double infinity = std::numeric_limits<double>::infinity();
void validate_points(std::span<const PointPair> points) {
    if (points.size() > 1000)
        throw std::invalid_argument("Geometry supports at most 1000 pairs");
    for (const auto &p : points)
        for (const auto q : {p.left, p.right})
            if (!std::isfinite(q.x) || !std::isfinite(q.y) || std::abs(q.x) > 1e9 || std::abs(q.y) > 1e9)
                throw std::invalid_argument("Invalid geometric point coordinate");
}
bool finite(const Homography &h) {
    return std::ranges::all_of(h, [](double x) { return std::isfinite(x); });
}
std::optional<Homography> normalized(Homography h) {
    if (!finite(h))
        return std::nullopt;
    const auto largest =
        std::max_element(h.begin(), h.end(), [](double a, double b) { return std::abs(a) < std::abs(b); });
    if (*largest == 0)
        return std::nullopt;
    const double scale = std::abs(h[8]) > 1e-12 * std::abs(*largest) ? h[8] : *largest;
    for (auto &x : h)
        x /= scale;
    return h;
}
Homography multiply(const Homography &a, const Homography &b) {
    Homography result{};
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            for (std::size_t k = 0; k < 3; ++k)
                result[3 * i + j] += a[3 * i + k] * b[3 * k + j];
    return result;
}
struct Normalization {
    double x = 0, y = 0, scale = 1;
};
std::optional<Normalization> normalization(std::span<const PointPair> pairs, bool right,
                                          std::span<const double> weights = {}) {
    Normalization n;
    double total = 0;
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        const auto &pair = pairs[i];
        const auto weight = weights.empty() ? 1. : weights[i];
        const auto p = right ? pair.right : pair.left;
        n.x += weight * p.x;
        n.y += weight * p.y;
        total += weight;
    }
    if (!(total > 0))
        return {};
    n.x /= total;
    n.y /= total;
    double distance = 0;
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        const auto &pair = pairs[i];
        const auto p = right ? pair.right : pair.left;
        distance += (weights.empty() ? 1. : weights[i]) * std::hypot(p.x - n.x, p.y - n.y);
    }
    distance /= total;
    if (distance < 1e-12)
        return std::nullopt;
    n.scale = std::sqrt(2.0) / distance;
    return n;
}
double cross(Point2d a, Point2d b, Point2d c) { return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x); }
bool nondegenerate_sample(std::span<const PointPair> pairs) {
    for (bool right : {false, true}) {
        const auto n = normalization(pairs, right);
        if (!n)
            return false;
        std::array<Point2d, 4> p{};
        for (std::size_t i = 0; i < 4; ++i) {
            const auto q = right ? pairs[i].right : pairs[i].left;
            p[i] = {(q.x - n->x) * n->scale, (q.y - n->y) * n->scale};
        }
        for (std::size_t i = 0; i < 4; ++i)
            for (std::size_t j = i + 1; j < 4; ++j)
                for (std::size_t k = j + 1; k < 4; ++k)
                    if (std::abs(cross(p[i], p[j], p[k])) < 1e-5)
                        return false;
    }
    return true;
}
struct Random {
    std::uint64_t state;
    std::uint64_t next() {
        auto z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    std::size_t bounded(std::size_t n) {
        const auto bound = static_cast<std::uint64_t>(n), threshold = -bound % bound;
        for (;;) {
            const auto v = next();
            if (v >= threshold)
                return v % bound;
        }
    }
};
struct Score {
    std::size_t count = 0;
    double cost = infinity;
    std::vector<std::uint8_t> mask;
    std::vector<double> errors;
};
Score score(const Homography &h, std::span<const PointPair> pairs, double threshold) {
    Score result;
    result.mask.resize(pairs.size());
    result.errors.resize(pairs.size(), infinity);
    const auto inverse = invert_homography(h);
    if (!inverse)
        return result;
    result.cost = 0;
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        const double e = symmetric_transfer_error(h, *inverse, pairs[i]);
        result.errors[i] = e;
        if (e <= threshold) {
            result.mask[i] = 1;
            ++result.count;
        }
        result.cost += std::min(e * e, threshold * threshold);
    }
    return result;
}
bool better(const Score &a, const Score &b) { return a.count > b.count || (a.count == b.count && a.cost < b.cost); }
std::vector<PointPair> selected(std::span<const PointPair> points, std::span<const std::uint8_t> mask) {
    std::vector<PointPair> out;
    for (std::size_t i = 0; i < points.size(); ++i)
        if (mask[i])
            out.push_back(points[i]);
    return out;
}
double percentile(std::vector<double> v, double fraction) {
    if (v.empty())
        return infinity;
    std::sort(v.begin(), v.end());
    return v[static_cast<std::size_t>(std::ceil(fraction * (v.size() - 1)))];
}
double hull_fraction(std::span<const PointPair> pairs, bool right, std::size_t w, std::size_t h) {
    std::vector<Point2d> p;
    for (const auto &pair : pairs)
        p.push_back(right ? pair.right : pair.left);
    std::sort(p.begin(), p.end(), [](auto a, auto b) { return std::tie(a.x, a.y) < std::tie(b.x, b.y); });
    std::vector<Point2d> hull;
    for (const auto q : p) {
        while (hull.size() >= 2 && cross(hull[hull.size() - 2], hull.back(), q) <= 0)
            hull.pop_back();
        hull.push_back(q);
    }
    const auto lower = hull.size();
    for (auto it = p.rbegin() + 1; it != p.rend(); ++it) {
        while (hull.size() > lower && cross(hull[hull.size() - 2], hull.back(), *it) <= 0)
            hull.pop_back();
        hull.push_back(*it);
    }
    double area = 0;
    for (std::size_t i = 1; i < hull.size(); ++i)
        area += hull[i - 1].x * hull[i].y - hull[i].x * hull[i - 1].y;
    return std::abs(area) / (2 * double(w) * h);
}
std::array<Point2d, 4> corners(std::size_t w, std::size_t h) {
    return {Point2d{0, 0}, Point2d{double(w - 1), 0}, Point2d{double(w - 1), double(h - 1)}, Point2d{0, double(h - 1)}};
}
bool plausible(const Homography &h, std::size_t w, std::size_t height) {
    const auto source = corners(w, height);
    std::array<Point2d, 4> mapped{};
    double sign = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        const auto p = source[i];
        const double z = h[6] * p.x + h[7] * p.y + h[8];
        if (i == 0)
            sign = z;
        else if (z * sign <= 0)
            return false;
        const auto q = project(h, p);
        if (!q)
            return false;
        mapped[i] = *q;
    }
    double area = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        if (cross(mapped[i], mapped[(i + 1) % 4], mapped[(i + 2) % 4]) <= 0)
            return false;
        area += mapped[i].x * mapped[(i + 1) % 4].y - mapped[(i + 1) % 4].x * mapped[i].y;
    }
    const double ratio = area / (2 * double(w - 1) * (height - 1));
    return ratio >= .02 && ratio <= 50;
}
void stability(GeometryResult &result, std::span<const PointPair> support, const GeometryConfig &config, std::size_t aw,
               std::size_t ah, std::size_t bw, std::size_t bh) {
    const auto &h = *result.candidate;
    const auto inverse = invert_homography(h);
    std::vector<double> observed, extrapolated;
    Random rng{config.seed ^ 0x73746162696c6974ULL};
    const auto sample_size = std::max<std::size_t>(4, (support.size() * 4) / 5);
    for (std::size_t trial = 0; trial < config.stability_trials; ++trial) {
        std::vector<std::size_t> order(support.size());
        std::iota(order.begin(), order.end(), 0);
        for (std::size_t i = 0; i < sample_size; ++i)
            std::swap(order[i], order[i + rng.bounded(order.size() - i)]);
        std::vector<PointPair> subset;
        for (std::size_t i = 0; i < sample_size; ++i)
            subset.push_back(support[order[i]]);
        const auto other = fit_homography(subset);
        if (!other)
            continue;
        const auto back = invert_homography(*other);
        if (!back)
            continue;
        ++result.valid_stability_trials;
        const auto drift = [](const Homography &a, const Homography &b, Point2d p) {
            const auto x = project(a, p), y = project(b, p);
            return x && y ? std::hypot(x->x - y->x, x->y - y->y) : infinity;
        };
        for (const auto &p : support)
            observed.push_back(std::max(drift(h, *other, p.left), drift(*inverse, *back, p.right)));
        for (const auto p : corners(aw, ah))
            extrapolated.push_back(drift(h, *other, p));
        for (const auto p : corners(bw, bh))
            extrapolated.push_back(drift(*inverse, *back, p));
    }
    result.support_drift_p95 = percentile(observed, .95);
    result.corner_drift_p95 = percentile(extrapolated, .95);
}
} // namespace

std::optional<Point2d> project(const Homography &h, Point2d p) {
    if (!finite(h) || !std::isfinite(p.x) || !std::isfinite(p.y))
        return std::nullopt;
    const double z = h[6] * p.x + h[7] * p.y + h[8];
    const double scale = std::abs(h[6] * p.x) + std::abs(h[7] * p.y) + std::abs(h[8]);
    if (std::abs(z) <= projective_relative_projection_limit * scale || z == 0)
        return std::nullopt;
    const Point2d q{(h[0] * p.x + h[1] * p.y + h[2]) / z, (h[3] * p.x + h[4] * p.y + h[5]) / z};
    if (!std::isfinite(q.x) || !std::isfinite(q.y))
        return std::nullopt;
    return q;
}
std::optional<Homography> invert_homography(const Homography &h) {
    if (!finite(h))
        return std::nullopt;
    Homography c{h[4] * h[8] - h[5] * h[7], h[2] * h[7] - h[1] * h[8], h[1] * h[5] - h[2] * h[4],
                 h[5] * h[6] - h[3] * h[8], h[0] * h[8] - h[2] * h[6], h[2] * h[3] - h[0] * h[5],
                 h[3] * h[7] - h[4] * h[6], h[1] * h[6] - h[0] * h[7], h[0] * h[4] - h[1] * h[3]};
    const double determinant = h[0] * c[0] + h[1] * c[3] + h[2] * c[6];
    const double scale = std::abs(h[0] * c[0]) + std::abs(h[1] * c[3]) + std::abs(h[2] * c[6]);
    if (!std::isfinite(determinant) || determinant == 0 || std::abs(determinant) <= 1e-13 * scale)
        return std::nullopt;
    // The adjugate is already proportional to the inverse: division by det is unnecessary.
    return normalized(c);
}
static std::optional<Homography> fit_homography_impl(std::span<const PointPair> pairs,
                                                     std::span<const double> weights) {
    validate_points(pairs);
    if (pairs.size() < 4)
        return std::nullopt;
    if (pairs.size() == 4 && !nondegenerate_sample(pairs))
        return std::nullopt;
    const auto a = normalization(pairs, false, weights), b = normalization(pairs, true, weights);
    if (!a || !b)
        return std::nullopt;
    std::array<std::array<double, 9>, 9> ata{};
    for (std::size_t point = 0; point < pairs.size(); ++point) {
        const auto &p = pairs[point];
        const auto weight = weights.empty() ? 1. : weights[point];
        const double x = (p.left.x - a->x) * a->scale, y = (p.left.y - a->y) * a->scale;
        const double u = (p.right.x - b->x) * b->scale, v = (p.right.y - b->y) * b->scale;
        const std::array<double, 9> row1{-x, -y, -1, 0, 0, 0, u * x, u * y, u},
            row2{0, 0, 0, -x, -y, -1, v * x, v * y, v};
        for (std::size_t i = 0; i < 9; ++i)
            for (std::size_t j = i; j < 9; ++j)
                ata[i][j] += weight * (row1[i] * row1[j] + row2[i] * row2[j]);
    }
    for (std::size_t i = 0; i < 9; ++i)
        for (std::size_t j = 0; j < i; ++j)
            ata[i][j] = ata[j][i];
    const auto eigen = detail::jacobi9(ata);
    std::array<std::size_t, 9> order{0, 1, 2, 3, 4, 5, 6, 7, 8};
    std::sort(order.begin(), order.end(), [&](auto i, auto j) { return eigen.values[i] < eigen.values[j]; });
    if (eigen.values[order[1]] <= 1e-10 * eigen.values[order[8]])
        return std::nullopt;
    Homography h{};
    for (std::size_t i = 0; i < 9; ++i)
        h[i] = eigen.vectors[i][order[0]];
    const Homography ta{a->scale, 0, -a->scale * a->x, 0, a->scale, -a->scale * a->y, 0, 0, 1};
    const Homography bi{1 / b->scale, 0, b->x, 0, 1 / b->scale, b->y, 0, 0, 1};
    const auto result = normalized(multiply(multiply(bi, h), ta));
    if (!result || !invert_homography(*result))
        return std::nullopt;
    return result;
}
std::optional<Homography> fit_homography(std::span<const PointPair> points) {
    return fit_homography_impl(points, {});
}
std::optional<Homography> fit_weighted_homography(std::span<const PointPair> points,
                                                 std::span<const double> weights) {
    if (weights.size() != points.size())
        throw std::invalid_argument("Weighted DLT size differs");
    for (auto w : weights)
        if (!std::isfinite(w) || w < 0 || w > 1)
            throw std::invalid_argument("Invalid DLT weight");
    return fit_homography_impl(points, weights);
}
double symmetric_transfer_error(const Homography &h, const Homography &inverse, const PointPair &pair) {
    const auto a = project(h, pair.left), b = project(inverse, pair.right);
    if (!a || !b)
        return infinity;
    return std::max(std::hypot(a->x - pair.right.x, a->y - pair.right.y),
                    std::hypot(b->x - pair.left.x, b->y - pair.left.y));
}
void validate_geometry_config(const GeometryConfig &c) {
    if (!std::isfinite(c.inlier_threshold) || c.inlier_threshold <= 0 || c.inlier_threshold > 10 ||
        c.minimum_inliers < 6 || c.minimum_inliers > 1000 || !std::isfinite(c.minimum_inlier_ratio) ||
        c.minimum_inlier_ratio <= 0 || c.minimum_inlier_ratio > 1 || !std::isfinite(c.minimum_hull_fraction) ||
        c.minimum_hull_fraction <= 0 || c.minimum_hull_fraction > 1 || c.maximum_iterations < 128 ||
        c.maximum_iterations > 10000 || !std::isfinite(c.confidence) || c.confidence <= .5 || c.confidence >= 1 ||
        c.stability_trials < 8 || c.stability_trials > 64 || !std::isfinite(c.maximum_support_drift) ||
        c.maximum_support_drift <= 0 || c.maximum_support_drift > 20 || !std::isfinite(c.competing_inlier_fraction) ||
        c.competing_inlier_fraction <= 0 || c.competing_inlier_fraction > 1)
        throw std::invalid_argument("Invalid geometric verification configuration");
}
static void finish_candidate(GeometryResult &result, const Score &best, std::span<const PointPair> pairs,
                             std::size_t aw, std::size_t ah, std::size_t bw, std::size_t bh,
                             const GeometryConfig &config) {
    const auto n = pairs.size();
    result.inliers = best.mask;
    result.errors = best.errors;
    result.inlier_count = best.count;
    result.inlier_ratio = n ? double(best.count) / n : 0;
    const auto support = selected(pairs, best.mask);
    std::vector<double> errors;
    for (std::size_t i = 0; i < n; ++i)
        if (best.mask[i])
            errors.push_back(best.errors[i]);
    result.median_error = errors.empty() ? 0 : percentile(errors, .5);
    result.p95_error = errors.empty() ? 0 : percentile(errors, .95);
    if (best.count < config.minimum_inliers)
        result.rejection_reasons.push_back("insufficient_inliers");
    if (result.inlier_ratio < config.minimum_inlier_ratio)
        result.rejection_reasons.push_back("low_inlier_ratio");
    if (best.count >= 3) {
        result.hull_fraction_left = hull_fraction(support, false, aw, ah);
        result.hull_fraction_right = hull_fraction(support, true, bw, bh);
        if (std::min(result.hull_fraction_left, result.hull_fraction_right) < config.minimum_hull_fraction)
            result.rejection_reasons.push_back("localized_support");
    }
    const auto inverse = invert_homography(*result.candidate);
    if (!plausible(*result.candidate, aw, ah) || !plausible(*inverse, bw, bh))
        result.rejection_reasons.push_back("implausible_transform");
    if (best.count >= config.minimum_inliers) {
        stability(result, support, config, aw, ah, bw, bh);
        if (result.valid_stability_trials * 4 < config.stability_trials * 3 ||
            result.support_drift_p95 > config.maximum_support_drift)
            result.rejection_reasons.push_back("unstable_support");
    }
    if (config.check_competing_models && best.count >= config.minimum_inliers &&
        n - best.count >= config.minimum_inliers && n - best.count >= config.competing_inlier_fraction * best.count) {
        std::vector<PointPair> remaining;
        for (std::size_t i = 0; i < n; ++i)
            if (!best.mask[i])
                remaining.push_back(pairs[i]);
        auto secondary_config = config;
        secondary_config.check_competing_models = false;
        secondary_config.seed ^= 0x7365636f6e646172ULL;
        const auto secondary = estimate_pair_geometry(remaining, aw, ah, bw, bh, secondary_config);
        result.secondary_inliers = secondary.inlier_count;
        result.secondary_iterations = secondary.iterations;
        if (secondary.accepted && secondary.inlier_count >= config.competing_inlier_fraction * best.count)
            result.rejection_reasons.push_back("competing_geometry");
    }
    result.accepted = result.rejection_reasons.empty();
}
GeometryResult assess_pair_geometry_candidate(std::span<const PointPair> pairs, const Homography &proposal,
                                              std::size_t aw, std::size_t ah, std::size_t bw, std::size_t bh,
                                              const GeometryConfig &config) {
    validate_points(pairs);
    validate_geometry_config(config);
    if (!finite(proposal))
        throw std::invalid_argument("Nonfinite proposed homography");
    if (aw < 2 || ah < 2 || bw < 2 || bh < 2 || checked_area(aw, ah) > 8000000 || checked_area(bw, bh) > 8000000)
        throw std::invalid_argument("Invalid proposed geometry image dimensions");
    for (const auto &p : pairs)
        if (p.left.x < 0 || p.left.y < 0 || p.left.x > aw - 1 || p.left.y > ah - 1 || p.right.x < 0 || p.right.y < 0 ||
            p.right.x > bw - 1 || p.right.y > bh - 1)
            throw std::invalid_argument("Proposed geometry point outside image");
    GeometryResult result;
    result.sampling_mode = "provided";
    result.inliers.resize(pairs.size());
    result.errors.assign(pairs.size(), infinity);
    const auto candidate = normalized(proposal);
    if (!candidate || !invert_homography(*candidate)) {
        result.rejection_reasons = {"singular_proposed_model"};
        return result;
    }
    result.candidate = candidate;
    if (pairs.size() < config.minimum_inliers)
        result.rejection_reasons.push_back("insufficient_correspondences");
    const auto evidence = score(*candidate, pairs, config.inlier_threshold);
    finish_candidate(result, evidence, pairs, aw, ah, bw, bh, config);
    return result;
}
static GeometryResult estimate_geometry_impl(std::span<const PointPair> pairs, std::size_t aw, std::size_t ah,
                                             std::size_t bw, std::size_t bh, const GeometryConfig &config,
                                             std::span<const double> priorities) {
    validate_points(pairs);
    validate_geometry_config(config);
    if (!priorities.empty() && priorities.size() != pairs.size())
        throw std::invalid_argument("Geometry priority count differs");
    for (auto v : priorities)
        if (!std::isfinite(v) || v < 0 || v > 1)
            throw std::invalid_argument("Geometry priorities must be finite in [0,1]");
    if (aw < 2 || ah < 2 || bw < 2 || bh < 2 || checked_area(aw, ah) > 8'000'000 || checked_area(bw, bh) > 8'000'000)
        throw std::invalid_argument("Invalid geometric image dimensions");
    for (const auto &p : pairs)
        if (p.left.x < 0 || p.left.y < 0 || p.left.x > aw - 1 || p.left.y > ah - 1 || p.right.x < 0 || p.right.y < 0 ||
            p.right.x > bw - 1 || p.right.y > bh - 1)
            throw std::invalid_argument("Geometric point outside image");
    GeometryResult result;
    result.inliers.resize(pairs.size());
    result.errors.resize(pairs.size(), infinity);
    if (pairs.size() < config.minimum_inliers) {
        result.rejection_reasons.push_back("insufficient_correspondences");
        return result;
    }
    Score best;
    const auto consider = [&](const std::array<std::size_t, 4> &indices) {
        ++result.iterations;
        std::array<PointPair, 4> sample{};
        for (std::size_t i = 0; i < 4; ++i)
            sample[i] = pairs[indices[i]];
        auto h = fit_homography(sample);
        if (!h)
            return;
        ++result.valid_hypotheses;
        auto s = score(*h, pairs, config.inlier_threshold);
        if (!better(s, best))
            return;
        for (int pass = 0; pass < 6 && s.count >= config.minimum_inliers; ++pass) {
            const auto support = selected(pairs, s.mask);
            auto refined = fit_homography(support);
            if (!refined)
                break;
            auto next = score(*refined, pairs, config.inlier_threshold);
            if (!better(next, s))
                break;
            const bool same = next.mask == s.mask;
            h = refined;
            s = std::move(next);
            if (same)
                break;
        }
        if (better(s, best)) {
            best = std::move(s);
            result.candidate = h;
            if (best.count >= config.minimum_inliers && !result.first_minimum_consensus_iteration)
                result.first_minimum_consensus_iteration = result.iterations;
        }
    };
    const auto n = pairs.size();
    // Small sets are fully enumerated: deterministic and no missed four-point sample.
    const auto combinations = std::uint64_t(n) * (n - 1) * (n - 2) * (n - 3) / 24;
    if (combinations <= config.maximum_iterations) {
        result.sampling_mode = "exhaustive";
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = i + 1; j < n; ++j)
                for (std::size_t k = j + 1; k < n; ++k)
                    for (std::size_t l = k + 1; l < n; ++l)
                        consider({i, j, k, l});
    } else {
        bool ranked = false;
        if (!priorities.empty()) {
            const auto [lo, hi] = std::minmax_element(priorities.begin(), priorities.end());
            ranked = *lo != *hi;
        }
        result.sampling_mode = ranked ? "quality_mixed" : "uniform";
        std::vector<std::size_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        if (ranked)
            std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return priorities[a] > priorities[b]; });
        Random rng{config.seed}, quality_rng{config.seed ^ 0x7175616c69747931ULL};
        std::size_t limit = config.maximum_iterations;
        for (std::size_t iteration = 0; iteration < limit; ++iteration) {
            const bool guided = ranked && iteration % 2 == 0;
            const auto pool =
                guided ? std::min(n, std::size_t(16) << std::min<std::size_t>(result.ranked_trials / 32, 6)) : n;
            auto &random = guided ? quality_rng : rng;
            if (guided) {
                ++result.ranked_trials;
                result.largest_ranked_pool = std::max(result.largest_ranked_pool, pool);
            } else
                ++result.uniform_trials;
            std::array<std::size_t, 4> sample{};
            for (std::size_t k = 0; k < 4; ++k) {
                for (;;) {
                    const auto index = random.bounded(pool);
                    const auto candidate = guided ? order[index] : index;
                    if (std::find(sample.begin(), sample.begin() + k, candidate) == sample.begin() + k) {
                        sample[k] = candidate;
                        break;
                    }
                }
            }
            std::sort(sample.begin(), sample.end());
            consider(sample);
            double exact_success = 1;
            for (std::size_t j = 0; j < 4; ++j)
                exact_success *= best.count > j ? double(best.count - j) / (n - j) : 0.;
            if (exact_success > 0) {
                const double required =
                    exact_success >= 1 ? 0 : std::ceil(std::log1p(-config.confidence) / std::log1p(-exact_success));
                const auto target = required >= double(std::numeric_limits<std::size_t>::max())
                                        ? std::numeric_limits<std::size_t>::max()
                                        : static_cast<std::size_t>(required);
                result.uniform_stop_target = std::max<std::size_t>(128, target);
            }
            if (ranked) {
                if (result.uniform_stop_target && *result.uniform_stop_target <= config.maximum_iterations / 2)
                    limit = std::min(limit, 2 * (*result.uniform_stop_target));
                continue;
            }
            const double fraction = double(best.count) / n, success = std::pow(fraction, 4);
            if (success >= 1)
                limit = std::min<std::size_t>(limit, 128);
            else if (success > 0) {
                const double required = std::ceil(std::log1p(-config.confidence) / std::log1p(-success));
                if (required < limit)
                    limit = std::max<std::size_t>(128, static_cast<std::size_t>(required));
            }
        }
        result.uniform_stop_quota_met =
            result.uniform_stop_target && result.uniform_trials >= *result.uniform_stop_target;
    }
    if (!result.candidate) {
        result.rejection_reasons.push_back("degenerate_correspondences");
        return result;
    }
    finish_candidate(result, best, pairs, aw, ah, bw, bh, config);
    return result;
}
GeometryResult estimate_pair_geometry(std::span<const PointPair> points, std::size_t aw, std::size_t ah, std::size_t bw,
                                      std::size_t bh, const GeometryConfig &c) {
    return estimate_geometry_impl(points, aw, ah, bw, bh, c, {});
}
GeometryResult estimate_pair_geometry_ranked(std::span<const PointPair> points, std::span<const double> priorities,
                                             std::size_t aw, std::size_t ah, std::size_t bw, std::size_t bh,
                                             const GeometryConfig &c) {
    if (priorities.size() != points.size())
        throw std::invalid_argument("Geometry priority count differs");
    return estimate_geometry_impl(points, aw, ah, bw, bh, c, priorities);
}
} // namespace panorama
