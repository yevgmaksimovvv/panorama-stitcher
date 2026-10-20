#include "panorama/adaptive_alignment.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace panorama {
namespace {
double cross(Point2d a, Point2d b, Point2d c) { return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x); }
double coverage(std::vector<Point2d> p, std::size_t w, std::size_t h) {
    if (p.size() < 3)
        return 0;
    std::sort(p.begin(), p.end(), [](auto a, auto b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
    p.erase(std::unique(p.begin(), p.end(), [](auto a, auto b) { return a.x == b.x && a.y == b.y; }), p.end());
    if (p.size() < 3)
        return 0;
    std::vector<Point2d> hull;
    for (auto q : p) {
        while (hull.size() > 1 && cross(hull[hull.size() - 2], hull.back(), q) <= 0)
            hull.pop_back();
        hull.push_back(q);
    }
    const auto lower = hull.size();
    for (std::size_t i = p.size() - 1; i > 0; --i) {
        auto q = p[i - 1];
        while (hull.size() > lower && cross(hull[hull.size() - 2], hull.back(), q) <= 0)
            hull.pop_back();
        hull.push_back(q);
    }
    double area = 0;
    for (std::size_t i = 1; i < hull.size(); ++i)
        area += hull[i - 1].x * hull[i].y - hull[i].x * hull[i - 1].y;
    return std::abs(area) / (2. * w * h);
}
double quantile(std::vector<double> v, double q) {
    if (v.empty())
        return -1;
    std::sort(v.begin(), v.end());
    return v[static_cast<std::size_t>(std::floor(q * (v.size() - 1)))];
}
} // namespace
AlignmentAudit audit_alignment_mapping(std::span<const AlignmentAuditPoint> points,
                                       const AlignmentPointMapping &forward, const AlignmentPointMapping &backward,
                                       std::size_t aw, std::size_t ah, std::size_t bw, std::size_t bh,
                                       double threshold) {
    if (aw < 2 || ah < 2 || bw < 2 || bh < 2 || checked_area(aw, ah) > 8'000'000 || checked_area(bw, bh) > 8'000'000 ||
        points.size() > 3000 || !std::isfinite(threshold) || threshold <= 0 || threshold > 10)
        throw std::invalid_argument("Invalid common alignment audit dimensions/budget");
    for (const auto &v : points) {
        const auto &p = v.points;
        for (const auto [q, w, h] : {std::tuple{p.left, aw, ah}, std::tuple{p.right, bw, bh}})
            if (!std::isfinite(q.x) || !std::isfinite(q.y) || q.x < 0 || q.y < 0 || q.x > w - 1 || q.y > h - 1)
                throw std::invalid_argument("Audit claim outside image");
    }
    AlignmentAudit out;
    out.errors.resize(points.size(), std::numeric_limits<double>::infinity());
    if (!forward || !backward)
        return out;
    out.model_available = true;
    std::vector<Point2d> left, right;
    std::vector<double> inlier_errors;
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto &p = points[i].points;
        const auto a = forward(p.left), b = backward(p.right);
        const bool valid =
            a && b && std::isfinite(a->x) && std::isfinite(a->y) && std::isfinite(b->x) && std::isfinite(b->y);
        const double error = valid ? std::max(std::hypot(a->x - p.right.x, a->y - p.right.y),
                                              std::hypot(b->x - p.left.x, b->y - p.left.y))
                                   : std::numeric_limits<double>::infinity();
        out.errors[i] = error;
        if (error <= threshold) {
            ++out.inliers;
            left.push_back(p.left);
            right.push_back(p.right);
            inlier_errors.push_back(error);
        }
    }
    out.inlier_ratio = points.empty() ? 0 : double(out.inliers) / points.size();
    out.hull_left = coverage(left, aw, ah);
    out.hull_right = coverage(right, bw, bh);
    out.median_error = quantile(inlier_errors, .5);
    out.p95_error = quantile(inlier_errors, .95);
    const double radius = std::max(24., .1 * std::sqrt(double(bw) * bh)), max_residual = .1 * std::hypot(bw, bh);
    for (std::size_t y = 0; y < bh; y += 32)
        for (std::size_t x = 0; x < bw; x += 32) {
            const Point2d centre{(x + std::min(x + 31, bw - 1)) / 2., (y + std::min(y + 31, bh - 1)) / 2.};
            std::size_t support = 0;
            std::vector<Point2d> residuals;
            for (std::size_t i = 0; i < points.size(); ++i) {
                const auto &p = points[i].points;
                if (std::hypot(p.right.x - centre.x, p.right.y - centre.y) > radius)
                    continue;
                if (out.errors[i] <= threshold)
                    ++support;
                else if (out.errors[i] < max_residual) {
                    if (const auto predicted = forward(p.left))
                        residuals.push_back({p.right.x - predicted->x, p.right.y - predicted->y});
                }
            }
            if (residuals.size() < 3 || residuals.size() <= support)
                continue;
            Point2d mean{};
            for (auto v : residuals) {
                mean.x += v.x;
                mean.y += v.y;
            }
            mean.x /= residuals.size();
            mean.y /= residuals.size();
            double variance = 0;
            for (auto v : residuals)
                variance += (v.x - mean.x) * (v.x - mean.x) + (v.y - mean.y) * (v.y - mean.y);
            variance /= residuals.size();
            const double length = std::hypot(mean.x, mean.y);
            if (length > threshold && std::sqrt(variance) <= std::max(1., .35 * length))
                out.conflict_centres.push_back(centre);
        }
    return out;
}
AlignmentAudit audit_alignment_model(std::span<const AlignmentAuditPoint> points,
                                     const std::optional<Homography> &model, std::size_t aw, std::size_t ah,
                                     std::size_t bw, std::size_t bh, double threshold) {
    const auto inverse = model ? invert_homography(*model) : std::nullopt;
    if (!inverse)
        return audit_alignment_mapping(points, {}, {}, aw, ah, bw, bh, threshold);
    return audit_alignment_mapping(
        points, [h = *model](Point2d p) { return project(h, p); }, [h = *inverse](Point2d p) { return project(h, p); },
        aw, ah, bw, bh, threshold);
}
} // namespace panorama
