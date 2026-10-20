#include "panorama/spatial_geometry.hpp"
#include "panorama/image.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>
namespace panorama {
namespace {
double percentile(std::vector<double> values) {
    if (values.empty())
        return -1;
    std::sort(values.begin(), values.end());
    return values[std::size_t(.95 * (values.size() - 1))];
}
double cross(Point2d a, Point2d b, Point2d c) { return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x); }
double hull_fraction(std::vector<Point2d> points, std::size_t w, std::size_t h) {
    std::sort(points.begin(), points.end(), [](auto a, auto b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
    points.erase(std::unique(points.begin(), points.end(), [](auto a, auto b) { return a.x == b.x && a.y == b.y; }),
                 points.end());
    if (points.size() < 3)
        return 0;
    std::vector<Point2d> hull;
    for (auto p : points) {
        while (hull.size() > 1 && cross(hull[hull.size() - 2], hull.back(), p) <= 0)
            hull.pop_back();
        hull.push_back(p);
    }
    const auto lower = hull.size();
    for (auto it = points.rbegin() + 1; it != points.rend(); ++it) {
        while (hull.size() > lower && cross(hull[hull.size() - 2], hull.back(), *it) <= 0)
            hull.pop_back();
        hull.push_back(*it);
    }
    hull.pop_back();
    long double twice = 0;
    for (std::size_t i = 0; i < hull.size(); ++i) {
        const auto a = hull[i], b = hull[(i + 1) % hull.size()];
        twice += static_cast<long double>(a.x) * b.y - static_cast<long double>(a.y) * b.x;
    }
    return double(std::abs(twice) / (2.L * w * h));
}
bool bounded(const Homography &h, std::size_t w, std::size_t height) {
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
double drift(const Homography &a, const Homography &ia, const Homography &b, const Homography &ib, const PointPair &p) {
    const auto x = project(a, p.left), y = project(b, p.left), u = project(ia, p.right), v = project(ib, p.right);
    return x && y && u && v ? std::max(std::hypot(x->x - y->x, x->y - y->y), std::hypot(u->x - v->x, u->y - v->y))
                            : std::numeric_limits<double>::infinity();
}
struct Box {
    double minx = std::numeric_limits<double>::infinity(), miny = minx, maxx = -minx, maxy = -minx;
    void add(Point2d p) {
        minx = std::min(minx, p.x);
        maxx = std::max(maxx, p.x);
        miny = std::min(miny, p.y);
        maxy = std::max(maxy, p.y);
    }
    bool contains(Point2d p) const { return p.x >= minx && p.x <= maxx && p.y >= miny && p.y <= maxy; }
};
} // namespace
SpatialGeometryAudit audit_spatial_geometry(std::span<const PointPair> points, std::span<const std::uint8_t> support,
                                            std::size_t aw, std::size_t ah, std::size_t bw, std::size_t bh,
                                            const SpatialGeometryConfig &c) {
    if (c.columns < 2 || c.columns > 8 || c.rows < 2 || c.rows > 8 || c.maximum_fits > 64 ||
        2 * (c.columns + c.rows + c.columns * c.rows) > c.maximum_fits || c.maximum_points < 8 ||
        c.maximum_points > 5000 || points.size() > c.maximum_points || support.size() != points.size() ||
        c.maximum_selected_points < 8 || c.maximum_selected_points > 1000 || c.minimum_training < 8 ||
        c.minimum_training > std::min(c.maximum_points, c.maximum_selected_points) || c.minimum_heldout < 4 ||
        c.minimum_heldout > std::min(c.maximum_points, c.maximum_selected_points) ||
        !std::isfinite(c.minimum_training_hull) || c.minimum_training_hull <= 0 || c.minimum_training_hull > .5 ||
        aw < 2 || ah < 2 || bw < 2 || bh < 2 || checked_area(aw, ah) > 8000000 || checked_area(bw, bh) > 8000000)
        throw std::invalid_argument("Invalid spatial geometry audit dimensions/configuration");
    SpatialGeometryAudit out;
    out.point_maximum_drift.assign(points.size(), -1);
    out.point_measurements.resize(points.size());
    std::vector<PointPair> selected;
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto &p = points[i];
        if (support[i] > 1)
            throw std::invalid_argument("Invalid spatial audit support mask");
        for (auto [v, w, h] : {std::tuple{p.left, aw, ah}, std::tuple{p.right, bw, bh}})
            if (!std::isfinite(v.x) || !std::isfinite(v.y) || v.x < 0 || v.y < 0 || v.x > w - 1 || v.y > h - 1)
                throw std::invalid_argument("Spatial audit correspondence outside its image");
        if (support[i])
            selected.push_back(p);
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
    out.full_model = fit_homography(selected);
    const auto inverse = out.full_model ? invert_homography(*out.full_model) : std::nullopt;
    if (!inverse) {
        out.full_model.reset();
        out.status = "rank_deficient_full_fit";
        return out;
    }
    if (!bounded(*out.full_model, aw, ah) || !bounded(*inverse, bw, bh)) {
        out.full_model.reset();
        out.status = "unsupported_full_footprint";
        return out;
    }
    std::vector<double> full_errors;
    for (const auto &p : selected)
        full_errors.push_back(symmetric_transfer_error(*out.full_model, *inverse, p));
    out.full_fit_p95 = percentile(full_errors);
    for (bool target : {false, true})
        for (auto kind : {SpatialOmission::row, SpatialOmission::column, SpatialOmission::cell}) {
            const auto count = kind == SpatialOmission::row      ? c.rows
                               : kind == SpatialOmission::column ? c.columns
                                                                 : c.rows * c.columns;
            for (std::size_t block = 0; block < count; ++block) {
                SpatialGeometryFold f;
                f.target_partition = target;
                f.omission = kind;
                f.partition = block;
                std::vector<PointPair> training;
                std::vector<Point2d> left, right;
                Box a_box, b_box;
                for (std::size_t i = 0; i < points.size(); ++i) {
                    if (!support[i])
                        continue;
                    const auto p = target ? points[i].right : points[i].left;
                    const auto x = std::min(c.columns - 1, std::size_t(p.x * c.columns / (target ? bw : aw))),
                               y = std::min(c.rows - 1, std::size_t(p.y * c.rows / (target ? bh : ah)));
                    const auto group = kind == SpatialOmission::row      ? y
                                       : kind == SpatialOmission::column ? x
                                                                         : y * c.columns + x;
                    if (group == block) {
                        f.heldout_indices.push_back(i);
                        continue;
                    }
                    f.training_indices.push_back(i);
                    training.push_back(points[i]);
                    left.push_back(points[i].left);
                    right.push_back(points[i].right);
                    a_box.add(points[i].left);
                    b_box.add(points[i].right);
                }
                f.status = "insufficient_heldout_support";
                if (f.heldout_indices.size() >= c.minimum_heldout) {
                    f.status = "insufficient_training_support";
                    if (training.size() >= c.minimum_training) {
                        f.training_hull_source = hull_fraction(left, aw, ah);
                        f.training_hull_target = hull_fraction(right, bw, bh);
                        f.status = "insufficient_training_coverage";
                        if (std::min(f.training_hull_source, f.training_hull_target) >= c.minimum_training_hull) {
                            f.model = fit_homography(training);
                            const auto back = f.model ? invert_homography(*f.model) : std::nullopt;
                            f.status = "rank_deficient_training_fit";
                            if (back) {
                                f.status = "unsupported_training_footprint";
                                if (bounded(*f.model, aw, ah) && bounded(*back, bw, bh)) {
                                    std::vector<double> train_errors;
                                    for (const auto &p : training)
                                        train_errors.push_back(symmetric_transfer_error(*f.model, *back, p));
                                    f.training_p95 = percentile(train_errors);
                                    for (auto i : f.heldout_indices) {
                                        const auto &p = points[i];
                                        f.heldout_full_error.push_back(
                                            symmetric_transfer_error(*out.full_model, *inverse, p));
                                        f.heldout_fit_error.push_back(symmetric_transfer_error(*f.model, *back, p));
                                        const double d = drift(*out.full_model, *inverse, *f.model, *back, p);
                                        f.heldout_model_drift.push_back(d);
                                        f.outside_training_bbox.push_back(!a_box.contains(p.left) ||
                                                                          !b_box.contains(p.right));
                                        out.point_maximum_drift[i] = std::max(out.point_maximum_drift[i], d);
                                        ++out.point_measurements[i];
                                    }
                                    f.heldout_full_p95 = percentile(f.heldout_full_error);
                                    f.heldout_fit_p95 = percentile(f.heldout_fit_error);
                                    f.drift_p95 = percentile(f.heldout_model_drift);
                                    f.measured = true;
                                    f.status = "measured_relative_spatial_sensitivity";
                                    ++out.measured_fits;
                                    out.worst_heldout_drift_p95 = std::max(out.worst_heldout_drift_p95, f.drift_p95);
                                }
                            }
                        }
                    }
                }
                out.folds.push_back(std::move(f));
            }
        }
    out.measured = out.measured_fits > 0;
    out.status = out.measured ? "relative_spatial_sensitivity_only" : "insufficient_spatial_resampling";
    return out;
}
} // namespace panorama
