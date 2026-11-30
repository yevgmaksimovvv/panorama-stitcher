#include "panorama/rotation_translation.hpp"
#include "panorama/detail/jacobi9.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

namespace panorama {
namespace {
using Vector = std::array<double, 3>;
constexpr double precision = 256 * std::numeric_limits<double>::epsilon();
constexpr auto infinite = std::numeric_limits<double>::infinity();

Vector vector(Direction3d p) { return {p.x, p.y, p.z}; }
Direction3d direction(Vector p) { return {p[0], p[1], p[2]}; }
double dot(Vector a, Vector b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
Vector sum(Vector a, Vector b) { return {a[0]+b[0], a[1]+b[1], a[2]+b[2]}; }
Vector scale(Vector a, double s) { return {s*a[0], s*a[1], s*a[2]}; }
Vector cross(Vector a, Vector b) {
    return {a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]};
}
double length(Vector a) { return std::hypot(a[0], a[1], a[2]); }
std::optional<Vector> unit(Vector a) {
    const double norm = length(a);
    if (!std::isfinite(norm) || norm <= precision)
        return {};
    return scale(a, 1/norm);
}
Vector world(const RotationCamera &camera, Vector p) {
    const auto &m = camera.camera_to_world();
    return {m[0]*p[0] + m[1]*p[1] + m[2]*p[2], m[3]*p[0] + m[4]*p[1] + m[5]*p[2],
            m[6]*p[0] + m[7]*p[1] + m[8]*p[2]};
}
struct Ray {
    Vector unit;
    std::array<Vector, 2> derivatives;
};
std::optional<Ray> sensor_ray(const RotationCamera &camera, Point2d p) {
    const auto ray = camera.original_direction(p);
    if (!ray)
        return {};
    const auto &k = camera.intrinsics();
    const double x = p.x-k.cx, y = p.y-k.cy, beta = camera.division_coefficient()/camera.aperture_radius_squared();
    // Direction before unit normalization, multiplied by the positive division
    // denominator. This equivalent form needs neither numerical differences
    // nor an inverse lens to take native sensor derivatives.
    const double norm = length({x/k.fx, y/k.fy, 1+beta*(x*x+y*y)});
    const auto a = vector(*ray);
    const auto differential = [&](Vector v) {
        v = world(camera, v);
        return scale(sum(v, scale(a, -dot(a,v))), 1/norm);
    };
    return Ray{a, {differential({1/k.fx, 0, 2*beta*x}), differential({0, 1/k.fy, 2*beta*y})}};
}
std::optional<Ray> sensor_ray(const CalibratedRayCamera &camera, Point2d p) {
    const auto direction_at = [&](Point2d q) -> std::optional<Vector> {
        const auto result = camera.direction(q);
        return result ? unit(vector(*result)) : std::nullopt;
    };
    const auto centre = direction_at(p);
    if (!centre)
        return {};
    Ray ray{*centre,{}};
    constexpr double step = .25;
    for (std::size_t axis = 0; axis < ray.derivatives.size(); ++axis) {
        auto lo = p,hi = p;
        (axis ? lo.y : lo.x) -= step;
        (axis ? hi.y : hi.x) += step;
        const auto before = direction_at(lo),after = direction_at(hi);
        if (!before && !after)
            return {};
        // Use both sides inside the sensor and the acquired side at an edge.
        const auto delta = sum(after.value_or(*centre),scale(before.value_or(*centre),-1));
        const auto span = before && after ? 2*step : step;
        ray.derivatives[axis] = scale(sum(delta,scale(*centre,-dot(delta,*centre))),1/span);
    }
    return ray;
}
struct Constraint {
    Vector a, b, n;
    std::array<Vector, 4> differential;
    double weight;
};
template<class Camera> std::optional<Constraint> constraint(const Camera &left, const Camera &right,
                                    const TranslationPairObservation &row) {
    const auto a = sensor_ray(left, row.points.left), b = sensor_ray(right, row.points.right);
    if (!a || !b)
        return {};
    return Constraint{a->unit, b->unit, cross(a->unit,b->unit),
        {cross(a->derivatives[0],b->unit), cross(a->derivatives[1],b->unit),
         cross(a->unit,b->derivatives[0]), cross(a->unit,b->derivatives[1])}, row.weight};
}
double variance(const Constraint &r, Vector t) {
    double v = 0;
    for (const auto &d : r.differential)
        v += std::pow(dot(d,t), 2);
    return v;
}
double error(const Constraint &r, Vector t, double v) {
    return v > precision*precision ? std::abs(dot(r.n,t))/std::sqrt(v) : infinite;
}
double loss(std::span<const Constraint> rows, Vector t, double huber) {
    double value = 0;
    for (const auto &r : rows) {
        const auto e = error(r, t, variance(r,t));
        value += r.weight * (e <= huber ? e*e : huber*(2*e-huber));
    }
    return value;
}
std::optional<Vector> solve(std::span<const Constraint> rows, std::optional<Vector> start, double huber) {
    std::array<std::array<double,9>,9> matrix{};
    double maximum_normal = 0;
    for (const auto &r : rows) {
        double w = r.weight;
        if (start) {
            const auto v = variance(r,*start), e = error(r,*start,v);
            if (!std::isfinite(e))
                return {};
            w *= std::min(1., huber / std::max(e,precision)) / v;
        }
        maximum_normal = std::max(maximum_normal,length(r.n));
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j)
                matrix[i][j] += w * r.n[i] * r.n[j];
    }
    const auto trace = matrix[0][0]+matrix[1][1]+matrix[2][2];
    if (maximum_normal <= precision || !(trace > 0) || !std::isfinite(trace))
        return {};
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            matrix[i][j] /= trace;
    for (std::size_t i = 3; i < 9; ++i)
        matrix[i][i] = 2;
    const auto eig = detail::jacobi9(matrix);
    std::array<std::size_t,3> order{0,1,2};
    std::ranges::sort(order, {}, [&](std::size_t i) { return eig.values[i]; });
    if (eig.values[order[1]] <= precision || eig.values[order[1]] - eig.values[order[0]] <= precision)
        return {};
    const auto k = order.front();
    return unit({eig.vectors[0][k],eig.vectors[1][k],eig.vectors[2][k]});
}
std::optional<std::array<double,2>> depths(Vector a, Vector b, Vector t) {
    const auto n = cross(a,b);
    const auto n2 = dot(n,n);
    if (n2 <= precision*precision)
        return {};
    return std::array{dot(cross(t,b),n)/n2, dot(cross(t,a),n)/n2};
}
double pixel_error(std::optional<Point2d> a, std::optional<Point2d> b, PointPair observed) {
    if (!a || !b)
        return -1;
    return std::max(std::hypot(a->x-observed.left.x, a->y-observed.left.y),
                    std::hypot(b->x-observed.right.x, b->y-observed.right.y));
}
template<class Camera> RotationTranslationFit fit_translation(const Camera &left, const Camera &right,
                                                 std::span<const TranslationPairObservation> fitting,
                                                 double huber_pixels) {
    if (!std::isfinite(huber_pixels) || huber_pixels <= 0 || fitting.size() > 4096)
        throw std::invalid_argument("Invalid translation fitting budget or loss scale");
    RotationTranslationFit result;
    result.fitting_rows = fitting.size();
    result.status = "insufficient_fitting_observations";
    if (fitting.size() < 8)
        return result;
    std::vector<Constraint> rows;
    rows.reserve(fitting.size());
    for (const auto &row : fitting) {
        if (!std::isfinite(row.weight) || row.weight <= 0 || row.weight > 1)
            throw std::invalid_argument("Invalid translation fitting weight");
        const auto r = constraint(left, right, row);
        if (!r) {
            result.status = "unacquired_fitting_observation";
            return result;
        }
        rows.push_back(*r);
    }
    auto best = solve(rows, {}, huber_pixels);
    result.status = "undetermined_baseline_direction";
    if (!best)
        return result;
    auto score = loss(rows, *best, huber_pixels);
    // A two-plane intersection supplies extra starts. Every start is scored
    // on ALL fitting rows using the same robust loss, with no inlier deletion.
    std::mt19937_64 random(0);
    for (unsigned i = 0; i < 128; ++i) {
        const auto &a = rows[random() % rows.size()], &b = rows[random() % rows.size()];
        const auto proposal = unit(cross(a.n,b.n));
        if (!proposal)
            continue;
        const auto candidate = loss(rows, *proposal, huber_pixels);
        if (candidate < score) {
            best = proposal;
            score = candidate;
        }
    }
    if (!std::isfinite(score))
        return result;
    for (unsigned i = 0; i < 16; ++i) {
        auto proposal = solve(rows, best, huber_pixels);
        if (!proposal)
            break;
        if (dot(*best,*proposal) < 0)
            *proposal = scale(*proposal,-1);
        const auto candidate = loss(rows, *proposal, huber_pixels);
        if (candidate >= score)
            break;
        best = proposal;
        score = candidate;
    }
    std::array<std::size_t,2> counts{};
    std::array<double,2> support{};
    for (const auto &r : rows) {
        if (error(r,*best,variance(r,*best)) > huber_pixels)
            continue;
        const auto d = depths(r.a,r.b,*best);
        if (!d || (*d)[0]*(*d)[1] <= 0)
            continue;
        const bool reversed = (*d)[0] < 0;
        ++counts[reversed];
        support[reversed] += r.weight;
    }
    const bool reversed = support[1] > support[0];
    result.positive_depth_inliers = counts[reversed];
    result.opposite_depth_inliers = counts[!reversed];
    result.robust_training_loss = score;
    if (counts[reversed] < 2 || std::abs(support[0]-support[1]) <= precision) {
        result.status = "undetermined_baseline_sign";
        return result;
    }
    result.available = true;
    result.status = "translation_proposal";
    result.baseline = direction(scale(*best, reversed ? -1 : 1));
    return result;
}

template<class Direction,class Coordinate>
RotationTranslationMeasurement measure_translation(const Direction &direction_at,const Coordinate &coordinate_at,
                                                    const RotationTranslationFit &fit,PointPair observed) {
    RotationTranslationMeasurement result;
    const auto a = direction_at(false,observed.left),b = direction_at(true,observed.right);
    if (!a || !b) {
        result.status = "unacquired_observation";
        return result;
    }
    const auto x = vector(*a), y = vector(*b);
    if (const auto rigid = unit(sum(x,y)))
        result.rotation_correction_px = pixel_error(coordinate_at(false,direction(*rigid)),
                                                    coordinate_at(true,direction(*rigid)), observed);
    if (!fit.available)
        return result;
    const auto t = unit(vector(fit.baseline));
    if (!t)
        throw std::invalid_argument("Invalid fitted baseline direction");
    const auto d = depths(x,y,*t);
    if (!d) {
        result.status = "unresolved_depth";
        return result;
    }
    result.left_depth_in_baselines = (*d)[0];
    result.right_depth_in_baselines = (*d)[1];
    if ((*d)[0] <= 0 || (*d)[1] <= 0) {
        result.status = "nonpositive_depth";
        return result;
    }
    const auto p = scale(sum(scale(x,(*d)[0]), sum(*t,scale(y,(*d)[1]))), .5);
    const auto from_right = sum(p,scale(*t,-1));
    result.translation_correction_px =
        pixel_error(coordinate_at(false,direction(p)), coordinate_at(true,direction(from_right)), observed);
    result.status = result.translation_correction_px >= 0 ? "measured" : "reprojection_outside_aperture";
    return result;
}
} // namespace

RotationTranslationFit fit_rotation_translation(const RotationCamera &left,const RotationCamera &right,
                                                 std::span<const TranslationPairObservation> fitting,double huber_pixels) {
    return fit_translation(left,right,fitting,huber_pixels);
}
RotationTranslationFit fit_rotation_translation(const CalibratedRayCamera &left,const CalibratedRayCamera &right,
                                                 std::span<const TranslationPairObservation> fitting,double huber_pixels) {
    if (!left.direction || !right.direction)
        throw std::invalid_argument("Calibrated camera has no ray mapping");
    return fit_translation(left,right,fitting,huber_pixels);
}
RotationTranslationMeasurement measure_rotation_translation(const RotationCamera &left,const RotationCamera &right,
                                                            const RotationTranslationFit &fit,PointPair observed) {
    return measure_translation([&](bool b,Point2d p) {return (b ? right : left).original_direction(p);},
        [&](bool b,Direction3d d) {return (b ? right : left).original_coordinate(d);},fit,observed);
}
RotationTranslationMeasurement measure_rotation_translation(const CalibratedRayCamera &left,const CalibratedRayCamera &right,
                                                            const RotationTranslationFit &fit,PointPair observed) {
    if (!left.direction || !right.direction || !left.coordinate || !right.coordinate)
        throw std::invalid_argument("Calibrated camera has incomplete projection");
    return measure_translation([&](bool b,Point2d p) -> std::optional<Direction3d> {
        const auto d = (b ? right : left).direction(p);
        const auto u = d ? unit(vector(*d)) : std::nullopt;
        return u ? std::optional(direction(*u)) : std::nullopt;
    },[&](bool b,Direction3d d) {return (b ? right : left).coordinate(d);},fit,observed);
}
} // namespace panorama
