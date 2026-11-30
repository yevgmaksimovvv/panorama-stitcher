#include "panorama/scene_native_reanchor.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace panorama {
namespace {
Direction3d minus(Direction3d a, Direction3d b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
double dot(Direction3d a, Direction3d b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
double norm(Direction3d a) { return std::hypot(a.x,a.y,a.z); }
} // namespace

std::optional<Point2d> map_scene_landmark_plane(
    const RotationCamera &source, const RotationCamera &target,
    Direction3d a, Direction3d b, Direction3d plane, Direction3d normal, Point2d native) {
    const auto ray = source.original_direction(native);
    if (!ray)
        return {};
    const auto denominator = dot(*ray,normal);
    if (std::abs(denominator) <= 1e-12*norm(normal))
        return {};
    const auto scale = dot(minus(plane,a),normal)/denominator;
    if (!(scale > 0) || !std::isfinite(scale))
        return {};
    const Direction3d target_ray{a.x-b.x+scale*ray->x,a.y-b.y+scale*ray->y,a.z-b.z+scale*ray->z};
    const auto length = norm(target_ray);
    return std::isfinite(length) && length > 1e-12 ? target.original_coordinate(target_ray) : std::nullopt;
}

namespace {
template<class Bearing,class Acquired>
std::optional<Direction3d> triangulate(
    std::size_t camera_count,std::span<const Direction3d> centres,
    std::span<const SceneTrackObservation> observations,const Bearing &bearing,const Acquired &acquired) {
    if (camera_count != centres.size() || observations.size() > camera_count)
        throw std::invalid_argument("Fixed scene triangulation context differs");
    if (observations.size() < 2)
        return {};
    // Normal equations of the orthogonal distances to the world rays.
    // This is a fixed-pose initializer, not a substitute for reprojection BA.
    std::array<std::array<double,4>,3> a{};
    for (std::size_t n = 0; n < observations.size(); ++n) {
        const auto &o = observations[n];
        if (o.frame >= camera_count || (n && observations[n-1].frame >= o.frame) ||
            !std::isfinite(o.weight) || o.weight <= 0 || o.weight > 1 ||
            !std::isfinite(o.pixel_sigma) || o.pixel_sigma < 1 || !std::isfinite(o.pixel_sigma*o.pixel_sigma))
            throw std::invalid_argument("Unordered or invalid fixed triangulation observation");
        const auto ray = bearing(o);
        if (!ray)
            return {};
        const auto &p = centres[o.frame];
        const std::array d{ray->x,ray->y,ray->z}, c{p.x,p.y,p.z};
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j) {
                const auto v = (o.weight/(o.pixel_sigma*o.pixel_sigma))*(double(i == j)-d[i]*d[j]);
                a[i][j] += v;
                a[i][3] += v*c[j];
            }
    }
    const double trace = a[0][0]+a[1][1]+a[2][2];
    for (std::size_t i = 0; i < 3; ++i) {
        auto pivot = i;
        for (std::size_t j = i+1; j < 3; ++j)
            if (std::abs(a[j][i]) > std::abs(a[pivot][i]))
                pivot = j;
        if (std::abs(a[pivot][i]) <= 1e-10*trace)
            return {};
        std::swap(a[i],a[pivot]);
        for (std::size_t j = i+1; j < 3; ++j) {
            const auto factor = a[j][i]/a[i][i];
            for (std::size_t k = i; k <= 3; ++k)
                a[j][k] -= factor*a[i][k];
        }
    }
    std::array<double,3> x{};
    for (std::size_t i = 3; i-- > 0;) {
        auto q = a[i][3];
        for (std::size_t j = i+1; j < 3; ++j)
            q -= a[i][j]*x[j];
        x[i] = q/a[i][i];
    }
    const Direction3d point{x[0],x[1],x[2]};
    for (const auto &o : observations) {
        const auto ray = minus(point,centres[o.frame]);
        const auto depth = norm(ray);
        if (!std::isfinite(depth) || depth <= 1e-12 || !acquired(o,ray))
            return {};
    }
    return point;
}
} // namespace

std::optional<Direction3d> triangulate_fixed_scene_track(
    std::span<const RotationCamera> cameras,std::span<const Direction3d> centres,
    std::span<const SceneTrackObservation> observations) {
    return triangulate(cameras.size(),centres,observations,
        [&](const auto &o) {return cameras[o.frame].original_direction(o.pixel);},
        [&](const auto &o,Direction3d d) {return cameras[o.frame].original_coordinate(d).has_value();});
}
std::optional<Direction3d> triangulate_fixed_scene_track(
    std::span<const CalibratedRayCamera> cameras,std::span<const Direction3d> centres,
    std::span<const SceneTrackObservation> observations) {
    const auto bearing = [&](const auto &o) -> std::optional<Direction3d> {
        const auto &camera = cameras[o.frame];
        if (!camera.direction || !camera.coordinate)
            throw std::invalid_argument("Calibrated triangulation camera has incomplete projection");
        const auto d = camera.direction(o.pixel);
        if (!d)
            return {};
        const auto length = norm(*d);
        return length > 0 && std::isfinite(length)
            ? std::optional(Direction3d{d->x/length,d->y/length,d->z/length}) : std::nullopt;
    };
    return triangulate(cameras.size(),centres,observations,bearing,[&](const auto &o,Direction3d d) {
        const auto observed = bearing(o);
        return observed && dot(d,*observed)>0 && cameras[o.frame].coordinate(d).has_value();
    });
}
} // namespace panorama
