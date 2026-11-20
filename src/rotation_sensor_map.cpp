#include "panorama/rotation_sensor_map.hpp"

#include "panorama/detail/rounded_interval.hpp"
#include "panorama/series_graph.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace panorama {
bool rotation_sensor_kernel_fits(Point2d centre, double radius) {
    const auto limit=detail::interval(radius);
    return std::isfinite(radius) && radius>0 && std::isfinite(centre.x) && std::isfinite(centre.y) &&
           (detail::interval(centre.x)-limit).lo>=0 && (detail::interval(centre.x)+limit).hi<=1 &&
           (detail::interval(centre.y)-limit).lo>=0 && (detail::interval(centre.y)+limit).hi<=1;
}

bool certify_rotation_sensor_field(const LocalDeformation &field) {
    if (!std::ranges::all_of(field.centres,[&](Point2d p){return rotation_sensor_kernel_fits(p,field.radius);}))
        return false;
    auto checked=field;
    return certify_local_deformation(checked) && checked.lipschitz_bound==field.lipschitz_bound &&
           checked.displacement_bound.x==field.displacement_bound.x &&
           checked.displacement_bound.y==field.displacement_bound.y;
}

Homography rotation_sensor_relative_homography(const RotationCamera &from, const RotationCamera &to) {
    const auto &a=from.intrinsics(), &b=to.intrinsics();
    const auto &r=to.camera_to_world();
    const Homography inverse_rotation{r[0],r[3],r[6],r[1],r[4],r[7],r[2],r[5],r[8]};
    const Homography intrinsics{b.fx,0,b.cx,0,b.fy,b.cy,0,0,1};
    const Homography inverse_intrinsics{1/a.fx,0,-a.cx/a.fx,0,1/a.fy,-a.cy/a.fy,0,0,1};
    const auto source_rays=multiply_homographies(from.camera_to_world(),inverse_intrinsics);
    const auto target_ideal=multiply_homographies(intrinsics,inverse_rotation);
    const auto relative=source_rays&&target_ideal?multiply_homographies(*target_ideal,*source_rays):std::nullopt;
    if (!relative)
        throw std::invalid_argument("Relative physical camera map is singular");
    return *relative;
}

std::optional<Point2d> map_rotation_sensor_pair(const RotationCamera &from, const RotationCamera &to,
    const LocalDeformation *source, const LocalDeformation *target, Point2d point,
    std::size_t inverse_iterations, bool *unproved) {
    const auto &a=from.intrinsics(),&b=to.intrinsics();
    const auto acquired=[](const PinholeIntrinsics &k,Point2d p) {
        return p.x>=-.5 && p.y>=-.5 && p.x<=k.width-.5 && p.y<=k.height-.5;
    };
    if (!acquired(a,point))
        return {};
    const auto deformed=deform_image_coordinate(source,a.width,a.height,point);
    const auto ray=from.original_direction(deformed);
    if (!ray) {
        if (unproved)
            *unproved=true;
        return {};
    }
    const auto mapped=to.original_coordinate(*ray);
    if (!mapped || !target)
        return mapped;
    const auto original=undeform_image_coordinate(target,b.width,b.height,*mapped,inverse_iterations);
    if (!original || !acquired(b,*original)) {
        if (unproved)
            *unproved=true;
        return {};
    }
    return original;
}
} // namespace panorama
