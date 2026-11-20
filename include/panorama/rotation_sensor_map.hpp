#pragma once

#include "panorama/local_deformation.hpp"
#include "panorama/rotation_camera.hpp"

namespace panorama {
// A compact displacement with all support strictly in the sensor rectangle.
// A global no-fold certificate plus identity outside makes this a bijection of
// the original acquired aperture. It neither gains nor loses source area.
bool rotation_sensor_kernel_fits(Point2d centre, double radius);
bool certify_rotation_sensor_field(const LocalDeformation &field);

// Ideal-pixel homography with positive scale so the sign of its last row
// applied to a source point is the target camera's physical depth sign.
Homography rotation_sensor_relative_homography(const RotationCamera &from, const RotationCamera &to);

// Caller owns the already certified fields. A measured ray outside the
// aperture is distinct from a failed numerical inverse.
std::optional<Point2d> map_rotation_sensor_pair(const RotationCamera &from, const RotationCamera &to,
    const LocalDeformation *source, const LocalDeformation *target, Point2d point,
    std::size_t inverse_iterations, bool *unproved = nullptr);
} // namespace panorama
