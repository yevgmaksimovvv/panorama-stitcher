#pragma once

#include "panorama/rotation_camera.hpp"

namespace panorama::detail {
struct SceneBundleProjection {
    Point2d pixel;
    std::array<std::array<double,3>,2> point_jacobian, rotation_jacobian;
};
// World point/centre, and a left-world SO(3) increment. A centre
// derivative is the negative of the world-point derivative.
std::optional<SceneBundleProjection> scene_bundle_projection(
    const RotationCamera &camera, Direction3d centre, Direction3d point);
} // namespace panorama::detail
