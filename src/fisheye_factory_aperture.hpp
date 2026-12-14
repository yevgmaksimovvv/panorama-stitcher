#pragma once

#include "panorama/fisheye_aperture.hpp"
#include <array>
#include <filesystem>

namespace panorama::fisheye_cli {
struct InnerDiskFold {
    std::array<std::size_t,4> anchors_by_quadrant{};
    std::size_t rim_observations=0, supported_radius=0;
    double hull_radius=0.;
};

struct FactoryInnerDisk {
    std::size_t sensor=0;
    Point2d centre{};
    double peer_radius_bound=0.,usable_radius=0.;
    std::array<InnerDiskFold,2> folds{};
    std::optional<CircularFisheyeAperture> disk;
    std::vector<FisheyeApertureRow> native_rows;
    std::size_t supported_centres=0;
    const char *decision="insufficient_native_support";
};

// Establish an inner bound on the convex optical footprint. The peer can
// only cap the radius. All vertices and the independent replay come from
// the sensor whose outer rim could not be established.
FactoryInnerDisk measure_factory_inner_disk(const RgbImage &source,const FisheyeApertureReview &rims,
                                             std::size_t sensor,Point2d optical_centre,double peer_radius_bound);
void write_factory_inner_disk(const std::filesystem::path &path,const FactoryInnerDisk &evidence);
}
