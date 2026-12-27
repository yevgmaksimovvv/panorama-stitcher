#pragma once

#include "fisheye_factory.hpp"
#include "fisheye_factory_geometry.hpp"

#include <array>
#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

namespace panorama::fisheye_cli {

struct FactoryPlane {
    std::size_t seed;
    std::array<capture_calibration::Rotation,2> cameras;
    capture_calibration::Ray normal, bearing, centre;
    double full_depth, full_bearing, radius, feather, derivative_bound;

    capture_calibration::Ray apply(const FactoryCapture &capture,std::size_t sensor,
                                   capture_calibration::Ray ray) const;
};

struct FactoryPlaneSearch {
    std::vector<FactoryPlane> planes;
    std::string_view reason;
};

FactoryPlaneSearch fit_factory_planes(const FactoryCapture &capture,std::size_t width,
    std::span<const FactorySeamEdge> edges,std::span<const std::size_t> colour_centres,
    const std::filesystem::path &logs);

struct FactoryMotionAudit {
    std::size_t probed = 0, controlled = 0, confirms = 0, distinct_windows = 0;
};
FactoryMotionAudit verify_factory_plane_motion(const FactoryCapture &capture,const FactoryPlane &plane,
    const std::filesystem::path &before,const std::filesystem::path &after,const RgbImage &owners,
    std::span<const FactorySeamEdge> old_edges,std::span<const FactorySeamEdge> new_edges,
    const std::filesystem::path &ledger);

struct FactoryPlaneExport {
    std::size_t seed, corrected, still_displaced, became_unknown, overlap;
    std::filesystem::path directory;
    RgbImage aperture;
    FactoryBlendAudit blend;
    FactorySeamGeometry geometry;
    FactoryMotionAudit motion;
};

std::optional<FactoryPlaneExport> select_factory_plane(std::ostream &diagnostics,const FactoryCapture &capture,const std::filesystem::path &base,
    const std::filesystem::path &scratch,const std::filesystem::path &logs,const RgbImage &owners,
    const RgbImage &coverage,const SphericalComposition &composition,const FactoryBlendAudit &colour,
    const FactorySeamGeometry &geometry,bool constrain_edges);

} // namespace panorama::fisheye_cli
