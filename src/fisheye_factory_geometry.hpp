#pragma once

#include "fisheye_factory_projection.hpp"

#include <cstddef>
#include <filesystem>
#include <functional>
#include <span>
#include <vector>

namespace panorama {
struct RgbImage;
namespace fisheye_cli {
struct FactoryCapture;

enum class FactoryEdgeStatus { no_evidence, aligned, unmeasured, displaced };

struct FactorySeamEdge {
    std::size_t from, to;
    FactoryEdgeStatus primary, measured;
};

using FactoryRayMap = std::function<capture_calibration::Ray(std::size_t,capture_calibration::Ray)>;
using SeamSourceProjection =
    std::function<std::optional<cv::Point2d>(std::size_t,capture_calibration::Ray)>;

double mixed_seam_chart_radius();

struct FactorySeamGeometry {
    std::size_t aligned = 0, displaced = 0, unmeasured = 0, wrap_edges = 0;
    std::vector<FactorySeamEdge> edges;
};

FactorySeamGeometry review_factory_seam_geometry(const FactoryCapture &capture,
    const std::filesystem::path &image, const RgbImage &owners, const FactoryRayMap *map=nullptr,
    bool additional=false);

// Owner codes are source index plus one. The projection must reject every
// ray whose bilinear support falls outside the acquired native aperture.
FactorySeamGeometry review_mixed_seam_geometry(const std::filesystem::path &image,
    const RgbImage &owners,std::span<const RgbImage *const> sources,
    const SeamSourceProjection &project);

} // namespace fisheye_cli
} // namespace panorama
