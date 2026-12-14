#pragma once

#include "fisheye_factory_projection.hpp"

#include <cstddef>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string_view>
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
struct NativeSeamObservation {
    FactorySeamEdge edge;
    std::string_view primary_reason;
};

using FactoryRayMap = std::function<capture_calibration::Ray(std::size_t,capture_calibration::Ray)>;
using SeamSourceProjection =
    std::function<std::optional<cv::Point2d>(std::size_t,capture_calibration::Ray)>;

struct ObliqueSeamEvidence { std::size_t aligned=0, displaced=0; };

double mixed_seam_chart_radius();

struct NewFactorySeamEvidence {
    std::size_t aligned=0,displaced=0,unmeasured=0;
    std::optional<FactorySeamEdge> first_displaced;
};

// The native pose and optics are fixed. A retained boundary has the same
// source geometry even though the two labels may be presented in reverse.
NewFactorySeamEvidence inspect_new_factory_seams(const FactoryCapture& capture,
    const RgbImage& before,const RgbImage& after,const FactoryRayMap& map);

struct FactorySeamGeometry {
    std::size_t aligned = 0, displaced = 0, unmeasured = 0, wrap_edges = 0;
    std::vector<FactorySeamEdge> edges;
};

FactorySeamGeometry review_factory_seam_geometry(const FactoryCapture &capture,
    const std::filesystem::path &image, const RgbImage &owners, const FactoryRayMap *map=nullptr,
    bool additional=false, bool unit_oblique_rays=false);
void verify_legacy_v1_overlap(const FactoryCapture &capture,const std::filesystem::path &logs);

// Owner codes are source index plus one. The projection must reject every
// ray whose bilinear support falls outside the acquired native aperture.
FactorySeamGeometry review_mixed_seam_geometry(const std::filesystem::path &image,
    const RgbImage &owners,std::span<const RgbImage *const> sources,
    const SeamSourceProjection &project);
FactorySeamGeometry review_mixed_seam_geometry(const std::filesystem::path &image,
    const RgbImage &owners,std::span<const RgbImage *const> sources,
    const SeamSourceProjection &project,ObliqueSeamEvidence &oblique);
FactorySeamGeometry review_mixed_seam_geometry_with_records(const std::filesystem::path &image,
    const RgbImage &owners,std::span<const RgbImage *const> sources,const SeamSourceProjection &project,
    std::vector<NativeSeamObservation> &records,ObliqueSeamEvidence *oblique=nullptr);

// Read and verify native grayscale in camera-pair order. The serialized
// edge and witness records retain the normal raster traversal order.
FactorySeamGeometry review_mixed_streamed_seam_geometry(const std::filesystem::path &image,
    const RgbImage &owners,std::size_t source_count,const std::function<cv::Mat(std::size_t)> &load,
    const SeamSourceProjection &project,std::vector<NativeSeamObservation> *records,
    ObliqueSeamEvidence *oblique);

} // namespace fisheye_cli
} // namespace panorama
