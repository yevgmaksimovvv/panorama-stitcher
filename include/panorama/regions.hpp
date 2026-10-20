#pragma once
#include "panorama/geometry.hpp"
#include "panorama/image.hpp"
#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace panorama {
struct ContourChain {
    std::vector<std::size_t> pixels;
    bool closed = false;
};
struct EdgeContours {
    FloatImage magnitude, suppressed;
    std::vector<std::uint8_t> mask;
    std::vector<ContourChain> chains;
    double low = 0, high = 0;
    std::size_t junctions = 0;
};
// Open chains stay open. Eight-neighbour graph without redundant diagonal bridges.
std::vector<ContourChain> trace_edge_chains(std::span<const std::uint8_t> mask, std::size_t width, std::size_t height,
                                            std::size_t *junctions = nullptr);
EdgeContours detect_contours(const FloatImage &luminance, double sigma = 1.2, double high = 0);

struct GridVertex {
    std::uint32_t x, y;
};
struct BoundaryRing {
    std::vector<GridVertex> vertices; // first vertex NOT repeated; implicitly closed
    double signed_area = 0;           // y-down: positive outer rings, negative holes
};
struct ImageRegion {
    std::size_t area = 0;
    double centroid_x = 0, centroid_y = 0;
    std::array<double, 3> colour{};
    bool touches_border = false;
    std::vector<BoundaryRing> rings;
};
struct RegionMap {
    std::size_t width = 0, height = 0, original_width = 0, original_height = 0, step = 1;
    std::vector<std::uint32_t> labels; // contiguous 1..N, 0 means outside
    std::vector<ImageRegion> regions;  // region ID minus one
};
struct RegionConfig {
    std::size_t maximum_analysis_pixels = 1'000'000, minimum_size = 64;
    double scale = 1.2, sigma = .8, edge_barrier = .04;
};
struct RegionAnalysis {
    EdgeContours contours;
    RegionMap map;
};
// Closed cell-boundary rings, including holes; not a claim that Canny gaps close.
void build_region_boundaries(RegionMap &map);
RegionAnalysis analyze_regions(const RgbImage &image, const RegionConfig &config = {});
std::uint32_t region_at(const RegionMap &map, Point2d original_pixel);

struct RegionAssociation {
    std::uint32_t source = 0, target = 0, group = 0;
    std::size_t intersection = 0, domain_pixels = 0;
    double iou = 0, margin = 0, source_visibility = 0, target_visibility = 0;
    double stability_iou = 0;
    bool accepted = false, coverage_conflict = false;
    bool seam_safety_rejected = false;
};
struct RegionGuidance {
    RegionAnalysis source, target;
    std::vector<RegionAssociation> associations; // all nonzero intersections, including rejected ones
    std::vector<std::uint32_t> groups;           // canvas-sized; 0 = no hard constraint
    std::vector<std::uint8_t> allowed;           // group IDs: 1=A, 2=B, 3=either
    std::size_t matched_regions = 0, protected_regions = 0, protected_pixels = 0;
    std::size_t baseline_conflicting_edges = 0, proposed_conflicting_edges = 0, safety_rejected_regions = 0;
    bool seam_fallback = false;
};
// Geometry-derived association, not independent evidence that H is correct.
// Input validity mask is the compositor's exact sampled footprint union.
RegionGuidance associate_regions(RegionAnalysis source, RegionAnalysis target, const Homography &h, long long origin_x,
                                 long long origin_y, std::size_t width, std::size_t height,
                                 std::span<const std::uint8_t> valid);
using RegionSourceMapping = std::function<std::optional<Point2d>(Point2d)>;
RegionGuidance associate_mapped_regions(RegionAnalysis source, RegionAnalysis target,
                                        const RegionSourceMapping &world_to_source, long long origin_x,
                                        long long origin_y, std::size_t width, std::size_t height,
                                        std::span<const std::uint8_t> valid);
} // namespace panorama
