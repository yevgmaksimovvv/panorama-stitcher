#pragma once
#include "panorama/geometry.hpp"
#include "panorama/image.hpp"
#include <array>
#include <optional>
namespace panorama {
struct NativeFootprintTap {
    int x = 0, y = 0;
    double weight = 0;
};
struct NativeFootprintKernel {
    std::vector<NativeFootprintTap> taps;
    int min_x = 0, max_x = 0, min_y = 0, max_y = 0;
};
struct NativeFootprintPair {
    bool available = false;
    std::string_view status = "not_processed";
    double source_spacing = 1;
    std::array<double, 4> source_basis{1, 0, 0, 1};
    NativeFootprintKernel source, target;
};
// Symmetric comparison at a common sampling bandwidth. Each side is filtered
// by the OTHER raster's locally transformed response. The response is the
// convolution of the unit pixel box and bilinear tent: the fixed quadratic
// B-spline, support [-1.5,1.5], variance 1/4 per axis. This is our positive
// discrete cross-filter, not an exact implementation of Gaussian EWA.
// Geometry alone chooses kernels/spacing; no RGB residual chooses a filter.
NativeFootprintPair make_native_footprints(std::array<double, 4> source_to_target_jacobian);
struct NativeFilteredRegion {
    Point2d origin;
    FloatImage image;
};
struct NativeFilterResult {
    std::optional<NativeFilteredRegion> region;
    bool work_unproved = false;
    std::string_view status = "not_processed";
};
// Bounds are original pixel coordinates. Missing taps are unknown: no border
// replication, zero fill, truncated kernel or intensity-dependent mask.
// Integer sample bounds need exactly that centre; fractional bounds require
// floor/ceil neighbours. No unused extra integer neighbour is demanded.
NativeFilterResult filter_native_region(const FloatImage &original, const NativeFootprintKernel &kernel,
                                        Point2d minimum, Point2d maximum,
                                        std::size_t maximum_work = 2'000'000);
} // namespace panorama
