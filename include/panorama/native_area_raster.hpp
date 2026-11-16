#pragma once
#include "panorama/image.hpp"
#include "panorama/inverse_mesh.hpp"
#include "panorama/radiometry.hpp"

namespace panorama {
struct NativeAreaRegion {
    double x = 0, y = 0; // Centre of the first OUTPUT pixel, in the mesh chart.
    std::size_t width = 0, height = 0;
};
struct NativeAreaBudget {
    std::size_t maximum_pixels = 8'000'000;
    std::size_t maximum_pieces = 64'000'000;
    std::size_t maximum_contributions = 128'000'000;
};
struct NativeAreaRaster {
    NativeAreaRegion region;
    std::vector<double> coverage;
    std::vector<std::array<double, 3>> linear_integral;
    double complete_mapped_area = 0, retained_mapped_area = 0;
    std::size_t pieces = 0, contributions = 0;
};
// Exact area raster of a BOX reconstruction: each acquired native pixel is
// constant on [x-.5,x+.5] x [y-.5,y+.5], in linear RGB. Split at EVERY mesh
// cell boundary; a native rectangle then maps to a straight-sided convex
// quadrilateral under the certified bilinear map. Clip it to output boxes
// and integrate polygon areas. No source extrapolation, inverse queries,
// supersampling grid, RGB8 intermediate, blending, or quality claim.
// Coverage is fractional (not a centre-in-image bit). For an affine colour
// map g*RGB+b the output integral is g*linear_integral+b*coverage.
NativeAreaRaster rasterize_native_pixel_areas(const RgbImage &image, const ForwardSourceMesh &mesh,
                                              const NativeAreaRegion &region,
                                              const NativeAreaBudget &budget = {});
struct NativeAreaBorders {
    std::vector<std::array<float, 3>> rgb;
    std::vector<std::uint8_t> changed;
    std::vector<std::uint16_t> contributors;
    std::size_t changed_pixels = 0, unrepresented_area_pixels = 0;
    double maximum_change = 0;
};
// Normalized convolution at fractional PRIMARY-source borders only:
// sum_s(g_s * integral_s + b_s * coverage_s) / sum_s(coverage_s).
// Whole-primary pixels and the supplied centre coverage mask stay unchanged.
// No parameter is learned from a seam. Additional area-only pixels are counted
// explicitly: this operation alone does NOT certify complete-area export.
// The caller must audit ALL changed edges, colour, detail and geometry before
// adoption. Baseline contributors include any pre-existing convex mixtures.
NativeAreaBorders reconstruct_native_area_borders(std::span<const NativeAreaRaster> rasters,
                                                  std::span<const radiometry::ColourMap> maps,
                                                  std::span<const std::uint8_t> primary,
                                                  std::span<const std::uint16_t> contributors,
                                                  std::span<const std::array<float, 3>> baseline);
} // namespace panorama
