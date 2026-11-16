#pragma once
#include "panorama/radiometry.hpp"
#include "panorama/series_graph.hpp"
#include "panorama/series_surface.hpp"
namespace panorama {
struct SeriesCanvasPreview {
    bool written = false;
    std::string_view status = "not_processed";
    long long origin_x = 0, origin_y = 0;
    RgbImage checkerboard{0, 0, {}}, coverage{0, 0, {}};
    std::vector<std::uint8_t> source_index; // 255 unobserved; otherwise original frame slot
    std::size_t covered_pixels = 0, overlap_pixels = 0;
};
// Full planar union, source availability and linear-light interpolation only.
// No seam, exposure correction, quality fusion or final panorama permission.
SeriesCanvasPreview preview_series_canvas(std::span<const RgbImage> images,
                                          std::span<const Homography> to_reference,
                                          std::size_t maximum_pixels = 8000000, std::size_t tile_size = 32);
// Diagnostic only: apply explicit maps after a SINGLE original-RGB bilinear
// sample, never by feeding corrected RGB8 PNGs back through a warp.
SeriesCanvasPreview preview_series_canvas(std::span<const RgbImage> images,
                                          std::span<const Homography> to_reference,
                                          std::size_t maximum_pixels, std::size_t tile_size,
                                          std::span<const radiometry::ColourMap> colour);
SeriesCanvasPreview preview_series_canvas(std::span<const RgbImage> images,
                                          std::span<const Homography> to_reference,
                                          std::size_t maximum_pixels, std::size_t tile_size,
                                          std::span<const radiometry::ColourMap> colour,
                                          const SeriesSurface &surface,
                                          std::span<const std::optional<LocalDeformation>> deformations = {},
                                          PixelSupport support = PixelSupport::sample_centres,
                                          std::span<const ForwardSourceMesh> meshes = {});
} // namespace panorama
