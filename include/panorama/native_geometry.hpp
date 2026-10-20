#pragma once
#include "panorama/series_surface.hpp"

namespace panorama {
struct NativePixelGrid {
    SeriesFrame original, working;
};
// Pixel-CENTRE coordinates for the exact area preparation convention.
// A scale without the half-pixel translations is not this coordinate map.
Homography native_to_working_grid(const NativePixelGrid &grid);
Homography working_to_native_grid(const NativePixelGrid &grid);
struct NativeSeriesCoordinates {
    std::vector<NativePixelGrid> grids;
    std::vector<Homography> poses; // Original source -> original reference chart coordinates.
    SeriesSurface surface;
    Homography working_chart_to_native = identity_homography;
    Homography native_chart_to_working = identity_homography;
    std::size_t reference = 0;
    // Pixel-edge-normalized fields commute exactly with the area-preparation
    // grid lift. They are copied, NOT rescaled or refitted on the native grid.
    std::vector<std::optional<LocalDeformation>> source_deformations;
};
// Coordinate lifting ONLY: it does not upgrade a working-resolution geometry,
// colour fit or seam into native-resolution validation/camera calibration.
NativeSeriesCoordinates lift_native_coordinates(std::span<const NativePixelGrid> grids,
                                                std::span<const Homography> working_poses,
                                                const SeriesSurface &working_surface = {},
                                                std::size_t reference = 0,
                                                std::span<const std::optional<LocalDeformation>> fields = {});
struct NativeCanvasBounds {
    bool available = false;
    std::string_view status = "not_processed";
    std::size_t refused_frame = 0, width = 0, height = 0;
    long long origin_x = 0, origin_y = 0;
};
// Uses ORIGINAL source geometry, never just an enlarged working bounding box.
// Default centre-hull is retained for legacy evidence; complete_pixels covers
// the entire acquired border cells under the same half-pixel grid convention.
NativeCanvasBounds native_canvas_bounds(const NativeSeriesCoordinates &coordinates,
                                        std::size_t maximum_pixels = 32'000'000,
                                        std::size_t maximum_side = 16'384,
                                        PixelSupport support = PixelSupport::sample_centres);
} // namespace panorama
