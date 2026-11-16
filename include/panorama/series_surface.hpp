#pragma once
#include "panorama/local_deformation.hpp"
#include "panorama/inverse_mesh.hpp"
#include "panorama/series_graph.hpp"
namespace panorama {
enum class SeriesSurfaceKind { planar, cylindrical };
struct SeriesSurface {
    SeriesSurfaceKind kind = SeriesSurfaceKind::planar;
    double focal = 0;
    Point2d principal{};
};
struct SeriesSurfaceBounds {
    double min_x = 0, min_y = 0, max_x = 0, max_y = 0;
};
// Complete planar bounds: a bilinear cell is a convex combination of its
// vertices, so no edge-interior/source pixel can escape this enclosure.
SeriesSurfaceBounds source_mesh_surface_bounds(const ForwardSourceMesh &mesh);
void validate_series_surface(const SeriesSurface &surface);
std::optional<Point2d> series_surface_point(const SeriesSurface &surface, Point2d reference);
std::optional<Point2d> series_reference_point(const SeriesSurface &surface, Point2d projected);
// Complete bounds, including cylindrical edge-interior extrema. Four corners
// alone crop the top/bottom of a curved footprint and are NOT sufficient.
std::optional<SeriesSurfaceBounds> series_surface_bounds(SeriesFrame frame, const Homography &pose,
                                                         const SeriesSurface &surface,
                                                         std::size_t maximum_frame_pixels = 8'000'000);
// Complete conservative footprint from the analytically bounded displacement.
std::optional<SeriesSurfaceBounds>
deformed_series_surface_bounds(SeriesFrame frame, const Homography &pose, const SeriesSurface &surface,
                               const LocalDeformation *deformation,
                               std::size_t maximum_frame_pixels = 8'000'000,
                               PixelSupport support = PixelSupport::sample_centres);
} // namespace panorama
