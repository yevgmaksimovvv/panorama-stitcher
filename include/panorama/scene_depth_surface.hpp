#pragma once

#include "panorama/rotation_camera.hpp"
#include "panorama/rotation_translation.hpp"

namespace panorama {
struct SceneDepthTransfer {
    std::optional<Point2d> pixel;
    std::string_view status = "no_source_surface";
    std::optional<Direction3d> world;
    std::size_t source_facet = 0;
    bool extended = false;
};
using SceneDepthTriangle = std::array<Direction3d,3>;

// Bounded shared 3D facets supported only by fitted landmarks observed in
// both cameras. Triangulate the first ideal sensor, refuse footprint flips
// and edges longer than two audit cells in either acquired sensor. A query
// must hit the same nearest 3D surface in both views. No extrapolation.
class SceneDepthSurface {
  public:
    SceneDepthSurface(const RotationCamera &first, const RotationCamera &second,
                      Direction3d first_centre, Direction3d second_centre,
                      std::span<const Direction3d> shared_landmarks, std::size_t columns, std::size_t rows);
    // An optional extended triangulation may supply unmodelled regions.
    // Existing nearest hits remain authoritative in each view and a
    // reciprocal conflict still refuses the transfer.
    SceneDepthTransfer transfer(std::size_t from, Point2d original_pixel,
                                const SceneDepthSurface *extension = nullptr) const;
    std::size_t facet_count() const { return facets_.size(); }
    std::size_t available_landmarks() const { return available_landmarks_; }
    std::size_t rejected_facets() const { return rejected_facets_; }
    std::span<const SceneDepthTriangle> triangles() const { return triangles_; }
    const RotationCamera &camera(std::size_t view) const { return cameras_.at(view); }
    Direction3d centre(std::size_t view) const { return centres_.at(view); }

  private:
    static constexpr std::size_t tiles = 16;
    struct Facet {
        Direction3d point, normal;
        std::array<std::array<Point2d,3>,2> ideal;
    };
    struct Index {
        Point2d low{}, high{};
        std::array<std::vector<std::size_t>,tiles*tiles> bins;
    };
    struct Hit { Direction3d world; double distance; std::size_t facet; bool extended = false; };
    std::optional<Hit> trace(std::size_t view, Point2d native) const;

    std::array<RotationCamera,2> cameras_;
    std::array<Direction3d,2> centres_;
    std::vector<Facet> facets_;
    std::vector<SceneDepthTriangle> triangles_;
    std::array<Index,2> indexes_;
    std::size_t available_landmarks_ = 0, rejected_facets_ = 0;
};

// Local two-view geometry from observed native tracks. Each short triangle
// transfers a ray with the same cone coordinates between its two views.
// No extrapolation, no competing inverse, and no inferred world depth.
class CalibratedTrackMesh {
  public:
    CalibratedTrackMesh(CalibratedRayCamera first,CalibratedRayCamera second,
                        std::array<SeriesFrame,2> sizes,std::span<const PointPair> landmarks,
                        std::size_t columns,std::size_t rows);
    std::optional<Point2d> transfer(std::size_t from,Point2d original) const;
    std::size_t facet_count() const {return facets_.size();}
  private:
    struct Face {
        std::array<Direction3d,3> rays,cofactors;
        double determinant;
    };
    std::optional<Point2d> project(std::size_t from,Point2d original) const;
    std::array<CalibratedRayCamera,2> cameras_;
    std::vector<std::array<Face,2>> facets_;
};
} // namespace panorama
