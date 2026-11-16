#pragma once
#include "panorama/geometry.hpp"

namespace panorama {
struct MeshDomain {
    double left = 0, top = 0, right = 0, bottom = 0;
    std::size_t columns = 0, rows = 0; // VERTICES, at least two per axis.
};
struct InverseMeshCertificate {
    bool injective = false, complete_source = false;
    std::string_view status = "not_processed";
    double minimum_jacobian = 0;
    std::size_t rejected_cells = 0;
};
struct MeshInverseQuery {
    std::optional<Point2d> point;
    bool inside = false;
    std::string_view status = "not_processed";
    std::size_t cell = 0;
};
struct MeshSupportPlane {
    Point2d normal;
    double upper_bound = 0;
};
// Reference canvas -> ORIGINAL source coordinates. Bilinear interpolation is
// continuous across cells. Its determinant is affine in the two cell axes;
// positive corner bounds certify the ENTIRE cell, not just sampled pixels.
// Positive cells + a simple oriented boundary give degree one and a global
// inverse. A disjoint boundary enclosing the complete source rectangle proves
// that no acquired source area is lost. Failure to certify is not proof of a fold.
class InverseMesh {
  public:
    InverseMesh(MeshDomain domain, std::size_t source_width, std::size_t source_height,
                std::span<const Point2d> native_vertices);
    // General coordinate patch without a required target rectangle. Used by
    // ForwardSourceMesh with the COMPLETE original image as its domain.
    InverseMesh(MeshDomain domain, std::span<const Point2d> target_vertices)
        : InverseMesh(domain, 0, 0, target_vertices) {}
    [[nodiscard]] const MeshDomain &domain() const { return domain_; }
    [[nodiscard]] const InverseMeshCertificate &certificate() const { return certificate_; }
    [[nodiscard]] std::span<const Point2d> vertices() const { return vertices_; }
    [[nodiscard]] std::size_t source_width() const { return width_; }
    [[nodiscard]] std::size_t source_height() const { return height_; }
    // No extrapolation, clipping or success on exhausted iteration budget.
    [[nodiscard]] std::optional<Point2d> source_point(Point2d reference) const;
    [[nodiscard]] std::optional<Point2d> reference_point(Point2d source,
                                                         std::size_t maximum_iterations = 24) const;
    [[nodiscard]] MeshInverseQuery inverse_query(Point2d target, std::size_t maximum_iterations = 24) const;

  private:
    MeshDomain domain_;
    std::size_t width_, height_;
    std::vector<Point2d> vertices_;
    InverseMeshCertificate certificate_;
    std::size_t bin_columns_ = 0, bin_rows_ = 0;
    double bin_left_ = 0, bin_top_ = 0, bin_width_ = 0, bin_height_ = 0;
    std::vector<std::vector<std::size_t>> bins_;
};
// Every point of the complete original rectangle belongs to a certified cell;
// no unknown extrapolation beyond the camera's view enters the certificate.
// All frames use the same reference chart, with independently invertible maps.
class ForwardSourceMesh {
  public:
    ForwardSourceMesh(std::size_t width, std::size_t height, std::size_t columns, std::size_t rows,
                      std::span<const Point2d> reference_vertices);
    [[nodiscard]] const InverseMeshCertificate &certificate() const { return mesh_.certificate(); }
    [[nodiscard]] std::size_t width() const { return width_; }
    [[nodiscard]] std::size_t height() const { return height_; }
    [[nodiscard]] const MeshDomain &domain() const { return mesh_.domain(); }
    [[nodiscard]] std::span<const Point2d> vertices() const { return mesh_.vertices(); }
    [[nodiscard]] std::optional<Point2d> original_to_reference(Point2d p) const {
        return mesh_.source_point(p);
    }
    [[nodiscard]] std::optional<Point2d> reference_to_original(Point2d p, std::size_t iterations = 24) const {
        return mesh_.reference_point(p, iterations);
    }
    [[nodiscard]] MeshInverseQuery query_reference(Point2d p, std::size_t iterations = 24) const {
        return mesh_.inverse_query(p, iterations);
    }
    [[nodiscard]] std::span<const MeshSupportPlane> support_planes() const { return planes_; }
    [[nodiscard]] bool contains_reference_segment(Point2d a, Point2d b) const;

  private:
    std::size_t width_, height_;
    InverseMesh mesh_;
    std::vector<MeshSupportPlane> planes_;
};
// Known absence returns null; a point inside a certified footprint whose
// inverse solver exhausted is an error, never a fabricated coverage hole.
std::optional<Point2d> source_mesh_original_coordinate(const ForwardSourceMesh &mesh, Point2d reference,
                                                       std::size_t maximum_iterations = 24);
std::optional<Point2d> map_source_mesh_pair(const ForwardSourceMesh &source, const ForwardSourceMesh &target,
                                            Point2d original);
bool same_source_mesh(const ForwardSourceMesh &first, const ForwardSourceMesh &second);
} // namespace panorama
