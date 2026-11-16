#pragma once
#include "panorama/coupled_deformation.hpp"
#include "panorama/inverse_mesh.hpp"
namespace panorama {
// Numerical representation of a fitted common-chart projective field. Each
// matrix is normalized to denominator one at its OWN original image centre;
// independent homogeneous matrix scales cannot distort interpolation.
// Clamped field extension is continuous, never a crop of original sources.
// Node fits and fixed-point convergence are proposals, not no-fold proofs.
// The resulting whole-source ForwardSourceMesh is certified separately.
class ProjectiveLattice {
  public:
    ProjectiveLattice(MeshDomain domain, std::span<const CoupledDeformationFrame> frames,
                      std::span<const Homography> vertex_frame_poses);
    [[nodiscard]] Homography pose(std::size_t frame, Point2d reference) const;
    [[nodiscard]] std::optional<Point2d> reference_point(std::size_t frame, Point2d original,
                                                         std::size_t maximum_iterations = 64) const;

  private:
    MeshDomain domain_;
    std::vector<CoupledDeformationFrame> frames_;
    std::vector<Homography> poses_;
};
} // namespace panorama
