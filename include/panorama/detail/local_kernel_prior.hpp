#pragma once
#include "panorama/geometry.hpp"
#include <span>
#include <string_view>
#include <vector>

namespace panorama::detail {
struct LocalKernelPrior {
    bool available = false;
    std::string_view status = "not_processed";
    std::vector<double> upper; // U^T U = K + a machine-precision null-space gauge.
};
// Native-space norm of f=sum c_i phi_i is c^T K c, K_ij=phi(|p_i-p_j|/R).
// Unlike ||c||^2, this is independent of duplicating an identical function.
// With centres equal to observations it reduces to (K+lambda I)c=y, the
// SAME regularized model as fit_local_deformation's interpolation solver.
// See https://jmlr.org/papers/volume5/rifkin04a/rifkin04a.pdf, section 2.
LocalKernelPrior local_kernel_prior(std::span<const Point2d> centres,double radius);
} // namespace panorama::detail
