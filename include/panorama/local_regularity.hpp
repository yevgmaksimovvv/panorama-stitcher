#pragma once
#include "panorama/local_deformation.hpp"

namespace panorama {
struct LocalRegularityCertificate {
    bool certified = false;
    std::string_view status = "not_processed";
    double minimum_singular_value = 0, inverse_lipschitz_bound = 0;
    std::size_t visited_cells = 0, maximum_depth = 0;
};
// Geometry ONLY, on the ENTIRE plane, ignoring any claimed/stored bounds.
// Every adaptive cell bounds its unsampled interior by Hessian/Taylor bounds.
// Positive sigma_min(DF) and orientation in every cell prove a local C1 inverse.
// F=id+compactly-supported displacement is proper; Hadamard's global inverse
// theorem then gives a UNIQUE global inverse. Its derivative norm is <=1/m,
// hence inverse position error is bounded by forward residual/m.
// See Ruzhansky--Sugimoto, Theorem 2.2: https://arxiv.org/abs/1305.5930
// This query does not change the map, certify image accuracy, or authorize
// rendering. No sampled determinant alone is accepted as a certificate.
LocalRegularityCertificate certify_local_regularity(const LocalDeformation &parameters,
                                                    std::size_t maximum_cells = 65536,
                                                    std::size_t maximum_depth = 14);
// Bounded damped Newton with the GLOBAL inverse norm above. Acceptance uses
// an outward interval evaluation of the forward residual, not just a small
// Newton increment or a last iterate. Raw parameter bounds are never trusted.
std::optional<Point2d> invert_regular_local_point(const LocalDeformation &parameters,Point2d target,
                                                double tolerance=1e-10,std::size_t maximum_iterations=64);
} // namespace panorama
