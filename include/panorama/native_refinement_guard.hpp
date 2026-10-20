#pragma once
#include "panorama/native_image_geometry.hpp"

namespace panorama {
struct NativeFrozenPoint {
    std::size_t observation = 0;
    double error_before = -1, error_after = -1;
};
struct NativeFrozenPair {
    std::size_t pair = 0, points = 0;
    double median_before = -1, median_after = -1, p95_before = -1, p95_after = -1;
    bool regressed = false;
};
struct NativeRefinementGuard {
    bool nonregressing = false, material_gain = false;
    std::size_t missing_eligible = 0, missing_matches = 0, regressed_pairs = 0;
    std::vector<NativeFrozenPoint> points;
    std::vector<NativeFrozenPair> pairs;
};
// Incremental guard, NOT absolute geometry/final-panorama certification.
// Inputs must be two completed original-RGB audits from the same images/grid.
// FREEZE baseline measured targets, including matches above the drift limit;
// never reselect an after-only inlier set. Cached counts/percentiles/support
// booleans are not used. This function NEVER fits either pose set.
NativeRefinementGuard assess_native_refinement(const NativeImageGeometryAudit &baseline,
                                               const NativeImageGeometryAudit &proposal);
} // namespace panorama
