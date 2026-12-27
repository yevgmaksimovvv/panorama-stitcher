#pragma once
#include "panorama/native_refinement_guard.hpp"

namespace panorama {
struct SceneGeometryReview;
struct PlanarMotionPairDiscovery;
namespace detail {
bool local_fitting_in_budget(std::size_t coarse, std::span<const PlanarMotionPairDiscovery> motions);
std::string_view projective_review_status(const SceneGeometryReview &review, bool in_budget);
std::uint64_t local_evidence_fingerprint(const SceneGeometryReview &review);

// Scene review and export each request fresh evidence, even for an unsupported
// proposal. The boolean-only selector may decline before measuring it.
bool decide_projective_local_mesh(const NativeImageGeometryAudit &baseline,
                                  const NativeImageGeometryAudit &proposal,
                                  const NativeWindowMeanSupplement *baseline_supplement,
                                  const NativeWindowMeanSupplement *proposal_supplement,
                                  NativeRefinementGuard *evidence);
} // namespace detail
} // namespace panorama
