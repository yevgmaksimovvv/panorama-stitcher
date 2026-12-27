#pragma once
#include "panorama/native_refinement_guard.hpp"

namespace panorama::detail {
// Scene review and export each request fresh evidence, even for an unsupported
// proposal. The boolean-only selector may decline before measuring it.
bool decide_projective_local_mesh(const NativeImageGeometryAudit &baseline,
                                  const NativeImageGeometryAudit &proposal,
                                  const NativeWindowMeanSupplement *baseline_supplement,
                                  const NativeWindowMeanSupplement *proposal_supplement,
                                  NativeRefinementGuard *evidence);
} // namespace panorama::detail
