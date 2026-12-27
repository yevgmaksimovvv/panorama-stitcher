#pragma once
#include "panorama/harris.hpp"

namespace panorama::detail {
// Before response ranking and the maximum_points cap, points follow the
// vertical NMS pass (x, then y). Both masks and counts are already complete.
NmsResult collect_local_maxima(const FloatImage &response, const NmsConfig &config);
} // namespace panorama::detail
