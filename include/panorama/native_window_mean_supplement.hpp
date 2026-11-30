#pragma once

#include "panorama/native_image_geometry.hpp"

namespace panorama {

struct NativeWindowMeanMeasurement {
    std::size_t primary_row = 0;
    NativeGeometryObservation observation;
};
struct NativeWindowMeanSupplement {
    std::vector<NativeWindowMeanMeasurement> attempts;
    std::vector<NativeGeometryPairAudit> combined_pairs;
    bool image_alignment_supported = false;
};
// Recheck unresolved eligible Gaussian queries against the existing window
// mean operator. Same owned map and frozen sampling chart. Primary coverage,
// matches and contradictions are retained, including secondary drift reports.
NativeWindowMeanSupplement audit_native_window_mean_supplement(
    std::span<const RgbImage> originals, const NativeImageGeometryAudit &primary);
} // namespace panorama
