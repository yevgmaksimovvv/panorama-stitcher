#pragma once
#include "panorama/native_image_geometry.hpp"

namespace panorama {
enum class NativeCellEvidence : std::uint8_t {
    no_data, single_view, supported_landmark_cell, measured_drift, unobserved_or_ambiguous
};
// A compact value snapshot of the source-cell measurements, independent of
// the renderer's camera/plane/mesh representation. This is landmark evidence:
// it does not certify all pixels in a cell, infer occlusion or identify objects.
class NativeCellIndex {
  public:
    explicit NativeCellIndex(const NativeImageGeometryAudit &audit);
    // Coordinates are acquired ORIGINAL pixels from the exact selected maps.
    // Missing coordinates mean proved absence; an unresolved inverse must throw
    // in the caller instead of being passed as missing. Every actual blend
    // contributor needs a peer witness. Any measured contradiction wins.
    [[nodiscard]] NativeCellEvidence classify(std::span<const std::optional<Point2d>> positions,
                                               std::uint16_t contributors) const;

  private:
    std::size_t columns_ = 0, rows_ = 0, cells_ = 0;
    std::vector<std::array<std::size_t, 2>> sizes_;
    std::vector<NativeCellEvidence> evidence_;
};
} // namespace panorama
