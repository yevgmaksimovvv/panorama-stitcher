#pragma once

#include "fisheye_nadir_view.hpp"

namespace panorama::fisheye_cli {

struct RegisteredContourAudit {
    std::string_view decision="unmeasured";
    std::size_t observed_edges=0, conflicts_before=0, conflicts_after=0, unmeasured=0;
    std::size_t corrected_pixels=0, detail_edges=0;
    bool verified() const {return decision=="verified";}
};

// Rechecks the locally reprojected observed layer against actual paired
// source gradients. Does not alter opacity, geometry or the registered donor.
RegisteredContourAudit verify_registered_contour(RegisteredNadirView &view,
    std::span<const std::uint8_t> blended_before_contour,
    const FloorContourSources &sources,const FloorContourProjection &projection);

}
