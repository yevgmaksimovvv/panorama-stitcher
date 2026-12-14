#pragma once

#include "sphere_gap.hpp"
#include <string_view>

namespace missing::loss {

struct Evidence {
    bool all_inputs_accounted_for{};
    bool disconnected{};
    bool ambiguous{};
    int inherited{};
    int unexported{};
    int uncertain{};
    int uncertain_aperture{};
    bool fitted_footprints{};
};

// A gap within a nominal sensor is not evidence that the scene was never
// photographed. Such an area can have a visual hypothesis only when it is
// specifically attributed to the unconfirmed aperture of a located camera.
inline std::string_view rejection(const Evidence& v) {
    if(v.unexported)return "donor_not_rendered";
    if(v.inherited)return "unverified_upstream_inference";
    if(v.disconnected||v.ambiguous)return "geometry_not_confirmed";
    if(!v.all_inputs_accounted_for)return "not_all_views_bound";
    if(v.uncertain && (!v.fitted_footprints || v.uncertain_aperture!=v.uncertain))
        return "visibility_not_confirmed";
    return {};
}

// A separate inspection layer is allowed more depth than a validated
// approximation. Keep the angular, context and colour bounds; do not
// promote it to a measured or automatically accepted output.
inline bool has_context(const SphereHole& h,const GapChart& chart) {
    return h.radiusDegrees<=tangentChartRadiusLimitDegrees &&
           chart.boundaryObservedFraction>=minimumSurroundingSupport &&
           chart.nearContextChromaDeviation>=0. &&
           chart.nearContextChromaDeviation<=maximumContextChromaShiftLab8;
}
} // namespace missing::loss
