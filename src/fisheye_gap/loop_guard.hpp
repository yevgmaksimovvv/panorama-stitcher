#pragma once

#include <cstddef>

namespace panorama::fisheye_cli::loop_guard {

struct Observations {
    std::size_t opaque = 0, conflicts = 0, displaced = 0, unmeasured = 0;
    double solid_angle = 0.;
    bool horizon = false;
};

// A closing correspondence is additional evidence, not permission to
// sacrifice an already measured region or to hide an unmeasured seam.
inline const char* rejection(const Observations& prior, const Observations& trial,
                             std::size_t lost, std::size_t unprojectable) {
    if (unprojectable) return "sensor_transfer_unconfirmed";
    if (lost || trial.opaque < prior.opaque || !(trial.solid_angle >= prior.solid_angle))
        return "observations_lost";
    if (prior.horizon && !trial.horizon) return "orientation_lost";
    if (trial.displaced > prior.displaced) return "increased_displacement";
    if (trial.conflicts > prior.conflicts) return "increased_colour_conflicts";
    if (trial.unmeasured > prior.unmeasured) return "additional_unmeasured_seams";
    if (trial.solid_angle == prior.solid_angle && trial.conflicts == prior.conflicts &&
        trial.displaced == prior.displaced && trial.unmeasured == prior.unmeasured)
        return "no_export_gain";
    return nullptr;
}

} // namespace panorama::fisheye_cli::loop_guard
