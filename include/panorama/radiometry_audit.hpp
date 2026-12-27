#pragma once
#include "panorama/radiometry.hpp"
#include <array>
#include <cstdint>
#include <vector>

namespace panorama::radiometry {
struct WindowResidualAudit {
    std::size_t pixel = 0, component = 0; // component 0 = no exceeded channel.
    bool validation = false;
    std::uint8_t range_channels = 0, calibration_channels = 0, assessed_channels = 0, exceeded_channels = 0;
    std::array<double, 3> target_errors{-1, -1, -1}, normalized_errors{-1, -1, -1};
};
struct ResidualComponent {
    std::size_t id = 0, windows = 0, training_windows = 0, validation_windows = 0;
    std::size_t x = 0, y = 0, width = 0, height = 0;
    std::array<std::size_t, 3> exceeded_channels{};
    double maximum_normalized_error = -1;
};
struct WindowResidualAuditSet {
    std::vector<WindowResidualAudit> windows; // Exactly the input order; no observations removed.
    std::vector<ResidualComponent> components;
    std::size_t range_eligible_channels = 0, assessed_channels = 0, unavailable_channels = 0;
    std::size_t exceeded_windows = 0, exceeded_training_windows = 0, exceeded_validation_windows = 0;
    std::size_t grid_step = 0, observation_radius = 0;
    std::size_t maximum_neighbour_steps = 2; // Inclusive grid steps per axis, including diagonals.
};
// Post-fit explanation ONLY. Reuses each channel's already established p95
// budget in the fitting direction. Every original range-eligible mean is
// checked, including training means excluded by the local-shape qualifier.
// Groups neighbouring failed measurements, NOT object/pixel segmentation.
// Component envelopes may contain unmeasured or consistent pixels; they do not
// change calibration, geometry, seam ownership, coverage or acceptance.
WindowResidualAuditSet audit_window_residuals(std::size_t width, std::size_t height, const PairEvidence &evidence);
} // namespace panorama::radiometry
