#pragma once
#include "panorama/series_photometry.hpp"
#include <stdexcept>

namespace panorama::detail {
// A fixed inner split of OUTER TRAINING windows. No final-validation mean or
// flag is reused as a training/proposal sample. Existing radiometric support,
// correlation and residual limits apply without adjustment.
inline std::array<radiometry::AffineRelation, 3> training_colour_consistency(
    const SeriesColourEdge &edge, const radiometry::FitConfig &config) {
    std::array<radiometry::AffineRelation, 3> result;
    for (std::size_t c = 0; c < 3; ++c) {
        std::vector<radiometry::Sample> samples;
        std::size_t ordinal = 0;
        for (const auto &point : edge.observations) {
            if (point.validation || !(point.valid_channels & (1U << c))) continue;
            samples.push_back({point.source_mean[c], point.target_mean[c], ordinal++ % 4 == 0});
        }
        result[c] = radiometry::fit_relation(samples, config);
    }
    return result;
}
// A geometric model decision uses TRAINING patch evidence only. Held-out
// geometry cannot change the cohort used to estimate colour. Unknown native
// geometry is kept distinct from a measured contradiction; RGB means and
// radiometric residuals are intentionally never accessed by this policy.
inline void qualify_native_colour_cohort(SeriesColourEdge &edge,
                                        const std::array<bool, 3> &training_colour_supported = {}) {
    const NativeImageGeometryConfig gates;
    edge.mixed_geometry.fill(false);
    for (auto &point : edge.observations)
        point.geometry_channels = 0;
    std::vector<bool> verified_any(edge.observations.size(), false);
    for (const auto &evidence : edge.correspondence_geometry) {
        if (evidence.size() != edge.observations.size())
            throw std::invalid_argument("Native colour cohort lost complete geometric attempts");
        for (std::size_t k = 0; k < evidence.size(); ++k) {
            const auto &n = evidence[k];
            verified_any[k] =
                verified_any[k] || (n.match_valid && n.predicted_distance >= 0 &&
                                    n.predicted_distance <= gates.maximum_patch_distance &&
                                    n.symmetric_drift >= 0 && n.symmetric_drift <= gates.maximum_p95_drift);
        }
    }
    for (std::size_t c = 0; c < 3; ++c) {
        const auto &evidence = edge.correspondence_geometry[c];
        if (evidence.size() != edge.observations.size())
            throw std::invalid_argument("Native colour cohort lost complete geometric attempts");
        bool measured_displacement = false;
        for (std::size_t k = 0; k < evidence.size(); ++k) {
            const auto &n = evidence[k];
            const auto &p = edge.observations[k];
            const bool contrary =
                n.status != "native_sampling_work_or_metric_unproved" &&
                n.status != "native_nonlinear_mapping_unproved" &&
                ((n.predicted_distance >= 0 && n.predicted_distance > gates.maximum_patch_distance) ||
                 (n.match_valid && n.symmetric_drift > gates.maximum_p95_drift));
            // Geometry is shared by RGB. A reliable match in another channel
            // prevents a colour-only disagreement being hidden as occlusion.
            if (!p.validation && (p.valid_channels & (1U << c)) && contrary && !verified_any[k])
                edge.mixed_geometry[c] = true;
            if (!p.validation && (p.valid_channels & (1U << c)) && contrary && !verified_any[k] &&
                n.match_valid && n.symmetric_drift > gates.maximum_p95_drift)
                measured_displacement = true;
        }
        // Appearance loss alone is not a measured displacement. If the full
        // colour model survives its TRAINING-only inner holdout, retain ALL
        // outer validation, including appearance failures. A real measured
        // displacement still requires the native geometry-qualified cohort.
        if (training_colour_supported[c] && !measured_displacement) edge.mixed_geometry[c] = false;
        for (std::size_t k = 0; k < evidence.size(); ++k) {
            const auto &n = evidence[k];
            const bool displaced = n.match_valid && n.symmetric_drift > gates.maximum_p95_drift;
            // A supported complete TRAINING colour model explains appearance
            // failures throughout this channel. A few measured displacements
            // exclude those points; they do not turn every OTHER unknown point
            // into a contradictory measurement. The final colour holdout still
            // receives all appearance failures, never residual-selected samples.
            if (!edge.mixed_geometry[c] || verified_any[k] || (training_colour_supported[c] && !displaced))
                edge.observations[k].geometry_channels |= std::uint8_t(1U << c);
        }
    }
}
} // namespace panorama::detail
