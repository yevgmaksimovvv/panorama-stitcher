#include "panorama/native_cell_index.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace panorama {
namespace {
void require(bool condition, const char *message) {
    if (!condition)
        throw std::invalid_argument(message);
}
NativeCellEvidence observed(const NativeGeometryObservation &o, const NativeImageGeometryConfig &c) {
    if (!o.eligible || !o.match_valid)
        return NativeCellEvidence::unobserved_or_ambiguous;
    require(std::isfinite(o.symmetric_drift) && o.symmetric_drift >= 0 &&
                (o.predicted_distance == -1 ||
                 (std::isfinite(o.predicted_distance) && o.predicted_distance >= 0)),
            "Invalid measured native cell evidence");
    if (o.symmetric_drift > c.maximum_p95_drift)
        return NativeCellEvidence::measured_drift;
    // A displaced match can be measured even when the nominal patch cannot be scored.
    if (o.predicted_distance < 0 || o.predicted_distance > c.maximum_patch_distance)
        return NativeCellEvidence::unobserved_or_ambiguous;
    return NativeCellEvidence::supported_landmark_cell;
}
} // namespace
NativeCellIndex::NativeCellIndex(const NativeImageGeometryAudit &audit)
    : columns_(audit.columns), rows_(audit.rows), sizes_(audit.original_sizes) {
    validate_native_image_geometry_config(audit.configuration);
    const auto n = sizes_.size();
    require(audit.processing_completed && n >= 2 && n <= 15 &&
                uses_source_harris_queries(audit.configuration.query_placement) &&
                columns_ == audit.configuration.columns && rows_ == audit.configuration.rows,
            "Native cell index requires a completed source-Harris audit");
    for (const auto &size : sizes_)
        require(size[0] >= 2 && size[1] >= 2, "Invalid native cell source dimensions");
    cells_ = columns_ * rows_;
    require(audit.pairs.size() <= n * (n - 1) / 2 &&
                audit.observations.size() == audit.pairs.size() * 2 * cells_,
            "Native cell index lost raw query attempts");
    evidence_.assign(n * n * cells_, NativeCellEvidence::unobserved_or_ambiguous);
    std::vector<bool> seen(n * n);
    for (std::size_t pair = 0; pair < audit.pairs.size(); ++pair) {
        const auto &p = audit.pairs[pair];
        require(p.first < p.second && p.second < n && !seen[p.first * n + p.second],
                "Invalid or duplicate native cell pair");
        seen[p.first * n + p.second] = true;
        for (std::size_t j = 0; j < 2 * cells_; ++j) {
            const auto &o = audit.observations[pair * 2 * cells_ + j];
            const auto from = j < cells_ ? p.first : p.second;
            const auto to = j < cells_ ? p.second : p.first;
            require(o.pair == pair && o.source == from && o.target == to && o.cell == j % cells_ &&
                        o.reverse == (j >= cells_) && (!o.match_valid || o.eligible),
                    "Native cell index query identity differs");
            evidence_[(from * n + to) * cells_ + o.cell] = observed(o, audit.configuration);
        }
    }
}
NativeCellEvidence NativeCellIndex::classify(std::span<const std::optional<Point2d>> positions,
                                            std::uint16_t contributors) const {
    const auto n = sizes_.size();
    require(positions.size() == n && !(contributors >> n), "Invalid native cell contributor slots");
    if (!contributors)
        return NativeCellEvidence::no_data;
    bool single = false, unknown = false, drift = false;
    for (std::size_t f = 0; f < n; ++f) {
        if (positions[f]) {
            const auto q = *positions[f];
            require(std::isfinite(q.x) && std::isfinite(q.y) && q.x >= -.5 && q.y >= -.5 &&
                        q.x <= sizes_[f][0] - .5 && q.y <= sizes_[f][1] - .5,
                    "Native cell coordinate is outside acquired source pixels");
        }
        if (!(contributors & (1U << f)))
            continue;
        require(positions[f].has_value(), "Native cell contributor has no acquired source coordinate");
        const auto q = *positions[f];
        const auto x = std::min(columns_ - 1, std::size_t(std::clamp(q.x, 0., double(sizes_[f][0] - 1)) *
                                                         columns_ / sizes_[f][0]));
        const auto y = std::min(rows_ - 1, std::size_t(std::clamp(q.y, 0., double(sizes_[f][1] - 1)) *
                                                      rows_ / sizes_[f][1]));
        bool coobserved = false, corroborated = false;
        for (std::size_t other = 0; other < n; ++other) {
            if (other == f || !positions[other])
                continue;
            coobserved = true;
            const auto kind = evidence_[(f * n + other) * cells_ + y * columns_ + x];
            drift |= kind == NativeCellEvidence::measured_drift;
            corroborated |= kind == NativeCellEvidence::supported_landmark_cell;
        }
        unknown |= coobserved && !corroborated;
        single |= !coobserved;
    }
    return drift ? NativeCellEvidence::measured_drift
                 : unknown ? NativeCellEvidence::unobserved_or_ambiguous
                           : single ? NativeCellEvidence::single_view
                                    : NativeCellEvidence::supported_landmark_cell;
}
} // namespace panorama
