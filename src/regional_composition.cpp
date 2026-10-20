#include "panorama/regional_composition.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace panorama {
namespace {
template <class F> void neighbours(std::size_t i, std::size_t w, std::size_t h, F visit) {
    if (i % w)
        visit(i - 1);
    if (i % w + 1 < w)
        visit(i + 1);
    if (i / w)
        visit(i - w);
    if (i / w + 1 < h)
        visit(i + w);
}
bool different_branches(const RegionalMotionMap &m, Point2d q) {
    const auto first = project(m.inverse[0], q);
    const auto second = project(m.inverse[1], q);
    return !first || !second || std::hypot(first->x - second->x, first->y - second->y) > 1e-7;
}
} // namespace
RegionalComposition compose_regional_pair(const RgbImage &a, const RgbImage &b, const RegionalMotionMap &m,
                                          const RegionalCompositionConfig &config) {
    validate_composition_config(config.colour);
    if (config.visibility_guard_radius > 16 || config.photometric_patch_radius > 8)
        throw std::invalid_argument("Regional visibility guard budget exceeded");
    auto canvas_config = config.canvas;
    canvas_config.maximum_pixels =
        std::min(canvas_config.maximum_pixels, config.colour.maximum_canvas_pixels);
    canvas_config.maximum_side = std::min<std::size_t>(canvas_config.maximum_side, 16384);
    RegionalComposition out;
    out.canvas = build_regional_canvas(a, b, m, canvas_config);
    if (!out.canvas.available) {
        out.status = "refused_full_union";
        out.reasons = out.canvas.reasons;
        return out;
    }
    const auto &canvas = out.canvas;
    const auto n = canvas.width * canvas.height;
    out.source_component.assign(n, 255);
    out.source_allowed.resize(n);
    out.reference_only.resize(n);
    std::vector<std::uint8_t> seeds(n);
    for (std::size_t i = 0; i < n; ++i)
        if (canvas.coverage_bits[i] & 3) {
            if (canvas.source_multiplicity[i] == 2) {
                out.source_component[i] = 254;
                seeds[i] = 1;
                ++out.ambiguous_reference_pixels;
            } else {
                out.source_component[i] = canvas.coverage_bits[i] & 2 ? 1 : 0;
                out.source_allowed[i] = 1;
            }
        }
    for (std::size_t i = 0; i < n; ++i)
        if (out.source_component[i] < 2)
            for (const auto j : {i % canvas.width + 1 < canvas.width ? i + 1 : n,
                                 i / canvas.width + 1 < canvas.height ? i + canvas.width : n})
                if (j < n && out.source_component[j] < 2 &&
                    out.source_component[i] != out.source_component[j]) {
                    const Point2d q{double(canvas.origin_x) + i % canvas.width,
                                    double(canvas.origin_y) + i / canvas.width};
                    const Point2d r{double(canvas.origin_x) + j % canvas.width,
                                    double(canvas.origin_y) + j / canvas.width};
                    if (different_branches(m, q) || different_branches(m, r)) {
                        seeds[i] |= 2;
                        seeds[j] |= 2;
                    }
                }
    std::vector<int> distances(n, -1);
    std::vector<std::size_t> queue;
    for (std::size_t i = 0; i < n; ++i)
        if (seeds[i]) {
            out.boundary_seed_pixels += (seeds[i] & 2) != 0;
            if (!(canvas.coverage_bits[i] & 4)) {
                ++out.missing_reference_pixels;
                continue;
            }
            distances[i] = 0;
            out.reference_only[i] = 1;
            queue.push_back(i);
        }
    const auto radius = std::max(config.visibility_guard_radius, config.colour.feather_radius + 1);
    for (std::size_t head = 0; head < queue.size(); ++head) {
        const auto i = queue[head];
        if (distances[i] >= int(radius))
            continue;
        neighbours(i, canvas.width, canvas.height, [&](std::size_t j) {
            if ((canvas.coverage_bits[j] & 4) && distances[j] < 0) {
                distances[j] = distances[i] + 1;
                out.reference_only[j] = 1;
                queue.push_back(j);
            }
        });
    }
    for (std::size_t i = 0; i < n; ++i)
        if (out.reference_only[i]) {
            out.source_allowed[i] = 0;
            ++out.reference_guard_pixels;
        }
    if (out.missing_reference_pixels) {
        out.status = "refused_unresolved_source_visibility";
        out.reasons.push_back("ambiguous_or_discontinuous_source_without_reference_observation");
        return out;
    }
    CompositionMapping mapping;
    mapping.origin_x = canvas.origin_x;
    mapping.origin_y = canvas.origin_y;
    mapping.width = canvas.width;
    mapping.height = canvas.height;
    mapping.source_allowed = out.source_allowed;
    mapping.protect_conflict_seams = true;
    mapping.require_photometric_validation = true;
    if (config.colour.local_photometry_shape)
        for (const Point2d q :
             {Point2d{0, 0}, Point2d{double(b.width - 1), 0}, Point2d{0, double(b.height - 1)},
              Point2d{double(b.width - 1), double(b.height - 1)}})
            mapping.require_photometric_shape |= different_branches(m, q);
    mapping.photometric_patch_radius = config.photometric_patch_radius;
    mapping.world_to_source = [m](Point2d q) -> std::optional<Point2d> {
        const auto p = regional_source_observations(m, q);
        if (p[0] && p[1] && std::hypot(p[0]->x - p[1]->x, p[0]->y - p[1]->y) > 1e-7)
            return std::nullopt;
        return p[1] ? p[1] : p[0];
    };
    out.composition = compose_mapped_pair(a, b, mapping, config.colour);
    const auto &composed = *out.composition;
    for (std::size_t i = 0; i < n; ++i)
        if (bool(composed.coverage.pixels[3 * i]) != bool(canvas.coverage_bits[i]))
            throw std::logic_error("Regional composition changed complete observation coverage");
    if (!composed.seam_constraints_satisfied)
        out.reasons.push_back(composed.seam_constraint_status);
    if (!composed.radiometry.allow_render)
        out.reasons.push_back("unsupported_radiometric_relation");
    if (!config.colour.adaptive_photometry) {
        out.composition->radiometry.allow_render = false;
        out.composition->radiometry.status = "photometric_validation_disabled";
        out.composition->radiometry.reference = "none";
        out.reasons.push_back("photometric_validation_disabled");
    }
    if (out.reasons.empty()) {
        for (std::size_t i = 0; i < n; ++i) {
            const auto weight = composed.source_weight.pixels()[i];
            if (out.reference_only[i] && weight != 0)
                throw std::logic_error("Regional reference-only constraint was blended away");
            if ((canvas.coverage_bits[i] & 3) && !(canvas.coverage_bits[i] & 4) && weight != 1)
                throw std::logic_error("Regional unique source observation disappeared");
        }
    }
    out.accepted = out.reasons.empty();
    out.status = out.accepted ? "renderable_regional_composition_with_warnings"
                              : "refused_critical_composition_constraints";
    if (!out.accepted && config.permit_uncalibrated_review && config.colour.adaptive_photometry &&
        composed.radiometry.examined && !composed.radiometry.allow_render && out.reasons.size() == 1 &&
        out.reasons.front() == "unsupported_radiometric_relation" && composed.seam_constraints_satisfied &&
        composed.unexplained_protected_seam_edges == 0 && composed.covered_pixels == canvas.covered_pixels &&
        composed.gain == std::array<double, 3>{1, 1, 1} && composed.bias == std::array<double, 3>{} &&
        composed.target_gain == std::array<double, 3>{1, 1, 1} &&
        composed.target_bias == std::array<double, 3>{} &&
        composed.highlight_samples == std::array<std::size_t, 3>{}) {
        out.review_risk.resize(n);
        for (std::size_t i = 0; i < n; ++i)
            if (canvas.coverage_bits[i]) {
                const auto weight = composed.source_weight.pixels()[i];
                if ((out.reference_only[i] && weight != 0) ||
                    ((canvas.coverage_bits[i] & 3) && !(canvas.coverage_bits[i] & 4) && weight != 1))
                    throw std::logic_error("Review output lost a protected original observation");
                const bool single = !(canvas.coverage_bits[i] & 4) || !(canvas.coverage_bits[i] & 3);
                out.review_risk[i] = std::uint8_t(
                    2 | 8 | (single ? 1 : 0) |
                    (composed.disagreement.pixels()[i] > config.colour.conflict_threshold ? 4 : 0) |
                    (weight != 0 && weight != 1 ? 16 : 0));
            }
        out.reviewable = true;
        out.status = "review_required_original_colours_with_risk_map";
        out.warnings.push_back("unsupported_colour_maps_not_applied_original_colours_retained");
        out.warnings.push_back("risk_mask_required_no_local_geometry_certification");
    }
    out.warnings.push_back("reference_selection_is_not_reconstructed_surface_visibility");
    out.warnings.push_back("unique_regions_and_series_reliability_not_independently_certified");
    if (composed.region_guidance && composed.region_guidance->seam_fallback)
        out.warnings.push_back("colour_region_must_links_rejected_by_directed_seam_feasibility");
    return out;
}
const RgbImage &renderable_regional_panorama(const RegionalComposition &r) {
    if (!r.accepted || !r.composition || !r.reasons.empty())
        throw std::logic_error("Cannot publish a refused regional composition");
    return renderable_panorama(*r.composition);
}
const RgbImage &reviewable_regional_panorama(const RegionalComposition &r) {
    if (!r.reviewable || r.accepted || !r.composition || !r.canvas.available ||
        !r.composition->seam_constraints_satisfied || r.composition->unexplained_protected_seam_edges ||
        r.composition->radiometry.allow_render || r.missing_reference_pixels ||
        r.composition->covered_pixels != r.canvas.covered_pixels ||
        r.review_risk.size() != r.canvas.width * r.canvas.height)
        throw std::logic_error("Cannot export an unsafe or unlabelled review panorama");
    const auto &p = *r.composition;
    if (r.reasons.size() != 1 || r.reasons.front() != "unsupported_radiometric_relation" ||
        !p.radiometry.examined || p.gain != std::array<double, 3>{1, 1, 1} ||
        p.target_gain != std::array<double, 3>{1, 1, 1} || p.bias != std::array<double, 3>{} ||
        p.target_bias != std::array<double, 3>{} || p.highlight_samples != std::array<std::size_t, 3>{})
        throw std::logic_error("Review panorama contains unvalidated colour processing");
    for (std::size_t i = 0; i < r.review_risk.size(); ++i)
        if (r.canvas.coverage_bits[i] ? (r.review_risk[i] & 10) != 10 : r.review_risk[i] != 0)
            throw std::logic_error("Review panorama risk map omits unverified observations");
    return r.composition->panorama;
}
} // namespace panorama
