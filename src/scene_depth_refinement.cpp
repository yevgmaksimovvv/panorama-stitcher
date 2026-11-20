#include "panorama/scene_depth_refinement.hpp"
#include "panorama/rotation_sensor_map.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace panorama {
namespace {
bool acquired(Point2d p, std::size_t width, std::size_t height) {
    return p.x >= -.5 && p.y >= -.5 && p.x <= width-.5 && p.y <= height-.5;
}
double percentile(std::vector<double> &errors, std::size_t percentile) {
    if (errors.empty())
        return -1;
    std::ranges::sort(errors);
    return errors[(errors.size()-1)*percentile/100];
}
std::optional<double> frozen_error(const std::array<NativeCoordinateMap,2> &maps,
                                   std::size_t source, Point2d p, Point2d target) {
    const auto a = maps[source](p), b = maps[1-source](target);
    if (!a || !b)
        return {};
    const auto e = std::max(std::hypot(a->x-target.x,a->y-target.y),std::hypot(b->x-p.x,b->y-p.y));
    return std::isfinite(e) ? std::optional(e) : std::nullopt;
}
} // namespace

LocalDeformationFit fit_scene_depth_residual(std::span<const SceneDepthResidualAnchor> anchors,
                                             std::size_t width, std::size_t height) {
    if (width < 2 || height < 2)
        throw std::invalid_argument("Invalid residual sensor size");
    // Same original-camera fitting floor, fixed lattice and compact radius
    // as the existing calibration/pair refinements, with no residual-driven
    // kernel placements or boundary displacement.
    if (anchors.size() < 8 || anchors.size() > 4096)
        return {false,"refused_depth_residual_fitting_row_budget",{},{}};
    constexpr double radius = .125;
    constexpr std::size_t columns = 32, rows = 24;
    std::array<bool,columns*rows> occupied{};
    std::vector<LocalDisplacement> observations;
    observations.reserve(anchors.size());
    for (const auto &a : anchors) {
        if (!acquired(a.base,width,height) || !acquired(a.measured,width,height))
            throw std::invalid_argument("Depth residual anchor is outside acquired pixels");
        const Point2d p{(a.base.x+.5)/width,(a.base.y+.5)/height};
        const auto x = std::min(columns-1,std::size_t(p.x*columns));
        const auto y = std::min(rows-1,std::size_t(p.y*rows));
        occupied[y*columns+x] = true;
        observations.push_back({p,{(a.measured.x-a.base.x)/width,(a.measured.y-a.base.y)/height}});
    }
    std::vector<Point2d> centres;
    for (std::size_t k = 0; k < occupied.size(); ++k) {
        if (!occupied[k])
            continue;
        const Point2d p{(k%columns+.5)/columns,(k/columns+.5)/rows};
        if (rotation_sensor_kernel_fits(p,radius))
            centres.push_back(p);
    }
    if (centres.empty() || centres.size() > 128)
        return {false,"refused_depth_residual_basis_budget",{},{}};
    auto result = fit_local_deformation_basis(observations,centres,radius);
    if (result.available && !certify_rotation_sensor_field(result.proposed)) {
        result.available = false;
        result.status = "refused_depth_residual_certificate";
    }
    return result;
}

std::optional<Point2d> corrected_scene_depth_transfer(
    std::size_t from, Point2d p, const NativeCoordinateMap &base,
    std::size_t width, std::size_t height, const LocalDeformation &field, std::size_t inverse_iterations) {
    if (from > 1 || !base || width < 2 || height < 2)
        throw std::invalid_argument("Invalid depth residual projection context");
    if (from == 0) {
        const auto q = base(p);
        if (!q || !acquired(*q,width,height))
            return {};
        const auto corrected = deform_image_coordinate(&field,width,height,*q);
        return acquired(corrected,width,height) ? std::optional(corrected) : std::nullopt;
    }
    if (!acquired(p,width,height))
        return {};
    const auto original = undeform_image_coordinate(&field,width,height,p,inverse_iterations);
    if (!original || !acquired(*original,width,height))
        return {};
    return base(*original);
}

SceneDepthRefinementDecision assess_scene_depth_refinement(
    std::span<const SceneDepthRgbComparison> audit,
    const std::array<NativeCoordinateMap,2> &base, const std::array<NativeCoordinateMap,2> &proposed,
    double limit) {
    if (!base[0] || !base[1] || !proposed[0] || !proposed[1] || !(limit > 0) || !std::isfinite(limit))
        throw std::invalid_argument("Missing fixed depth map context");
    SceneDepthRefinementDecision result;
    std::vector<double> before_errors, after_errors;
    for (std::size_t i = 0; i < audit.size(); ++i) {
        const auto &r = audit[i];
        const auto &a = r.before, &b = r.proposed;
        if (r.from > 1 || a.source_point.x != b.source_point.x || a.source_point.y != b.source_point.y)
            throw std::invalid_argument("Depth refinement changed the audit cohort");
        result.lost_surface_projection += base[r.from](a.source_point).has_value() &&
                                          !proposed[r.from](a.source_point);
        result.original_matches += a.match_valid;
        result.proposed_matches += b.match_valid;
        result.lost_eligible += a.eligible && !b.eligible;
        result.lost_matches += a.match_valid && !b.match_valid;
        const bool original_within = a.match_valid && a.symmetric_drift <= limit;
        const bool proposed_within = b.match_valid && b.symmetric_drift <= limit;
        result.original_within += original_within;
        result.proposed_within += proposed_within;
        result.lost_within += original_within && !proposed_within;
        if (!a.match_valid)
            continue;
        const auto old = frozen_error(base,r.from,a.source_point,a.matched);
        const auto next = frozen_error(proposed,r.from,a.source_point,a.matched);
        if (!old)
            throw std::invalid_argument("Existing verified depth pair is missing a reciprocal projection");
        before_errors.push_back(*old);
        result.lost_frozen_projection += !next;
        if (next) {
            after_errors.push_back(*next);
            if (*next > std::max(*old,limit)+1e-8) {
                ++result.worsened_exceedances;
                result.worsened_rows.push_back(i);
            }
        }
    }
    result.frozen_median_before = percentile(before_errors,50);
    result.frozen_median_after = percentile(after_errors,50);
    result.frozen_p95_before = percentile(before_errors,95);
    result.frozen_p95_after = percentile(after_errors,95);
    if (before_errors.empty())
        result.disposition = "refused_no_original_rgb_witness";
    else if (result.lost_eligible || result.lost_matches || result.lost_within || result.lost_surface_projection ||
             result.lost_frozen_projection || result.worsened_exceedances ||
             result.frozen_median_after > result.frozen_median_before+1e-8 ||
             result.frozen_p95_after > result.frozen_p95_before+1e-8)
        result.disposition = "refused_depth_rgb_regression";
    else if (result.proposed_within > result.original_within ||
             result.frozen_p95_after < result.frozen_p95_before-1e-6 ||
             result.frozen_median_after < result.frozen_median_before-1e-6) {
        result.accepted = true;
        result.disposition = "depth_residual_pair_gain";
    } else {
        result.disposition = "refused_no_depth_rgb_gain";
    }
    return result;
}
} // namespace panorama
