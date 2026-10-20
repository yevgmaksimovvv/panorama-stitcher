#include "panorama/native_geometry.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace panorama {
namespace {
void validate(const NativePixelGrid &g) {
    const auto native = checked_area(g.original.width, g.original.height),
               working = checked_area(g.working.width, g.working.height);
    if (native > 32'000'000 || working > 8'000'000 || g.working.width > g.original.width ||
        g.working.height > g.original.height)
        throw std::invalid_argument("Invalid native/working pixel grid");
}
Homography product(const Homography &a, const Homography &b) {
    const auto result = multiply_homographies(a, b);
    if (!result || !invert_homography(*result))
        throw std::invalid_argument("Nonfinite/singular native coordinate lift");
    return *result;
}
} // namespace
Homography native_to_working_grid(const NativePixelGrid &g) {
    validate(g);
    const double sx = double(g.working.width) / g.original.width,
                 sy = double(g.working.height) / g.original.height;
    return {sx, 0, .5 * sx - .5, 0, sy, .5 * sy - .5, 0, 0, 1};
}
Homography working_to_native_grid(const NativePixelGrid &g) {
    validate(g);
    const double sx = double(g.original.width) / g.working.width,
                 sy = double(g.original.height) / g.working.height;
    return {sx, 0, .5 * sx - .5, 0, sy, .5 * sy - .5, 0, 0, 1};
}
NativeSeriesCoordinates lift_native_coordinates(std::span<const NativePixelGrid> grids,
                                                std::span<const Homography> working_poses,
                                                const SeriesSurface &surface, std::size_t reference,
                                                std::span<const std::optional<LocalDeformation>> fields) {
    validate_series_surface(surface);
    if (grids.empty() || grids.size() > 15 || grids.size() != working_poses.size() ||
        reference >= grids.size() || (!fields.empty() && fields.size() != grids.size()))
        throw std::invalid_argument("Invalid native coordinate-lift dimensions");
    NativeSeriesCoordinates out;
    out.grids.assign(grids.begin(), grids.end());
    out.source_deformations.assign(fields.begin(), fields.end());
    for (const auto &field : fields)
        if (field)
            (void)local_displacement(*field, {.5, .5});
    out.reference = reference;
    out.working_chart_to_native = working_to_native_grid(grids[reference]);
    out.native_chart_to_working = native_to_working_grid(grids[reference]);
    std::size_t native_pixels = 0, working_pixels = 0;
    for (std::size_t i = 0; i < grids.size(); ++i) {
        const auto to_working = native_to_working_grid(grids[i]);
        native_pixels += checked_area(grids[i].original.width, grids[i].original.height);
        working_pixels += checked_area(grids[i].working.width, grids[i].working.height);
        if (native_pixels > 256'000'000 || working_pixels > 32'000'000)
            throw std::invalid_argument("Native coordinate-lift series budget exceeded");
        const auto pose = product(out.working_chart_to_native, product(working_poses[i], to_working));
        out.poses.push_back(pose);
    }
    out.surface = surface;
    const auto principal = project(out.working_chart_to_native, surface.principal);
    if (!principal)
        throw std::invalid_argument("Nonfinite native projection principal point");
    out.surface.principal = *principal;
    out.surface.focal *= out.working_chart_to_native[0];
    validate_series_surface(out.surface);
    return out;
}
NativeCanvasBounds native_canvas_bounds(const NativeSeriesCoordinates &c, std::size_t maximum,
                                        std::size_t maximum_side, PixelSupport support) {
    if (!maximum || maximum > 32'000'000 || !maximum_side || maximum_side > 32'768 || c.grids.empty() ||
        c.grids.size() > 15 || c.poses.size() != c.grids.size() || c.reference >= c.grids.size() ||
        (!c.source_deformations.empty() && c.source_deformations.size() != c.grids.size()))
        throw std::invalid_argument("Invalid native canvas dimensions/budget");
    validate_series_surface(c.surface);
    NativeCanvasBounds result;
    double min_x = std::numeric_limits<double>::infinity(), min_y = min_x, max_x = -min_x, max_y = -min_x;
    for (std::size_t i = 0; i < c.grids.size(); ++i) {
        validate(c.grids[i]);
        const auto field =
            !c.source_deformations.empty() && c.source_deformations[i] ? &*c.source_deformations[i] : nullptr;
        const auto bounds = deformed_series_surface_bounds(c.grids[i].original, c.poses[i], c.surface, field,
                                                           32'000'000, support);
        if (!bounds) {
            result.status = "refused_native_frame_footprint";
            result.refused_frame = i;
            return result; // Never skip the failed frame.
        }
        min_x = std::min(min_x, bounds->min_x);
        min_y = std::min(min_y, bounds->min_y);
        max_x = std::max(max_x, bounds->max_x);
        max_y = std::max(max_y, bounds->max_y);
    }
    const auto x0 = std::floor(min_x), y0 = std::floor(min_y), w = std::ceil(max_x) - x0 + 1,
               h = std::ceil(max_y) - y0 + 1;
    if (!std::isfinite(x0) || !std::isfinite(y0) || std::abs(x0) > 1e9 || std::abs(y0) > 1e9) {
        result.status = "refused_native_canvas_coordinate_range";
        return result;
    }
    if (!std::isfinite(w) || !std::isfinite(h) || w < 1 || h < 1 || w > maximum_side || h > maximum_side ||
        w * h > maximum) {
        result.status = "refused_native_canvas_budget";
        return result;
    }
    result.origin_x = static_cast<long long>(x0);
    result.origin_y = static_cast<long long>(y0);
    result.width = std::size_t(w);
    result.height = std::size_t(h);
    result.available = true;
    result.status = "original_pixel_centre_union_bounds";
    return result;
}
} // namespace panorama
