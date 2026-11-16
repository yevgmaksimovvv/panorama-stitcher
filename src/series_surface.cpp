#include "panorama/series_surface.hpp"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace panorama {
SeriesSurfaceBounds source_mesh_surface_bounds(const ForwardSourceMesh &mesh) {
    if(!mesh.certificate().injective || mesh.vertices().empty())
        throw std::invalid_argument("Cannot bound an uncertified source mesh");
    const auto first=mesh.vertices().front();
    SeriesSurfaceBounds out{first.x,first.y,first.x,first.y};
    for(auto p:mesh.vertices()) {
        out.min_x=std::min(out.min_x,p.x);out.max_x=std::max(out.max_x,p.x);
        out.min_y=std::min(out.min_y,p.y);out.max_y=std::max(out.max_y,p.y);
    }
    return out;
}
void validate_series_surface(const SeriesSurface &s) {
    if ((s.kind != SeriesSurfaceKind::planar && s.kind != SeriesSurfaceKind::cylindrical) ||
        !std::isfinite(s.principal.x) || !std::isfinite(s.principal.y) || !std::isfinite(s.focal) ||
        s.focal < 0 || s.focal > 1000000 || (s.kind == SeriesSurfaceKind::cylindrical && s.focal <= 0))
        throw std::invalid_argument("Invalid series projection surface");
}
std::optional<Point2d> series_surface_point(const SeriesSurface &s, Point2d p) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y))
        return {};
    if (s.kind == SeriesSurfaceKind::planar)
        return p;
    const auto x = (p.x - s.principal.x) / s.focal;
    const Point2d q{s.focal * std::atan(x) + s.principal.x,
                    (p.y - s.principal.y) / std::hypot(1., x) + s.principal.y};
    return std::isfinite(q.x) && std::isfinite(q.y) ? std::optional{q} : std::nullopt;
}
std::optional<Point2d> series_reference_point(const SeriesSurface &s, Point2d p) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y))
        return {};
    if (s.kind == SeriesSurfaceKind::planar)
        return p;
    const auto angle = (p.x - s.principal.x) / s.focal;
    if (std::abs(angle) >= std::numbers::pi / 2)
        return {}; // No invented backside / periodic wrap.
    const Point2d q{s.focal * std::tan(angle) + s.principal.x,
                    (p.y - s.principal.y) / std::cos(angle) + s.principal.y};
    return std::isfinite(q.x) && std::isfinite(q.y) ? std::optional{q} : std::nullopt;
}
std::optional<SeriesSurfaceBounds> series_surface_bounds(SeriesFrame frame, const Homography &h,
                                                         const SeriesSurface &s,
                                                         std::size_t maximum_frame_pixels) {
    validate_series_surface(s);
    if (!maximum_frame_pixels || maximum_frame_pixels > 32'000'000 || !frame.width || !frame.height ||
        frame.width > maximum_frame_pixels / frame.height)
        throw std::invalid_argument("Invalid series surface frame extent");
    for (const auto value : h)
        if (!std::isfinite(value))
            throw std::invalid_argument("Nonfinite surface pose");
    double coefficient_scale = 0;
    for (const auto value : h)
        coefficient_scale = std::max(coefficient_scale, std::abs(value));
    if (!(coefficient_scale > 0))
        return {};
    Homography derivative_pose = h;
    for (auto &value : derivative_pose)
        value /= coefficient_scale;
    if (!invert_homography(derivative_pose))
        return {};
    const std::array<Point2d, 4> corners{{{0, 0},
                                          {double(frame.width - 1), 0},
                                          {double(frame.width - 1), double(frame.height - 1)},
                                          {0, double(frame.height - 1)}}};
    SeriesSurfaceBounds bounds{1e30, 1e30, -1e30, -1e30};
    double sign = 0;
    const auto add = [&](Point2d point) {
        const auto p = project(h, point);
        if (!p || std::abs(p->x) > 200000 || std::abs(p->y) > 200000)
            return false;
        const auto q = series_surface_point(s, *p);
        if (!q)
            return false;
        bounds.min_x = std::min(bounds.min_x, q->x);
        bounds.max_x = std::max(bounds.max_x, q->x);
        bounds.min_y = std::min(bounds.min_y, q->y);
        bounds.max_y = std::max(bounds.max_y, q->y);
        return true;
    };
    for (const auto p : corners) {
        const auto w = h[6] * p.x + h[7] * p.y + h[8];
        if ((sign && sign * w <= 0) || !add(p))
            return {};
        sign = w;
    }
    if (s.kind == SeriesSurfaceKind::planar)
        return bounds;
    for (std::size_t edge = 0; edge < 4; ++edge) {
        const auto p = corners[edge], q = corners[(edge + 1) % 4];
        const auto components = [&](Point2d v) {
            const auto &m = derivative_pose;
            const double z = m[6] * v.x + m[7] * v.y + m[8];
            return std::array<double, 3>{m[0] * v.x + m[1] * v.y + m[2] - s.principal.x * z, s.focal * z,
                                         m[3] * v.x + m[4] * v.y + m[5] - s.principal.y * z};
        };
        const auto a = components(p), end = components(q);
        const std::array<double, 3> b{end[0] - a[0], end[1] - a[1], end[2] - a[2]};
        const auto aa = a[0] * a[0] + a[1] * a[1], ab = a[0] * b[0] + a[1] * b[1],
                   bb = b[0] * b[0] + b[1] * b[1];
        // d(C/sqrt(A*A+B*B))/dt has a LINEAR numerator: t^2 cancels.
        const auto constant = b[2] * aa - a[2] * ab, linear = b[2] * ab - a[2] * bb;
        if (std::abs(linear) > 1e-14 * std::max({std::abs(constant), std::abs(linear), 1e-30})) {
            const auto t = -constant / linear;
            if (t > 0 && t < 1 && !add({std::lerp(p.x, q.x, t), std::lerp(p.y, q.y, t)}))
                return {};
        }
    }
    return bounds;
}
std::optional<SeriesSurfaceBounds> deformed_series_surface_bounds(SeriesFrame frame, const Homography &pose,
                                                                  const SeriesSurface &surface,
                                                                  const LocalDeformation *d,
                                                                  std::size_t maximum_frame_pixels, PixelSupport support) {
    if (support != PixelSupport::sample_centres && support != PixelSupport::complete_pixels)
        throw std::invalid_argument("Invalid source footprint convention");
    if (!d && support == PixelSupport::sample_centres)
        return series_surface_bounds(frame, pose, surface, maximum_frame_pixels);
    if (d) (void)local_displacement(*d, {.5, .5});
    if (frame.width < 2 || frame.height < 2)
        return std::nullopt;
    const auto border = support == PixelSupport::complete_pixels ? .5 : 0.;
    const auto dx = (d ? d->displacement_bound.x * frame.width : 0.) + border,
        dy = (d ? d->displacement_bound.y * frame.height : 0.) + border;
    const Homography expanded{
        1 + 2 * dx / (frame.width - 1), 0, -dx, 0, 1 + 2 * dy / (frame.height - 1), -dy, 0, 0, 1};
    const auto mapped = multiply_homographies(pose, expanded);
    if (!mapped)
        return std::nullopt;
    return series_surface_bounds(frame, *mapped, surface, maximum_frame_pixels);
}
} // namespace panorama
