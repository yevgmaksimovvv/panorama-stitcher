#pragma once
#include "panorama/projective_lens.hpp"
#include <cmath>
#include <stdexcept>
namespace verification {
// Evaluation only: independent long-double Gauss-Jordan inverse and radius
// bisection, never production project()/inverse(), division inverse or residual.
inline panorama::Homography inverse_plane(const panorama::Homography &h) {
    long double a[3][6]{};
    for (unsigned i = 0; i < 3; ++i) {
        for (unsigned j = 0; j < 3; ++j)
            a[i][j] = h[3 * i + j];
        a[i][i + 3] = 1;
    }
    for (unsigned k = 0; k < 3; ++k) {
        unsigned pivot = k;
        for (unsigned i = k + 1; i < 3; ++i)
            if (std::abs(a[i][k]) > std::abs(a[pivot][k]))
                pivot = i;
        if (a[pivot][k] == 0)
            throw std::runtime_error("Singular independent plane inverse");
        for (unsigned j = 0; j < 6; ++j)
            std::swap(a[k][j], a[pivot][j]);
        const auto scale = a[k][k];
        for (auto &v : a[k])
            v /= scale;
        for (unsigned i = 0; i < 3; ++i)
            if (i != k) {
                const auto factor = a[i][k];
                for (unsigned j = 0; j < 6; ++j)
                    a[i][j] -= factor * a[k][j];
            }
    }
    panorama::Homography result{};
    for (unsigned i = 0; i < 3; ++i)
        for (unsigned j = 0; j < 3; ++j)
            result[3 * i + j] = double(a[i][j + 3]);
    return result;
}
inline std::optional<panorama::Point2d> plane_project(const panorama::Homography &h, panorama::Point2d p) {
    const long double x = (long double)h[0] * p.x + (long double)h[1] * p.y + h[2],
                      y = (long double)h[3] * p.x + (long double)h[4] * p.y + h[5],
                      z = (long double)h[6] * p.x + (long double)h[7] * p.y + h[8];
    if (z == 0)
        return {};
    return panorama::Point2d{double(x / z), double(y / z)};
}
inline std::optional<panorama::Point2d> reference_plane_forward(const panorama::ProjectiveLensSource &s,
                                                                panorama::Point2d p) {
    const long double cx = (s.width() - 1) / 2.L, cy = (s.height() - 1) / 2.L, dx = p.x - cx, dy = p.y - cy;
    const auto r2 = (long double)s.width() * s.width() / 4 + (long double)s.height() * s.height() / 4;
    const auto d = 1 + s.division_coefficient() * (dx * dx + dy * dy) / r2;
    return plane_project(s.homography(), {double(cx + dx / d), double(cy + dy / d)});
}
inline std::optional<panorama::Point2d> reference_plane_inverse(const panorama::ProjectiveLensSource &s,
                                                                panorama::Point2d world,
                                                                bool aperture = true) {
    const auto ideal = plane_project(inverse_plane(s.homography()), world);
    if (!ideal)
        return {};
    const long double cx = (s.width() - 1) / 2.L, cy = (s.height() - 1) / 2.L, u = ideal->x - cx,
                      v = ideal->y - cy, norm = std::hypot(u, v), beta = s.division_coefficient();
    const auto r2 = (long double)s.width() * s.width() / 4 + (long double)s.height() * s.height() / 4;
    long double gain = 1;
    if (beta != 0 && norm > 0) {
        long double lo = 0, hi = std::sqrt(r2 / std::abs(beta));
        if (beta > 0 && norm >= hi / 2)
            return {};
        for (unsigned i = 0; i < 100; ++i) {
            const auto r = (lo + hi) / 2;
            if (r / (1 + beta * r * r / r2) < norm)
                lo = r;
            else
                hi = r;
        }
        gain = (lo + hi) / (2 * norm);
    }
    const panorama::Point2d p{double(cx + u * gain), double(cy + v * gain)};
    if (aperture && (p.x < -.5 || p.y < -.5 || p.x > s.width() - .5 || p.y > s.height() - .5))
        return {};
    return p;
}
inline std::optional<panorama::Point2d> reference_plane_pair(const panorama::ProjectiveLensSource &a,
                                                             const panorama::ProjectiveLensSource &b,
                                                             panorama::Point2d p, bool aperture = true) {
    const auto world = reference_plane_forward(a, p);
    return world ? reference_plane_inverse(b, *world, aperture) : std::nullopt;
}
} // namespace verification
