#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

// Independent value-only global bound. Repeated exhaustive selection in long
// double, without production certificate/cache, sorting or deformation calls.
namespace verification::reference_kernel {
template <class Points>
long double cancellation_bound(long double radius, const Points &centres, const Points &coefficients) {
    const auto n = centres.size();
    const auto gradient = 2.109375L / radius, hessian = 20.L / (radius * radius);
    std::vector<long double> norms(n);
    std::vector<bool> used(n);
    for (std::size_t i = 0; i < n; ++i)
        norms[i] = std::hypot(coefficients[i][0], coefficients[i][1]);
    const auto pair_bound = [&](std::size_t i, std::size_t j) {
        return gradient * std::hypot(coefficients[i][0] + coefficients[j][0],
                                     coefficients[i][1] + coefficients[j][1]) +
               hessian * std::min(norms[i], norms[j]) *
                   std::hypot(centres[i][0] - centres[j][0], centres[i][1] - centres[j][1]);
    };
    long double result = 0;
    for (;;) {
        long double saving = 0, chosen_bound = 0;
        std::size_t a = n, b = n;
        for (std::size_t i = 0; i < n; ++i)
            if (!used[i] && norms[i] > 0)
                for (std::size_t j = i + 1; j < n; ++j)
                    if (!used[j] && norms[j] > 0) {
                        const auto bound = pair_bound(i, j);
                        const auto improvement = gradient * (norms[i] + norms[j]) - bound;
                        if (improvement > saving) {
                            saving = improvement;
                            chosen_bound = bound;
                            a = i;
                            b = j;
                        }
                    }
        if (a == n)
            break;
        used[a] = used[b] = true;
        result += chosen_bound;
    }
    for (std::size_t i = 0; i < n; ++i)
        if (!used[i])
            result += gradient * norms[i];
    return result + 128 * std::numeric_limits<long double>::epsilon() * (1 + result);
}
template <class Points>
long double spatial_bound(long double radius, const Points &centres, const Points &coefficients,
                          long double desired = 1) {
    using Real = long double;
    Real x0 = centres[0][0] - radius, x1 = centres[0][0] + radius;
    Real y0 = centres[0][1] - radius, y1 = centres[0][1] + radius, mass = 0;
    for (std::size_t i = 0; i < centres.size(); ++i) {
        x0 = std::min(x0, centres[i][0] - radius);
        x1 = std::max(x1, centres[i][0] + radius);
        y0 = std::min(y0, centres[i][1] - radius);
        y1 = std::max(y1, centres[i][1] + radius);
        mass += std::hypot(coefficients[i][0], coefficients[i][1]);
    }
    const auto epsilon = 2048 * std::numeric_limits<Real>::epsilon();
    const auto coordinate_error =
        epsilon * (1 + std::max({std::abs(x0), std::abs(x1), std::abs(y0), std::abs(y1)}));
    x0 -= coordinate_error;
    x1 += coordinate_error;
    y0 -= coordinate_error;
    y1 += coordinate_error;
    const auto hessian = 20 * mass / (radius * radius) * (1 + epsilon);
    const auto third = 480 * mass / (radius * radius * radius) * (1 + epsilon);
    Real best = 2.109375L * mass / radius;
    // Different axis resolutions from production. The full Hessian remainder,
    // rather than a dense-grid assumption, covers EVERY point inside each box.
    for (unsigned columns = 6; columns <= 192; columns *= 2) {
        const auto rows = columns + columns / 2;
        const auto dx = (x1 - x0) / columns, dy = (y1 - y0) / rows;
        const auto variation = hessian * (std::hypot(dx, dy) / 2 + coordinate_error);
        const auto rho=std::hypot(dx,dy)/2+coordinate_error;
        Real maximum = 0;
        for (unsigned x = 0; x < columns; ++x)
            for (unsigned y = 0; y < rows; ++y) {
                const auto px = x0 + (x + .5L) * dx, py = y0 + (y + .5L) * dy;
                std::array<Real, 4> j{};
                std::array<Real,6> second{};
                for (std::size_t i = 0; i < centres.size(); ++i) {
                    const auto u = px - centres[i][0], v = py - centres[i][1];
                    const auto r = std::hypot(u, v) / radius;
                    if (r >= 1)
                        continue;
                    const auto s = 1 - r, g = -20 * s * s * s / (radius * radius);
                    j[0] += coefficients[i][0] * g * u;
                    j[1] += coefficients[i][0] * g * v;
                    j[2] += coefficients[i][1] * g * u;
                    j[3] += coefficients[i][1] * g * v;
                    const auto length=std::hypot(u,v),nx=length>0?u/length:0,ny=length>0?v/length:0;
                    const auto radial=60*r*s*s/(radius*radius);
                    const auto xx=g+radial*nx*nx,xy=radial*nx*ny,yy=g+radial*ny*ny;
                    second[0]+=coefficients[i][0]*xx;second[1]+=coefficients[i][0]*xy;second[2]+=coefficients[i][0]*yy;
                    second[3]+=coefficients[i][1]*xx;second[4]+=coefficients[i][1]*xy;second[5]+=coefficients[i][1]*yy;
                }
                // Frobenius norm is independently simpler and conservative.
                const auto norm = std::hypot(std::hypot(j[0], j[1]), std::hypot(j[2], j[3]));
                const auto tensor_l1=std::abs(second[0])+2*std::abs(second[1])+std::abs(second[2])+
                                      std::abs(second[3])+2*std::abs(second[4])+std::abs(second[5]);
                const auto second_variation=tensor_l1*rho+third*rho*rho/2+hessian*coordinate_error;
                maximum = std::max(maximum, norm+std::min(variation,second_variation));
            }
        const auto bound = maximum + epsilon * (1 + mass * 2.109375L / radius + variation);
        best = std::min(best, bound);
        if (bound < desired - epsilon)
            break;
    }
    return best;
}
} // namespace verification::reference_kernel
