#pragma once
#include <algorithm>
#include <array>
#include <cmath>

namespace panorama::detail {
struct EigenSystem9 {
    std::array<double, 9> values{};
    std::array<std::array<double, 9>, 9> vectors{};
};
// Shared own fixed-size symmetric Jacobi solver: DLT and 3x3-patch covariance.
inline EigenSystem9 jacobi9(std::array<std::array<double, 9>, 9> a) {
    EigenSystem9 result;
    for (std::size_t i = 0; i < 9; ++i)
        result.vectors[i][i] = 1;
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0, diag = 0;
        for (std::size_t p = 0; p < 9; ++p) {
            diag = std::max(diag, std::abs(a[p][p]));
            for (std::size_t q = p + 1; q < 9; ++q)
                off = std::max(off, std::abs(a[p][q]));
        }
        if (off <= 1e-14 * std::max(1., diag))
            break;
        for (std::size_t p = 0; p < 9; ++p)
            for (std::size_t q = p + 1; q < 9; ++q) {
                if (std::abs(a[p][q]) <= 1e-16 * std::max(1., diag))
                    continue;
                const double tau = (a[q][q] - a[p][p]) / (2 * a[p][q]),
                             t = std::copysign(1., tau) / (std::abs(tau) + std::hypot(1., tau)),
                             c = 1 / std::hypot(1., t), s = t * c, app = a[p][p], aqq = a[q][q], apq = a[p][q];
                a[p][p] = app - t * apq;
                a[q][q] = aqq + t * apq;
                a[p][q] = a[q][p] = 0;
                for (std::size_t k = 0; k < 9; ++k)
                    if (k != p && k != q) {
                        const auto akp = a[k][p], akq = a[k][q];
                        a[k][p] = a[p][k] = c * akp - s * akq;
                        a[k][q] = a[q][k] = s * akp + c * akq;
                    }
                for (std::size_t k = 0; k < 9; ++k) {
                    const auto vkp = result.vectors[k][p], vkq = result.vectors[k][q];
                    result.vectors[k][p] = c * vkp - s * vkq;
                    result.vectors[k][q] = s * vkp + c * vkq;
                }
            }
    }
    for (std::size_t i = 0; i < 9; ++i)
        result.values[i] = a[i][i];
    return result;
}
} // namespace panorama::detail
