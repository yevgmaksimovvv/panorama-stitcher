#pragma once
#include <algorithm>
#include <array>
#include <cmath>

namespace panorama::detail {
template <std::size_t N> struct SymmetricEigenSystem {
    std::array<double,N> values{};
    std::array<std::array<double,N>,N> vectors{};
};
// Own symmetric Jacobi sweeps over an active leading block.
template <std::size_t N>
SymmetricEigenSystem<N> jacobi_symmetric(std::array<std::array<double,N>,N> a, std::size_t n = N) {
    SymmetricEigenSystem<N> result;
    for (std::size_t i = 0; i < n; ++i)
        result.vectors[i][i] = 1;
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0, diag = 0;
        for (std::size_t p = 0; p < n; ++p) {
            diag = std::max(diag, std::abs(a[p][p]));
            for (std::size_t q = p + 1; q < n; ++q)
                off = std::max(off, std::abs(a[p][q]));
        }
        if (off <= 1e-14 * std::max(1., diag))
            break;
        for (std::size_t p = 0; p < n; ++p)
            for (std::size_t q = p + 1; q < n; ++q) {
                if (std::abs(a[p][q]) <= 1e-16 * std::max(1., diag))
                    continue;
                const double tau = (a[q][q] - a[p][p]) / (2 * a[p][q]),
                             t = std::copysign(1., tau) / (std::abs(tau) + std::hypot(1., tau)),
                             c = 1 / std::hypot(1., t), s = t * c, app = a[p][p], aqq = a[q][q], apq = a[p][q];
                a[p][p] = app - t * apq;
                a[q][q] = aqq + t * apq;
                a[p][q] = a[q][p] = 0;
                for (std::size_t k = 0; k < n; ++k)
                    if (k != p && k != q) {
                        const auto akp = a[k][p], akq = a[k][q];
                        a[k][p] = a[p][k] = c * akp - s * akq;
                        a[k][q] = a[q][k] = s * akp + c * akq;
                    }
                for (std::size_t k = 0; k < n; ++k) {
                    const auto vkp = result.vectors[k][p], vkq = result.vectors[k][q];
                    result.vectors[k][p] = c * vkp - s * vkq;
                    result.vectors[k][q] = s * vkp + c * vkq;
                }
            }
    }
    for (std::size_t i = 0; i < n; ++i)
        result.values[i] = a[i][i];
    return result;
}
using EigenSystem9 = SymmetricEigenSystem<9>;
inline EigenSystem9 jacobi9(std::array<std::array<double,9>,9> a) {
    return jacobi_symmetric(a);
}
} // namespace panorama::detail
