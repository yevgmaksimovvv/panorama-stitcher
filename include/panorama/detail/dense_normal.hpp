#pragma once
#include "panorama/detail/normal_rank.hpp"
#include <cmath>
#include <span>
#include <utility>
#include <vector>
namespace panorama::detail {
// Cholesky solve for A * step = -g. Damping does not enter the data rank check.
inline bool solve_positive_normal(std::vector<double> a, std::span<const double> g,
                                  std::vector<double> &step) {
    const auto n = g.size();
    if (!has_normal_dimensions(a.size(), n))
        return false;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j <= i; ++j) {
            double v = a[i * n + j];
            for (std::size_t k = 0; k < j; ++k)
                v -= a[i * n + k] * a[j * n + k];
            if (i == j) {
                if (!(v > 0) || !std::isfinite(v))
                    return false;
                a[i * n + j] = std::sqrt(v);
            } else
                a[i * n + j] = v / a[j * n + j];
        }
    step.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        double v = -g[i];
        for (std::size_t j = 0; j < i; ++j)
            v -= a[i * n + j] * step[j];
        step[i] = v / a[i * n + i];
    }
    for (std::size_t i = n; i-- > 0;) {
        double v = step[i];
        for (std::size_t j = i + 1; j < n; ++j)
            v -= a[j * n + i] * step[j];
        step[i] = v / a[i * n + i];
        if (!std::isfinite(step[i]))
            return false;
    }
    return true;
}
inline std::pair<std::size_t, double> scaled_normal_rank(std::vector<double> a, std::size_t n) {
    return normal_rank(std::move(a), n);
}
} // namespace panorama::detail
