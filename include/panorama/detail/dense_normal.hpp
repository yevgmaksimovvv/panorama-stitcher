#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <utility>
#include <vector>
namespace panorama::detail {
// Own Cholesky and undamped scaled-normal rank accounting, as used by the
// existing rotation-camera solver. Damping never supplies missing data rank.
inline bool solve_positive_normal(std::vector<double> a, std::span<const double> g,
                                  std::vector<double> &step) {
    const auto n = g.size();
    if (a.size() != n * n)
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
    double minimum = 1;
    const auto tolerance = 64 * std::numeric_limits<double>::epsilon() * n;
    for (std::size_t k = 0; k < n; ++k) {
        auto best = k;
        for (std::size_t j = k + 1; j < n; ++j)
            if (a[j * n + j] > a[best * n + best])
                best = j;
        const auto pivot = a[best * n + best];
        if (!std::isfinite(pivot) || pivot <= tolerance)
            return {k, minimum};
        minimum = std::min(minimum, pivot);
        if (best != k) {
            for (std::size_t j = 0; j < n; ++j)
                std::swap(a[k * n + j], a[best * n + j]);
            for (std::size_t i = 0; i < n; ++i)
                std::swap(a[i * n + k], a[i * n + best]);
        }
        for (std::size_t i = k + 1; i < n; ++i)
            for (std::size_t j = k + 1; j < n; ++j)
                a[i * n + j] -= a[i * n + k] * a[k * n + j] / pivot;
    }
    return {n, minimum};
}
} // namespace panorama::detail
