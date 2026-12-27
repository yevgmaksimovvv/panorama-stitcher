#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace panorama::detail {
inline bool has_normal_dimensions(std::size_t entries, std::size_t n) {
    return (n == 0 || n <= std::numeric_limits<std::size_t>::max() / n) && entries == n * n;
}

// Pivoted elimination on the undamped, diagonally scaled symmetric normal.
inline std::pair<std::size_t,double> normal_rank(std::vector<double> a, std::size_t n) {
    if (!has_normal_dimensions(a.size(), n))
        return {0, -1};
    double minimum = 1;
    const auto tolerance = 64*std::numeric_limits<double>::epsilon()*n;
    for (std::size_t k = 0; k < n; ++k) {
        auto best = k;
        for (std::size_t j = k+1; j < n; ++j)
            if (a[j*n+j] > a[best*n+best])
                best = j;
        const auto pivot = a[best*n+best];
        if (!std::isfinite(pivot) || pivot <= tolerance)
            return {k,minimum};
        minimum = std::min(minimum,pivot);
        if (best != k) {
            for (std::size_t j = 0; j < n; ++j)
                std::swap(a[k*n+j],a[best*n+j]);
            for (std::size_t i = 0; i < n; ++i)
                std::swap(a[i*n+k],a[i*n+best]);
        }
        for (std::size_t i = k+1; i < n; ++i)
            for (std::size_t j = k+1; j < n; ++j)
                a[i*n+j] -= a[i*n+k]*a[k*n+j]/pivot;
    }
    return {n,minimum};
}
} // namespace panorama::detail
