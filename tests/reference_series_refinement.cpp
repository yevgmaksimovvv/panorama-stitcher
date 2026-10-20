#include "reference_series_refinement.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace reference {
namespace {
using Real = long double;
using M = std::array<Real, 9>;
M multiply(const M &a, const M &b) {
    M c{};
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            for (std::size_t k = 0; k < 3; ++k)
                c[i * 3 + j] += a[i * 3 + k] * b[k * 3 + j];
    return c;
}
M inverse(const M &m) {
    std::array<std::array<Real, 6>, 3> a{};
    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < 3; ++j)
            a[i][j] = m[3 * i + j];
        a[i][i + 3] = 1;
    }
    for (std::size_t j = 0; j < 3; ++j) {
        auto pivot = j;
        for (std::size_t i = j + 1; i < 3; ++i)
            if (std::abs(a[i][j]) > std::abs(a[pivot][j]))
                pivot = i;
        if (std::abs(a[pivot][j]) < 1e-30L)
            throw std::runtime_error("Singular reference matrix");
        std::swap(a[j], a[pivot]);
        const auto divisor = a[j][j];
        for (auto &v : a[j])
            v /= divisor;
        for (std::size_t i = 0; i < 3; ++i)
            if (i != j) {
                const auto factor = a[i][j];
                for (std::size_t k = 0; k < 6; ++k)
                    a[i][k] -= factor * a[j][k];
            }
    }
    M result;
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            result[3 * i + j] = a[i][j + 3];
    return result;
}
std::pair<Real, Real> project(const M &h, Real x, Real y) {
    const auto w = h[6] * x + h[7] * y + h[8];
    if (std::abs(w) < 1e-30L)
        throw std::runtime_error("Unbounded reference projection");
    return {(h[0] * x + h[1] * y + h[2]) / w, (h[3] * x + h[4] * y + h[5]) / w};
}
} // namespace
SeriesNumericalStep numerical_series_step(std::span<const std::pair<std::size_t, std::size_t>> dimensions,
                                          std::span<const SeriesFitObservation> observations,
                                          std::span<const std::array<double, 9>> initial, std::size_t reference,
                                          double damping) {
    const auto n = (initial.size() - 1) * 8;
    if (initial.size() < 2 || initial.size() > 15 || dimensions.size() != initial.size() ||
        reference >= initial.size() || observations.size() > 1000)
        throw std::invalid_argument("Reference finite-difference budget exceeded");
    std::vector<M> matrices, coordinates;
    for (std::size_t i = 0; i < initial.size(); ++i) {
        M matrix;
        std::copy(initial[i].begin(), initial[i].end(), matrix.begin());
        matrices.push_back(matrix);
        const auto [w, h] = dimensions[i];
        coordinates.push_back({2.L / (w - 1), 0, -1, 0, 2.L / (h - 1), -1, 0, 0, 1});
    }
    const auto reference_inverse = inverse(matrices[reference]);
    for (std::size_t i = 0; i < matrices.size(); ++i)
        matrices[i] = multiply(coordinates[reference],
                               multiply(reference_inverse, multiply(matrices[i], inverse(coordinates[i]))));
    const auto residuals = [&](std::span<const Real> parameters) {
        auto g = matrices;
        for (std::size_t i = 0; i < g.size(); ++i) {
            if (i == reference)
                continue;
            const auto offset = (i < reference ? i : i - 1) * 8;
            M update{1, 0, 0, 0, 1, 0, 0, 0, 1};
            for (std::size_t k = 0; k < 8; ++k)
                update[k] += parameters[offset + k];
            update[8] -= parameters[offset] + parameters[offset + 4];
            g[i] = multiply(update, g[i]);
        }
        std::vector<M> physical;
        for (std::size_t i = 0; i < g.size(); ++i)
            physical.push_back(multiply(inverse(coordinates[reference]), multiply(g[i], coordinates[i])));
        std::vector<Real> result;
        for (const auto &p : observations) {
            const auto forward = multiply(inverse(physical[p.target]), physical[p.source]);
            const auto backward = inverse(forward);
            const auto a = project(forward, p.ax, p.ay), b = project(backward, p.bx, p.by);
            const Real scale = std::sqrt(Real(p.weight));
            result.push_back(scale * (a.first - p.bx));
            result.push_back(scale * (a.second - p.by));
            result.push_back(scale * (b.first - p.ax));
            result.push_back(scale * (b.second - p.ay));
        }
        return result;
    };
    std::vector<Real> zero(n);
    const auto r = residuals(zero);
    const Real epsilon = 1e-6L;
    std::vector<std::vector<Real>> jacobian(n);
    for (std::size_t j = 0; j < n; ++j) {
        auto plus = zero, minus = zero;
        plus[j] = epsilon;
        minus[j] = -epsilon;
        const auto a = residuals(plus), b = residuals(minus);
        for (std::size_t i = 0; i < r.size(); ++i)
            jacobian[j].push_back((a[i] - b[i]) / (2 * epsilon));
    }
    std::vector<std::vector<Real>> system(n, std::vector<Real>(n + 1));
    SeriesNumericalStep result;
    for (const auto value : r)
        result.cost += double(.5L * value * value);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j)
            for (std::size_t k = 0; k < r.size(); ++k)
                system[i][j] += jacobian[i][k] * jacobian[j][k];
        system[i][i] += damping * std::max(1.L, system[i][i]);
        for (std::size_t k = 0; k < r.size(); ++k)
            system[i][n] -= jacobian[i][k] * r[k];
    }
    for (std::size_t j = 0; j < n; ++j) {
        auto pivot = j;
        for (std::size_t i = j + 1; i < n; ++i)
            if (std::abs(system[i][j]) > std::abs(system[pivot][j]))
                pivot = i;
        if (std::abs(system[pivot][j]) < 1e-25L)
            throw std::runtime_error("Singular numerical reference equations");
        std::swap(system[j], system[pivot]);
        const auto divisor = system[j][j];
        for (std::size_t k = j; k <= n; ++k)
            system[j][k] /= divisor;
        for (std::size_t i = 0; i < n; ++i)
            if (i != j) {
                const auto factor = system[i][j];
                for (std::size_t k = j; k <= n; ++k)
                    system[i][k] -= factor * system[j][k];
            }
    }
    for (std::size_t i = 0; i < n; ++i)
        result.step.push_back(double(system[i][n]));
    return result;
}
} // namespace reference
