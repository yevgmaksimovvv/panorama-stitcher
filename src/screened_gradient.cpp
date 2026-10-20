#include "panorama/screened_gradient.hpp"
#include "panorama/image.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace panorama {
namespace {
struct Level {
    std::size_t width = 0, height = 0;
    std::vector<float> right, down;
    std::vector<double> mass, owned_rhs, owned_x, owned_temporary;
    std::span<const double> rhs;
    std::span<double> x, temporary;
    explicit Level(std::size_t w, std::size_t h, bool scratch = true)
        : width(w), height(h), right(w * h), down(w * h), mass(w * h), owned_rhs(scratch ? w * h : 0),
          owned_x(scratch ? w * h : 0), owned_temporary(scratch ? w * h : 0), rhs(owned_rhs), x(owned_x),
          temporary(owned_temporary) {}
    Level(const Level &) = delete;
    Level &operator=(const Level &) = delete;
    Level(Level &&) = default;
    Level &operator=(Level &&) = default;
    std::size_t size() const { return mass.size(); }
    double diagonal(std::size_t p) const {
        return double(mass[p]) + right[p] + down[p] + (p % width ? right[p - 1] : 0) +
               (p >= width ? down[p - width] : 0);
    }
    double product(std::span<const double> v, std::size_t p) const {
        if (!mass[p])
            return 0;
        double value = diagonal(p) * v[p];
        if (right[p])
            value -= right[p] * v[p + 1];
        if (down[p])
            value -= down[p] * v[p + width];
        if (p % width && right[p - 1])
            value -= right[p - 1] * v[p - 1];
        if (p >= width && down[p - width])
            value -= down[p - width] * v[p - width];
        return value;
    }
};
double dot(std::span<const double> a, std::span<const double> b) {
    double out = 0;
    for (std::size_t p = 0; p < a.size(); ++p)
        out += a[p] * b[p];
    return out;
}
void smooth(Level &level, std::size_t rounds) {
    for (std::size_t round = 0; round < rounds; ++round) {
        for (std::size_t p = 0; p < level.size(); ++p)
            level.temporary[p] =
                level.mass[p]
                    ? level.x[p] + (2. / 3.) * (level.rhs[p] - level.product(level.x, p)) / level.diagonal(p)
                    : 0;
        std::swap(level.x, level.temporary);
    }
}
void cycle(std::vector<Level> &levels, std::size_t k) {
    auto &fine = levels[k];
    if (k + 1 == levels.size()) {
        smooth(fine, 64);
        return;
    }
    smooth(fine, 2);
    auto &coarse = levels[k + 1];
    std::fill(coarse.owned_rhs.begin(), coarse.owned_rhs.end(), 0.);
    std::fill(coarse.x.begin(), coarse.x.end(), 0.);
    for (std::size_t p = 0; p < fine.size(); ++p)
        if (fine.mass[p])
            coarse.owned_rhs[(p / fine.width / 2) * coarse.width + (p % fine.width / 2)] +=
                fine.rhs[p] - fine.product(fine.x, p);
    cycle(levels, k + 1);
    for (std::size_t p = 0; p < fine.size(); ++p)
        if (fine.mass[p])
            fine.x[p] += coarse.x[(p / fine.width / 2) * coarse.width + (p % fine.width / 2)];
    smooth(fine, 2);
}
void apply(const Level &level, std::span<const double> x, std::span<double> output) {
    for (std::size_t p = 0; p < level.size(); ++p)
        output[p] = level.product(x, p);
}
void precondition(std::vector<Level> &levels, std::span<const double> r, std::span<double> z,
                  std::span<double> scratch) {
    auto &fine = levels.front();
    fine.rhs = r;
    fine.x = z;
    fine.temporary = scratch;
    std::fill(fine.x.begin(), fine.x.end(), 0.);
    cycle(levels, 0);
    // An even number of Jacobi sweeps leaves x bound to z. Fine-level PCG
    // vectors provide scratch storage; no three extra full-native buffers.
    if (fine.x.data() != z.data())
        throw std::logic_error("Multigrid fine scratch ownership changed");
}
} // namespace
ScreenedGradientResult solve_screened_gradient(std::size_t width, std::size_t height,
                                               std::span<const std::uint8_t> observed,
                                               std::span<const std::uint8_t> fixed,
                                               std::span<const GradientOffsetEdge> forcing,
                                               const ScreenedGradientConfig &config) {
    const auto area = checked_area(width, height);
    if (area > config.maximum_pixels || config.maximum_pixels > 32'000'000 || observed.size() != area ||
        fixed.size() != area || forcing.size() > 1'000'000 || !std::isfinite(config.screening) ||
        config.screening < 1. / 1048576. || config.screening > 4 ||
        !std::isfinite(config.relative_residual) || config.relative_residual <= 0 ||
        config.relative_residual > 1e-4 || !std::isfinite(config.maximum_residual) ||
        config.maximum_residual <= 0 || config.maximum_residual > 1e-4 || !config.maximum_iterations ||
        config.maximum_iterations > 512)
        throw std::invalid_argument("Invalid screened-gradient dimensions/budget");
    ScreenedGradientResult out;
    std::vector<Level> levels;
    levels.emplace_back(width, height, false);
    auto &fine = levels.front();
    std::vector<double> rhs(area);
    for (std::size_t p = 0; p < area; ++p) {
        if (observed[p] > 1 || fixed[p] > 1 || (!observed[p] && fixed[p]))
            throw std::invalid_argument("Invalid screened-gradient observed/fixed mask");
        if (!observed[p] || fixed[p])
            continue;
        ++out.unknown_pixels;
        double mass = config.screening;
        for (auto q : {p % width ? p - 1 : area, p % width + 1 < width ? p + 1 : area,
                       p >= width ? p - width : area, p + width < area ? p + width : area})
            if (q != area && observed[q] && fixed[q])
                mass += 1;
        fine.mass[p] = mass;
        if (p % width + 1 < width && observed[p + 1] && !fixed[p + 1])
            fine.right[p] = 1;
        if (p + width < area && observed[p + width] && !fixed[p + width])
            fine.down[p] = 1;
    }
    std::vector<std::size_t> edge_keys;
    edge_keys.reserve(forcing.size());
    for (const auto &edge : forcing) {
        const auto p = edge.first, q = edge.second;
        if (p >= area || q >= area || !observed[p] || !observed[q] ||
            !((q == p + 1 && p / width == q / width) || q == p + width) || !std::isfinite(edge.delta) ||
            std::abs(edge.delta) > .5)
            throw std::invalid_argument("Invalid immutable screened-gradient forcing edge");
        edge_keys.push_back(2 * p + std::size_t(q == p + width));
        if (fine.mass[p])
            rhs[p] -= edge.delta;
        if (fine.mass[q])
            rhs[q] += edge.delta;
        out.fixed_forcing_edges += !fine.mass[p] && !fine.mass[q] && edge.delta != 0;
    }
    std::sort(edge_keys.begin(), edge_keys.end());
    if (std::adjacent_find(edge_keys.begin(), edge_keys.end()) != edge_keys.end())
        throw std::invalid_argument("Duplicate screened-gradient forcing edge");
    out.offset.assign(area, 0.);
    out.rhs_norm = std::sqrt(dot(rhs, rhs));
    if (!out.rhs_norm) {
        out.levels = levels.size();
        out.workspace_bytes = (out.offset.size() + rhs.size() + fine.mass.size()) * sizeof(double) +
                              (fine.right.size() + fine.down.size()) * sizeof(float) +
                              edge_keys.size() * sizeof(std::size_t);
        out.converged = true;
        out.status = "screened_gradient_zero_rhs_exact";
        return out;
    }
    // Galerkin aggregation: sum diagonal MASS and crossing graph weights.
    // Internal fine edges cancel under piecewise-constant prolongation.
    while (levels.back().size() > 64) {
        const auto &previous = levels.back();
        Level coarse((previous.width + 1) / 2, (previous.height + 1) / 2);
        const auto parent = [&](std::size_t p) {
            return (p / previous.width / 2) * coarse.width + (p % previous.width / 2);
        };
        for (std::size_t p = 0; p < previous.size(); ++p) {
            const auto a = parent(p);
            coarse.mass[a] += previous.mass[p];
            if (previous.right[p] && a != parent(p + 1))
                coarse.right[a] += previous.right[p];
            if (previous.down[p] && a != parent(p + previous.width))
                coarse.down[a] += previous.down[p];
        }
        levels.push_back(std::move(coarse));
    }
    out.levels = levels.size();
    out.workspace_bytes = 6 * area * sizeof(double); // result, immutable RHS, r,p,Ap,z.
    for (const auto &level : levels)
        out.workspace_bytes += (level.right.size() + level.down.size()) * sizeof(float) +
                               (level.mass.size() + level.owned_rhs.size() + level.owned_x.size() +
                                level.owned_temporary.size()) *
                                   sizeof(double);
    out.workspace_bytes += edge_keys.size() * sizeof(std::size_t);
    std::vector<double> r = rhs, p(area), ap(area), z(area);
    precondition(levels, r, z, ap);
    p = z;
    double rz = dot(r, z);
    const auto audit = [&]() {
        apply(levels.front(), out.offset, ap);
        out.maximum_residual = 0;
        for (std::size_t i = 0; i < area; ++i) {
            r[i] = rhs[i] - ap[i];
            out.maximum_residual = std::max(out.maximum_residual, std::abs(r[i]));
        }
        out.residual_norm = std::sqrt(dot(r, r));
        out.converged = out.residual_norm <= config.relative_residual * std::max(1., out.rhs_norm) &&
                        out.maximum_residual <= config.maximum_residual;
    };
    for (std::size_t iteration = 0; iteration < config.maximum_iterations; ++iteration) {
        apply(levels.front(), p, ap);
        const auto curvature = dot(p, ap);
        if (!std::isfinite(rz) || !(rz > 0) || !std::isfinite(curvature) || !(curvature > 0)) {
            out.status = "refused_screened_gradient_curvature";
            return out;
        }
        const auto alpha = rz / curvature;
        for (std::size_t i = 0; i < area; ++i) {
            out.offset[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        out.iterations = iteration + 1;
        bool restart = (iteration + 1) % 32 == 0;
        if (restart || std::sqrt(dot(r, r)) <= config.relative_residual * std::max(1., out.rhs_norm)) {
            audit();
            if (out.converged)
                break;
            restart = true;
        }
        precondition(levels, r, z, ap);
        const auto next = dot(r, z), beta = restart ? 0 : next / rz;
        for (std::size_t i = 0; i < area; ++i)
            p[i] = z[i] + beta * p[i];
        rz = next;
    }
    audit();
    for (std::size_t i = 0; i < area; ++i)
        if (!std::isfinite(out.offset[i]) || ((!observed[i] || fixed[i]) && out.offset[i] != 0))
            throw std::runtime_error("Screened-gradient solver changed a fixed/unobserved pixel");
    out.status = out.converged ? "screened_gradient_fine_residual_supported"
                               : "refused_screened_gradient_iteration_budget";
    return out;
}
} // namespace panorama
