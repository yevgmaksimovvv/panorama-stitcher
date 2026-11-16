#include "panorama/moving_dlt.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace panorama {
namespace {
bool finite(Point2d p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::abs(p.x) <= 1e9 && std::abs(p.y) <= 1e9;
}
Homography product(const Homography &a, const Homography &b) {
    Homography out{};
    for (unsigned i = 0; i < 3; ++i)
        for (unsigned j = 0; j < 3; ++j)
            for (unsigned k = 0; k < 3; ++k)
                out[3 * i + j] += a[3 * i + k] * b[3 * k + j];
    return out;
}
} // namespace
MovingDlt::MovingDlt(std::span<const PointPair> fitting) {
    if (fitting.size() < 4 || fitting.size() > 4096)
        throw std::invalid_argument("Moving DLT needs 4..4096 fitting correspondences");
    for (const auto &p : fitting)
        if (!finite(p.left) || !finite(p.right))
            throw std::invalid_argument("Invalid Moving DLT fitting coordinate");
    points_.assign(fitting.begin(), fitting.end());
    const auto normalize = [&](bool target) {
        std::array<double, 3> out{};
        for (const auto &pair : fitting) {
            const auto p = target ? pair.right : pair.left;
            out[0] += p.x / fitting.size();
            out[1] += p.y / fitting.size();
        }
        double distance = 0;
        for (const auto &pair : fitting) {
            const auto p = target ? pair.right : pair.left;
            distance += std::hypot(p.x - out[0], p.y - out[1]) / fitting.size();
        }
        out[2] = distance > 0 ? std::sqrt(2.) / distance : 0;
        return out;
    };
    source_ = normalize(false);
    target_ = normalize(true);
    if (!source_[2] || !target_[2])
        return;
    for (const auto &p : fitting) {
        const auto x = (p.left.x - source_[0]) * source_[2], y = (p.left.y - source_[1]) * source_[2];
        const auto u = (p.right.x - target_[0]) * target_[2], v = (p.right.y - target_[1]) * target_[2];
        rows_.push_back({-x, -y, -1, 0, 0, 0, u * x, u * y, u});
        rows_.push_back({0, 0, 0, -x, -y, -1, v * x, v * y, v});
    }
}
MovingDltEstimate MovingDlt::estimate(Point2d query, const MovingDltConfig &config) const {
    if (!finite(query) || !std::isfinite(config.sigma_pixels) || config.sigma_pixels <= 0 ||
        config.sigma_pixels > 1e9 || !std::isfinite(config.weight_floor) || config.weight_floor < 0 ||
        config.weight_floor > 1 || !config.maximum_sweeps || config.maximum_sweeps > 128 ||
        (config.nearest_neighbors && config.nearest_neighbors < 4) || config.nearest_neighbors > 4096)
        throw std::invalid_argument("Invalid Moving DLT query/configuration");
    MovingDltEstimate out;
    if (rows_.empty()) {
        out.status = "refused_degenerate_coordinate_scale";
        return out;
    }
    out.bandwidth_pixels = config.sigma_pixels;
    if (config.nearest_neighbors) {
        std::vector<double> distances;
        for (const auto &p : points_)
            distances.push_back(std::hypot(query.x - p.left.x, query.y - p.left.y));
        const auto neighbour = std::min(config.nearest_neighbors, distances.size()) - 1;
        std::nth_element(distances.begin(), distances.begin() + std::ptrdiff_t(neighbour), distances.end());
        out.bandwidth_pixels = std::max(out.bandwidth_pixels, distances[neighbour]);
    }
    auto b = rows_;
    for (std::size_t i = 0; i < points_.size(); ++i) {
        const auto radius =
            std::hypot(query.x - points_[i].left.x, query.y - points_[i].left.y) / out.bandwidth_pixels;
        const auto weight = std::max(std::exp(-radius * radius), config.weight_floor);
        for (auto r : {2 * i, 2 * i + 1})
            for (auto &value : b[r])
                value *= weight;
    }
    std::array<std::array<double, 9>, 9> v{};
    for (unsigned i = 0; i < 9; ++i)
        v[i][i] = 1;
    const auto numerical = 32 * std::numeric_limits<double>::epsilon() * std::max<std::size_t>(9, b.size());
    bool converged = false;
    for (std::size_t sweep = 0; sweep < config.maximum_sweeps; ++sweep) {
        bool rotated = false;
        for (unsigned p = 0; p < 9; ++p)
            for (unsigned q = p + 1; q < 9; ++q) {
                long double aa = 0, bb = 0, ab = 0;
                for (const auto &row : b) {
                    aa += static_cast<long double>(row[p]) * row[p];
                    bb += static_cast<long double>(row[q]) * row[q];
                    ab += static_cast<long double>(row[p]) * row[q];
                }
                if (aa == 0 || bb == 0 || std::abs(ab) <= numerical * std::sqrt(aa * bb))
                    continue;
                const auto tau = (bb - aa) / (2 * ab);
                const auto tangent = std::copysign(1.L, tau) / (std::abs(tau) + std::hypot(1.L, tau));
                const auto cosine = double(1 / std::hypot(1.L, tangent)), sine = double(tangent * cosine);
                for (auto &row : b) {
                    const auto x = row[p], y = row[q];
                    row[p] = cosine * x - sine * y;
                    row[q] = sine * x + cosine * y;
                }
                for (auto &row : v) {
                    const auto x = row[p], y = row[q];
                    row[p] = cosine * x - sine * y;
                    row[q] = sine * x + cosine * y;
                }
                rotated = true;
            }
        out.sweeps = sweep + 1;
        if (!rotated) {
            converged = true;
            break;
        }
    }
    if (!converged) {
        out.status = "refused_svd_work_budget";
        return out;
    }
    std::array<double, 9> singular{};
    for (unsigned k = 0; k < 9; ++k)
        for (const auto &row : b)
            singular[k] = std::hypot(singular[k], row[k]);
    std::array<unsigned, 9> order{};
    std::iota(order.begin(), order.end(), 0U);
    std::sort(order.begin(), order.end(), [&](auto a, auto c) { return singular[a] < singular[c]; });
    out.singular_values = {singular[order[0]], singular[order[1]], singular[order[8]]};
    if (!(out.singular_values[2] > 0) || !(out.singular_values[1] > 2 * numerical * out.singular_values[2])) {
        out.status = "refused_rank_deficient_weighted_dlt";
        return out;
    }
    Homography h{};
    for (unsigned k = 0; k < 9; ++k)
        h[k] = v[k][order[0]];
    const Homography from{source_[2], 0, -source_[2] * source_[0], 0, source_[2], -source_[2] * source_[1], 0,
                          0,          1};
    const Homography to{1 / target_[2], 0, target_[0], 0, 1 / target_[2], target_[1], 0, 0, 1};
    h = product(product(to, h), from);
    const auto largest =
        *std::max_element(h.begin(), h.end(), [](auto a, auto c) { return std::abs(a) < std::abs(c); });
    const auto scale = std::abs(h[8]) > 1e-12 * std::abs(largest) ? h[8] : largest;
    if (!std::isfinite(scale) || scale == 0) {
        out.status = "refused_unbounded_local_homography";
        return out;
    }
    for (auto &value : h)
        value /= scale;
    if (!invert_homography(h)) {
        out.status = "refused_singular_local_homography";
        return out;
    }
    out.mapped = project(h, query);
    if (!out.mapped) {
        out.status = "refused_local_projective_horizon";
        return out;
    }
    out.homography = h;
    out.available = true;
    out.status = "moving_dlt_query_proposal";
    return out;
}
} // namespace panorama
