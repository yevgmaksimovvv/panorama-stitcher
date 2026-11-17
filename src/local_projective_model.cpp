#include "panorama/local_projective_model.hpp"
#include "panorama/detail/fixed_point_iteration.hpp"
#include "panorama/series_graph.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace panorama {
LocalProjectiveModel::LocalProjectiveModel(std::span<const CoupledDeformationFrame> frames,
                                           std::span<const CoupledDeformationObservation> observations,
                                           std::size_t reference, const LocalProjectiveConfig &config)
    : reference_(reference), config_(config) {
    if (frames.size() < 2 || frames.size() > 15 || reference >= frames.size() || observations.size() < 8 ||
        observations.size() > 4096 || !std::isfinite(config.minimum_bandwidth_pixels) ||
        config.minimum_bandwidth_pixels <= 0 || config.minimum_bandwidth_pixels > 1e9 ||
        !std::isfinite(config.weight_floor) || config.weight_floor <= 0 || config.weight_floor > 1 ||
        config.nearest_neighbors < 4 || config.nearest_neighbors > 4096)
        throw std::invalid_argument("Invalid local projective model dimensions/configuration");
    for (const auto &f : frames)
        if (f.prior)
            throw std::invalid_argument(
                "Local projective initialization must not contain a fitted nonlinear field");
    frames_.assign(frames.begin(), frames.end());
    observations_.assign(observations.begin(), observations.end());
    config_.optimization.refine_global_poses = true;
    config_.optimization.refine_local_fields = false;
    // Core validation checks every original coordinate/pose, before a support
    // graph can turn an invalid observation into a mere disconnected status.
    const auto global = refine_coupled_deformations(frames_, observations_, reference_, config_.optimization);
    if (global.proposed_poses.size() != frames_.size())
        throw std::runtime_error("Global projective initialization refused");
    std::vector<std::vector<std::size_t>> graph(frames_.size());
    std::map<std::pair<std::size_t, std::size_t>, std::size_t> counts;
    for (const auto &o : observations_)
        ++counts[std::minmax(o.source, o.target)];
    for (const auto &[pair, count] : counts)
        if (count >= 8) {
            graph[pair.first].push_back(pair.second);
            graph[pair.second].push_back(pair.first);
        }
    std::vector<bool> seen(frames_.size());
    std::vector<std::size_t> queue{reference_};
    seen[reference_] = true;
    for (std::size_t i = 0; i < queue.size(); ++i)
        for (auto f : graph[queue[i]])
            if (!seen[f]) {
                seen[f] = true;
                queue.push_back(f);
            }
    if (queue.size() != frames_.size())
        throw std::invalid_argument("Local projective observation graph is disconnected");
    const auto inv = invert_homography(global.proposed_poses[reference_]);
    if (!inv)
        throw std::runtime_error("Singular local projective reference");
    for (std::size_t f = 0; f < frames_.size(); ++f) {
        const auto h = multiply_homographies(*inv, global.proposed_poses[f]);
        if (!h)
            throw std::runtime_error("Unbounded local projective chart");
        frames_[f].pose = *h;
    }
    frames_[reference_].pose = identity_homography;
    for (const auto &o : observations_) {
        const auto p = project(frames_[o.source].pose, o.source_point),
                   q = project(frames_[o.target].pose, o.target_point);
        if (!p || !q)
            throw std::runtime_error("Fitting-only local projective location crosses a horizon");
        locations_.push_back({(p->x + q->x) / 2, (p->y + q->y) / 2});
    }
}
LocalProjectiveEstimate LocalProjectiveModel::estimate(Point2d query) const {
    if (!std::isfinite(query.x) || !std::isfinite(query.y) || std::abs(query.x) > 1e9 ||
        std::abs(query.y) > 1e9)
        throw std::invalid_argument("Invalid local projective query coordinate");
    LocalProjectiveEstimate out;
    out.query = query;
    out.bandwidth_pixels = config_.minimum_bandwidth_pixels;
    std::vector<double> distances;
    for (auto p : locations_)
        distances.push_back(std::hypot(p.x - query.x, p.y - query.y));
    const auto k = std::min(config_.nearest_neighbors, distances.size()) - 1;
    std::nth_element(distances.begin(), distances.begin() + std::ptrdiff_t(k), distances.end());
    out.bandwidth_pixels = std::max(out.bandwidth_pixels, distances[k]);
    std::vector<double> weights;
    for (auto p : locations_)
        weights.push_back(std::max(
            config_.weight_floor,
            std::exp(-std::pow(std::hypot(p.x - query.x, p.y - query.y) / out.bandwidth_pixels, 2))));
    const auto fit =
        refine_coupled_deformations(frames_, observations_, reference_, config_.optimization, weights);
    if (fit.proposed_poses.size() != frames_.size()) {
        out.status = fit.status;
        return out;
    }
    out.poses = fit.proposed_poses;
    out.available = true;
    out.status = "local_projective_query_proposal";
    out.weighted_squared_error = fit.final_squared_error;
    out.unweighted_squared_error = fit.final_unweighted_squared_error;
    out.iterations = fit.iterations;
    return out;
}
LocalProjectivePair LocalProjectiveModel::map_pair(std::size_t source, std::size_t target, Point2d p,
                                                   std::size_t maximum_iterations, double tolerance,
                                                   std::optional<Point2d> initial_reference,
                                                   bool damp_oscillation) const {
    if (source >= frames_.size() || target >= frames_.size() || source == target || !std::isfinite(p.x) ||
        !std::isfinite(p.y) || p.x < -.5 || p.y < -.5 || p.x > frames_[source].width - .5 ||
        p.y > frames_[source].height - .5 || maximum_iterations == 0 || maximum_iterations > 64 ||
        !std::isfinite(tolerance) || tolerance <= 0 || tolerance > .01)
        throw std::invalid_argument("Invalid local projective pair/query budget");
    if (initial_reference && (!std::isfinite(initial_reference->x) || !std::isfinite(initial_reference->y) ||
                              std::abs(initial_reference->x) > 1e9 || std::abs(initial_reference->y) > 1e9))
        throw std::invalid_argument("Invalid local projective numerical initial position");
    LocalProjectivePair out;
    const auto initial = initial_reference ? initial_reference : project(frames_[source].pose, p);
    if (!initial) {
        out.status = "unbounded_initial_local_chart";
        return out;
    }
    std::string_view unavailable = "unbounded_local_reference_point";
    const auto solved = detail::iterate_fixed_point(
        *initial, maximum_iterations, tolerance,
        [&](Point2d x) -> std::optional<Point2d> {
            out.local = estimate(x);
            if (!out.local.available) {
                unavailable = out.local.status;
                return {};
            }
            return project(out.local.poses[source], p);
        },
        damp_oscillation);
    out.iterations = solved.iterations;
    out.damped_updates = solved.damped_updates;
    out.numerical_update = solved.residual;
    if (!solved.mapping_available) {
        out.status = unavailable;
        return out;
    }
    if (!solved.converged) {
        out.status = "local_reference_iteration_budget";
        return out;
    }
    const auto inv = invert_homography(out.local.poses[target]);
    const auto q = inv ? project(*inv, solved.mapped) : std::nullopt;
    if (!q) {
        out.status = "unbounded_local_target_point";
        return out;
    }
    out.available = true;
    out.status = "numerically_converged_local_projective_pair";
    out.reference_point = solved.mapped;
    out.target_point = *q;
    return out;
}
} // namespace panorama
