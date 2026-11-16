#include "panorama/adaptive_native_refinement.hpp"
#include "panorama/native_image_geometry.hpp"
#include "panorama/series_graph.hpp"
#include "panorama/series_update_guard.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <tuple>

namespace panorama {
AdaptiveNativeRefinement
refine_adaptive_native_geometry(std::span<const CoupledDeformationFrame> frames,
                                std::span<const CoupledDeformationObservation> global_fitting,
                                std::span<const CoupledDeformationObservation> local_fitting,
                                std::size_t reference, const CoupledDeformationConfig &optimizer) {
    if (frames.size() < 2 || frames.size() > 15 || reference >= frames.size() || global_fitting.size() < 8 ||
        global_fitting.size() > 4096 || local_fitting.size() > 4096 - global_fitting.size())
        throw std::invalid_argument("Invalid adaptive native-refinement cohort");
    for (const auto &f : frames) {
        if (f.width < 2 || f.height < 2 || f.width > 100000 || f.height > 100000 ||
            !invert_homography(f.pose))
            throw std::invalid_argument("Invalid adaptive original frame/pose");
        if (f.prior)
            (void)local_displacement(*f.prior, {.5, .5});
    }
    const auto validate = [&](const auto &observations) {
        for (const auto &o : observations) {
            if (o.source >= frames.size() || o.target >= frames.size() || o.source == o.target)
                throw std::invalid_argument("Invalid adaptive observation frame");
            const auto inside = [&](auto f, Point2d p) {
                return std::isfinite(p.x) && std::isfinite(p.y) && p.x >= 0 && p.y >= 0 &&
                       p.x <= frames[f].width - 1 && p.y <= frames[f].height - 1;
            };
            if (!inside(o.source, o.source_point) || !inside(o.target, o.target_point))
                throw std::invalid_argument("Adaptive observation outside original pixels");
        }
    };
    validate(global_fitting);
    validate(local_fitting);
    AdaptiveNativeRefinement out;
    out.local_candidates.resize(frames.size());
    std::map<std::pair<std::size_t, std::size_t>, std::vector<PointPair>> pairs;
    for (const auto &o : global_fitting) {
        const bool forward = o.source < o.target;
        pairs[std::minmax(o.source, o.target)].push_back(forward ? PointPair{o.source_point, o.target_point}
                                                                 : PointPair{o.target_point, o.source_point});
    }
    std::vector<std::vector<std::size_t>> graph(frames.size());
    for (auto &[edge, points] : pairs) {
        const auto coordinates = [](const auto &p) {
            return std::tuple{p.left.x, p.left.y, p.right.x, p.right.y};
        };
        std::sort(points.begin(), points.end(),
                  [&](const auto &a, const auto &b) { return coordinates(a) < coordinates(b); });
        points.erase(
            std::unique(points.begin(), points.end(),
                        [&](const auto &a, const auto &b) { return coordinates(a) == coordinates(b); }),
            points.end());
        if (points.size() >= SeriesUpdateConfig{}.minimum_support && fit_homography(points)) {
            graph[edge.first].push_back(edge.second);
            graph[edge.second].push_back(edge.first);
        }
    }
    std::vector<bool> reached(frames.size());
    std::vector<std::size_t> queue{reference};
    reached[reference] = true;
    for (std::size_t i = 0; i < queue.size(); ++i)
        for (auto f : graph[queue[i]])
            if (!reached[f]) {
                reached[f] = true;
                queue.push_back(f);
            }
    out.supported_camera_graph_connected = queue.size() == frames.size();
    if (!out.supported_camera_graph_connected) {
        out.status = "refused_unsupported_global_camera_graph";
        return out;
    }
    auto global_frames = std::vector<CoupledDeformationFrame>(frames.begin(), frames.end());
    for (std::size_t f = 0; f < frames.size(); ++f)
        if (f != reference && !frames[f].field_fixed)
            global_frames[f].prior.reset();
    auto camera_config = optimizer;
    camera_config.refine_global_poses = true;
    camera_config.refine_local_fields = false;
    out.calibration = refine_coupled_deformations(global_frames, global_fitting, reference, camera_config);
    if (out.calibration.proposed_poses.size() != frames.size() ||
        out.calibration.proposed.size() != frames.size()) {
        out.status = "refused_global_native_calibration";
        return out;
    }
    std::vector<CoupledDeformationObservation> all(local_fitting.begin(), local_fitting.end());
    all.insert(all.end(), global_fitting.begin(), global_fitting.end());
    std::map<std::pair<std::size_t, std::size_t>, std::vector<double>> errors;
    for (const auto &o : all) {
        const auto inv = invert_homography(out.calibration.proposed_poses[o.target]);
        const auto h =
            inv ? multiply_homographies(*inv, out.calibration.proposed_poses[o.source]) : std::nullopt;
        const auto backward = h ? invert_homography(*h) : std::nullopt;
        if (!h || !backward) {
            out.status = "refused_adaptive_camera_geometry";
            return out;
        }
        const auto field = [&](std::size_t f) {
            return out.calibration.proposed[f] ? &*out.calibration.proposed[f] : nullptr;
        };
        const DeformedImageMap source{frames[o.source].width, frames[o.source].height, field(o.source)},
            target{frames[o.target].width, frames[o.target].height, field(o.target)};
        const auto q = map_deformed_pair(*h, source, target, o.source_point),
                   p = map_deformed_pair(*backward, target, source, o.target_point);
        if (!p || !q) {
            out.status = "refused_unproved_adaptive_training_residual";
            return out;
        }
        errors[std::minmax(o.source, o.target)].push_back(
            std::max(std::hypot(q->x - o.target_point.x, q->y - o.target_point.y),
                     std::hypot(p->x - o.source_point.x, p->y - o.source_point.y)));
    }
    for (auto &[edge, values] : errors) {
        std::sort(values.begin(), values.end());
        const auto percentile = [&](double fraction) {
            return values[std::size_t(std::ceil(fraction * (values.size() - 1)))];
        };
        NativeResidualPair result{edge.first,     edge.second,     values.size(),
                                  percentile(.5), percentile(.95), false};
        result.local_required = values.size() >= SeriesUpdateConfig{}.minimum_support &&
                                (result.median > NativeImageGeometryConfig{}.maximum_median_drift ||
                                 result.p95 > NativeImageGeometryConfig{}.maximum_p95_drift);
        if (result.local_required) {
            out.local_model_requested = true;
            for (auto f : {edge.first, edge.second})
                if (f != reference && !frames[f].field_fixed)
                    out.local_candidates[f] = 1;
        }
        out.camera_residuals.push_back(result);
    }
    if (!out.local_model_requested) {
        out.model = out.calibration;
        out.available = true;
        out.status = "global_native_camera_model_sufficient_on_fitting";
        return out;
    }
    if (std::none_of(out.local_candidates.begin(), out.local_candidates.end(),
                     [](auto x) { return x != 0; })) {
        out.status = "refused_no_free_local_fields";
        return out;
    }
    auto residual_frames = global_frames;
    for (std::size_t f = 0; f < frames.size(); ++f) {
        residual_frames[f].pose = out.calibration.proposed_poses[f];
        residual_frames[f].field_fixed = !out.local_candidates[f];
        if (out.local_candidates[f] && frames[f].prior) {
            auto dictionary = *frames[f].prior;
            dictionary.coefficients.assign(dictionary.centres.size(), {});
            if (!certify_local_deformation(dictionary))
                throw std::logic_error("Zero adaptive dictionary lost its certificate");
            residual_frames[f].prior = std::move(dictionary);
        }
    }
    auto local_config = optimizer;
    local_config.refine_global_poses = false;
    local_config.refine_local_fields = true;
    out.model = refine_coupled_deformations(residual_frames, all, reference, local_config);
    out.available = out.model.available;
    out.status = out.available ? "adaptive_native_residual_proposal" : "refused_adaptive_residual_model";
    return out;
}
} // namespace panorama
