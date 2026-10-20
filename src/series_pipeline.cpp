#include "panorama/series_pipeline.hpp"
#include "panorama/detail/series_gauge.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace panorama {
namespace {
void notify(const SeriesPipelineCallback &callback, std::string_view phase, std::size_t completed, std::size_t total,
            std::string_view strategy, std::string_view status, std::size_t a = 0, std::size_t b = 0) {
    if (callback)
        callback({phase, strategy, status, completed, total, a, b});
}
bool guarded(const SeriesUpdateGuard &r) {
    return r.safe_update && r.material_gain && r.adoptable_update && r.rejection_reasons.empty() &&
           std::none_of(r.edges.begin(), r.edges.end(), [](const auto &e) { return !e.rejection_reasons.empty(); });
}
} // namespace
namespace detail {
std::vector<SeriesPlanarGauge> finite_series_planar_gauges(std::span<const SeriesFrame> frames,
                                                           std::span<const Homography> poses) {
    if (frames.size() < 2 || frames.size() > 15 || poses.size() != frames.size())
        throw std::invalid_argument("Invalid planar reference dimensions");
    for (const auto &f : frames)
        if (!f.width || !f.height || f.width > 8000000 / f.height)
            throw std::invalid_argument("Invalid planar reference frame extent");
    std::vector<SeriesPlanarGauge> out;
    for (std::size_t reference = 0; reference < frames.size(); ++reference) {
        const auto inverse = invert_homography(poses[reference]);
        if (!inverse)
            continue;
        SeriesPlanarGauge candidate;
        candidate.reference = reference;
        bool valid = true;
        double minx = 1e30, miny = 1e30, maxx = -1e30, maxy = -1e30;
        for (std::size_t i = 0; i < frames.size() && valid; ++i) {
            const auto h = multiply_homographies(*inverse, poses[i]);
            if (!h || !invert_homography(*h)) {
                valid = false;
                break;
            }
            candidate.poses.push_back(i == reference ? identity_homography : *h);
            double sign = 0;
            for (const auto p : {Point2d{0, 0}, Point2d{double(frames[i].width - 1), 0},
                                 Point2d{double(frames[i].width - 1), double(frames[i].height - 1)},
                                 Point2d{0, double(frames[i].height - 1)}}) {
                const auto q = project(*h, p);
                const auto denominator = (*h)[6] * p.x + (*h)[7] * p.y + (*h)[8];
                if (!q || (sign && sign * denominator <= 0) || std::abs(q->x) > 200000 || std::abs(q->y) > 200000) {
                    valid = false;
                    break;
                }
                sign = denominator;
                minx = std::min(minx, q->x);
                maxx = std::max(maxx, q->x);
                miny = std::min(miny, q->y);
                maxy = std::max(maxy, q->y);
            }
        }
        if (valid) {
            candidate.normalized_footprint_area =
                (maxx - minx + 1) * (maxy - miny + 1) / (double(frames[reference].width) * frames[reference].height);
            if (std::isfinite(candidate.normalized_footprint_area))
                out.push_back(std::move(candidate));
        }
    }
    return out;
}
} // namespace detail
void validate_series_pipeline_config(const SeriesPipelineConfig &c) {
    validate_adaptive_alignment_config(c.pairs);
    validate_series_graph_config(c.graph);
    validate_series_update_config(c.update);
    if (c.maximum_refinement_attempts > 3 || c.grid_rounds < 1 || c.grid_rounds > 3 ||
        c.graph.inlier_threshold != c.pairs.base.geometry.inlier_threshold ||
        c.update.inlier_threshold != c.graph.inlier_threshold ||
        c.graph.minimum_support < c.pairs.base.geometry.minimum_inliers ||
        c.update.minimum_support < c.graph.minimum_support ||
        c.update.minimum_hull_fraction < std::max(.01, c.pairs.base.geometry.minimum_hull_fraction) ||
        c.update.maximum_model_drift > c.graph.maximum_cycle_drift ||
        c.update.maximum_model_drift > c.pairs.base.geometry.maximum_support_drift ||
        (c.enable_experimental_direct && c.pairs.base.guided.minimum_stddev < 1e-6))
        throw std::invalid_argument("Series pipeline budget or geometry-gate mismatch");
}
bool may_adopt_series_update(const SeriesUpdateGuard &origin, const SeriesUpdateGuard &current) {
    return guarded(origin) && guarded(current);
}
SeriesPipelineResult refine_series_alignment(std::span<const RgbImage> images, SeriesAlignment alignment,
                                             const SeriesPipelineConfig &c, const SeriesPipelineCallback &progress) {
    validate_series_pipeline_config(c);
    const auto n = images.size();
    if (n < 5 || n > 15 || alignment.frames.size() != n || alignment.edges.size() != n * (n - 1) / 2 ||
        alignment.pairs.size() != alignment.edges.size())
        throw std::invalid_argument("Series refinement requires a complete 5..15-frame in-memory alignment");
    std::size_t total = 0, common_claims = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const auto area = checked_area(images[i].width, images[i].height);
        if (area > 8000000 || images[i].pixels.size() != 3 * area || total + area > 32000000 ||
            alignment.frames[i].width != images[i].width || alignment.frames[i].height != images[i].height)
            throw std::invalid_argument("Series alignment does not match RGB dimensions/budget");
        total += area;
    }
    SeriesPipelineResult out;
    out.initial = std::move(alignment);
    auto &graph = out.initial.graph;
    out.warnings = graph.warnings;
    out.warnings.push_back("final_series_reliability_and_composition_not_assessed");
    if (graph.hypotheses.size() && graph.selected_hypothesis < graph.hypotheses.size())
        out.origin_poses = out.diagnostic_poses = graph.hypotheses[graph.selected_hypothesis].to_reference;
    if (!graph.accepted) {
        out.status = "rejected_initial_graph";
        out.rejection_reasons = graph.rejection_reasons;
        return out;
    }
    if (graph.reference >= n || graph.selected_hypothesis >= graph.hypotheses.size() || out.origin_poses.size() != n ||
        graph.eligible_edges.size() != out.initial.edges.size() ||
        graph.hypotheses[graph.selected_hypothesis].edge_audits.size() != out.initial.edges.size())
        throw std::invalid_argument("Malformed accepted series graph");
    const auto &baseline = graph.hypotheses[graph.selected_hypothesis];
    for (std::size_t i = 0; i < out.initial.edges.size(); ++i) {
        common_claims += out.initial.edges[i].claims.size();
        out.protected_edges.push_back(baseline.edge_audits[i].compatible ? 1 : 0);
    }
    if (common_claims > 100000) {
        out.status = "rejected_common_audit_budget";
        out.rejection_reasons = {"common_audit_work_budget_exceeded"};
        return out;
    }
    const auto check_at = [&](std::span<const Homography> before, std::span<const Homography> after,
                              std::size_t reference) {
        return guard_series_update(images, out.initial.edges, graph.eligible_edges, out.protected_edges, before, after,
                                   reference, c.update, c.pairs.base, c.pairs.validation_columns,
                                   c.pairs.validation_rows);
    };
    const auto check = [&](std::span<const Homography> before, std::span<const Homography> after) {
        return check_at(before, after, graph.reference);
    };
    out.baseline_guard = check(out.origin_poses, out.origin_poses);
    const bool footprint_only =
        !out.baseline_guard.rejection_reasons.empty() &&
        std::all_of(out.baseline_guard.rejection_reasons.begin(), out.baseline_guard.rejection_reasons.end(),
                    [](auto r) { return r == "invalid_baseline_footprint" || r == "invalid_proposal_footprint"; });
    if (!out.baseline_guard.safe_update && footprint_only) {
        auto candidates = detail::finite_series_planar_gauges(out.initial.frames, out.origin_poses);
        if (!candidates.empty()) {
            const auto best = std::min_element(candidates.begin(), candidates.end(), [](const auto &a, const auto &b) {
                                  return a.normalized_footprint_area < b.normalized_footprint_area;
                              })->normalized_footprint_area;
            const auto tolerance = 1e-10 * std::max(1., best);
            std::erase_if(candidates, [&](const auto &candidate) {
                return candidate.normalized_footprint_area > best + tolerance;
            });
        }
        std::sort(candidates.begin(), candidates.end(), [&](const auto &a, const auto &b) {
            const auto &left = images[a.reference];
            const auto &right = images[b.reference];
            if (left.width != right.width)
                return left.width < right.width;
            if (left.height != right.height)
                return left.height < right.height;
            if (left.pixels != right.pixels)
                return left.pixels < right.pixels;
            return out.origin_poses[a.reference] < out.origin_poses[b.reference];
        });
        // Select by geometry alone, then run the SAME complete native guard
        // once. Do not search reference frames to optimize validation scores.
        if (!candidates.empty()) {
            const auto reference = candidates.front().reference;
            std::vector<std::vector<Homography>> rebased;
            bool valid = true;
            for (const auto &hypothesis : graph.hypotheses) {
                if (hypothesis.to_reference.size() != n) {
                    valid = false;
                    break;
                }
                const auto inverse = invert_homography(hypothesis.to_reference[reference]);
                if (!inverse) {
                    valid = false;
                    break;
                }
                std::vector<Homography> poses;
                for (std::size_t f = 0; f < n; ++f) {
                    const auto h = multiply_homographies(*inverse, hypothesis.to_reference[f]);
                    if (!h) {
                        valid = false;
                        break;
                    }
                    poses.push_back(f == reference ? identity_homography : *h);
                }
                if (!valid)
                    break;
                rebased.push_back(std::move(poses));
            }
            if (valid) {
                graph.reference = reference;
                for (std::size_t i = 0; i < rebased.size(); ++i)
                    graph.hypotheses[i].to_reference = std::move(rebased[i]);
                out.origin_poses = out.diagnostic_poses = graph.hypotheses[graph.selected_hypothesis].to_reference;
                out.baseline_guard = check_at(out.origin_poses, out.origin_poses, reference);
                out.warnings.push_back("planar_reference_rebased_without_changing_native_pair_geometry");
            }
        }
    }
    if (!out.baseline_guard.safe_update) {
        out.status = "rejected_baseline_validation";
        out.rejection_reasons = out.baseline_guard.rejection_reasons;
        return out;
    }
    out.geometry_supported = true;
    const std::size_t available = c.enable_experimental_direct ? 3 : 2,
                      attempts = std::min(c.maximum_refinement_attempts, available);
    for (std::size_t i = 0; i < attempts; ++i) {
        SeriesPipelineAttempt attempt;
        attempt.starting_revision = out.selected_attempt ? *out.selected_attempt + 1 : 0;
        attempt.strategy = i == 0 ? "joint_points" : i == 1 ? "image_grid" : "direct_pixels_experimental";
        notify(progress, "refinement", i, attempts, attempt.strategy, "started");
        if (i == 0) {
            const auto matches = collect_series_fit_matches(out.initial);
            attempt.fits.push_back(
                refine_series_projective(out.initial.frames, matches, out.diagnostic_poses, graph.reference));
            attempt.proposed = attempt.fits.back().proposed;
        } else if (i == 1) {
            auto poses = out.diagnostic_poses;
            SeriesGridConfig grid;
            grid.check_pair_geometry = true;
            grid.geometry = c.pairs.base.geometry;
            grid.patches = c.pairs.base.guided;
            for (std::size_t round = 0; round < c.grid_rounds; ++round) {
                attempt.grids.push_back(
                    match_series_grid(images, poses, out.initial.edges, graph.eligible_edges, grid));
                attempt.fits.push_back(
                    refine_series_projective(out.initial.frames, attempt.grids.back().matches, poses, graph.reference));
                notify(progress, "grid_round", round + 1, c.grid_rounds, attempt.strategy, attempt.fits.back().status);
                if (attempt.fits.back().status.starts_with("rejected"))
                    break;
                poses = attempt.fits.back().proposed;
            }
            attempt.proposed = attempt.fits.back().proposed;
        } else {
            SeriesDirectConfig direct;
            direct.patches = c.pairs.base.guided;
            attempt.direct = refine_series_direct(images, out.initial.edges, graph.eligible_edges, out.diagnostic_poses,
                                                  graph.reference, direct);
            attempt.proposed = attempt.direct.fit.proposed;
        }
        const auto status = i == 2 ? attempt.direct.fit.status : attempt.fits.back().status;
        attempt.fitting_gain = i == 2 ? attempt.direct.fit.improved_fit
                                      : std::any_of(attempt.fits.begin(), attempt.fits.end(),
                                                    [](const auto &f) { return f.improved_fit; });
        if (attempt.proposed.size() != n || status.starts_with("rejected"))
            attempt.decision = "proposal_generation_rejected";
        else {
            attempt.against_origin = check(out.origin_poses, attempt.proposed);
            attempt.against_selected =
                out.selected_attempt ? check(out.diagnostic_poses, attempt.proposed) : attempt.against_origin;
            attempt.adopted =
                attempt.fitting_gain && may_adopt_series_update(attempt.against_origin, attempt.against_selected);
            attempt.decision = attempt.adopted ? "adopted_guarded_geometry_update"
                                               : (!attempt.against_origin.safe_update     ? "rejected_against_origin"
                                                  : !attempt.against_selected.safe_update ? "rejected_against_selected"
                                                                                          : "no_material_gain");
        }
        if (attempt.adopted) {
            out.diagnostic_poses = attempt.proposed;
            out.selected_attempt = i;
        }
        notify(progress, "refinement", i + 1, attempts, attempt.strategy, attempt.decision);
        out.attempts.push_back(std::move(attempt));
    }
    out.status =
        out.selected_attempt ? "geometry_supported_with_guarded_refinement" : "geometry_supported_without_refinement";
    if (std::any_of(out.attempts.begin(), out.attempts.end(),
                    [](const auto &a) { return a.decision.starts_with("rejected"); }))
        out.warnings.push_back("refinement_candidates_rejected_and_retained_for_diagnostics");
    notify(progress, "geometry", 1, 1, "complete", out.status);
    return out;
}
SeriesPipelineResult align_series(std::span<const RgbImage> images, const SeriesPipelineConfig &config,
                                  const SeriesPipelineCallback &progress) {
    validate_series_pipeline_config(config);
    auto initial =
        align_series_geometry(images, config.graph, config.pairs, [&](auto done, auto total, const SeriesEdge &e) {
            notify(progress, "pairs", done, total, "adaptive_pair",
                   e.mandatory_pair_gates_passed ? "supported" : "rejected", e.source, e.target);
        });
    return refine_series_alignment(images, std::move(initial), config, progress);
}
} // namespace panorama
