#include "alignment_cli.hpp"
#include "adaptive_cli.hpp"
#include "panorama/codecs.hpp"
#include "panorama/match_visualization.hpp"
#include "panorama/registration.hpp"
#include "panorama/reliability_visualization.hpp"
#include "regional_cli.hpp"
#include "step04_oriented_cli.hpp"
#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <ostream>
#include <stdexcept>

namespace panorama {
namespace {
void finish(std::ofstream &out) {
    out.flush();
    if (!out)
        throw std::runtime_error("Cannot write alignment output");
}
void number(std::ostream &out, double value) {
    if (std::isfinite(value))
        out << value;
    else
        out << "null";
}
void reasons(std::ostream &out, std::span<const std::string_view> values) {
    out << '[';
    for (std::size_t i = 0; i < values.size(); ++i)
        out << (i ? "," : "") << '"' << values[i] << '"';
    out << ']';
}
void matrix(std::ostream &out, const std::optional<Homography> &h) {
    if (!h) {
        out << "null";
        return;
    }
    out << '[';
    for (std::size_t i = 0; i < 9; ++i)
        out << (i ? "," : "") << (*h)[i];
    out << ']';
}
void export_matrix(const std::filesystem::path &path, const std::optional<Homography> &h) {
    std::ofstream out(path);
    out << "h00,h01,h02,h10,h11,h12,h20,h21,h22\n" << std::setprecision(17);
    if (h) {
        for (std::size_t i = 0; i < 9; ++i)
            out << (i ? "," : "") << (*h)[i];
        out << '\n';
    }
    finish(out);
}
constexpr std::string_view match_header =
    "stage_match,left_group,right_group,ax,ay,bx,by,distance,model_error,inlier,used_final\n";
void row(std::ostream &out, std::size_t id, const AlignmentMatch &m, double error, bool inlier, bool final) {
    out << id << ',' << m.left_group << ',' << m.right_group << ',' << m.points.left.x << ','
        << m.points.left.y << ',' << m.points.right.x << ',' << m.points.right.y << ',' << m.distance << ',';
    if (std::isfinite(error))
        out << error;
    else
        out << "inf";
    out << ',' << inlier << ',' << final << '\n';
}
void geometry_json(std::ostream &out, const GeometryResult &g) {
    out << "{\"accepted\":" << (g.accepted ? "true" : "false") << ",\"candidate\":";
    matrix(out, g.candidate);
    out << ",\"inliers\":" << g.inlier_count << ",\"secondary_inliers\":" << g.secondary_inliers
        << ",\"inlier_ratio\":" << g.inlier_ratio << ",\"hull_fraction_left\":" << g.hull_fraction_left
        << ",\"hull_fraction_right\":" << g.hull_fraction_right << ",\"median_error\":";
    number(out, g.median_error);
    out << ",\"p95_error\":";
    number(out, g.p95_error);
    out << ",\"support_drift_p95\":";
    number(out, g.support_drift_p95);
    out << ",\"corner_drift_p95\":";
    number(out, g.corner_drift_p95);
    out << ",\"iterations\":" << g.iterations << ",\"valid_hypotheses\":" << g.valid_hypotheses
        << ",\"valid_stability_trials\":" << g.valid_stability_trials << ",\"rejection_reasons\":";
    reasons(out, g.rejection_reasons);
    out << '}';
}
void usage(std::ostream &out) {
    out << "Usage: panorama_align_pair LEFT.png RIGHT.png OUTPUT_DIR [--seed INTEGER] [--no-guided] "
           "[--no-adaptive] "
           "[--regional]\n"
           "Own oriented patches, normalized DLT, deterministic RANSAC, projective guided patches, stability "
           "gates.\n"
           "A valid data refusal exits 0; global accepted=false or regional geometry_supported=false. No "
           "reference H "
           "input.\n";
    out << "--regional enables experimental typed two-motion registration, not a single-H panorama export.\n";
}
} // namespace
void write_alignment(const std::filesystem::path &root, const RgbImage &a, const RgbImage &b,
                     const PairAlignment &result, const AlignmentConfig &config) {
    if (result.stages.empty() || result.final_stage >= result.stages.size())
        throw std::invalid_argument("Invalid alignment result");
    std::filesystem::create_directories(root);
    std::ofstream decision(root / "decision.csv");
    decision << "accepted,selected_stage,stage_count,reasons\n"
             << result.accepted << ',' << result.final_stage << ',' << result.stages.size() << ',';
    if (result.rejection_reasons.empty())
        decision << "none";
    else
        for (std::size_t i = 0; i < result.rejection_reasons.size(); ++i)
            decision << (i ? "|" : "") << result.rejection_reasons[i];
    decision << '\n';
    finish(decision);
    std::ofstream history(root / "stages.csv");
    history << std::setprecision(17)
            << "stage,name,adopted,decision,accepted,inliers,inlier_ratio,hull_left,hull_right,median_error,"
               "p95_error,"
               "support_drift,corner_drift\n";
    for (std::size_t i = 0; i < result.stages.size(); ++i) {
        const auto &s = result.stages[i];
        const auto &g = s.geometry;
        history << i << ',' << s.name << ',' << s.adopted << ',' << s.decision << ',' << g.accepted << ','
                << g.inlier_count << ',' << g.inlier_ratio << ',' << g.hull_fraction_left << ','
                << g.hull_fraction_right << ',' << g.median_error << ',' << g.p95_error << ','
                << g.support_drift_p95 << ',' << g.corner_drift_p95 << '\n';
    }
    finish(history);
    // Full original features/proposals remain inspectable, including every rejected hypothesis.
    write_oriented_pair(root / "features", a, b, {result.left, result.right, result.descriptor_matches},
                        config.features, config.descriptors);
    std::ofstream final(root / "matches.csv");
    final << match_header << std::setprecision(17);
    std::vector<CorrespondenceLine> lines;
    for (std::size_t stage_id = 0; stage_id < result.stages.size(); ++stage_id) {
        const auto &stage = result.stages[stage_id];
        const auto stem = "stage-" + std::to_string(stage_id);
        std::ofstream out(root / (stem + ".csv"));
        out << match_header << std::setprecision(17);
        for (std::size_t i = 0; i < stage.matches.size(); ++i) {
            const auto &m = stage.matches[i];
            const bool inlier = stage.geometry.inliers.at(i) != 0;
            const bool used = result.accepted && stage_id == result.final_stage && inlier;
            row(out, i, m, stage.geometry.errors.at(i), inlier, used);
            if (used) {
                row(final, i, m, stage.geometry.errors[i], true, true);
                lines.push_back({static_cast<std::size_t>(std::lround(m.points.left.x)),
                                 static_cast<std::size_t>(std::lround(m.points.left.y)),
                                 static_cast<std::size_t>(std::lround(m.points.right.x)),
                                 static_cast<std::size_t>(std::lround(m.points.right.y)),
                                 LineAssessment::Unknown});
            }
        }
        finish(out);
        export_matrix(root / (stem + "-model.csv"), stage.geometry.candidate);
        if (stage.robust_fit) {
            const auto &fit = *stage.robust_fit;
            std::ofstream frozen(root / (stem + "-frozen-robust.csv"));
            frozen << std::setprecision(17) << "stage_match,before_error,after_error,positive_weight\n";
            for (std::size_t k = 0; k < stage.frozen_fitting_indices.size(); ++k)
                frozen << stage.frozen_fitting_indices[k] << ',' << fit.errors_before[k] << ','
                       << fit.errors_after[k] << ',' << fit.weights[k] << '\n';
            finish(frozen);
            if (!stage.parent_stage || *stage.parent_stage >= stage_id)
                throw std::logic_error("Robust stage lost its original correspondence provenance");
            std::ofstream parent(root / (stem + "-inherits.csv")), fit_values(root / (stem + "-fit.csv"));
            parent << "parent_stage\n" << *stage.parent_stage << '\n';
            fit_values << std::setprecision(17) << "noise_scale,cost_before,cost_after\n"
                       << fit.noise_scale << ',' << fit.cost_before << ',' << fit.cost_after << '\n';
            finish(parent);
            finish(fit_values);
        }
    }
    finish(final);
    export_matrix(root / "model.csv",
                  result.accepted ? result.stages[result.final_stage].geometry.candidate : std::nullopt);
    write_rgb_png(root / "matches-unverified.png", correspondence_image(a, b, lines));
    std::size_t overlap = 0;
    if (result.accepted) {
        const auto views = registration_views(a, b, accepted_alignment(result));
        overlap = views.overlap_pixels;
        write_rgb_png(root / "alignment-checkerboard.png", views.checkerboard);
        write_rgb_png(root / "alignment-overlay.png", views.overlay);
        write_rgb_png(root / "alignment-difference.png", views.difference);
        write_rgb_png(root / "alignment-coverage.png", views.coverage);
        write_pfm(root / "alignment-difference.pfm", views.linear_luminance_difference);
    }
    std::ofstream json(root / "metrics.json");
    json << std::setprecision(17)
         << "{\n\"implementation\":\"C++20\",\"accepted\":" << (result.accepted ? "true" : "false")
         << ",\"final_stage\":" << result.final_stage << ",\"rejection_reasons\":";
    reasons(json, result.rejection_reasons);
    json << ",\n\"reference_geometry_used\":false,\"confidence_is_probability\":false,\n"
         << "\"configuration\":{\"inlier_threshold_px\":" << config.geometry.inlier_threshold
         << ",\"minimum_inliers\":" << config.geometry.minimum_inliers
         << ",\"minimum_inlier_ratio\":" << config.geometry.minimum_inlier_ratio
         << ",\"minimum_hull_fraction\":" << config.geometry.minimum_hull_fraction
         << ",\"maximum_iterations\":" << config.geometry.maximum_iterations
         << ",\"confidence\":" << config.geometry.confidence << ",\"seed\":" << config.geometry.seed
         << ",\"stability_trials\":" << config.geometry.stability_trials
         << ",\"maximum_support_drift_px\":" << config.geometry.maximum_support_drift
         << ",\"check_competing_models\":" << (config.geometry.check_competing_models ? "true" : "false")
         << ",\"competing_inlier_fraction\":" << config.geometry.competing_inlier_fraction
         << ",\"maximum_corner_drift_px\":" << config.maximum_corner_drift
         << ",\"maximum_guided_rounds\":" << config.maximum_guided_rounds
         << ",\"robust_geometric_refinement\":" << (config.robust_geometric_refinement ? "true" : "false")
         << ",\"guided_search_radius_px\":" << config.guided.search_radius
         << ",\"guided_max_l2\":" << config.guided.maximum_distance
         << ",\"guided_singleton_max_l2\":" << config.guided.singleton_distance
         << ",\"guided_ratio\":" << config.guided.ratio
         << ",\"guided_max_refinement_px\":" << config.guided.maximum_refinement
         << ",\"guided_max_roundtrip_px\":" << config.guided.maximum_roundtrip
         << ",\"guided_continuous_refinement\":" << (config.guided.continuous_refinement ? "true" : "false")
         << ",\"guided_search\":\"bounded_coarse_to_fine_with_reverse_image_check\"},\n\"stages\":[";
    for (std::size_t i = 0; i < result.stages.size(); ++i) {
        const auto &s = result.stages[i];
        json << (i ? "," : "") << "{\"name\":\"" << s.name << "\",\"proposals\":" << s.matches.size()
             << ",\"adopted\":" << (s.adopted ? "true" : "false") << ",\"decision\":\"" << s.decision
             << "\",\"geometry\":";
        geometry_json(json, s.geometry);
        if (s.robust_fit)
            json << ",\"robust_fixed_fitting_points\":" << s.frozen_fitting_indices.size()
                 << ",\"robust_noise_scale\":" << s.robust_fit->noise_scale
                 << ",\"robust_cost_before\":" << s.robust_fit->cost_before
                 << ",\"robust_cost_after\":" << s.robust_fit->cost_after;
        json << '}';
    }
    json << "],\n\"registration_overlap_pixels\":" << overlap
         << ",\"diagnostic_notes\":\"Checkerboard/overlay use estimated geometry, linear RGB bilinear "
            "sampling, no "
            "seam or exposure correction. "
            "Difference is abs linear Rec709 luminance, PNG gain 4; PFM is meaningful only where coverage "
            "mask is "
            "white. "
            "Cyan lines are model-consistent, not independently proven ground truth.\"\n}\n";
    finish(json);
    write_pair_reliability(root / "reliability", a, b, result, config);
}
int run_align_pair(std::span<const std::string_view> args, std::ostream &out, std::ostream &err) {
    try {
        if (args.size() == 2 && args[1] == "--help") {
            usage(out);
            return 0;
        }
        if (args.size() < 4) {
            usage(out);
            return 2;
        }
        AlignmentConfig config;
        bool adaptive_enabled = true, regional_enabled = false;
        for (std::size_t i = 4; i < args.size(); ++i) {
            if (args[i] == "--regional") {
                regional_enabled = true;
                continue;
            }
            if (args[i] == "--no-adaptive") {
                adaptive_enabled = false;
                continue;
            }
            if (args[i] == "--no-guided") {
                config.maximum_guided_rounds = 0;
                continue;
            }
            if (args[i] != "--seed" || i + 1 >= args.size())
                throw std::invalid_argument("Unknown or missing alignment option");
            const auto text = args[++i];
            const auto [p, e] = std::from_chars(text.data(), text.data() + text.size(), config.geometry.seed);
            if (e != std::errc{} || p != text.data() + text.size())
                throw std::invalid_argument("Invalid RANSAC seed");
        }
        const std::filesystem::path left = args[1], right = args[2], root = args[3];
        const auto output = std::filesystem::weakly_canonical(root);
        if (output == std::filesystem::weakly_canonical(left).parent_path() ||
            output == std::filesystem::weakly_canonical(right).parent_path())
            throw std::invalid_argument("Alignment output must not be a source directory");
        // Do not reuse an evidence directory: a refusal must never leave stale successful warps.
        if (std::filesystem::exists(root) && !std::filesystem::is_empty(root))
            throw std::invalid_argument("Alignment output directory must be new or empty");
        const auto a = read_rgb8(left, 8'000'000), b = read_rgb8(right, 8'000'000);
        PairAlignment result;
        std::optional<AdaptivePairAlignment> adaptive;
        AdaptiveAlignmentConfig ac;
        ac.base = config;
        if (adaptive_enabled) {
            adaptive = align_pair_adaptive(a, b, ac);
            result = selected_alignment_view(*adaptive);
            config = adaptive->attempts[adaptive->selected_attempt].config;
        } else
            result = align_pair(a, b, config);
        if (std::filesystem::exists(root) && !std::filesystem::is_empty(root))
            throw std::invalid_argument("Alignment output became nonempty during processing");
        if (regional_enabled) {
            RegionalPairConfig rc;
            rc.comparison.point_policy = RegionalPointPolicy::geometry_and_spatial;
            const auto local =
                refine_pair_regional(a, b, std::move(result), config, rc,
                                     adaptive ? std::span<const AlignmentAuditPoint>(adaptive->audit_points)
                                              : std::span<const AlignmentAuditPoint>{});
            if (std::filesystem::exists(root) && !std::filesystem::is_empty(root))
                throw std::invalid_argument("Regional output became nonempty during processing");
            write_regional_alignment(root, a, b, local, rc);
            if (adaptive)
                write_adaptive_alignment(root / "global-adaptive", a, b, *adaptive, ac);
            out << "Regional alignment: " << local.status << ", common claims " << local.common.size()
                << ", tested candidates " << local.candidates.size() << ", multiple motions "
                << bool(local.selected_candidate) << "; final panorama not produced\n";
            return 0;
        }
        write_alignment(root, a, b, result, config);
        if (adaptive)
            write_adaptive_alignment(root / "adaptive", a, b, *adaptive, ac);
        if (adaptive) {
            out << "Adaptive alignment: " << adaptive->status << ", attempt " << adaptive->selected_attempt
                << "/" << adaptive->attempts.size() << '\n';
            for (const auto reason : adaptive->warnings)
                out << "  warning: " << reason << '\n';
        }
        out << "Alignment " << (result.accepted ? "accepted" : "refused") << ": "
            << result.stages[0].matches.size() << " initial -> "
            << (result.accepted ? result.stages[result.final_stage].geometry.inlier_count : 0)
            << " verified model inliers\n";
        return 0;
    } catch (const std::exception &e) {
        err << "panorama_align_pair: " << e.what() << '\n';
        return 2;
    }
}
} // namespace panorama
