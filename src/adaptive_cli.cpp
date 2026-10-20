#include "adaptive_cli.hpp"
#include "alignment_cli.hpp"
#include "panorama/codecs.hpp"
#include "panorama/match_visualization.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>
namespace panorama {
namespace {
void finish(std::ofstream &s) {
    s.flush();
    if (!s)
        throw std::runtime_error("Cannot write adaptive alignment evidence");
}
void number(std::ostream &s, double v) {
    if (std::isfinite(v))
        s << v;
    else
        s << "null";
}
void reasons(std::ostream &s, std::span<const std::string_view> v) {
    s << '[';
    for (std::size_t i = 0; i < v.size(); ++i)
        s << (i ? "," : "") << '"' << v[i] << '"';
    s << ']';
}
RgbImage anchor_view(const RgbImage &input, const OrientedFeatures &f, std::span<const AnchorQuality> quality) {
    if (!quality.empty() && quality.size() != f.groups.size())
        throw std::invalid_argument("Anchor visualization quality count differs");
    auto out = input;
    for (std::size_t i = 0; i < f.groups.size(); ++i) {
        const auto &p = f.groups[i];
        std::array<std::uint8_t, 3> colour{140, 145, 155};
        if (!quality.empty() && (quality[i].measured || quality[i].clipped_fraction >= .5)) {
            const double t = quality[i].sampling_priority;
            colour = {static_cast<std::uint8_t>(240 - 205 * t), static_cast<std::uint8_t>(60 + 170 * t), 70};
        }
        const auto x = std::llround(p.x), y = std::llround(p.y);
        for (int d = -2; d <= 2; ++d)
            for (const auto [xx, yy] : {std::pair{x + d, y}, std::pair{x, y + d}})
                if (xx >= 0 && yy >= 0 && xx < static_cast<long long>(out.width) &&
                    yy < static_cast<long long>(out.height))
                    for (std::size_t k = 0; k < 3; ++k)
                        out.pixels[3 * (std::size_t(yy) * out.width + std::size_t(xx)) + k] = colour[k];
    }
    return out;
}
void anchors(const std::filesystem::path &root, const RgbImage &image, const OrientedFeatures &features,
             std::span<const AnchorQuality> quality, std::string_view name) {
    std::ofstream csv(root / (std::string(name) + "-anchors.csv"));
    csv << std::setprecision(17)
        << "group,x,y,scale,measured,sampling_priority,structure,noise_sigma,clipped_fraction,response\n";
    for (std::size_t i = 0; i < features.groups.size(); ++i) {
        const auto &p = features.groups[i];
        csv << i << ',' << p.x << ',' << p.y << ',' << p.scale << ',';
        if (quality.empty())
            csv << "0,-1,-1,-1,-1,-1\n";
        else {
            const auto &q = quality[i];
            csv << q.measured << ',' << q.sampling_priority << ',' << q.structure << ',' << q.noise_sigma << ','
                << q.clipped_fraction << ',' << q.response << '\n';
        }
    }
    finish(csv);
    write_rgb_png(root / (std::string(name) + "-anchors.png"), anchor_view(image, features, quality));
}
} // namespace
void write_adaptive_alignment(const std::filesystem::path &root, const RgbImage &a, const RgbImage &b,
                              const AdaptivePairAlignment &r, const AdaptiveAlignmentConfig &c) {
    if (r.attempts.empty() || r.attempts.size() > 3 || r.selected_attempt >= r.attempts.size())
        throw std::invalid_argument("Invalid adaptive evidence result");
    std::filesystem::create_directories(root);
    std::ofstream table(root / "attempts.csv");
    table << std::setprecision(17)
          << "attempt,strategy,selected,geometry_accepted,decision,common_inliers,common_ratio,hull_left,hull_right,"
             "p95_error,common_local_conflicts,patches,patch_median,patch_p95,feature_limit,minimum_stddev\n";
    for (std::size_t i = 0; i < r.attempts.size(); ++i) {
        const auto &attempt = r.attempts[i];
        const auto dir = root / ("attempt-" + std::to_string(i));
        write_alignment(dir, a, b, attempt.alignment, attempt.config);
        anchors(dir, a, attempt.alignment.left, attempt.alignment.left_anchor_quality, "source");
        anchors(dir, b, attempt.alignment.right, attempt.alignment.right_anchor_quality, "target");
        table << i << ',' << attempt.strategy << ',' << (i == r.selected_attempt) << ',' << attempt.alignment.accepted
              << ',' << attempt.decision << ',' << attempt.audit.inliers << ',' << attempt.audit.inlier_ratio << ','
              << attempt.audit.hull_left << ',' << attempt.audit.hull_right << ',' << attempt.audit.p95_error << ','
              << attempt.audit.conflict_centres.size() << ',' << attempt.patches.measured << ','
              << attempt.patches.median_error << ',' << attempt.patches.p95_error << ','
              << attempt.config.features.maximum_detections << ',' << attempt.config.features.minimum_stddev << '\n';
        std::ofstream sampling(dir / "sampling.csv");
        sampling << std::setprecision(17)
                 << "stage,match,left_group,right_group,ax,ay,bx,by,distance,sampling_priority,model_error,inlier\n";
        std::ofstream stops(dir / "sampler-stages.csv");
        stops << "stage,mode,iterations,uniform_trials,ranked_trials,largest_ranked_pool,uniform_stop_target,uniform_"
                 "stop_quota_met,secondary_iterations,first_minimum_consensus_iteration\n";
        for (std::size_t j = 0; j < attempt.alignment.stages.size(); ++j) {
            const auto &s = attempt.alignment.stages[j];
            const auto &g = s.geometry;
            stops << j << ',' << g.sampling_mode << ',' << g.iterations << ',' << g.uniform_trials << ','
                  << g.ranked_trials << ',' << g.largest_ranked_pool << ',';
            if (g.uniform_stop_target)
                stops << *g.uniform_stop_target;
            else
                stops << -1;
            stops << ',' << g.uniform_stop_quota_met << ',' << g.secondary_iterations << ',';
            if (g.first_minimum_consensus_iteration)
                stops << *g.first_minimum_consensus_iteration;
            else
                stops << -1;
            stops << '\n';
            for (std::size_t k = 0; k < s.matches.size(); ++k) {
                const auto &m = s.matches[k];
                sampling << j << ',' << k << ',' << m.left_group << ',' << m.right_group << ',' << m.points.left.x
                         << ',' << m.points.left.y << ',' << m.points.right.x << ',' << m.points.right.y << ','
                         << m.distance << ',' << m.sampling_priority << ',' << g.errors.at(k) << ','
                         << unsigned(g.inliers.at(k)) << '\n';
            }
        }
        finish(sampling);
        finish(stops);
    }
    finish(table);
    std::ofstream audit(root / "common-audit.csv");
    audit << std::setprecision(17) << "claim,seen_attempts,ax,ay,bx,by";
    for (std::size_t i = 0; i < r.attempts.size(); ++i)
        audit << ",error_" << i;
    audit << '\n';
    std::vector<CorrespondenceLine> lines;
    for (std::size_t i = 0; i < r.audit_points.size(); ++i) {
        const auto &p = r.audit_points[i];
        audit << i << ',' << unsigned(p.seen_attempts) << ',' << p.points.left.x << ',' << p.points.left.y << ','
              << p.points.right.x << ',' << p.points.right.y;
        for (const auto &attempt : r.attempts)
            audit << ',' << attempt.audit.errors.at(i);
        audit << '\n';
        const auto error = r.attempts[r.selected_attempt].audit.errors.at(i);
        const auto assessment =
            !std::isfinite(error)
                ? LineAssessment::Unknown
                : (error <= c.base.geometry.inlier_threshold
                       ? LineAssessment::Consistent
                       : (error <= 2 * c.base.geometry.inlier_threshold ? LineAssessment::Borderline
                                                                        : LineAssessment::Inconsistent));
        lines.push_back({std::size_t(std::llround(p.points.left.x)), std::size_t(std::llround(p.points.left.y)),
                         std::size_t(std::llround(p.points.right.x)), std::size_t(std::llround(p.points.right.y)),
                         assessment});
    }
    finish(audit);
    write_rgb_png(root / "audit-lines.png", correspondence_image(a, b, lines));
    std::ofstream validation(root / "fixed-patches.csv");
    validation << std::setprecision(17) << "location,reverse,x,y";
    for (std::size_t i = 0; i < r.attempts.size(); ++i)
        validation << ",error_" << i;
    validation << '\n';
    for (std::size_t i = 0; i < r.validation_locations.size(); ++i) {
        const auto &p = r.validation_locations[i];
        validation << i << ',' << p.reverse << ',' << p.centre.x << ',' << p.centre.y;
        for (const auto &attempt : r.attempts)
            validation << ',' << attempt.patches.errors.at(i);
        validation << '\n';
    }
    finish(validation);
    std::ofstream json(root / "metrics.json");
    json << std::setprecision(17)
         << "{\"implementation\":\"own C++ quality-ranked mixed RANSAC and bounded alignment controller\",\"accepted\":"
         << (r.accepted ? "true" : "false") << ",\"status\":\"" << r.status << "\",\"stop_reason\":\"" << r.stop_reason
         << "\",\"selected_attempt\":" << r.selected_attempt << ",\"attempt_count\":" << r.attempts.size()
         << ",\"maximum_attempts\":" << c.maximum_attempts << ",\"model_samples\":" << r.total_model_samples
         << ",\"worst_case_model_samples\":" << r.worst_case_model_samples
         << ",\"common_claims\":" << r.audit_points.size()
         << ",\"fixed_patch_locations\":" << r.validation_locations.size()
         << ",\"prior_is_probability\":false,\"reference_geometry_used\":false,\"training_run\":false,\"rejection_"
            "reasons\":";
    reasons(json, r.rejection_reasons);
    json << ",\"warnings\":";
    reasons(json, r.warnings);
    json << ",\"geometric_gates\":{\"inlier_threshold\":" << c.base.geometry.inlier_threshold
         << ",\"minimum_inliers\":" << c.base.geometry.minimum_inliers
         << ",\"minimum_ratio\":" << c.base.geometry.minimum_inlier_ratio
         << ",\"minimum_hull\":" << c.base.geometry.minimum_hull_fraction
         << ",\"maximum_support_drift\":" << c.base.geometry.maximum_support_drift
         << ",\"maximum_corner_drift\":" << c.base.maximum_corner_drift
         << ",\"maximum_iterations\":" << c.base.geometry.maximum_iterations
         << ",\"maximum_guided_rounds\":" << c.base.maximum_guided_rounds
         << ",\"stability_trials\":" << c.base.geometry.stability_trials
         << ",\"check_competing_models\":" << (c.base.geometry.check_competing_models ? "true" : "false")
         << ",\"competing_inlier_fraction\":" << c.base.geometry.competing_inlier_fraction
         << ",\"stop_parameter\":" << c.base.geometry.confidence << ",\"seed\":\"" << c.base.geometry.seed
         << "\"},\"anchor_quality\":{\"radius\":" << c.anchor_quality.radius
         << ",\"noise_block\":" << c.anchor_quality.noise_block
         << ",\"smoothing_sigma\":" << c.anchor_quality.smoothing_sigma
         << ",\"minimum_structure\":" << c.anchor_quality.minimum_structure
         << "},\"validation\":{\"columns\":" << c.validation_columns << ",\"rows\":" << c.validation_rows
         << ",\"patch_radius\":" << c.base.guided.patch_radius << ",\"minimum_stddev\":" << c.base.guided.minimum_stddev
         << ",\"pre_sigma\":1},\"sampler\":{\"method\":\"prefix_mixture_not_original_PROSAC\",\"uniform_share\":0.5,"
            "\"prefix_start\":16,\"prefix_doubling_period\":32,"
            "\"separate_uniform_rng\":true,\"unweighted_model_score\":true,\"ranked_seed\":\""
         << (c.base.geometry.seed ^ 0x7175616c69747931ULL)
         << "\"},\"policy\":{\"audit_merge_tolerance_px\":1e-9,\"incompatible_model_drift_px\":4,\"competing_audit_"
            "count_fraction\":0.85,\"minimum_fixed_patch_validation\":8,\"compare_to_first_supported\":true},"
            "\"attempts\":[";
    for (std::size_t i = 0; i < r.attempts.size(); ++i) {
        const auto &t = r.attempts[i];
        json << (i ? "," : "") << "{\"strategy\":\"" << t.strategy << "\",\"decision\":\"" << t.decision
             << "\",\"geometry_accepted\":" << (t.alignment.accepted ? "true" : "false")
             << ",\"common_inliers\":" << t.audit.inliers
             << ",\"common_local_conflicts\":" << t.audit.conflict_centres.size()
             << ",\"patches\":" << t.patches.measured << ",\"patch_median\":";
        number(json, t.patches.median_error);
        json << ",\"feature_limit\":" << t.config.features.maximum_detections
             << ",\"minimum_stddev\":" << t.config.features.minimum_stddev
             << ",\"guided_minimum_stddev\":" << t.config.guided.minimum_stddev << ",\"scales\":[";
        for (std::size_t k = 0; k < t.config.features.scales.size(); ++k)
            json << (k ? "," : "") << t.config.features.scales[k];
        json << "]}";
    }
    json << "],\"notes\":\"All profile claims share an unweighted audit. Only exact coordinate duplicates are merged; "
            "alternative claims remain and are not independent observations. Guided matches do not enlarge this audit. "
            "Green audit lines show model residual, not ground truth. Priors affect proposals only. Fixed patches use "
            "the same image grid and contrast floor for every attempt. A stop parameter is not a calibrated "
            "correctness probability.\"}\n";
    finish(json);
}
} // namespace panorama
