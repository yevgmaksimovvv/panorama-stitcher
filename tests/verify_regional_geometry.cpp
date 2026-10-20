#include "pair_fixtures.hpp"
#include "pair_support.hpp"
#include "panorama/adaptive_alignment.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/regional_geometry.hpp"
#include "panorama/regional_validation.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
namespace {
using namespace panorama;
namespace fs = std::filesystem;
void require(bool ok, const char *text) {
    if (!ok)
        throw std::runtime_error(text);
}
std::string kind(SpatialOmission k) {
    return k == SpatialOmission::row ? "row" : k == SpatialOmission::column ? "column" : "cell";
}
std::string number(double value) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(4) << value;
    return out.str();
}
void cross(RgbImage &image, Point2d p, detail::raster::Colour colour) {
    const int x = std::lround(p.x), y = std::lround(p.y);
    for (int yy = std::max(0, y - 5); yy <= std::min(int(image.height) - 1, y + 5); ++yy)
        for (int xx = std::max(0, x - 5); xx <= std::min(int(image.width) - 1, x + 5); ++xx)
            if (xx == x || yy == y)
                std::copy(colour.begin(), colour.end(),
                          image.pixels.begin() + 3 * (std::size_t(yy) * image.width + std::size_t(xx)));
}
void ring(RgbImage &image, Point2d p) {
    for (int yy = std::max(0, int(p.y) - 10); yy <= std::min(int(image.height) - 1, int(p.y) + 10); ++yy)
        for (int xx = std::max(0, int(p.x) - 10); xx <= std::min(int(image.width) - 1, int(p.x) + 10); ++xx) {
            const double distance = std::hypot(xx - p.x, yy - p.y);
            if (distance >= 7 && distance <= 9) {
                const auto k = 3 * (std::size_t(yy) * image.width + std::size_t(xx));
                image.pixels[k] = 185;
                image.pixels[k + 1] = 45;
                image.pixels[k + 2] = 230;
            }
        }
}
void model(std::ostream &out, int split, int round, int region, const std::optional<Homography> &h) {
    out << split << ',' << round << ',' << region << ',' << bool(h);
    for (std::size_t k = 0; k < 9; ++k)
        out << ',' << (h ? (*h)[k] : 0);
    out << '\n';
}
struct Case {
    verification::PairFixture fixture;
    fs::path output;
    RgbImage source, target;
    std::vector<PointPair> points;
    std::vector<std::uint8_t> input_support, proposal_support;
    std::size_t stage_points = 0;
    RegionalGeometryAudit audit, strict_audit;
    std::optional<std::size_t> diagnostic_split;
    std::optional<Homography> diagnostic_pose;
    std::string frozen_hash;
    std::vector<std::pair<std::string, std::string>> frozen_files;
    std::vector<std::size_t> spatial_triggers;
    std::vector<std::pair<std::size_t, GeometryResult>> geometry_checks;
    std::optional<GeometryResult> diagnostic_geometry;
    std::vector<AlignmentAuditPoint> common;
    std::optional<Homography> baseline;
    std::optional<RegionalUpdateAudit> image_guard;
};
void same_measurements(const RegionalGeometryAudit &a, const RegionalGeometryAudit &b) {
    require(a.full_model == b.full_model && a.global_cv_models == b.global_cv_models &&
                a.global_training == b.global_training && a.global_validation == b.global_validation &&
                a.splits.size() == b.splits.size(),
            "Point policy changed model fitting or samples");
    for (std::size_t k = 0; k < a.splits.size(); ++k) {
        const auto &x = a.splits[k], &y = b.splits[k];
        require(x.members == y.members && x.full_models == y.full_models, "Policy ablation changed regional models");
        for (std::size_t r = 0; r < 4; ++r)
            require(x.crossfit[r].training == y.crossfit[r].training &&
                        x.crossfit[r].validation == y.crossfit[r].validation &&
                        x.crossfit[r].models == y.crossfit[r].models &&
                        x.crossfit[r].global_errors == y.crossfit[r].global_errors &&
                        x.crossfit[r].regional_errors == y.crossfit[r].regional_errors,
                    "Policy ablation changed measured validation errors");
    }
}
// This policy is fixed before opening ANY reference homography. It creates a
// shadow diagnostic only. Native geometric gates and a separate relative
// common-pool/fixed-image guard are recorded; no normal pose is replaced.
void choose_diagnostic(Case &c) {
    if (c.spatial_triggers.empty()) {
        c.proposal_support.assign(c.points.size(), 0);
        return;
    }
    std::vector<AlignmentAuditPoint> stage;
    std::vector<PointPair> stage_points;
    for (std::size_t i = 0; i < c.stage_points; ++i) {
        stage.push_back({c.points[i], 1});
        stage_points.push_back(c.points[i]);
    }
    std::vector<std::pair<double, std::size_t>> ranked;
    for (std::size_t k = 0; k < c.audit.splits.size(); ++k) {
        const auto &s = c.audit.splits[k];
        if (!s.conditional_gain || !s.dominant_region)
            continue;
        const auto primary = *s.dominant_region;
        if (!s.full_models[primary] || !s.full_footprint_supported[primary])
            continue;
        const auto a = audit_alignment_model(stage, s.full_models[primary], c.source.width, c.source.height,
                                             c.target.width, c.target.height, 2.5);
        if (!a.model_available || a.inliers < 8 || a.inlier_ratio < .35 || std::min(a.hull_left, a.hull_right) < .01)
            continue;
        double score = 0;
        for (std::size_t region = 0; region < 2; ++region) {
            if (!std::all_of(s.crossfit.begin(), s.crossfit.end(),
                             [&](const auto &v) { return v.material_gain[region]; }))
                continue;
            double minimum = 1;
            for (const auto &v : s.crossfit)
                minimum = std::min(minimum, 1 - v.regional_stats[region].mean_huber_cost /
                                                    v.global_stats[region].mean_huber_cost);
            score = std::max(score, minimum);
        }
        ranked.push_back({score, k});
    }
    std::stable_sort(ranked.begin(), ranked.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
    for (std::size_t trial = 0; trial < std::min<std::size_t>(3, ranked.size()); ++trial) {
        const auto k = ranked[trial].second;
        const auto &s = c.audit.splits[k];
        auto geometry = assess_pair_geometry_candidate(stage_points, *s.full_models[*s.dominant_region], c.source.width,
                                                       c.source.height, c.target.width, c.target.height);
        c.geometry_checks.push_back({k, geometry});
        if (!geometry.accepted || geometry.corner_drift_p95 > AlignmentConfig{}.maximum_corner_drift)
            continue;
        c.diagnostic_split = k;
        c.diagnostic_pose = geometry.candidate;
        c.diagnostic_geometry = std::move(geometry);
        const auto motion = make_regional_motion(s, c.source.width, c.source.height, c.target.width, c.target.height);
        require(motion && c.baseline, "Regional candidate lost its baseline or motion domain");
        c.image_guard = guard_regional_update(c.source, c.target, c.common, *c.baseline, *motion);
        break;
    }
    c.proposal_support.assign(c.points.size(), 0);
    if (c.diagnostic_pose) {
        for (std::size_t i = 0; i < c.stage_points; ++i)
            c.proposal_support[i] = c.diagnostic_geometry->inliers[i];
    }
}
Case process(const fs::path &data, const fs::path &root, const verification::PairFixture &fixture) {
    Case c;
    c.fixture = fixture;
    c.output = root / std::string(fixture.id);
    fs::create_directory(c.output);
    require(verification::file_sha256(data / fixture.left) == fixture.left_hash &&
                verification::file_sha256(data / fixture.right) == fixture.right_hash,
            "Regional photo fixture hash changed");
    c.source = verification::read_ppm(data / fixture.left);
    c.target = verification::read_ppm(data / fixture.right);
    const auto aligned = align_pair(c.source, c.target);
    const auto &stage = aligned.stages.at(aligned.final_stage);
    c.baseline = stage.geometry.candidate;
    // The frozen pre-RANSAC descriptor pool, not the refined observations used
    // in these fits. Shared images/features mean it is NOT an independent
    // held-out scene. Never filter it by score/mask or change its observations.
    for (const auto &match : aligned.stages.front().matches)
        c.common.push_back({match.points, 1});
    c.stage_points = stage.matches.size();
    const auto reliability =
        assess_pair_reliability(aligned, c.source.width, c.source.height, c.target.width, c.target.height);
    std::ofstream input(c.output / "input-points.csv");
    input << std::setprecision(17) << "ax,ay,bx,by,symmetric_error,inlier\n";
    for (const auto &p : reliability.points) {
        c.points.push_back(p.points);
        c.input_support.push_back(p.inlier);
        input << p.points.left.x << ',' << p.points.left.y << ',' << p.points.right.x << ',' << p.points.right.y << ','
              << p.error << ',' << p.inlier << '\n';
    }
    input.flush();
    require(bool(input), "Cannot retain regional input pool");
    const auto spatial = audit_spatial_geometry(c.points, c.input_support, c.source.width, c.source.height,
                                                c.target.width, c.target.height);
    std::ofstream triggers(c.output / "spatial-trigger.csv");
    triggers << std::setprecision(17)
             << "fold,measured,training_p95,full_heldout_p95,fit_heldout_p95,heldout_points,trigger\n";
    for (std::size_t k = 0; k < spatial.folds.size(); ++k) {
        const auto &f = spatial.folds[k];
        const bool trigger = f.measured && f.heldout_indices.size() >= 8 && f.training_p95 <= 2.5 &&
                             f.heldout_fit_p95 > 2.5 && f.heldout_fit_p95 > f.heldout_full_p95 + .5;
        if (trigger)
            c.spatial_triggers.push_back(k);
        triggers << k << ',' << f.measured << ',' << f.training_p95 << ',' << f.heldout_full_p95 << ','
                 << f.heldout_fit_p95 << ',' << f.heldout_indices.size() << ',' << trigger << '\n';
    }
    triggers.flush();
    require(bool(triggers), "Cannot retain spatial repair trigger");
    RegionalGeometryConfig config;
    c.strict_audit = audit_regional_geometry(c.points, c.input_support, c.source.width, c.source.height, c.target.width,
                                             c.target.height, config);
    config.point_policy = RegionalPointPolicy::geometry_and_spatial;
    c.audit = audit_regional_geometry(c.points, c.input_support, c.source.width, c.source.height, c.target.width,
                                      c.target.height, config);
    same_measurements(c.strict_audit, c.audit);
    choose_diagnostic(c);
    if (c.image_guard) {
        const auto &g = *c.image_guard;
        std::ofstream points(c.output / "common-raw-guard.csv"), pixels(c.output / "fixed-image-guard.csv"),
            summary(c.output / "relative-guard.json");
        points << std::setprecision(17) << "point,ax,ay,bx,by,before_error,after_error\n";
        for (std::size_t i = 0; i < c.common.size(); ++i) {
            const auto &p = c.common[i].points;
            points << i << ',' << p.left.x << ',' << p.left.y << ',' << p.right.x << ',' << p.right.y << ','
                   << g.common_before.errors[i] << ',' << g.common_after.errors[i] << '\n';
        }
        pixels << std::setprecision(17) << "location,reverse,column,row,before_error,after_error,change\n";
        const auto area = g.columns * g.rows;
        for (std::size_t i = 0; i < g.patch_changes.size(); ++i)
            pixels << i << ',' << (i >= area) << ',' << i % g.columns << ',' << (i % area) / g.columns << ','
                   << g.pixels_before.errors[i] << ',' << g.pixels_after.errors[i] << ',' << int(g.patch_changes[i])
                   << '\n';
        summary << std::setprecision(17) << "{\"status\":\"" << g.status
                << "\",\"safe_update\":" << (g.safe_update ? "true" : "false")
                << ",\"material_gain\":" << (g.material_gain ? "true" : "false")
                << ",\"adoptable_relative_update\":" << (g.adoptable_update ? "true" : "false")
                << ",\"normal_pose_adopted\":false,\"reference_used\":false,\"common_points\":" << c.common.size()
                << ",\"common_before_inliers\":" << g.common_before.inliers
                << ",\"common_after_inliers\":" << g.common_after.inliers
                << ",\"common_old_support_p95_before\":" << g.old_support_p95_before
                << ",\"common_old_support_p95_after\":" << g.old_support_p95_after
                << ",\"model_drift_p95\":" << g.model_drift_p95 << ",\"paired_patches\":" << g.paired_patches
                << ",\"lost_patches\":" << g.lost_patches << ",\"paired_median_before\":" << g.median_before
                << ",\"paired_median_after\":" << g.median_after << ",\"paired_p95_before\":" << g.p95_before
                << ",\"paired_p95_after\":" << g.p95_after
                << ",\"largest_regression_cluster\":" << g.largest_regression_cluster
                << ",\"largest_lost_cluster\":" << g.largest_lost_cluster << ",\"reasons\":[";
        for (std::size_t i = 0; i < g.reasons.size(); ++i)
            summary << (i ? "," : "") << '"' << g.reasons[i] << '"';
        summary << "]}\n";
        for (auto *stream : {&points, &pixels, &summary}) {
            stream->flush();
            require(bool(*stream), "Cannot save relative regional guard");
        }
        using namespace detail::raster;
        Canvas sheet(1680, c.source.height + 306);
        sheet.rectangle(0, 0, 1680, 120, ink);
        sheet.text(24, 20, "FIXED NATIVE IMAGE GRID / REGIONAL UPDATE GUARD", 3, white);
        sheet.text(24, 70, "GREEN IMPROVED / RED REGRESSED / ORANGE LOST / BLUE STABLE / GREY UNAVAILABLE", 2, white);
        auto a = c.source, b = c.target;
        for (std::size_t i = 0; i < g.patch_changes.size(); ++i) {
            auto &image = i < area ? a : b;
            const auto change = g.patch_changes[i];
            const Colour colour = change == SeriesPatchChange::improved    ? Colour{35, 205, 95}
                                  : change == SeriesPatchChange::regressed ? Colour{245, 45, 45}
                                  : change == SeriesPatchChange::lost      ? Colour{245, 145, 25}
                                  : change == SeriesPatchChange::stable    ? Colour{30, 155, 235}
                                                                           : Colour{150, 155, 165};
            cross(image,
                  {double(i % g.columns + 1) * (image.width - 1) / (g.columns + 1),
                   double((i % area) / g.columns + 1) * (image.height - 1) / (g.rows + 1)},
                  colour);
        }
        sheet.text(24, 144, "FORWARD / FIXED SOURCE PIXELS", 2);
        sheet.text(864, 144, "BACKWARD / FIXED TARGET PIXELS", 2);
        sheet.fit(a, 24, 178, 792, c.source.height, true);
        sheet.fit(b, 864, 178, 792, c.source.height, true);
        sheet.text(24, c.source.height + 210,
                   "PAIRED MEDIAN " + number(g.median_before) + " -> " + number(g.median_after) + " / P95 " +
                       number(g.p95_before) + " -> " + number(g.p95_after) + " / LOST " +
                       std::to_string(g.lost_patches),
                   2);
        sheet.text(24, c.source.height + 242,
                   "SAFE RELATIVE UPDATE " + std::string(g.safe_update ? "YES" : "NO") + " / REGRESSION CLUSTER " +
                       std::to_string(g.largest_regression_cluster) + " / LOST CLUSTER " +
                       std::to_string(g.largest_lost_cluster),
                   2);
        sheet.text(24, c.source.height + 274,
                   "NO CENTRE SEARCH / NO REFERENCE H / AMBIGUOUS INVERSE STAYS UNKNOWN / NO NORMAL POSE ADOPTED", 2,
                   muted);
        sheet.save(c.output / "fixed-image-guard.png");
    }
    std::ofstream native(c.output / "native-geometry.csv");
    native << std::setprecision(17)
           << "split,accepted,corner_gate_passed,inliers,ratio,hull_source,hull_target,p95,support_drift,corner_drift,"
              "valid_stability_trials,reasons\n";
    for (const auto &[k, g] : c.geometry_checks) {
        native << k << ',' << g.accepted << ',' << (g.corner_drift_p95 <= AlignmentConfig{}.maximum_corner_drift) << ','
               << g.inlier_count << ',' << g.inlier_ratio << ',' << g.hull_fraction_left << ',' << g.hull_fraction_right
               << ',' << g.p95_error << ',' << g.support_drift_p95 << ',' << g.corner_drift_p95 << ','
               << g.valid_stability_trials << ',';
        for (std::size_t i = 0; i < g.rejection_reasons.size(); ++i)
            native << (i ? "|" : "") << g.rejection_reasons[i];
        native << '\n';
    }
    native.flush();
    require(bool(native), "Cannot save native geometry gates");
    std::ofstream splits(c.output / "splits.csv"), stats(c.output / "crossfit.csv"), matrices(c.output / "models.csv"),
        values(c.output / "validation-observations.csv"), membership(c.output / "membership.csv"),
        proposal(c.output / "diagnostic-proposal.csv"), policies(c.output / "policy-decisions.csv");
    for (auto *f : {&splits, &stats, &matrices, &values, &membership, &proposal, &policies})
        *f << std::setprecision(17);
    splits << "split,target_partition,kind,partition,measured,conditional_gain,region0,region1,dominant_region,"
              "footprint0,footprint1,status\n";
    stats << "split,round,target_checkerboard,test_phase,region,training,validation,before_median,after_median,before_"
             "p95,after_p95,before_cost,after_cost,small_regressions,critical_regressions,largest_cluster,safe,"
             "material_gain,status\n";
    policies << "split,round,region,strict_safe,experimental_safe,strict_material,experimental_material,small_"
                "regressions,critical_regressions,largest_cluster\n";
    matrices << "split,round,region,model_available,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
    values << "split,round,region,point,before_error,after_error\n";
    membership << "split,round,region,point,training\n";
    proposal << "point,input_inlier,in_final_stage,diagnostic_proposal_inlier\n";
    model(matrices, -1, -1, -1, c.audit.full_model);
    for (std::size_t round = 0; round < 4; ++round)
        model(matrices, -1, int(round), -1, c.audit.global_cv_models[round]);
    for (std::size_t k = 0; k < c.audit.splits.size(); ++k) {
        const auto &s = c.audit.splits[k];
        splits << k << ',' << s.target_partition << ',' << kind(s.omission) << ',' << s.partition << ',' << s.measured
               << ',' << s.conditional_gain << ',' << s.members[0].size() << ',' << s.members[1].size() << ','
               << (s.dominant_region ? int(*s.dominant_region) : -1) << ',' << s.full_footprint_supported[0] << ','
               << s.full_footprint_supported[1] << ',' << s.status << '\n';
        for (std::size_t region = 0; region < 2; ++region)
            model(matrices, int(k), -1, int(region), s.full_models[region]);
        for (std::size_t round = 0; round < 4; ++round) {
            const auto &v = s.crossfit[round];
            for (std::size_t region = 0; region < 2; ++region) {
                model(matrices, int(k), int(round), int(region), v.models[region]);
                const auto &a = v.global_stats[region], &b = v.regional_stats[region];
                stats << k << ',' << round << ',' << v.target_checkerboard << ',' << v.test_phase << ',' << region
                      << ',' << v.training[region].size() << ',' << v.validation[region].size() << ',' << a.median
                      << ',' << b.median << ',' << a.p95 << ',' << b.p95 << ',' << a.mean_huber_cost << ','
                      << b.mean_huber_cost << ',' << v.large_point_regressions[region] << ','
                      << v.critical_point_regressions[region] << ',' << v.largest_regression_cluster << ',' << v.safe
                      << ',' << v.material_gain[region] << ',' << v.status << '\n';
                const auto &strict = c.strict_audit.splits[k].crossfit[round];
                policies << k << ',' << round << ',' << region << ',' << strict.safe << ',' << v.safe << ','
                         << strict.material_gain[region] << ',' << v.material_gain[region] << ','
                         << v.large_point_regressions[region] << ',' << v.critical_point_regressions[region] << ','
                         << v.largest_regression_cluster << '\n';
                for (auto i : v.training[region])
                    membership << k << ',' << round << ',' << region << ',' << i << ",1\n";
                for (auto i : v.validation[region])
                    membership << k << ',' << round << ',' << region << ',' << i << ",0\n";
                if (v.measured)
                    for (std::size_t j = 0; j < v.validation[region].size(); ++j)
                        values << k << ',' << round << ',' << region << ',' << v.validation[region][j] << ','
                               << v.global_errors[region][j] << ',' << v.regional_errors[region][j] << '\n';
            }
        }
    }
    for (std::size_t i = 0; i < c.points.size(); ++i)
        proposal << i << ',' << unsigned(c.input_support[i]) << ',' << (i < c.stage_points) << ','
                 << unsigned(c.proposal_support[i]) << '\n';
    for (auto *f : {&splits, &stats, &matrices, &values, &membership, &proposal, &policies}) {
        f->flush();
        require(bool(*f), "Cannot save regional evidence");
    }
    std::optional<std::size_t> display = c.diagnostic_split;
    if (!display)
        for (std::size_t k = 0; k < c.audit.splits.size(); ++k) {
            const auto &s = c.audit.splits[k];
            if (!s.target_partition && s.omission == SpatialOmission::row && s.partition == 3) {
                display = k;
                break;
            }
        }
    auto source = c.source, target = c.target;
    for (std::size_t i = 0; i < c.points.size(); ++i) {
        cross(source, c.points[i].left, {150, 155, 165});
        cross(target, c.points[i].right, {150, 155, 165});
    }
    if (display)
        for (std::size_t region = 0; region < 2; ++region)
            for (auto i : c.audit.splits[*display].members[region]) {
                const detail::raster::Colour colour =
                    region ? detail::raster::Colour{245, 145, 25} : detail::raster::Colour{30, 155, 235};
                cross(source, c.points[i].left, colour);
                cross(target, c.points[i].right, colour);
            }
    using namespace detail::raster;
    const auto height = std::max(source.height, target.height);
    Canvas sheet(1680, height + 510);
    sheet.rectangle(0, 0, 1680, 120, ink);
    sheet.text(24, 20, "EXPERIMENTAL REGIONAL CROSS-FIT / NO POSE ADOPTED", 3, white);
    sheet.text(24, 70, "BLUE REGION0 / ORANGE REGION1 / GREY ORIGINAL NONSUPPORT / NO REFERENCE H IN COMPARISON", 2,
               white);
    sheet.text(24, 144,
               std::string(fixture.id) + " / CONDITIONAL GAINS " + std::to_string(c.audit.conditional_gains) +
                   " / MEASURED SPLITS " + std::to_string(c.audit.measured_partitions),
               2);
    sheet.fit(source, 24, 178, 792, height, true);
    sheet.fit(target, 864, 178, 792, height, true);
    if (display) {
        const auto &s = c.audit.splits[*display];
        sheet.text(24, height + 212,
                   std::string(s.target_partition ? "TARGET " : "SOURCE ") + kind(s.omission) + " " +
                       std::to_string(s.partition) + " / REGION0 " + std::to_string(s.members[0].size()) +
                       " / REGION1 " + std::to_string(s.members[1].size()) + " / CONDITIONAL GAIN " +
                       (s.conditional_gain ? "YES" : "NO"),
                   2);
        for (std::size_t round = 0; round < 4; ++round)
            for (std::size_t region = 0; region < 2; ++region) {
                const auto &v = s.crossfit[round];
                const auto &a = v.global_stats[region], &b = v.regional_stats[region];
                const auto text = std::string(v.target_checkerboard ? "TARGET" : "SOURCE") + " PHASE " +
                                  std::to_string(v.test_phase) + " REGION " + std::to_string(region) + " / N " +
                                  std::to_string(v.validation[region].size()) + " / P95 " + number(a.p95) + " -> " +
                                  number(b.p95) + " / COST " + number(a.mean_huber_cost) + " -> " +
                                  number(b.mean_huber_cost) + " / SMALL " +
                                  std::to_string(v.large_point_regressions[region]) + " CRITICAL " +
                                  std::to_string(v.critical_point_regressions[region]) + " CLUSTER " +
                                  std::to_string(v.largest_regression_cluster);
                sheet.text(24, height + 252 + 26 * (round * 2 + region), text, 2);
            }
    }
    sheet.text(24, height + 478, "FIXED ORIGINAL SUPPORT / CONDITIONAL DIAGNOSTIC / NO OBJECT LABEL / NO POSE ADOPTED",
               2, muted);
    sheet.save(c.output / "comparison.png");
    write_rgb_png(c.output / "left.png", c.source);
    write_rgb_png(c.output / "right.png", c.target);
    for (const auto name : {"input-points.csv", "spatial-trigger.csv", "splits.csv", "crossfit.csv", "models.csv",
                            "validation-observations.csv", "membership.csv", "diagnostic-proposal.csv",
                            "policy-decisions.csv", "native-geometry.csv"})
        c.frozen_files.push_back({name, verification::file_sha256(c.output / name)});
    if (c.image_guard)
        for (const auto name : {"common-raw-guard.csv", "fixed-image-guard.csv", "relative-guard.json"})
            c.frozen_files.push_back({name, verification::file_sha256(c.output / name)});
    std::ofstream frozen(c.output / "processing.json");
    frozen << std::setprecision(17)
           << "{\"reference_in_processing\":false,\"support_mask_changed\":false,\"automatic_pose_adoption\":false,"
           << "\"relative_common_and_image_guard_assessed\":" << (c.image_guard ? "true" : "false")
           << ",\"parent_stability_and_image_guards_assessed\":false,\"native_geometric_gates_checked\":"
           << (!c.geometry_checks.empty() ? "true" : "false")
           << ",\"native_geometry_check_count\":" << c.geometry_checks.size()
           << ",\"maximum_native_geometry_checks\":3,"
           << "\"experimental_geometry_and_spatial_policy\":true,"
           << "\"default_policy_still_strict\":true,\"raw_measurements_identical_between_policies\":true,\"geometric_"
              "threshold_px\":2.5,"
           << "\"cluster_minimum\":3,\"strict_conditional_gains\":" << c.strict_audit.conditional_gains
           << ",\"stage_points\":" << c.stage_points << ",\"input_points\":" << c.points.size()
           << ",\"selected_points\":" << c.audit.selected_points
           << ",\"measured_splits\":" << c.audit.measured_partitions
           << ",\"conditional_gains\":" << c.audit.conditional_gains << ",\"fit_attempts\":" << c.audit.fit_attempts
           << ",\"spatial_trigger_count\":" << c.spatial_triggers.size() << ",\"diagnostic_split\":";
    if (c.diagnostic_split)
        frozen << *c.diagnostic_split;
    else
        frozen << "null";
    frozen << ",\"diagnostic_pose\":";
    if (c.diagnostic_pose) {
        frozen << '[';
        for (std::size_t i = 0; i < 9; ++i)
            frozen << (i ? "," : "") << (*c.diagnostic_pose)[i];
        frozen << ']';
    } else
        frozen << "null";
    frozen << ",\"frozen_files\":[";
    for (std::size_t i = 0; i < c.frozen_files.size(); ++i)
        frozen << (i ? "," : "") << "{\"file\":\"" << c.frozen_files[i].first << "\",\"sha256\":\""
               << c.frozen_files[i].second << "\"}";
    frozen << ']';
    frozen << ",\"input_pool_sha256\":\"" << verification::file_sha256(c.output / "input-points.csv")
           << "\",\"diagnostic_mask_sha256\":\"" << verification::file_sha256(c.output / "diagnostic-proposal.csv")
           << "\"}\n";
    frozen.flush();
    require(bool(frozen), "Cannot freeze regional processing record");
    c.frozen_hash = verification::file_sha256(c.output / "processing.json");
    std::cout << fixture.id << " measured=" << c.audit.measured_partitions
              << " strict_gains=" << c.strict_audit.conditional_gains
              << " experimental_gains=" << c.audit.conditional_gains
              << " diagnostic_proposal=" << bool(c.diagnostic_pose) << std::endl;
    return c;
}
double p95(std::vector<double> values) {
    if (values.empty())
        return -1;
    std::sort(values.begin(), values.end());
    return values[std::size_t(.95 * (values.size() - 1))];
}
void evaluate(const fs::path &data, const Case &c) {
    // All cases have finished comparison/proposal selection before this call.
    require(verification::file_sha256(data / c.fixture.homography) == c.fixture.homography_hash,
            "Reference annotation hash changed");
    const auto truth = verification::read_reference_homography(data / c.fixture.homography),
               inverse = verification::inverse_reference_homography(truth);
    std::vector<double> before, after;
    auto a = c.source, b = c.source;
    for (std::size_t i = 0; i < c.points.size(); ++i) {
        const auto &p = c.points[i];
        const double error =
            verification::reference_transfer_error(truth, inverse, p.left.x, p.left.y, p.right.x, p.right.y);
        const detail::raster::Colour colour =
            error <= 3 ? detail::raster::Colour{35, 205, 95} : detail::raster::Colour{245, 45, 45};
        cross(a, p.left, c.input_support[i] ? colour : detail::raster::Colour{150, 155, 165});
        cross(b, p.left,
              (c.input_support[i] || c.proposal_support[i]) ? colour : detail::raster::Colour{150, 155, 165});
        if (c.input_support[i])
            before.push_back(error);
        if (c.proposal_support[i])
            after.push_back(error);
        if (c.diagnostic_pose && c.input_support[i] && !c.proposal_support[i])
            ring(b, p.left);
    }
    const double original = p95(before), proposed = p95(after);
    using namespace detail::raster;
    Canvas sheet(1680, c.source.height + 274);
    sheet.rectangle(0, 0, 1680, 120, ink);
    sheet.text(24, 20, "POSTHOC REFERENCE CHECK / OBSERVATIONS NOT MOVED", 3, white);
    sheet.text(24, 70, "GREEN <=3 PX / RED >3 PX / PURPLE RING NOT IN PROPOSAL SUPPORT / GREY OLD NONSUPPORT", 2,
               white);
    sheet.text(24, 144, "ORIGINAL SUPPORT P95 " + number(original) + " / N " + std::to_string(before.size()), 2);
    sheet.text(864, 144, "DIAGNOSTIC PROPOSAL P95 " + number(proposed) + " / N " + std::to_string(after.size()), 2);
    sheet.fit(a, 24, 178, 792, c.source.height, true);
    sheet.fit(b, 864, 178, 792, c.source.height, true);
    sheet.text(24, c.source.height + 218,
               "SAME SOURCE IMAGE / ALL POINTS RETAINED / REFERENCE FIRST READ AFTER ALL PROPOSALS WERE FROZEN", 2,
               muted);
    sheet.text(24, c.source.height + 250,
               "NATIVE INLIER RULE REMAINS 2.5 PX / THIS DIAGNOSTIC POSE HAS NOT BEEN ADOPTED BY THE PIPELINE", 2,
               muted);
    sheet.save(c.output / "posthoc-support.png");
    std::ofstream out(c.output / "reference-evaluation.json");
    out << std::setprecision(17)
        << "{\"evaluation_after_all_processing\":true,\"reference_used_for_diagnostic_choice\":false,\"processing_"
           "frozen_sha256\":\""
        << c.frozen_hash << "\",\"original_support_points\":" << before.size()
        << ",\"original_support_p95_px\":" << original
        << ",\"diagnostic_proposal_exists\":" << (c.diagnostic_pose ? "true" : "false")
        << ",\"proposal_support_points\":" << after.size() << ",\"proposal_support_p95_px\":" << proposed
        << ",\"limit_px\":3,\"proposal_margin_passed\":" << (after.size() >= 8 && proposed < 3 ? "true" : "false")
        << ",\"normal_pipeline_changed\":false}\n";
    out.flush();
    require(bool(out) && verification::file_sha256(c.output / "processing.json") == c.frozen_hash,
            "Reference evaluation changed the frozen processing decision");
    for (const auto &[name, hash] : c.frozen_files)
        require(verification::file_sha256(c.output / name) == hash,
                "Reference evaluation changed a frozen processing artifact");
    std::cout << c.fixture.id << " posthoc point p95 " << original << " -> " << proposed << " /3 (diagnostic only)"
              << std::endl;
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 3, "Usage: panorama_verify_regional_geometry PAIR_DATA OUTPUT_ROOT");
        const fs::path data = argv[1];
        const auto root =
            fs::path(argv[2]) / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        require(fs::create_directories(root), "Regional output already exists");
        std::cout << root << std::endl;
        std::vector<Case> cases;
        for (const auto &fixture : verification::pair_fixtures)
            cases.push_back(process(data, root, fixture));
        for (const auto &c : cases)
            evaluate(data, c);
        require(std::all_of(cases.begin(), cases.end(), [](const auto &c) { return c.audit.measured; }),
                "Pinned pair lacks conditional regional comparison data");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
