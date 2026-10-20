#include "regional_cli.hpp"
#include "alignment_cli.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "regional_canvas_cli.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
namespace panorama {
namespace {
void finish(std::ofstream &s) {
    s.flush();
    if (!s)
        throw std::runtime_error("Cannot write regional alignment evidence");
}
void number(std::ostream &s, double value) {
    if (std::isfinite(value))
        s << value;
    else
        s << "null";
}
void reasons(std::ostream &s, std::span<const std::string_view> values) {
    s << '[';
    for (std::size_t i = 0; i < values.size(); ++i)
        s << (i ? "," : "") << '"' << values[i] << '"';
    s << ']';
}
std::string fixed(double v) {
    std::ostringstream s;
    s << std::fixed << std::setprecision(4) << v;
    return s.str();
}
void matrix(std::ostream &s, int split, int round, int region, const std::optional<Homography> &h) {
    s << split << ',' << round << ',' << region << ',' << bool(h);
    for (std::size_t k = 0; k < 9; ++k)
        s << ',' << (h ? (*h)[k] : 0);
    s << '\n';
}
void save_views(const std::filesystem::path &root, const RegistrationViews &v) {
    write_rgb_png(root / "registration-checkerboard.png", v.checkerboard);
    write_rgb_png(root / "registration-overlay.png", v.overlay);
    write_rgb_png(root / "registration-difference.png", v.difference);
    write_rgb_png(root / "registration-coverage.png", v.coverage);
    write_pfm(root / "registration-difference.pfm", v.linear_luminance_difference);
}
} // namespace
void write_regional_alignment(const std::filesystem::path &root, const RgbImage &a, const RgbImage &b,
                              const RegionalPairAlignment &r, const RegionalPairConfig &config) {
    std::filesystem::create_directories(root);
    write_alignment(root / "global-baseline", a, b, r.baseline, r.baseline_config);
    write_rgb_png(root / "left.png", a);
    write_rgb_png(root / "right.png", b);
    std::ofstream input(root / "input-observations.csv"), common(root / "raw-common.csv"),
        spatial(root / "spatial-folds.csv"), splits(root / "comparison-splits.csv"),
        models(root / "comparison-models.csv"), cv(root / "crossfit.csv"), points(root / "crossfit-points.csv"),
        native(root / "candidate-observations.csv"), candidates(root / "candidates.csv"),
        patches(root / "fixed-image-locations.csv"), common_errors(root / "candidate-common-errors.csv");
    for (auto *stream :
         {&input, &common, &spatial, &splits, &models, &cv, &points, &native, &candidates, &patches, &common_errors})
        *stream << std::setprecision(17);
    input << "point,ax,ay,bx,by,original_inlier\n";
    for (std::size_t i = 0; i < r.points.size(); ++i) {
        const auto &p = r.points[i];
        input << i << ',' << p.left.x << ',' << p.left.y << ',' << p.right.x << ',' << p.right.y << ','
              << unsigned(r.original_support[i]) << '\n';
    }
    common << "point,ax,ay,bx,by,profile_provenance\n";
    common_errors << "candidate,common_point,before_error,after_error\n";
    for (std::size_t i = 0; i < r.common.size(); ++i) {
        const auto &p = r.common[i];
        common << i << ',' << p.points.left.x << ',' << p.points.left.y << ',' << p.points.right.x << ','
               << p.points.right.y << ',' << unsigned(p.seen_attempts) << '\n';
    }
    spatial << "fold,target_partition,kind,partition,measured,training,heldout,training_p95,full_heldout_p95,omission_"
               "heldout_p95,drift_p95,status\n";
    for (std::size_t i = 0; i < r.spatial.folds.size(); ++i) {
        const auto &f = r.spatial.folds[i];
        spatial << i << ',' << f.target_partition << ',' << int(f.omission) << ',' << f.partition << ',' << f.measured
                << ',' << f.training_indices.size() << ',' << f.heldout_indices.size() << ',' << f.training_p95 << ','
                << f.heldout_full_p95 << ',' << f.heldout_fit_p95 << ',' << f.drift_p95 << ',' << f.status << '\n';
    }
    splits << "split,target_partition,kind,partition,measured,conditional_gain,region0,region1,dominant,status\n";
    models << "split,round,region,available,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
    cv << "split,round,region,measured,safe,training,validation,before_median,after_median,before_p95,after_p95,before_"
          "cost,after_cost,critical_regressions,regression_cluster,material_gain,status\n";
    points << "split,round,region,point,training,before_error,after_error\n";
    matrix(models, -1, -1, -1, r.comparison.full_model);
    for (std::size_t round = 0; round < 4; ++round)
        matrix(models, -1, int(round), -1, r.comparison.global_cv_models[round]);
    for (std::size_t i = 0; i < r.comparison.splits.size(); ++i) {
        const auto &s = r.comparison.splits[i];
        splits << i << ',' << s.target_partition << ',' << int(s.omission) << ',' << s.partition << ',' << s.measured
               << ',' << s.conditional_gain << ',' << s.members[0].size() << ',' << s.members[1].size() << ','
               << (s.dominant_region ? int(*s.dominant_region) : -1) << ',' << s.status << '\n';
        for (std::size_t region = 0; region < 2; ++region)
            matrix(models, int(i), -1, int(region), s.full_models[region]);
        for (std::size_t round = 0; round < 4; ++round)
            for (std::size_t region = 0; region < 2; ++region) {
                const auto &v = s.crossfit[round];
                const auto &before = v.global_stats[region], &after = v.regional_stats[region];
                matrix(models, int(i), int(round), int(region), v.models[region]);
                cv << i << ',' << round << ',' << region << ',' << v.measured << ',' << v.safe << ','
                   << v.training[region].size() << ',' << v.validation[region].size() << ',' << before.median << ','
                   << after.median << ',' << before.p95 << ',' << after.p95 << ',' << before.mean_huber_cost << ','
                   << after.mean_huber_cost << ',' << v.critical_point_regressions[region] << ','
                   << v.largest_regression_cluster << ',' << v.material_gain[region] << ',' << v.status << '\n';
                for (auto k : v.training[region])
                    points << i << ',' << round << ',' << region << ',' << k << ",1,-1,-1\n";
                for (std::size_t k = 0; k < v.validation[region].size(); ++k)
                    points << i << ',' << round << ',' << region << ',' << v.validation[region][k] << ",0,"
                           << (v.measured ? v.global_errors[region][k] : -1) << ','
                           << (v.measured ? v.regional_errors[region][k] : -1) << '\n';
            }
    }
    candidates << "candidate,split,primary_region,supported,selected,native_accepted,native_inliers,native_p95,native_"
                  "support_drift,native_corner_drift,native_subset_trials,relative_checked,relative_safe,raw_before,"
                  "raw_after,paired_pixels,lost_pixels,median_before,median_after,p95_before,p95_after,regression_"
                  "cluster,lost_cluster,decision\n";
    native << "candidate,stage_point,primary_inlier,primary_error\n";
    patches << "candidate,location,reverse,column,row,before_error,after_error,change\n";
    for (std::size_t i = 0; i < r.candidates.size(); ++i) {
        const auto &c = r.candidates[i];
        const auto &g = c.primary_geometry;
        candidates << i << ',' << c.split << ',' << c.primary_region << ',' << c.supported << ','
                   << (r.selected_candidate == i) << ',' << g.accepted << ',' << g.inlier_count << ',' << g.p95_error
                   << ',' << g.support_drift_p95 << ',' << g.corner_drift_p95 << ',' << g.valid_stability_trials << ','
                   << bool(c.update) << ',';
        if (c.update) {
            const auto &v = *c.update;
            for (std::size_t k = 0; k < v.common_before.errors.size(); ++k)
                common_errors << i << ',' << k << ',' << v.common_before.errors[k] << ',' << v.common_after.errors[k]
                              << '\n';
            candidates << v.safe_update << ',' << v.common_before.inliers << ',' << v.common_after.inliers << ','
                       << v.paired_patches << ',' << v.lost_patches << ',' << v.median_before << ',' << v.median_after
                       << ',' << v.p95_before << ',' << v.p95_after << ',' << v.largest_regression_cluster << ','
                       << v.largest_lost_cluster << ',';
            for (std::size_t k = 0; k < v.patch_changes.size(); ++k)
                patches << i << ',' << k << ',' << (k >= v.columns * v.rows) << ',' << k % v.columns << ','
                        << (k % (v.columns * v.rows)) / v.columns << ',' << v.pixels_before.errors[k] << ','
                        << v.pixels_after.errors[k] << ',' << int(v.patch_changes[k]) << '\n';
        } else
            candidates << "0,0,0,0,0,-1,-1,-1,-1,0,0,";
        candidates << c.decision << '\n';
        for (std::size_t k = 0; k < g.inliers.size(); ++k)
            native << i << ',' << k << ',' << unsigned(g.inliers[k]) << ',' << g.errors[k] << '\n';
    }
    for (auto *stream :
         {&input, &common, &spatial, &splits, &models, &cv, &points, &native, &candidates, &patches, &common_errors})
        finish(*stream);
    std::size_t overlap = 0, lost_native = 0, gained_native = 0, overlap_before = 0;
    bool full_union_available = false;
    if (r.geometry_supported) {
        const auto before = registration_views(a, b, accepted_alignment(r.baseline)),
                   after = regional_registration_views(a, b, r);
        std::optional<RegionalMotionMap> full_motion;
        if (r.selected_candidate)
            full_motion = accepted_regional_motion(r);
        else {
            RegionalGeometrySplit split;
            split.full_models = {accepted_regional_global(r), accepted_regional_global(r)};
            split.omission = SpatialOmission::row;
            split.partition = 3;
            full_motion = make_regional_motion(split, a.width, a.height, b.width, b.height);
        }
        RegionalCanvas canvas;
        if (full_motion)
            canvas = build_regional_canvas(a, b, *full_motion);
        else {
            canvas.status = "rejected_global_footprint";
            canvas.reasons.push_back("unsupported_global_footprint");
        }
        full_union_available = canvas.available;
        write_regional_canvas(root / "full-union", a, canvas);
        overlap = after.overlap_pixels;
        overlap_before = before.overlap_pixels;
        for (std::size_t k = 0; k < b.width * b.height; ++k) {
            lost_native += before.coverage.pixels[3 * k] && !after.coverage.pixels[3 * k];
            gained_native += !before.coverage.pixels[3 * k] && after.coverage.pixels[3 * k];
        }
        save_views(root, after);
        using namespace detail::raster;
        const auto panel_height = std::min<std::size_t>(640, b.height);
        Canvas sheet(1680, 3 * panel_height + 430);
        sheet.rectangle(0, 0, 1680, 120, ink);
        sheet.text(24, 20, "NORMAL RGB CLI / TYPED REGIONAL REGISTRATION", 3, white);
        sheet.text(24, 70, "FULL TARGET VIEW / NO SEAM OR EXPOSURE CORRECTION / NOT A FINAL PANORAMA", 2, white);
        sheet.text(24, 144, "GLOBAL BASELINE / CHECKERBOARD", 2);
        sheet.text(
            864, 144,
            r.selected_candidate ? "SELECTED TWO-MODEL MAP / CHECKERBOARD" : "UNCHANGED GLOBAL MAP / CHECKERBOARD", 2);
        sheet.fit(before.checkerboard, 24, 178, 792, panel_height, true);
        sheet.fit(after.checkerboard, 864, 178, 792, panel_height, true);
        sheet.text(24, panel_height + 204, "GLOBAL / ABS LINEAR LUMINANCE DIFFERENCE X4", 2);
        sheet.text(864, panel_height + 204, "SELECTED / ABS LINEAR LUMINANCE DIFFERENCE X4", 2);
        sheet.fit(before.difference, 24, panel_height + 238, 792, panel_height, true);
        sheet.fit(after.difference, 864, panel_height + 238, 792, panel_height, true);
        sheet.text(24, 2 * panel_height + 264, "GLOBAL / WHITE COVERAGE IS VALID COMPARISON", 2);
        sheet.text(864, 2 * panel_height + 264, "SELECTED / BLACK IS UNAVAILABLE NOT ZERO ERROR", 2);
        sheet.fit(before.coverage, 24, 2 * panel_height + 298, 792, panel_height, true);
        sheet.fit(after.coverage, 864, 2 * panel_height + 298, 792, panel_height, true);
        if (r.selected_candidate) {
            const auto &u = *r.candidates[*r.selected_candidate].update;
            sheet.text(24, 3 * panel_height + 326,
                       "FIXED PATCH MEDIAN " + fixed(u.median_before) + " -> " + fixed(u.median_after) +
                           " / RAW SUPPORT " + std::to_string(u.common_before.inliers) + " -> " +
                           std::to_string(u.common_after.inliers),
                       2);
        }
        sheet.text(24, 3 * panel_height + 358,
                   "LOST BASELINE NATIVE COMPARISONS " + std::to_string(lost_native) + " / GAINED " +
                       std::to_string(gained_native),
                   2, muted);
        sheet.text(24, 3 * panel_height + 394,
                   "BOTH MODELS RETAINED / AMBIGUOUS INVERSE IS UNCOVERED / SAME PIXELS / NO REFERENCE H", 2, muted);
        sheet.save(root / "registration-comparison.png");
    }
    std::ofstream json(root / "geometry.json");
    json << std::setprecision(17)
         << "{\"implementation\":\"own C++20\",\"geometry_supported\":" << (r.geometry_supported ? "true" : "false")
         << ",\"status\":\"" << r.status << "\",\"selected_model_kind\":\""
         << (!r.geometry_supported  ? "unavailable"
             : r.selected_candidate ? "regional"
                                    : "global")
         << "\",\"reference_matrices_loaded\":false,\"training_run\":false,\"final_panorama_written\":false,\"series_"
            "reliability_assessed\":false,\"single_homography_composition_available\":"
         << (r.geometry_supported && !r.selected_candidate ? "true" : "false")
         << ",\"original_pool_points\":" << r.points.size() << ",\"common_raw_points\":" << r.common.size()
         << ",\"spatial_triggers\":" << r.triggers.size() << ",\"regional_fit_calls\":" << r.comparison.fit_attempts
         << ",\"spatial_fit_calls\":" << r.spatial.measured_fits << ",\"ranked_candidates\":" << r.ranked_candidates
         << ",\"tested_candidates\":" << r.candidates.size() << ",\"maximum_candidates\":" << config.maximum_candidates
         << ",\"native_secondary_ransac_samples\":" << r.native_secondary_samples << ",\"experimental_point_policy\":"
         << (config.comparison.point_policy == RegionalPointPolicy::geometry_and_spatial ? "true" : "false")
         << ",\"full_union_layers_available\":" << (full_union_available ? "true" : "false")
         << ",\"full_union_is_final_panorama\":false,\"registration_overlap_pixels\":" << overlap
         << ",\"baseline_overlap_pixels\":" << overlap_before
         << ",\"registration_lost_baseline_pixels\":" << lost_native
         << ",\"registration_gained_pixels\":" << gained_native
         << ",\"native_registration_coverage_is_panorama_union\":false,\"selected_candidate\":";
    if (r.selected_candidate)
        json << *r.selected_candidate;
    else
        json << "null";
    json << ",\"warnings\":";
    reasons(json, r.warnings);
    json << ",\"candidates\":[";
    for (std::size_t i = 0; i < r.candidates.size(); ++i) {
        const auto &c = r.candidates[i];
        json << (i ? "," : "") << "{\"split\":" << c.split << ",\"primary_region\":" << c.primary_region
             << ",\"supported\":" << (c.supported ? "true" : "false") << ",\"decision\":\"" << c.decision
             << "\",\"native_reasons\":";
        reasons(json, c.primary_geometry.rejection_reasons);
        json << ",\"relative_reasons\":";
        if (c.update)
            reasons(json, c.update->reasons);
        else
            json << "[]";
        json << '}';
    }
    json << "],\"selected_motion\":";
    if (r.selected_candidate) {
        const auto &m = accepted_regional_motion(r);
        json << "{\"target_partition\":" << (m.target_partition ? "true" : "false") << ",\"kind\":" << int(m.omission)
             << ",\"partition\":" << m.partition << ",\"columns\":" << m.columns << ",\"rows\":" << m.rows
             << ",\"source_width\":" << m.source_width << ",\"source_height\":" << m.source_height
             << ",\"target_width\":" << m.target_width << ",\"target_height\":" << m.target_height << ",\"models\":[";
        for (std::size_t region = 0; region < 2; ++region) {
            json << (region ? ",[" : "[");
            for (std::size_t k = 0; k < 9; ++k) {
                json << (k ? "," : "");
                number(json, m.forward[region][k]);
            }
            json << ']';
        }
        json << "]}";
    } else
        json << "null";
    json << ",\"notes\":\"Registration uses the full target canvas, not the full source union. Both local models and "
            "all claims are retained; a single-H compositor and series graph must not consume only the primary H. "
            "Baseline diagnostics are not the selected regional geometry.\"}\n";
    finish(json);
}
} // namespace panorama
