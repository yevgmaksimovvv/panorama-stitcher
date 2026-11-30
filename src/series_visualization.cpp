#include "panorama/series_visualization.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/match_visualization.hpp"
#include "panorama/series_canvas.hpp"
#include "panorama/series_refinement.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <tuple>
namespace panorama {
namespace {
void quoted(std::ostream &out, std::string_view text) {
    out << '"';
    for (unsigned char c : text) {
        if (c == '"' || c == '\\')
            out << '\\' << char(c);
        else if (c < 32) {
            const auto flags = out.flags();
            const auto fill = out.fill();
            out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << unsigned(c);
            out.flags(flags);
            out.fill(fill);
        } else
            out << char(c);
    }
    out << '"';
}
void strings(std::ostream &out, std::span<const std::string_view> values) {
    out << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i)
            out << ',';
        quoted(out, values[i]);
    }
    out << ']';
}
void scalar(std::ostream &out, double value) {
    if (std::isfinite(value))
        out << value;
    else
        out << "null";
}
void fit_json(std::ostream &out, const SeriesRefinement &fit) {
    out << "{\"status\":";
    quoted(out, fit.status);
    out << ",\"improved_fit\":" << (fit.improved_fit ? "true" : "false")
        << ",\"accepted_steps\":" << fit.accepted_steps << ",\"initial_cost\":";
    scalar(out, fit.initial_cost);
    out << ",\"final_cost\":";
    scalar(out, fit.final_cost);
    out << '}';
}
void canvas_images(const std::filesystem::path &output, const SeriesCanvasPreview &preview,
                   std::size_t frames) {
    using namespace detail::raster;
    constexpr std::array<Colour, 15> palette{{{230, 70, 60},
                                              {40, 155, 215},
                                              {245, 185, 40},
                                              {65, 180, 100},
                                              {175, 80, 200},
                                              {230, 125, 40},
                                              {45, 185, 180},
                                              {200, 90, 145},
                                              {125, 145, 225},
                                              {165, 170, 60},
                                              {140, 95, 60},
                                              {115, 190, 215},
                                              {225, 145, 170},
                                              {90, 120, 90},
                                              {180, 170, 215}}};
    RgbImage sources{preview.checkerboard.width, preview.checkerboard.height,
                     std::vector<std::uint8_t>(preview.checkerboard.pixels.size())};
    for (std::size_t k = 0; k < preview.source_index.size(); ++k) {
        const auto index = preview.source_index[k];
        if (index == 255)
            continue;
        if (index >= frames)
            throw std::logic_error("Invalid preview source index");
        std::copy(palette[index].begin(), palette[index].end(), sources.pixels.begin() + 3 * k);
    }
    write_rgb_png(output / "diagnostic-checkerboard.png", preview.checkerboard);
    write_rgb_png(output / "diagnostic-coverage.png", preview.coverage);
    write_rgb_png(output / "diagnostic-sources.png", sources);
    write_coverage_png(output / "diagnostic-covered-rgb.png", preview.checkerboard, preview.coverage);
    const auto display_height = std::max<std::size_t>(
        240, std::min<std::size_t>(
                 1000, std::lround(1632. * preview.checkerboard.height / preview.checkerboard.width)));
    const auto maps_y = 246 + display_height;
    Canvas sheet(1680, maps_y + 420);
    sheet.rectangle(0, 0, 1680, 120, ink);
    sheet.text(24, 20, "SERIES / DIAGNOSTIC PLANAR UNION", 3, white);
    sheet.text(24, 70, "NO SEAM / NO PHOTOMETRY / NO FINAL RELIABILITY / NOT A FINAL PANORAMA", 2, white);
    sheet.text(24, 144, "32 PX TILES ALTERNATE ONLY AVAILABLE SOURCES / FULL RESOLUTION PNG SAVED SEPARATELY",
               2);
    sheet.fit(preview.checkerboard, 24, 178, 1632, display_height);
    sheet.text(24, display_height + 204,
               "CANVAS " + std::to_string(preview.checkerboard.width) + " X " +
                   std::to_string(preview.checkerboard.height) + " / ORIGIN " +
                   std::to_string(preview.origin_x) + ", " + std::to_string(preview.origin_y),
               2);
    sheet.text(24, maps_y, "COVERAGE / WHITE OBSERVED / BLACK UNKNOWN", 2);
    sheet.text(864, maps_y, "SOURCE FRAME / BLACK UNKNOWN", 2);
    sheet.fit(preview.coverage, 24, maps_y + 32, 792, 260, true);
    sheet.fit(sources, 864, maps_y + 32, 792, 260, true);
    for (std::size_t i = 0; i < frames; ++i) {
        const auto x = 24 + (i % 8) * 204, y = maps_y + 310 + (i / 8) * 32;
        sheet.rectangle(x, y, 20, 20, palette[i]);
        sheet.text(x + 30, y + 2, "F" + std::to_string(i), 2);
    }
    sheet.text(24, maps_y + 388, "BLACK RGB MAY BE REAL / THE COVERAGE MASK DECIDES WHAT IS OBSERVED", 2,
               muted);
    sheet.save(output / "diagnostic-canvas.png");
}
bool guard_sheet(const std::filesystem::path &path, std::span<const RgbImage> images,
                 std::span<const SeriesEdge> edges, const SeriesUpdateGuard &guard,
                 std::string_view comparison) {
    if (edges.empty() || guard.edges.size() != edges.size() || guard.columns < 2 || guard.rows < 2)
        return false;
    std::size_t worst = 0;
    const auto score = [](const auto &e) {
        return std::tuple{!e.rejection_reasons.empty(), e.new_conflict_centres.size(),
                          e.largest_regression_cluster, e.largest_lost_cluster};
    };
    for (std::size_t i = 1; i < edges.size(); ++i)
        if (score(guard.edges[i]) > score(guard.edges[worst]))
            worst = i;
    const auto &edge = edges[worst];
    const auto width = images[edge.source].width + 24 + images[edge.target].width,
               height = std::max(images[edge.source].height, images[edge.target].height);
    if (checked_area(width, height) > 24000000)
        return false;
    auto a = images[edge.source], b = images[edge.target];
    const auto &changes = guard.edges[worst].patch_changes;
    const auto area = guard.columns * guard.rows;
    if (changes.size() != 2 * area)
        return false;
    constexpr std::array<std::array<double, 3>, 6> colours{
        {{110, 110, 110}, {40, 140, 230}, {230, 190, 60}, {30, 200, 90}, {235, 45, 40}, {180, 45, 220}}};
    for (std::size_t direction = 0; direction < 2; ++direction) {
        auto &image = direction ? b : a;
        const auto original = image;
        for (std::size_t y = 0; y < guard.rows; ++y)
            for (std::size_t x = 0; x < guard.columns; ++x) {
                const auto colour =
                    colours.at(std::size_t(changes[direction * area + y * guard.columns + x]));
                const auto cx = std::size_t(
                               std::lround(double(x + 1) * (image.width - 1) / (guard.columns + 1))),
                           cy = std::size_t(
                               std::lround(double(y + 1) * (image.height - 1) / (guard.rows + 1)));
                for (std::size_t yy = cy > 10 ? cy - 10 : 0; yy <= std::min(image.height - 1, cy + 10); ++yy)
                    for (std::size_t xx = cx > 10 ? cx - 10 : 0; xx <= std::min(image.width - 1, cx + 10);
                         ++xx)
                        for (std::size_t c = 0; c < 3; ++c)
                            image.pixels[3 * (yy * image.width + xx) + c] = std::uint8_t(
                                .35 * original.pixels[3 * (yy * image.width + xx) + c] + .65 * colour[c]);
            }
    }
    for (auto centre : guard.edges[worst].new_conflict_centres)
        for (int y = std::max(0, int(centre.y) - 18); y <= std::min(int(b.height) - 1, int(centre.y) + 18);
             ++y)
            for (int x = std::max(0, int(centre.x) - 18); x <= std::min(int(b.width) - 1, int(centre.x) + 18);
                 ++x) {
                const double r = std::hypot(x - centre.x, y - centre.y);
                if (r < 14 || r > 17)
                    continue;
                const auto k = 3 * (std::size_t(y) * b.width + std::size_t(x));
                b.pixels[k] = 255;
                b.pixels[k + 1] = b.pixels[k + 2] = 20;
            }
    RgbImage pair{width, height, std::vector<std::uint8_t>(3 * width * height, 235)};
    for (std::size_t y = 0; y < a.height; ++y)
        std::copy_n(a.pixels.begin() + 3 * y * a.width, 3 * a.width, pair.pixels.begin() + 3 * y * width);
    for (std::size_t y = 0; y < b.height; ++y)
        std::copy_n(b.pixels.begin() + 3 * y * b.width, 3 * b.width,
                    pair.pixels.begin() + 3 * (y * width + a.width + 24));
    using namespace detail::raster;
    Canvas sheet(std::max<std::size_t>(1680, width + 48), height + 274);
    sheet.rectangle(0, 0, sheet.image.width, 120, ink);
    sheet.text(24, 20, "NORMAL SERIES / GUARDED UPDATE", 3, white);
    sheet.text(24, 70, "GREEN GAIN / RED REGRESSION / PURPLE LOST / GREY UNKNOWN / YELLOW STABLE / BLUE NEW",
               2, white);
    sheet.text(24, 144,
               "EDGE " + std::to_string(worst) + " / F" + std::to_string(edge.source) + " TO F" +
                   std::to_string(edge.target) + " / " + std::string(comparison),
               2);
    sheet.fit(pair, 24, 178, sheet.image.width - 48, height);
    sheet.text(24, height + 222,
               "RED RINGS NEW RAW CONFLICT CELLS / NO REFERENCE MATRIX / NOT A FINAL PANORAMA", 2, muted);
    sheet.save(path);
    return true;
}
std::string fingerprint(const RgbImage &image) {
    std::uint64_t hash = 14695981039346656037ULL;
    const auto byte = [&](std::uint8_t value) {
        hash ^= value;
        hash *= 1099511628211ULL;
    };
    for (auto size : {image.width, image.height})
        for (std::size_t i = 0; i < 8; ++i)
            byte(std::uint8_t(std::uint64_t(size) >> (8 * i)));
    for (auto value : image.pixels)
        byte(value);
    std::ostringstream out;
    out << std::hex << std::setw(16) << std::setfill('0') << hash;
    return out.str();
}
void finish(std::ofstream &stream) {
    stream.flush();
    if (!stream)
        throw std::runtime_error("Cannot save series geometry evidence");
}
void guard_json(std::ostream &out, const SeriesUpdateGuard &g) {
    out << "{\"safe_update\":" << (g.safe_update ? "true" : "false")
        << ",\"material_gain\":" << (g.material_gain ? "true" : "false")
        << ",\"adoptable_update\":" << (g.adoptable_update ? "true" : "false") << ",\"status\":";
    quoted(out, g.status);
    out << ",\"reasons\":";
    strings(out, g.rejection_reasons);
    out << ",\"edges\":[";
    for (std::size_t i = 0; i < g.edges.size(); ++i) {
        if (i)
            out << ',';
        out << "{\"edge\":" << i << ",\"reasons\":";
        strings(out, g.edges[i].rejection_reasons);
        out << '}';
    }
    out << "]}";
}
std::optional<Homography> model(std::span<const Homography> poses, const SeriesEdge &edge) {
    if (poses.empty())
        return edge.model;
    const auto inverse = invert_homography(poses[edge.target]);
    return inverse ? multiply_homographies(*inverse, poses[edge.source]) : std::nullopt;
}
void write_pair_attempts(const std::filesystem::path &path, const SeriesAlignment &alignment) {
    std::ofstream selection(path.parent_path() / "feature-selection.csv");
    selection << std::setprecision(17)
              << "edge,source,target,attempt,side,level,scale,policy,candidates,local_maxima,selected,"
                 "descriptors,peak,proposal_threshold,selection_node_visits\n";
    for (std::size_t e = 0; e < alignment.pairs.size(); ++e)
        for (std::size_t i = 0; i < alignment.pairs[e].attempts.size(); ++i) {
            const auto &a = alignment.pairs[e].attempts[i].alignment;
            for (unsigned side = 0; side < 2; ++side) {
                const auto &f = side ? a.right : a.left;
                for (std::size_t l = 0; l < f.pyramid.size(); ++l) {
                    const auto &p = f.pyramid[l];
                    selection << e << ',' << alignment.edges.at(e).source << ','
                              << alignment.edges.at(e).target << ',' << i << ',' << side << ',' << l << ','
                              << p.scale << ','
                              << (f.selection == OrientedSelection::adaptive_spatial
                                      ? "anms_raw_harris_9_over10"
                                      : "strongest_raw_harris")
                              << ',' << p.candidates << ',' << p.local_maxima << ',' << p.detections << ','
                              << p.descriptors << ',' << p.positive_peak << ',' << p.selection_threshold
                              << ',' << p.selection_node_visits << '\n';
                }
            }
        }
    finish(selection);
    std::ofstream out(path);
    const auto csv = [&](std::string_view text) {
        out << '"';
        for (char c : text) {
            if (c == '"')
                out << '"';
            out << c;
        }
        out << '"';
    };
    const auto reasons = [&](std::span<const std::string_view> values) {
        std::string joined;
        for (auto value : values) {
            if (!joined.empty())
                joined += '|';
            joined += value;
        }
        csv(joined);
    };
    out << std::setprecision(17)
        << "edge,source,target,attempt,selected,strategy,decision,left_groups,right_groups,left_descriptors,"
           "right_descriptors,left_rejected,right_rejected,descriptor_matches,stages,final_stage,candidate_"
           "available,final_matches,inliers,inlier_ratio,hull_source,hull_target,p95,support_drift,corner_"
           "drift,secondary_inliers,geometry_accepted,alignment_accepted,reliability_gates_passed,"
           "reliability,"
           "adaptive_accepted,geometry_reasons,alignment_reasons,reliability_reasons,adaptive_reasons,"
           "minimum_stddev,maximum_detections,descriptor_kind,maximum_corner_drift_limit,minimum_hull_limit,"
           "inlier_threshold\n";
    if (alignment.pairs.size() != alignment.edges.size())
        throw std::invalid_argument("Series pair-attempt evidence dimensions differ");
    for (std::size_t e = 0; e < alignment.pairs.size(); ++e) {
        const auto &pair = alignment.pairs[e];
        const auto &edge = alignment.edges[e];
        for (std::size_t i = 0; i < pair.attempts.size(); ++i) {
            const auto &attempt = pair.attempts[i];
            const auto &a = attempt.alignment;
            if (a.final_stage >= a.stages.size())
                throw std::invalid_argument("Series pair attempt lost its selected stage");
            const auto &stage = a.stages[a.final_stage];
            const auto &g = stage.geometry;
            out << e << ',' << edge.source << ',' << edge.target << ',' << i << ','
                << (i == pair.selected_attempt) << ',';
            csv(attempt.strategy);
            out << ',';
            csv(attempt.decision);
            out << ',' << a.left.groups.size() << ',' << a.right.groups.size() << ','
                << a.left.descriptors.size() << ',' << a.right.descriptors.size() << ','
                << a.left.rejected.size() << ',' << a.right.rejected.size() << ','
                << a.descriptor_matches.matches.size() << ',' << a.stages.size() << ',' << a.final_stage
                << ',' << bool(g.candidate) << ',' << stage.matches.size() << ',' << g.inlier_count << ','
                << g.inlier_ratio << ',' << g.hull_fraction_left << ',' << g.hull_fraction_right << ','
                << (g.candidate ? g.p95_error : -1) << ',' << (g.candidate ? g.support_drift_p95 : -1) << ','
                << (g.candidate ? g.corner_drift_p95 : -1) << ',' << g.secondary_inliers << ',' << g.accepted
                << ',' << a.accepted << ',' << attempt.reliability.mandatory_gates_passed << ',';
            csv(reliability_name(attempt.reliability.level));
            out << ',' << pair.accepted << ',';
            reasons(g.rejection_reasons);
            out << ',';
            reasons(a.rejection_reasons);
            out << ',';
            reasons(attempt.reliability.reasons);
            out << ',';
            reasons(pair.rejection_reasons);
            out << ',' << attempt.config.features.minimum_stddev << ','
                << attempt.config.features.maximum_detections << ','
                << (attempt.config.features.descriptor == OrientedDescriptor::gradient_histogram
                        ? "gradient_histogram_4x4x8"
                        : "normalized_intensity_patch")
                << ',' << attempt.config.maximum_corner_drift << ','
                << attempt.config.geometry.minimum_hull_fraction << ','
                << attempt.config.geometry.inlier_threshold << '\n';
        }
    }
    finish(out);
}
} // namespace
void write_series_geometry(const std::filesystem::path &output, std::span<const RgbImage> images,
                           std::span<const std::string_view> names, const SeriesPipelineResult &run,
                           const SeriesPipelineConfig &config) {
    const auto n = images.size();
    if (n < 5 || n > 15 || names.size() != n || run.initial.frames.size() != n ||
        (!run.diagnostic_poses.empty() && run.diagnostic_poses.size() != n))
        throw std::invalid_argument("Invalid series output dimensions");
    for (std::size_t i = 0; i < n; ++i)
        if (images[i].width != run.initial.frames[i].width ||
            images[i].height != run.initial.frames[i].height ||
            images[i].pixels.size() != 3 * checked_area(images[i].width, images[i].height))
            throw std::invalid_argument("Series output RGB/frame mismatch");
    for (const auto &edge : run.initial.edges)
        if (edge.source >= n || edge.target >= n || edge.source == edge.target || edge.claims.size() > 3000)
            throw std::invalid_argument("Invalid diagnostic series edge");
    std::filesystem::create_directories(output / "pairs");
    write_pair_attempts(output / "pair-attempts.csv", run.initial);
    // Export the actual selected RANSAC inliers separately from the common
    // diagnostic claims. This is fitting provenance, not native RGB evidence.
    std::ofstream fitting(output / "coarse-fitting.csv");
    fitting << std::setprecision(17) << "source,target,sx,sy,tx,ty,weight\n";
    for (const auto &m : collect_series_fit_matches(run.initial))
        fitting << m.source << ',' << m.target << ',' << m.points.left.x << ',' << m.points.left.y << ','
                << m.points.right.x << ',' << m.points.right.y << ',' << m.weight << '\n';
    finish(fitting);
    SeriesCanvasPreview preview;
    preview.status = "geometry_not_supported";
    if (run.geometry_supported && run.diagnostic_poses.size() == n)
        preview = preview_series_canvas(images, run.diagnostic_poses);
    if (preview.written)
        canvas_images(output, preview, n);
    std::ofstream json(output / "geometry.json"), poses(output / "diagnostic-poses.csv"),
        claims(output / "common-claims.csv"), edge_table(output / "edges.csv");
    std::ofstream relaxation(output / "tree-relaxation.csv"), tree_poses(output / "tree-initial-poses.csv");
    relaxation << std::setprecision(17)
               << "hypothesis,attempted,adopted,fitting_points,initial_cost,final_cost\n";
    tree_poses << std::setprecision(17) << "hypothesis,frame,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
    for (std::size_t i = 0; i < run.initial.graph.hypotheses.size(); ++i) {
        const auto &h = run.initial.graph.hypotheses[i];
        relaxation << i << ',' << h.relaxation_attempted << ',' << h.relaxation_adopted << ','
                   << h.relaxation_matches << ',' << h.relaxation_initial_cost << ','
                   << h.relaxation_final_cost << '\n';
        for (std::size_t frame = 0; frame < h.tree_initial_poses.size(); ++frame) {
            tree_poses << i << ',' << frame;
            for (const auto value : h.tree_initial_poses[frame])
                tree_poses << ',' << value;
            tree_poses << '\n';
        }
    }
    finish(relaxation);
    finish(tree_poses);
    const auto &graph=run.initial.graph;
    if (graph.status=="rejected_ambiguous") {
        const auto support=graph.hypotheses.at(graph.selected_hypothesis).compatible_edges;
        std::ofstream alternatives(output/"ambiguous-poses.csv");
        alternatives<<std::setprecision(17)<<"hypothesis,selected_for_diagnostics,compatible_edges,frame,"
                                             "h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
        for (std::size_t i=0;i<graph.hypotheses.size();++i) {
            const auto &candidate=graph.hypotheses[i];
            if (candidate.compatible_edges!=support)
                continue;
            for (std::size_t frame=0;frame<candidate.to_reference.size();++frame) {
                alternatives<<i<<','<<(i==graph.selected_hypothesis)<<','<<support<<','<<frame;
                for (const auto value:candidate.to_reference[frame])
                    alternatives<<','<<value;
                alternatives<<'\n';
            }
        }
        finish(alternatives);
    }
    json << std::setprecision(17)
         << "{\"stage\":\"series_geometry_only\",\"implementation\":\"own_cpp20\",\"status\":";
    quoted(json, run.status);
    json << ",\"geometry_supported\":" << (run.geometry_supported ? "true" : "false")
         << ",\"initial_graph_supported\":" << (run.initial.graph.accepted ? "true" : "false")
         << ",\"reference_matrices_loaded\":false,\"series_reliability_assessed\":false,\"final_panorama_"
            "written\":"
            "false,\"poses_are_diagnostic\":true,\"frames\":"
         << n << ",\"reference_frame\":" << run.initial.graph.reference
         << ",\"pairs\":" << run.initial.edges.size()
         << ",\"pair_model_samples\":" << run.initial.total_model_samples
         << ",\"maximum_refinement_attempts\":" << config.maximum_refinement_attempts
         << ",\"initial_feature_descriptor\":\""
         << (config.pairs.base.features.descriptor == OrientedDescriptor::gradient_histogram ? "gradient_histogram_4x4x8_v1" : "normalized_intensity_patch_v1") << '"'
         << ",\"grid_rounds\":" << config.grid_rounds
         << ",\"experimental_direct_enabled\":" << (config.enable_experimental_direct ? "true" : "false")
         << ",\"geometry_inlier_threshold_px\":" << config.graph.inlier_threshold
         << ",\"maximum_tree_relaxation_iterations\":" << config.graph.relaxation_iterations
         << ",\"minimum_raw_support\":" << config.update.minimum_support
         << ",\"minimum_raw_hull_fraction\":" << config.update.minimum_hull_fraction
         << ",\"minimum_patch_median_gain\":" << config.update.minimum_patch_median_gain
         << ",\"validation_columns\":" << config.pairs.validation_columns
         << ",\"validation_rows\":" << config.pairs.validation_rows
         << ",\"maximum_pair_attempts\":" << config.pairs.maximum_attempts << ",\"selected_attempt\":";
    if (run.selected_attempt)
        json << *run.selected_attempt;
    else
        json << "null";
    json << ",\"geometry_preview_written\":" << (preview.written ? "true" : "false")
         << ",\"geometry_preview\":{\"status\":";
    quoted(json, preview.status);
    json << ",\"projection\":\"planar_diagnostic\",\"maximum_pixels\":8000000,\"tile_size\":32,\"origin_x\":"
         << preview.origin_x << ",\"origin_y\":" << preview.origin_y
         << ",\"width\":" << preview.checkerboard.width << ",\"height\":" << preview.checkerboard.height
         << ",\"observed_pixels\":" << preview.covered_pixels
         << ",\"overlap_pixels\":" << preview.overlap_pixels
         << ",\"unobserved_pixels\":" << preview.source_index.size() - preview.covered_pixels << '}';
    json << ",\"warnings\":";
    strings(json, run.warnings);
    json << ",\"reasons\":";
    strings(json, run.rejection_reasons);
    json << ",\"baseline_guard\":";
    guard_json(json, run.baseline_guard);
    json << ",\"sources\":[";
    for (std::size_t i = 0; i < n; ++i) {
        if (i)
            json << ',';
        json << "{\"frame\":" << i << ",\"path\":";
        quoted(json, names[i]);
        json << ",\"width\":" << images[i].width << ",\"height\":" << images[i].height
             << ",\"decoded_rgb_layout_fnv1a64\":";
        quoted(json, fingerprint(images[i]));
        json << '}';
        write_rgb_png(output / ("F" + std::to_string(i) + ".png"), images[i]);
    }
    json << "],\"fingerprint_is_cryptographic\":false,\"attempts\":[";
    for (std::size_t i = 0; i < run.attempts.size(); ++i) {
        const auto &a = run.attempts[i];
        if (i)
            json << ',';
        json << "{\"attempt\":" << i << ",\"strategy\":";
        quoted(json, a.strategy);
        json << ",\"decision\":";
        quoted(json, a.decision);
        json << ",\"adopted\":" << (a.adopted ? "true" : "false")
             << ",\"fitting_gain\":" << (a.fitting_gain ? "true" : "false")
             << ",\"starting_revision\":" << a.starting_revision << ",\"against_origin\":";
        guard_json(json, a.against_origin);
        json << ",\"against_selected\":";
        guard_json(json, a.against_selected);
        json << ",\"fitting_steps\":[";
        for (std::size_t step = 0; step < a.fits.size(); ++step) {
            if (step)
                json << ',';
            fit_json(json, a.fits[step]);
        }
        json << "],\"direct_fit\":";
        fit_json(json, a.direct.fit);
        const bool origin = !a.against_origin.safe_update;
        const bool guard_image = guard_sheet(
            output / ("attempt-" + std::to_string(i) + "-guard.png"), images, run.initial.edges,
            origin ? a.against_origin : a.against_selected, origin ? "AGAINST ORIGIN" : "AGAINST SELECTED");
        json << ",\"guard_image_written\":" << (guard_image ? "true" : "false");
        json << '}';
        std::ofstream matrices(output / ("attempt-" + std::to_string(i) + "-poses.csv"));
        matrices << std::setprecision(17) << "frame,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
        for (std::size_t frame = 0; frame < a.proposed.size(); ++frame) {
            matrices << frame;
            for (auto v : a.proposed[frame])
                matrices << ',' << v;
            matrices << '\n';
        }
        finish(matrices);
    }
    poses << std::setprecision(17) << "frame,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
    for (std::size_t i = 0; i < run.diagnostic_poses.size(); ++i) {
        poses << i;
        for (auto v : run.diagnostic_poses[i])
            poses << ',' << v;
        poses << '\n';
    }
    claims << std::setprecision(17) << "edge,claim,ax,ay,bx,by,seen_attempts,estimated_symmetric_error_px\n";
    edge_table
        << std::setprecision(17)
        << "edge,source,target,pair_supported,eligible,protected,claims,inliers,p95,hull_source,hull_target,"
           "visualization\n";
    std::size_t drawn_pixels = 0, pair_images = 0;
    for (std::size_t i = 0; i < run.initial.edges.size(); ++i) {
        const auto &e = run.initial.edges[i];
        const auto estimated = model(run.diagnostic_poses, e);
        const auto audit = audit_alignment_model(e.claims, estimated, images[e.source].width,
                                                 images[e.source].height, images[e.target].width,
                                                 images[e.target].height, config.graph.inlier_threshold);
        std::vector<CorrespondenceLine> lines;
        for (std::size_t j = 0; j < e.claims.size(); ++j) {
            const auto &p = e.claims[j];
            claims << i << ',' << j << ',' << p.points.left.x << ',' << p.points.left.y << ','
                   << p.points.right.x << ',' << p.points.right.y << ',' << unsigned(p.seen_attempts) << ',';
            if (std::isfinite(audit.errors[j]))
                claims << audit.errors[j];
            else
                claims << "inf";
            claims << '\n';
            const auto assessment =
                !audit.model_available                                 ? LineAssessment::Unknown
                : audit.errors[j] <= config.graph.inlier_threshold     ? LineAssessment::Consistent
                : audit.errors[j] <= 2 * config.graph.inlier_threshold ? LineAssessment::Borderline
                                                                       : LineAssessment::Inconsistent;
            lines.push_back({std::size_t(std::llround(p.points.left.x)),
                             std::size_t(std::llround(p.points.left.y)),
                             std::size_t(std::llround(p.points.right.x)),
                             std::size_t(std::llround(p.points.right.y)), assessment});
        }
        const auto canvas = checked_area(images[e.source].width + 24 + images[e.target].width,
                                         std::max(images[e.source].height, images[e.target].height));
        std::string_view visual = "no_claims";
        if (!lines.empty()) {
            visual = "visualization_budget";
            const auto w =
                std::max<std::size_t>(1680, images[e.source].width + 24 + images[e.target].width + 48);
            const auto h = std::max(images[e.source].height, images[e.target].height) + 224;
            const auto annotated = checked_area(w, h);
            if (canvas <= 24000000 && annotated <= 24000000 && drawn_pixels + annotated <= 128000000) {
                using namespace detail::raster;
                const auto matches = correspondence_image(images[e.source], images[e.target], lines);
                Canvas sheet(w, h);
                sheet.rectangle(0, 0, w, 120, ink);
                sheet.text(24, 20,
                           "F" + std::to_string(e.source) + " TO F" + std::to_string(e.target) +
                               " / ESTIMATED REPROJECTION",
                           3, white);
                std::ostringstream legend;
                legend << std::fixed << std::setprecision(2) << "GREEN <= " << config.graph.inlier_threshold
                       << " PX / YELLOW <= " << 2 * config.graph.inlier_threshold
                       << " PX / RED LARGER / CYAN NO MODEL";
                sheet.text(24, 70, legend.str(), 2, white);
                sheet.fit(matches, 24, 144, w - 48, matches.height);
                sheet.text(
                    24, matches.height + 178,
                    "ALL COMMON CLAIMS / SUPPORT OF AN ESTIMATE IS NOT GROUND TRUTH OR FINAL CONFIDENCE", 2,
                    muted);
                sheet.save(output / "pairs" /
                           ("F" + std::to_string(e.source) + "-F" + std::to_string(e.target) + ".png"));
                drawn_pixels += annotated;
                ++pair_images;
                visual = "written";
            }
        }
        edge_table << i << ',' << e.source << ',' << e.target << ',' << e.mandatory_pair_gates_passed << ','
                   << (i < run.initial.graph.eligible_edges.size()
                           ? unsigned(run.initial.graph.eligible_edges[i])
                           : 0)
                   << ',' << (i < run.protected_edges.size() ? unsigned(run.protected_edges[i]) : 0) << ','
                   << e.claims.size() << ',' << audit.inliers << ',' << audit.p95_error << ','
                   << audit.hull_left << ',' << audit.hull_right << ',' << visual << '\n';
    }
    json << "],\"pair_images_written\":" << pair_images
         << ",\"line_colours_are_reference_errors\":false,\"line_colours_mean\":\"estimated-model support "
            "only; green "
            "<= threshold, yellow <= twice threshold, red larger; cyan no model\"}\n";
    finish(json);
    finish(poses);
    finish(claims);
    finish(edge_table);
    using namespace detail::raster;
    const auto rows = (n + 2) / 3;
    Canvas sheet(1800, 250 + rows * 310);
    sheet.rectangle(0, 0, 1800, 120, ink);
    sheet.text(24, 20, "SERIES GEOMETRY / ORDINARY RGB INPUT", 3, white);
    sheet.text(24, 70, "ESTIMATES AND GUARDED UPDATES / NO REFERENCE MATRIX / NOT A FINAL PANORAMA", 2,
               white);
    for (std::size_t i = 0; i < n; ++i) {
        const auto x = 24 + (i % 3) * 592, y = 144 + (i / 3) * 310;
        sheet.text(x, y,
                   "F" + std::to_string(i) + " / " + std::to_string(images[i].width) + " X " +
                       std::to_string(images[i].height),
                   2);
        sheet.fit(images[i], x, y + 30, 552, 250);
    }
    std::string label(run.status);
    std::replace(label.begin(), label.end(), '_', ' ');
    sheet.text(24, rows * 310 + 160, label, 2);
    sheet.text(24, rows * 310 + 194,
               "PAIR COLOURS SUPPORT AN ESTIMATE / THEY ARE NOT GROUND TRUTH OR CALIBRATED CONFIDENCE", 2,
               muted);
    sheet.save(output / "overview.png");
}
} // namespace panorama
