#include "evidence.hpp"
#include "pair_support.hpp"
#include "panorama/series_direct_refinement.hpp"
#include "panorama/series_grid_matching.hpp"
#include "panorama/series_validation.hpp"
#include "series_fixtures.hpp"
#include "series_update_evidence.hpp"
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
using namespace verification;
namespace fs = std::filesystem;
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
std::vector<std::vector<double>> numeric_csv(const fs::path &path, std::string_view header, std::size_t columns,
                                             std::size_t maximum_rows = 10000) {
    std::ifstream input(path);
    std::string line;
    require(bool(std::getline(input, line)) && line == header,
            "Unexpected replay schema (evaluation columns forbidden)");
    std::vector<std::vector<double>> rows;
    while (std::getline(input, line)) {
        std::vector<double> row;
        std::istringstream stream(line);
        std::string cell;
        while (std::getline(stream, cell, ',')) {
            std::size_t consumed = 0;
            const double value = std::stod(cell, &consumed);
            require(consumed == cell.size() && std::isfinite(value), "Invalid numeric replay cell");
            row.push_back(value);
        }
        require(row.size() == columns && rows.size() < maximum_rows, "Invalid replay CSV dimensions");
        rows.push_back(std::move(row));
    }
    require(input.eof(), "Cannot finish reading replay CSV");
    return rows;
}
ReferenceHomography product(const ReferenceHomography &a, const ReferenceHomography &b) {
    std::array<long double, 9> values{};
    long double scale = 0;
    for (std::size_t r = 0; r < 3; ++r)
        for (std::size_t c = 0; c < 3; ++c) {
            for (std::size_t k = 0; k < 3; ++k)
                values[3 * r + c] += static_cast<long double>(a[3 * r + k]) * b[3 * k + c];
            scale = std::max(scale, std::abs(values[3 * r + c]));
        }
    require(scale > 0, "Invalid evaluation matrix");
    ReferenceHomography out;
    for (std::size_t i = 0; i < 9; ++i)
        out[i] = double(values[i] / scale);
    return out;
}
std::pair<double, RgbImage> evaluate(const RgbImage &source, const Homography &actual,
                                     const ReferenceHomography &expected, const RgbImage &target) {
    auto overlay = source;
    for (auto &v : overlay.pixels)
        v = std::uint8_t(.45 * v + .55 * 110);
    const auto inverse = inverse_reference_homography(actual);
    std::vector<double> errors;
    for (std::size_t y = 16; y + 16 < source.height; y += 32)
        for (std::size_t x = 16; x + 16 < source.width; x += 32) {
            const long double w =
                static_cast<long double>(expected[6]) * x + static_cast<long double>(expected[7]) * y + expected[8];
            require(std::abs(w) > 1e-18L, "Unbounded evaluation projection");
            const double qx = double(
                (static_cast<long double>(expected[0]) * x + static_cast<long double>(expected[1]) * y + expected[2]) /
                w);
            const double qy = double(
                (static_cast<long double>(expected[3]) * x + static_cast<long double>(expected[4]) * y + expected[5]) /
                w);
            if (qx < 0 || qy < 0 || qx > target.width - 1 || qy > target.height - 1)
                continue;
            const double error = reference_transfer_error(actual, inverse, x, y, qx, qy);
            errors.push_back(error);
            const std::array<double, 3> colour = error <= 3   ? std::array<double, 3>{30, 190, 90}
                                                 : error <= 6 ? std::array<double, 3>{235, 185, 30}
                                                              : std::array<double, 3>{235, 50, 45};
            for (std::size_t yy = y - 16; yy < y + 16; ++yy)
                for (std::size_t xx = x - 16; xx < x + 16; ++xx)
                    for (std::size_t c = 0; c < 3; ++c)
                        overlay.pixels[3 * (yy * source.width + xx) + c] =
                            std::uint8_t(.45 * source.pixels[3 * (yy * source.width + xx) + c] + .55 * colour[c]);
        }
    require(errors.size() >= 8, "Insufficient evaluation coverage");
    std::sort(errors.begin(), errors.end());
    return {errors[std::size_t(.95 * (errors.size() - 1))], std::move(overlay)};
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc >= 4 && argc <= 7, "Usage: panorama_replay_series_grid ESTIMATED_RUN RAW_SERIES_DATA OUTPUT "
                                        "[--robust-grid] [--guard] [--direct]");
        SeriesGridConfig grid_config;
        bool use_guard = false, use_direct = false;
        for (int i = 4; i < argc; ++i) {
            const std::string_view flag = argv[i];
            if (flag == "--robust-grid" && !grid_config.check_pair_geometry)
                grid_config.check_pair_geometry = true;
            else if (flag == "--guard" && !use_guard)
                use_guard = true;
            else if (flag == "--direct" && !use_direct)
                use_direct = true;
            else
                throw std::invalid_argument("Unknown or repeated grid replay option");
        }
        const fs::path input = argv[1], data = argv[2];
        constexpr std::array<std::size_t, 6> order{3, 0, 5, 1, 4, 2};
        const auto out =
            fs::path(argv[3]) / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(out);
        std::ofstream provenance(out / "input-provenance.txt");
        provenance << "Development replay only. Original matching/graph is not recomputed.\n"
                   << "No evaluation columns allowed in estimated-pose or edge CSV inputs.\n"
                   << "robust_grid=" << grid_config.check_pair_geometry << " guard=" << use_guard
                   << " direct_after_grid=" << use_direct << '\n';
        for (const auto name : {"refined-estimated-poses.csv", "edges.csv"})
            provenance << name << ' ' << file_sha256(input / name) << '\n';
        std::vector<RgbImage> images;
        std::vector<SeriesFrame> frames;
        std::vector<Homography> initial;
        const auto pose_rows =
            numeric_csv(input / "refined-estimated-poses.csv", "frame,h0,h1,h2,h3,h4,h5,h6,h7,h8", 10);
        require(pose_rows.size() == 6, "Expected the pinned six-view development input");
        for (std::size_t i = 0; i < 6; ++i) {
            require(pose_rows[i][0] == i, "Unordered replay pose rows");
            Homography h;
            std::copy_n(pose_rows[i].begin() + 1, 9, h.begin());
            initial.push_back(h);
            images.push_back(read_rgb8(input / ("F" + std::to_string(i) + ".png")));
            const auto &fixture = series_fixtures[order[i]];
            require(file_sha256(data / fixture.file) == fixture.sha256, "Raw series image hash changed");
            const auto original = read_ppm(data / fixture.file);
            require(images.back().width == original.width && images.back().height == original.height &&
                        images.back().pixels == original.pixels,
                    "Replay PNG does not contain the pinned original RGB samples");
            provenance << "F" << i << ".png " << file_sha256(input / ("F" + std::to_string(i) + ".png")) << '\n';
            frames.push_back({images.back().width, images.back().height});
        }
        require(initial[0] == identity_homography, "Expected fixed input reference F0");
        std::vector<SeriesEdge> edges;
        std::vector<std::uint8_t> eligible;
        std::vector<std::uint8_t> protected_edges;
        const auto edge_rows = numeric_csv(input / "edges.csv",
                                           "edge,source,target,pair_accepted,priority,claims,direct_inliers,eligible,"
                                           "compatible,tree,cycle_p95,path_inliers",
                                           12);
        for (const auto &row : edge_rows) {
            require(row[0] == edges.size() && row[1] >= 0 && row[1] < 6 && std::floor(row[1]) == row[1] &&
                        row[2] >= 0 && row[2] < 6 && std::floor(row[2]) == row[2] && (row[3] == 0 || row[3] == 1) &&
                        (row[7] == 0 || row[7] == 1),
                    "Invalid replay edge indices or flags");
            SeriesEdge e;
            e.source = std::size_t(row[1]);
            e.target = std::size_t(row[2]);
            e.mandatory_pair_gates_passed = row[3] == 1;
            edges.push_back(e);
            eligible.push_back(std::uint8_t(row[7]));
            require(row[8] == 0 || row[8] == 1, "Invalid protected edge flag");
            protected_edges.push_back(std::uint8_t(row[8]));
        }
        if (use_guard) {
            const auto rows =
                numeric_csv(input / "pre-ransac-common.csv", "edge,claim,ax,ay,bx,by,seen_attempts", 7, 100000);
            for (const auto &row : rows) {
                require(row[0] >= 0 && row[0] < edges.size() && std::floor(row[0]) == row[0] && row[6] >= 0 &&
                            row[6] <= 255 && std::floor(row[6]) == row[6],
                        "Invalid raw common claim metadata");
                auto &edge = edges[std::size_t(row[0])];
                require(row[1] == edge.claims.size(), "Raw common claims were pruned or reordered");
                edge.claims.push_back({{{row[2], row[3]}, {row[4], row[5]}}, std::uint8_t(row[6])});
            }
            for (std::size_t i = 0; i < edges.size(); ++i)
                require(edges[i].claims.size() == edge_rows[i][5], "Raw common pool count changed");
            provenance << "pre-ransac-common.csv " << file_sha256(input / "pre-ransac-common.csv") << '\n';
        }
        std::cout << out << std::endl;
        auto poses = initial;
        SeriesGridMatches last_grid;
        std::ofstream observations(out / "grid-observations.csv"), estimates(out / "estimated-poses.csv");
        std::ofstream geometry(out / "grid-geometry.csv");
        geometry << std::setprecision(17) << "round,edge,accepted,inliers,ratio,p95,stability_drift,reason\n";
        observations << std::setprecision(17)
                     << "round,edge,source,target,location,ax,ay,predicted_bx,predicted_by,bx,by,tensor,distance,"
                        "backward_distance,roundtrip,displacement,image_accepted,accepted,decision\n";
        estimates << std::setprecision(17) << "round,frame,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
        for (std::size_t round = 0; round < 3; ++round) {
            auto grid = match_series_grid(images, poses, edges, eligible, grid_config);
            for (std::size_t edge = 0; edge < grid.geometry.size(); ++edge) {
                const auto &g = grid.geometry[edge];
                geometry << round << ',' << edge << ',' << g.accepted << ',' << g.inlier_count << ',' << g.inlier_ratio
                         << ',' << g.p95_error << ',' << g.support_drift_p95 << ',';
                for (auto reason : g.rejection_reasons)
                    geometry << reason << ';';
                geometry << '\n';
            }
            for (const auto &o : grid.observations)
                observations << round << ',' << o.edge << ',' << o.source << ',' << o.target << ',' << o.location << ','
                             << o.original.x << ',' << o.original.y << ',' << o.predicted.x << ',' << o.predicted.y
                             << ',' << o.matched.x << ',' << o.matched.y << ',' << o.tensor_ratio << ',' << o.distance
                             << ',' << o.backward_distance << ',' << o.roundtrip << ',' << o.displacement << ','
                             << o.image_accepted << ',' << o.accepted << ',' << o.decision << '\n';
            const auto refined = refine_series_projective(frames, grid.matches, poses, 0);
            require(refined.proposed.size() == 6, "Grid fitting lost a frame");
            poses = refined.proposed;
            for (std::size_t i = 0; i < poses.size(); ++i) {
                estimates << round << ',' << i;
                for (auto v : poses[i])
                    estimates << ',' << v;
                estimates << '\n';
            }
            std::cout << "Grid round " << round << ": " << grid.matches.size() << '/' << grid.observations.size()
                      << " fitting proposals, " << refined.status << ' ' << refined.initial_cost << " -> "
                      << refined.final_cost << std::endl;
            last_grid = std::move(grid);
        }
        const auto grid_seed = poses;
        SeriesDirectRefinement direct;
        if (use_direct) {
            direct = refine_series_direct(images, edges, eligible, poses);
            poses = direct.fit.proposed;
            std::ofstream samples(out / "direct-samples.csv"), trace(out / "direct-steps.csv"),
                matrices(out / "direct-estimated-poses.csv");
            samples << std::setprecision(17)
                    << "edge,source,target,x,y,selected,distance_before,distance_after,source_stddev,target_stddev_"
                       "before,target_stddev_after,decision\n";
            for (const auto &s : direct.samples)
                samples << s.edge << ',' << s.source << ',' << s.target << ',' << s.centre.x << ',' << s.centre.y << ','
                        << s.selected << ',' << s.distance_before << ',' << s.distance_after << ',' << s.source_stddev
                        << ',' << s.target_stddev_before << ',' << s.target_stddev_after << ',' << s.decision << '\n';
            trace << std::setprecision(17) << "iteration,trial,damping,cost,increment,accepted\n";
            for (const auto &s : direct.fit.steps)
                trace << s.iteration << ',' << s.damping_trial << ',' << s.damping << ',' << s.cost << ','
                      << s.increment << ',' << s.accepted << '\n';
            matrices << std::setprecision(17) << "frame,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
            for (std::size_t i = 0; i < poses.size(); ++i) {
                matrices << i;
                for (auto v : poses[i])
                    matrices << ',' << v;
                matrices << '\n';
            }
            samples.flush();
            trace.flush();
            matrices.flush();
            require(bool(samples) && bool(trace) && bool(matrices), "Cannot save fixed direct fitting evidence");
            std::cout << "Direct projective fit: " << direct.fit.status << ", frozen patches=" << direct.fit.matches
                      << ", cost " << direct.fit.initial_cost << " -> " << direct.fit.final_cost
                      << ", steps=" << direct.fit.accepted_steps << std::endl;
        }
        SeriesGraph graph;
        graph.eligible_edges = eligible;
        SeriesPoseHypothesis proposal;
        proposal.to_reference = poses;
        SeriesPoseHypothesis baseline;
        baseline.to_reference = initial;
        graph.hypotheses = use_guard ? std::vector<SeriesPoseHypothesis>{baseline, proposal}
                                     : std::vector<SeriesPoseHypothesis>{proposal};
        const auto evidence = evaluate_series_images(images, edges, graph);
        if (use_guard) {
            const auto guard = assess_series_update(frames, edges, eligible, protected_edges, initial, poses, evidence);
            save_series_update_evidence(out, images, edges, evidence, guard);
            std::cout << "Image/raw update guard: " << guard.status << ", adoptable=" << guard.adoptable_update
                      << std::endl;
        }
        std::ofstream image_check(out / "fixed-image-validation.csv");
        image_check << std::setprecision(17) << "edge,measured,median,p95\n";
        for (std::size_t i = 0; i < edges.size(); ++i) {
            const auto &e = evidence.hypotheses[use_guard ? 1 : 0][i];
            image_check << i << ',' << e.measured << ',' << e.median << ',' << e.p95 << '\n';
        }
        observations.flush();
        estimates.flush();
        image_check.flush();
        provenance.flush();
        geometry.flush();
        require(bool(observations) && bool(estimates) && bool(image_check) && bool(provenance) && bool(geometry),
                "Cannot save estimation evidence");
        // All fitting is complete. Evaluation files are first opened BELOW.
        std::array<ReferenceHomography, 6> truth;
        truth[0] = identity_homography;
        for (std::size_t i = 1; i < 6; ++i) {
            require(file_sha256(data / series_fixtures[i].from_first) == series_fixtures[i].from_first_sha256,
                    "Evaluation fixture hash changed");
            truth[i] = read_reference_homography(data / series_fixtures[i].from_first);
        }
        for (std::size_t edge = 0; edge < edges.size(); ++edge) {
            const auto &e = edges[edge];
            if (e.source != 0 || e.target != 2)
                continue;
            const auto expected = product(truth[order[e.target]], inverse_reference_homography(truth[order[e.source]]));
            const auto inverse = inverse_reference_homography(expected);
            std::vector<CorrespondenceLine> lines;
            std::ofstream table(out / "accepted-F0-F2.csv");
            table << std::setprecision(17) << "ax,ay,bx,by,reference_error_evaluation_only\n";
            for (const auto &o : last_grid.observations)
                if (o.edge == edge && o.source == e.source && o.accepted) {
                    const double error = reference_transfer_error(expected, inverse, o.original.x, o.original.y,
                                                                  o.matched.x, o.matched.y);
                    table << o.original.x << ',' << o.original.y << ',' << o.matched.x << ',' << o.matched.y << ','
                          << error << '\n';
                    lines.push_back({std::size_t(std::llround(o.original.x)), std::size_t(std::llround(o.original.y)),
                                     std::size_t(std::llround(o.matched.x)), std::size_t(std::llround(o.matched.y)),
                                     error_assessment(error)});
                }
            write_rgb_png(out / "accepted-F0-F2.png", correspondence_image(images[e.source], images[e.target], lines));
            const std::vector<MatchEvidencePanel> accepted{
                {"ALL ACCEPTED FORWARD GRID MATCHES / F0 TO F2", out / "accepted-F0-F2.png"}};
            render_match_sheet(out / "matches.png", accepted,
                               use_direct ? "GRID SEED MATCHES / BEFORE DIRECT FIT"
                                          : "DENSE GRID / BIDIRECTIONAL IMAGE CHECK",
                               "REFERENCE COLOURS FOR EVALUATION ONLY / ALL ACCEPTED MATCHES REMAIN VISIBLE",
                               "OWN CPP GRID AND PATCH SEARCH / NO REFERENCE IN FITTING / NOT A FINAL PANORAMA.");
            table.flush();
            require(bool(table), "Cannot save accepted grid match evaluation");
        }
        std::ofstream evaluation(out / "reference-evaluation.csv");
        evaluation << std::setprecision(17)
                   << (use_direct ? "frame,point_seed_p95,grid_seed_p95,direct_p95\n" : "frame,before_p95,after_p95\n");
        std::vector<double> errors;
        std::vector<double> grid_errors;
        std::vector<MatchEvidencePanel> panels;
        for (std::size_t i = 0; i < 6; ++i) {
            const auto expected = product(truth[order[0]], inverse_reference_homography(truth[order[i]]));
            const auto before = evaluate(images[i], initial[i], expected, images[0]);
            const auto after = evaluate(images[i], poses[i], expected, images[0]);
            auto display_before = before;
            if (use_direct)
                display_before = evaluate(images[i], grid_seed[i], expected, images[0]);
            errors.push_back(after.first);
            grid_errors.push_back(display_before.first);
            evaluation << i << ',' << before.first << ',';
            if (use_direct)
                evaluation << display_before.first << ',';
            evaluation << after.first << '\n';
            std::cout << "Evaluation only F" << i << ": " << before.first << " -> " << after.first << std::endl;
            if (i == 2) {
                write_rgb_png(out / "before.png", display_before.second);
                write_rgb_png(out / "after.png", after.second);
                panels = {
                    {use_direct ? "BEFORE / BIDIRECTIONAL GRID SEED" : "BEFORE / JOINT POINT FIT", out / "before.png"},
                    {use_direct ? "AFTER / DIRECT PROJECTIVE PATCH FIT" : "AFTER / BIDIRECTIONAL GRID FIT",
                     out / "after.png"}};
            }
        }
        if (use_direct) {
            const auto a = read_rgb8(out / "before.png"), b = read_rgb8(out / "after.png");
            require(a.width == b.width && a.height == b.height, "Direct comparison dimensions differ");
            RgbImage pair{a.width + b.width + 24, a.height,
                          std::vector<std::uint8_t>(3 * (a.width + b.width + 24) * a.height, 235)};
            for (std::size_t y = 0; y < a.height; ++y) {
                std::copy_n(a.pixels.begin() + 3 * y * a.width, 3 * a.width, pair.pixels.begin() + 3 * y * pair.width);
                std::copy_n(b.pixels.begin() + 3 * y * b.width, 3 * b.width,
                            pair.pixels.begin() + 3 * (y * pair.width + a.width + 24));
            }
            write_rgb_png(out / "comparison-body.png", pair);
            std::ostringstream caption;
            caption << std::fixed << std::setprecision(2) << "F2 / GRID P95 " << grid_errors[2]
                    << " PX LEFT / DIRECT P95 " << errors[2] << " PX RIGHT";
            panels = {{caption.str(), out / "comparison-body.png"}};
        }
        render_region_sheet(out / "comparison.png", panels,
                            use_direct ? "DIRECT PATCH FIT / REAL SIX VIEW DEVELOPMENT SERIES"
                                       : "GRID FITTING / REAL SIX VIEW DEVELOPMENT SERIES",
                            "GREEN <=3 PX / YELLOW <=6 PX / RED >6 PX / GREY NO COMMON OBSERVATION",
                            "REFERENCE OPENED AFTER FITTING / PROPOSAL ONLY / NO FINAL PANORAMA OR TRAINING");
        const auto worst = *std::max_element(errors.begin(), errors.end());
        std::ofstream report(out / "verification.json");
        report << std::setprecision(17)
               << "{\"proposal_only\":true,\"reference_in_estimation\":false,\"graph_recomputed\":false,\"training_"
                  "run\":false,\"final_panorama_written\":false,\"limit_px\":6,\"worst_p95\":"
               << worst << ",\"accuracy_margin_passed\":" << (worst < 6 ? "true" : "false")
               << ",\"direct_fit\":" << (use_direct ? "true" : "false") << ",\"direct_status\":\"" << direct.fit.status
               << "\",\"direct_initial_cost\":" << direct.fit.initial_cost
               << ",\"direct_final_cost\":" << direct.fit.final_cost
               << ",\"direct_frozen_patches\":" << direct.fit.matches << ",\"display_before\":\""
               << (use_direct ? "grid_seed" : "point_seed")
               << "\",\"display_before_worst_p95\":" << *std::max_element(grid_errors.begin(), grid_errors.end())
               << "}\n";
        evaluation.flush();
        report.flush();
        require(bool(evaluation) && bool(report), "Cannot save post-hoc evaluation");
        return worst < 6 ? 0 : 1;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
