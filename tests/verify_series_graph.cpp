#include "evidence.hpp"
#include "pair_support.hpp"
#include "panorama/series_graph.hpp"
#include "panorama/series_match_refinement.hpp"
#include "panorama/series_refinement.hpp"
#include "panorama/series_validation.hpp"
#include "series_fixtures.hpp"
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
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
ReferenceHomography product(const ReferenceHomography &a, const ReferenceHomography &b) {
    ReferenceHomography out{};
    long double maximum = 0;
    std::array<long double, 9> values{};
    for (std::size_t r = 0; r < 3; ++r)
        for (std::size_t c = 0; c < 3; ++c) {
            for (std::size_t k = 0; k < 3; ++k)
                values[3 * r + c] += static_cast<long double>(a[3 * r + k]) * b[3 * k + c];
            maximum = std::max(maximum, std::abs(values[3 * r + c]));
        }
    require(maximum > 0, "Zero evaluation matrix product");
    for (std::size_t i = 0; i < 9; ++i)
        out[i] = static_cast<double>(values[i] / maximum);
    return out;
}
Point2d evaluation_project(const ReferenceHomography &h, double x, double y) {
    const long double w = static_cast<long double>(h[6]) * x + static_cast<long double>(h[7]) * y + h[8];
    require(std::abs(w) > 1e-18L, "Unbounded evaluation point");
    return {double((static_cast<long double>(h[0]) * x + static_cast<long double>(h[1]) * y + h[2]) / w),
            double((static_cast<long double>(h[3]) * x + static_cast<long double>(h[4]) * y + h[5]) / w)};
}
double percentile(std::vector<double> values, double q) {
    if (values.empty())
        return -1;
    std::sort(values.begin(), values.end());
    return values[static_cast<std::size_t>(std::floor(q * (values.size() - 1)))];
}
double grid_error(const Homography &actual, const ReferenceHomography &expected, SeriesFrame from, SeriesFrame to) {
    const auto inverse = inverse_reference_homography(actual);
    std::vector<double> errors;
    for (std::size_t y = 16; y + 16 < from.height; y += 32)
        for (std::size_t x = 16; x + 16 < from.width; x += 32) {
            const auto q = evaluation_project(expected, x, y);
            if (q.x >= 0 && q.y >= 0 && q.x <= to.width - 1 && q.y <= to.height - 1)
                errors.push_back(reference_transfer_error(actual, inverse, x, y, q.x, q.y));
        }
    require(errors.size() >= 8, "Insufficient visible reference grid for a retained series frame");
    return percentile(errors, .95);
}
RgbImage error_overlay(const RgbImage &source, const Homography &actual, const ReferenceHomography &expected,
                       SeriesFrame target) {
    auto output = source;
    for (auto &v : output.pixels)
        v = static_cast<std::uint8_t>(.45 * v + .55 * 110);
    const auto inverse = inverse_reference_homography(actual);
    for (std::size_t y = 16; y + 16 < source.height; y += 32)
        for (std::size_t x = 16; x + 16 < source.width; x += 32) {
            const auto q = evaluation_project(expected, x, y);
            if (q.x < 0 || q.y < 0 || q.x > target.width - 1 || q.y > target.height - 1)
                continue;
            const auto error = reference_transfer_error(actual, inverse, x, y, q.x, q.y);
            const std::array<double, 3> colour = error <= 3   ? std::array<double, 3>{30, 190, 90}
                                                 : error <= 6 ? std::array<double, 3>{235, 185, 30}
                                                              : std::array<double, 3>{235, 50, 45};
            for (std::size_t yy = y - 16; yy < y + 16; ++yy)
                for (std::size_t xx = x - 16; xx < x + 16; ++xx)
                    for (std::size_t c = 0; c < 3; ++c)
                        output.pixels[3 * (yy * source.width + xx) + c] = static_cast<std::uint8_t>(
                            .45 * source.pixels[3 * (yy * source.width + xx) + c] + .55 * colour[c]);
        }
    return output;
}
void scalar(std::ostream &out, double v) {
    if (std::isfinite(v))
        out << v;
    else
        out << "null";
}
RgbImage side_by_side(const RgbImage &a, const RgbImage &b) {
    require(a.width == b.width && a.height == b.height, "Comparison image dimensions differ");
    RgbImage out{2 * a.width, a.height, std::vector<std::uint8_t>(6 * a.width * a.height)};
    for (std::size_t y = 0; y < a.height; ++y) {
        std::copy_n(a.pixels.begin() + 3 * y * a.width, 3 * a.width, out.pixels.begin() + 3 * y * out.width);
        std::copy_n(b.pixels.begin() + 3 * y * b.width, 3 * b.width,
                    out.pixels.begin() + 3 * (y * out.width + a.width));
    }
    return out;
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 3, "Usage: panorama_verify_series_graph SERIES_DATA OUTPUT");
        const fs::path data = argv[1], output = argv[2];
        const auto run =
            output / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(run / "pairs");
        require(series_fixtures.size() == 6, "Expected the pinned six-view development series");
        constexpr std::array<std::size_t, 6> order{3, 0, 5, 1, 4, 2};
        std::vector<RgbImage> images;
        std::vector<fs::path> frame_paths;
        for (auto i : order) {
            const auto &f = series_fixtures[i];
            require(file_sha256(data / f.file) == f.sha256, "Series image hash changed");
            images.push_back(read_ppm(data / f.file));
            const auto path = run / ("F" + std::to_string(images.size() - 1) + ".png");
            write_rgb_png(path, images.back());
            frame_paths.push_back(path);
        }
        std::cout << run << std::endl;
        // Evaluation matrices have not been read. The estimator sees only RGB.
        const auto alignment = align_series_geometry(images, {}, {}, [&](auto done, auto total, const SeriesEdge &e) {
            std::cout << done << '/' << total << " F" << e.source << " -> F" << e.target
                      << " pair_accepted=" << e.mandatory_pair_gates_passed << " claims=" << e.claims.size()
                      << std::endl;
        });
        const auto &graph = alignment.graph;
        // Raw common evidence, saved BEFORE opening any evaluation matrix.
        std::ofstream raw_common(run / "pre-ransac-common.csv");
        raw_common << std::setprecision(17) << "edge,claim,ax,ay,bx,by,seen_attempts\n";
        for (std::size_t edge = 0; edge < alignment.edges.size(); ++edge)
            for (std::size_t claim = 0; claim < alignment.edges[edge].claims.size(); ++claim) {
                const auto &p = alignment.edges[edge].claims[claim];
                raw_common << edge << ',' << claim << ',' << p.points.left.x << ',' << p.points.left.y << ','
                           << p.points.right.x << ',' << p.points.right.y << ',' << unsigned(p.seen_attempts) << '\n';
            }
        raw_common.flush();
        require(bool(raw_common), "Cannot save immutable pre-RANSAC common evidence");
        const auto pixel_evidence = evaluate_series_images(images, alignment.edges, graph);
        std::ofstream pixel_table(run / "fixed-image-validation.csv");
        pixel_table << std::setprecision(17) << "hypothesis,edge,measured,median,p95\n";
        for (std::size_t i = 0; i < pixel_evidence.hypotheses.size(); ++i)
            for (std::size_t e = 0; e < pixel_evidence.hypotheses[i].size(); ++e) {
                const auto &v = pixel_evidence.hypotheses[i][e];
                pixel_table << i << ',' << e << ',' << v.measured << ',' << v.median << ',' << v.p95 << '\n';
            }
        pixel_table.flush();
        require(bool(pixel_table), "Cannot save independent fixed-image checks");
        const auto *best = graph.hypotheses.empty() ? nullptr : &graph.hypotheses.at(graph.selected_hypothesis);
        SeriesRefinement refined;
        std::vector<Homography> image_refined_poses;
        if (best) {
            const auto fitting = collect_series_fit_matches(alignment);
            refined = refine_series_projective(alignment.frames, fitting, best->to_reference, graph.reference);
            std::cout << "Joint fitting proposal: " << refined.status << " cost " << refined.initial_cost << " -> "
                      << refined.final_cost << ", steps " << refined.accepted_steps << std::endl;
            std::ofstream trace(run / "refinement-steps.csv"), estimated(run / "refined-estimated-poses.csv");
            trace << std::setprecision(17) << "iteration,trial,damping,cost,increment,accepted\n";
            for (const auto &s : refined.steps)
                trace << s.iteration << ',' << s.damping_trial << ',' << s.damping << ',' << s.cost << ','
                      << s.increment << ',' << s.accepted << '\n';
            estimated << std::setprecision(17) << "frame,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
            for (std::size_t i = 0; i < refined.proposed.size(); ++i) {
                estimated << i;
                for (auto v : refined.proposed[i])
                    estimated << ',' << v;
                estimated << '\n';
            }
            auto proposal_graph = graph;
            SeriesPoseHypothesis proposal;
            proposal.to_reference = refined.proposed;
            if (proposal.to_reference.size() == images.size()) {
                proposal_graph.hypotheses = {proposal};
                const auto evidence = evaluate_series_images(images, alignment.edges, proposal_graph);
                std::ofstream validation(run / "refined-fixed-image-validation.csv");
                validation << std::setprecision(17) << "edge,measured,median,p95\n";
                for (std::size_t i = 0; i < evidence.hypotheses[0].size(); ++i) {
                    const auto &e = evidence.hypotheses[0][i];
                    validation << i << ',' << e.measured << ',' << e.median << ',' << e.p95 << '\n';
                }
                validation.flush();
                require(bool(validation), "Cannot save refined fixed-image evidence");
            }
            trace.flush();
            estimated.flush();
            require(bool(trace) && bool(estimated), "Cannot save fitting proposal trace");
            // Fixed three-round fitting budget. Each image search starts at the
            // ORIGINAL observed target centre (radius <= 4px), never at a pose
            // prediction or at a previously moved point. No evaluation data read.
            image_refined_poses = refined.proposed;
            std::ofstream centres(run / "image-centre-refinement.csv"),
                alternating(run / "alternating-estimated-poses.csv"),
                alternating_trace(run / "alternating-refinement-steps.csv");
            centres << std::setprecision(17)
                    << "round,match,source,target,ax,ay,original_bx,original_by,proposed_bx,proposed_by,weight,before,"
                       "after,displacement\n";
            alternating << std::setprecision(17) << "round,frame,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
            alternating_trace << std::setprecision(17) << "round,iteration,trial,damping,cost,increment,accepted\n";
            for (std::size_t round = 0; round < 3; ++round) {
                const auto moved = refine_series_match_centres(images, image_refined_poses, fitting);
                for (std::size_t i = 0; i < fitting.size(); ++i) {
                    const auto &a = fitting[i];
                    const auto &b = moved.proposed[i];
                    centres << round << ',' << i << ',' << a.source << ',' << a.target << ',' << a.points.left.x << ','
                            << a.points.left.y << ',' << a.points.right.x << ',' << a.points.right.y << ','
                            << b.points.right.x << ',' << b.points.right.y << ',' << b.weight << ','
                            << moved.distance_before[i] << ',' << moved.distance_after[i] << ','
                            << moved.displacement[i] << '\n';
                }
                const auto proposal =
                    refine_series_projective(alignment.frames, moved.proposed, image_refined_poses, graph.reference);
                image_refined_poses = proposal.proposed;
                for (const auto &s : proposal.steps)
                    alternating_trace << round << ',' << s.iteration << ',' << s.damping_trial << ',' << s.damping
                                      << ',' << s.cost << ',' << s.increment << ',' << s.accepted << '\n';
                for (std::size_t i = 0; i < image_refined_poses.size(); ++i) {
                    alternating << round << ',' << i;
                    for (auto value : image_refined_poses[i])
                        alternating << ',' << value;
                    alternating << '\n';
                }
                std::cout << "Image/pose fitting round " << round << ": measured " << moved.measured << ", moved "
                          << moved.changed << ", cost " << proposal.initial_cost << " -> " << proposal.final_cost
                          << std::endl;
            }
            auto image_graph = graph;
            SeriesPoseHypothesis image_proposal;
            image_proposal.to_reference = image_refined_poses;
            image_graph.hypotheses = {image_proposal};
            const auto image_evidence = evaluate_series_images(images, alignment.edges, image_graph);
            std::ofstream image_validation(run / "alternating-fixed-image-validation.csv");
            image_validation << std::setprecision(17) << "edge,measured,median,p95\n";
            for (std::size_t i = 0; i < image_evidence.hypotheses[0].size(); ++i) {
                const auto &e = image_evidence.hypotheses[0][i];
                image_validation << i << ',' << e.measured << ',' << e.median << ',' << e.p95 << '\n';
            }
            centres.flush();
            alternating.flush();
            alternating_trace.flush();
            image_validation.flush();
            require(bool(centres) && bool(alternating) && bool(alternating_trace) && bool(image_validation),
                    "Cannot save image-driven proposal evidence");
        }
        // Evaluation only, AFTER all graph decisions have been made.
        std::array<ReferenceHomography, 6> truth;
        truth[0] = identity_homography;
        for (std::size_t i = 1; i < 6; ++i) {
            require(file_sha256(data / series_fixtures[i].from_first) == series_fixtures[i].from_first_sha256,
                    "Series evaluation homography hash changed");
            truth[i] = read_reference_homography(data / series_fixtures[i].from_first);
        }
        std::vector<double> refined_errors, image_refined_errors;
        if (refined.proposed.size() == images.size()) {
            std::ofstream evaluation(run / "refined-reference-evaluation.csv");
            evaluation << std::setprecision(17)
                       << "frame,initial_reference_p95,refined_reference_p95,image_refined_reference_p95\n";
            for (std::size_t i = 0; i < images.size(); ++i) {
                const auto expected =
                    product(truth[order[graph.reference]], inverse_reference_homography(truth[order[i]]));
                const auto before =
                    grid_error(best->to_reference[i], expected, alignment.frames[i], alignment.frames[graph.reference]);
                const auto after =
                    grid_error(refined.proposed[i], expected, alignment.frames[i], alignment.frames[graph.reference]);
                refined_errors.push_back(after);
                const auto image_after = grid_error(image_refined_poses[i], expected, alignment.frames[i],
                                                    alignment.frames[graph.reference]);
                image_refined_errors.push_back(image_after);
                evaluation << i << ',' << before << ',' << after << ',' << image_after << '\n';
                write_rgb_png(
                    run / ("F" + std::to_string(i) + "-image-refined-reference-error.png"),
                    error_overlay(images[i], image_refined_poses[i], expected, alignment.frames[graph.reference]));
                std::cout << "Evaluation only F" << i << " p95 " << before << " -> " << after << " -> " << image_after
                          << std::endl;
            }
            evaluation.flush();
            require(bool(evaluation), "Cannot save refined post-hoc evaluation");
        }
        std::vector<SeriesEvidenceEdge> drawn;
        std::ofstream edges(run / "edges.csv"), poses(run / "poses.csv"), hypotheses(run / "hypotheses.csv");
        std::ofstream models(run / "pair-models.csv"), fit_points(run / "fitting-matches.csv"),
            hypothesis_poses(run / "hypothesis-poses.csv");
        models << std::setprecision(17) << "edge,model_available,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
        fit_points << std::setprecision(17) << "edge,match,ax,ay,bx,by,sampling_priority\n";
        hypothesis_poses << std::setprecision(17) << "hypothesis,frame,h0,h1,h2,h3,h4,h5,h6,h7,h8,reference_grid_p95\n";
        edges << std::setprecision(17)
              << "edge,source,target,pair_accepted,priority,claims,direct_inliers,eligible,compatible,tree,cycle_p95,"
                 "path_inliers\n";
        for (std::size_t i = 0; i < alignment.edges.size(); ++i) {
            const auto &e = alignment.edges[i];
            models << i << ',' << bool(e.model);
            for (const auto v : e.model.value_or(Homography{}))
                models << ',' << v;
            models << '\n';
            const auto &pair = alignment.pairs[i];
            if (pair.accepted) {
                const auto &a = pair.attempts[pair.selected_attempt].alignment;
                const auto &stage = a.stages[a.final_stage];
                for (std::size_t j = 0; j < stage.matches.size(); ++j)
                    if (stage.geometry.inliers[j]) {
                        const auto &p = stage.matches[j];
                        fit_points << i << ',' << j << ',' << p.points.left.x << ',' << p.points.left.y << ','
                                   << p.points.right.x << ',' << p.points.right.y << ',' << p.sampling_priority << '\n';
                    }
            }
            const auto *audit = best ? &best->edge_audits[i] : nullptr;
            const bool tree =
                best && std::find(best->tree_edges.begin(), best->tree_edges.end(), i) != best->tree_edges.end();
            edges << i << ',' << e.source << ',' << e.target << ',' << e.mandatory_pair_gates_passed << ','
                  << e.proposal_priority << ',' << e.claims.size() << ',' << graph.direct_audits[i].inliers << ','
                  << unsigned(graph.eligible_edges[i]) << ',' << (audit && audit->compatible) << ',' << tree << ','
                  << (audit ? audit->cycle_drift_p95 : -1) << ',' << (audit ? audit->evidence.inliers : 0) << '\n';
            drawn.push_back({e.source, e.target, graph.eligible_edges[i] != 0, audit && audit->compatible, tree});
            const auto expected = product(truth[order[e.target]], inverse_reference_homography(truth[order[e.source]]));
            const auto back = inverse_reference_homography(expected);
            std::vector<CorrespondenceLine> lines;
            std::ofstream claims(run / "pairs" /
                                 ("F" + std::to_string(e.source) + "-F" + std::to_string(e.target) + ".csv"));
            claims << std::setprecision(17) << "claim,ax,ay,bx,by,reference_error_evaluation_only\n";
            for (std::size_t j = 0; j < e.claims.size(); ++j) {
                const auto &p = e.claims[j].points;
                const auto error = reference_transfer_error(expected, back, p.left.x, p.left.y, p.right.x, p.right.y);
                claims << j << ',' << p.left.x << ',' << p.left.y << ',' << p.right.x << ',' << p.right.y << ','
                       << error << '\n';
                lines.push_back({std::size_t(std::llround(p.left.x)), std::size_t(std::llround(p.left.y)),
                                 std::size_t(std::llround(p.right.x)), std::size_t(std::llround(p.right.y)),
                                 error_assessment(error)});
            }
            write_rgb_png(run / "pairs" / ("F" + std::to_string(e.source) + "-F" + std::to_string(e.target) + ".png"),
                          correspondence_image(images[e.source], images[e.target], lines));
        }
        poses << std::setprecision(17) << "frame,h0,h1,h2,h3,h4,h5,h6,h7,h8,reference_grid_p95\n";
        std::vector<double> pose_errors;
        if (best)
            for (std::size_t i = 0; i < images.size(); ++i) {
                const auto expected =
                    product(truth[order[graph.reference]], inverse_reference_homography(truth[order[i]]));
                const auto error =
                    grid_error(best->to_reference[i], expected, alignment.frames[i], alignment.frames[graph.reference]);
                pose_errors.push_back(error);
                write_rgb_png(
                    run / ("F" + std::to_string(i) + "-reference-error.png"),
                    error_overlay(images[i], best->to_reference[i], expected, alignment.frames[graph.reference]));
                poses << i;
                for (const auto v : best->to_reference[i])
                    poses << ',' << v;
                poses << ',' << error << '\n';
            }
        hypotheses << "hypothesis,compatible_edges,proposal_score,tree_edges\n";
        for (std::size_t i = 0; i < graph.hypotheses.size(); ++i) {
            const auto &h = graph.hypotheses[i];
            hypotheses << i << ',' << h.compatible_edges << ',' << h.proposal_score << ',';
            for (auto e : h.tree_edges)
                hypotheses << e << ' ';
            hypotheses << '\n';
            for (std::size_t frame = 0; frame < images.size(); ++frame) {
                const auto expected =
                    product(truth[order[graph.reference]], inverse_reference_homography(truth[order[frame]]));
                const auto error = grid_error(h.to_reference[frame], expected, alignment.frames[frame],
                                              alignment.frames[graph.reference]);
                hypothesis_poses << i << ',' << frame;
                for (const auto v : h.to_reference[frame])
                    hypothesis_poses << ',' << v;
                hypothesis_poses << ',' << error << '\n';
            }
        }
        render_series_graph(output / "graph.png", frame_paths, drawn, graph.reference, graph.status);
        const bool accuracy_passed =
            pose_errors.size() == 6 && *std::max_element(pose_errors.begin(), pose_errors.end()) < 6;
        if (!pose_errors.empty()) {
            const auto worst =
                std::size_t(std::max_element(pose_errors.begin(), pose_errors.end()) - pose_errors.begin());
            const std::vector<MatchEvidencePanel> panels{
                {"WORST FRAME / ORIGINAL INPUT F" + std::to_string(worst), frame_paths[worst]},
                {"REFERENCE ERROR / GREEN <=3 PX / YELLOW <=6 PX / RED >6 PX / GREY NOT EVALUATED",
                 run / ("F" + std::to_string(worst) + "-reference-error.png")}};
            render_region_sheet(output / "worst-frame-reference-error.png", panels,
                                "EVALUATION ONLY / GLOBAL POSE ERROR REMAINS VISIBLE",
                                "REFERENCE MATRICES LOADED AFTER ESTIMATION / NO REFERENCE IN PROCESSING",
                                "GRAPH SELF-CONSISTENCY DOES NOT PROVE PIXEL ACCURACY / NOT A FINAL PANORAMA.");
            if (!image_refined_errors.empty()) {
                std::size_t improved = 0;
                for (std::size_t i = 1; i < pose_errors.size(); ++i)
                    if (pose_errors[i] - image_refined_errors[i] >
                        pose_errors[improved] - image_refined_errors[improved])
                        improved = i;
                std::vector<MatchEvidencePanel> comparison;
                for (auto frame : {improved, worst}) {
                    const auto expected =
                        product(truth[order[graph.reference]], inverse_reference_homography(truth[order[frame]]));
                    const auto before = error_overlay(images[frame], best->to_reference[frame], expected,
                                                      alignment.frames[graph.reference]);
                    const auto after = error_overlay(images[frame], image_refined_poses[frame], expected,
                                                     alignment.frames[graph.reference]);
                    const auto path = run / ("F" + std::to_string(frame) + "-before-after.png");
                    write_rgb_png(path, side_by_side(before, after));
                    std::ostringstream caption;
                    caption << std::fixed << std::setprecision(2) << "F" << frame << " / BEFORE LEFT P95 "
                            << pose_errors[frame] << " PX / AFTER RIGHT P95 " << image_refined_errors[frame] << " PX";
                    comparison.push_back({caption.str(), path});
                }
                render_region_sheet(
                    output / "refinement-comparison.png", comparison,
                    "REAL SIX VIEW DEVELOPMENT SERIES / FITTING PROPOSAL ONLY",
                    "GREEN <=3 PX / YELLOW <=6 PX / RED >6 PX / GREY NO COMMON OBSERVATION",
                    "6 PX LIMIT STILL FAILED / REFERENCE USED ONLY FOR EVALUATION / NOT A FINAL PANORAMA.");
            }
        }
        std::ofstream report(run / "verification.json");
        report << std::setprecision(17) << "{\"status\":\""
               << (!graph.accepted   ? "failed_graph_decision"
                   : accuracy_passed ? "passed_initial_graph"
                                     : "failed_reference_accuracy")
               << "\",\"graph_status\":\"" << graph.status << "\",\"frames\":6,\"pairs\":" << alignment.edges.size()
               << ",\"reference\":" << graph.reference << ",\"hypotheses\":" << graph.hypotheses.size()
               << ",\"selected_hypothesis\":" << graph.selected_hypothesis
               << ",\"compatible_edges\":" << (best ? best->compatible_edges : 0)
               << ",\"cycle_rank\":" << graph.cycle_rank << ",\"bridge_edges\":" << graph.bridge_edges.size()
               << ",\"accuracy_margin_passed\":" << (accuracy_passed ? "true" : "false")
               << ",\"grid_accuracy_limit_px\":6,\"reference_in_processing\":false,"
                  "\"graph_layout_is_camera_trajectory\":false,\"full_360\":false,\"held_out_scene\":false,"
                  "\"training_run\":false,\"final_panorama_written\":false,\"reference_grid_p95\":[";
        for (std::size_t i = 0; i < pose_errors.size(); ++i) {
            if (i)
                report << ',';
            scalar(report, pose_errors[i]);
        }
        report << "],\"refinement_is_proposal_only\":true,\"refinement_initial_cost\":" << refined.initial_cost
               << ",\"refinement_final_cost\":" << refined.final_cost << ",\"refined_reference_grid_p95\":[";
        for (std::size_t i = 0; i < refined_errors.size(); ++i) {
            if (i)
                report << ',';
            scalar(report, refined_errors[i]);
        }
        report << "],\"image_refinement_is_proposal_only\":true,\"image_refinement_rounds\":3,"
                  "\"image_refined_reference_grid_p95\":[";
        for (std::size_t i = 0; i < image_refined_errors.size(); ++i) {
            if (i)
                report << ',';
            scalar(report, image_refined_errors[i]);
        }
        report << "],\"run_directory\":\"" << run.filename().string() << "\"}\n";
        report.flush();
        edges.flush();
        poses.flush();
        hypotheses.flush();
        models.flush();
        fit_points.flush();
        hypothesis_poses.flush();
        require(bool(report) && bool(edges) && bool(poses) && bool(hypotheses) && bool(models) && bool(fit_points) &&
                    bool(hypothesis_poses),
                "Cannot save real series evidence");
        fs::copy_file(run / "verification.json", output / "verification.json", fs::copy_options::overwrite_existing);
        require(graph.accepted, "Real series graph refused; inspect all pair claims and competing trees");
        require(accuracy_passed,
                "Initial series poses exceed the declared 6px development-grid margin; global refinement still needed");
        std::cout
            << "Six-view series graph passed initial geometry checks; this is not global refinement or a panorama.\n";
    } catch (const std::exception &e) {
        std::cerr << "Series graph verification: " << e.what() << '\n';
        return 1;
    }
}
