#include "pair_support.hpp"
#include "panorama/codecs.hpp"
#include "panorama/series_direct_refinement.hpp"
#include "panorama/series_update_guard.hpp"
#include "series_update_evidence.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
namespace {
using namespace panorama;
Homography multiply(const Homography &a, const Homography &b) {
    Homography c{};
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            for (std::size_t k = 0; k < 3; ++k)
                c[3 * i + j] += a[3 * i + k] * b[3 * k + j];
    return c;
}
Point2d reference_project(const Homography &h, Point2d p) {
    const long double w = static_cast<long double>(h[6]) * p.x + static_cast<long double>(h[7]) * p.y + h[8];
    if (std::abs(w) < 1e-18L)
        throw std::runtime_error("Unbounded independent control projection");
    return {double((static_cast<long double>(h[0]) * p.x + static_cast<long double>(h[1]) * p.y + h[2]) / w),
            double((static_cast<long double>(h[3]) * p.x + static_cast<long double>(h[4]) * p.y + h[5]) / w)};
}
RgbImage warp(const RgbImage &original, const Homography &to_original) {
    RgbImage out{400, 230, std::vector<std::uint8_t>(400 * 230 * 3)};
    for (std::size_t y = 0; y < out.height; ++y)
        for (std::size_t x = 0; x < out.width; ++x) {
            const auto p = reference_project(to_original, {double(x), double(y)});
            if (p.x < 0 || p.y < 0 || p.x > original.width - 1 || p.y > original.height - 1)
                throw std::runtime_error("Controlled warp would invent uncovered RGB");
            const auto x0 = std::size_t(p.x), y0 = std::size_t(p.y),
                       x1 = std::min(original.width - 1, x0 + 1), y1 = std::min(original.height - 1, y0 + 1);
            const double u = p.x - x0, v = p.y - y0;
            for (std::size_t c = 0; c < 3; ++c) {
                const auto linear = [&](auto xx, auto yy) {
                    return srgb_to_linear(original.pixels[3 * (yy * original.width + xx) + c] / 255.);
                };
                const double value = (1 - u) * (1 - v) * linear(x0, y0) + u * (1 - v) * linear(x1, y0) +
                                     (1 - u) * v * linear(x0, y1) + u * v * linear(x1, y1);
                out.pixels[3 * (y * out.width + x) + c] =
                    std::uint8_t(std::lround(255 * linear_to_srgb(value)));
            }
        }
    return out;
}
} // namespace
int main(int argc, char **argv) {
    namespace fs = std::filesystem;
    try {
        const bool mode = argc >= 4 && (std::string_view(argv[3]) == "--projective" ||
                                        std::string_view(argv[3]) == "--foreshortened");
        const bool quality_constraint =
            argc == 5 && std::string_view(argv[4]) == "--quality-threshold-in-objective";
        const bool angular = argc == 5 && std::string_view(argv[4]) == "--gradient-field";
        if (argc != 3 && !(mode && (argc == 4 || quality_constraint || angular)))
            throw std::invalid_argument("Usage: panorama_verify_series_direct_control COFFEE_PNG OUTPUT "
                                        "[--projective|--foreshortened] "
                                        "[--quality-threshold-in-objective|--gradient-field]");
        const bool projective = argc >= 4;
        const bool foreshortened = projective && std::string_view(argv[3]) == "--foreshortened";
        if (verification::file_sha256(argv[1]) != SERIES_DIRECT_COFFEE_SHA)
            throw std::runtime_error("Direct control photo hash changed");
        const auto original = read_rgb8(argv[1]);
        if (original.width < 544 || original.height < 360)
            throw std::runtime_error("Direct control photo dimensions changed");
        const auto output =
            fs::path(argv[2]) /
            ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(output);
        std::vector<RgbImage> images;
        std::vector<Homography> truth, initial;
        if (projective) {
            const Homography mapping = foreshortened
                                           ? Homography{.35, .3, 80, -.05, 1.1, 100, .001, -.0005, 1}
                                           : Homography{.9, .25, 35, -.15, 1.1, 90, .001, -.0005, 1};
            images = {original, warp(original, mapping)};
            truth = {identity_homography, mapping};
        } else {
            for (std::size_t i = 0; i < 5; ++i) {
                RgbImage image{384, 320, std::vector<std::uint8_t>(384 * 320 * 3)};
                for (std::size_t y = 0; y < image.height; ++y)
                    std::copy_n(original.pixels.begin() + 3 * ((y + 40) * original.width + 40 * i),
                                3 * image.width, image.pixels.begin() + 3 * y * image.width);
                images.push_back(std::move(image));
                truth.push_back({1, 0, 40. * i, 0, 1, 0, 0, 0, 1});
            }
        }
        for (std::size_t i = 0; i < truth.size(); ++i) {
            auto h = truth[i];
            const double dx = projective ? 1.2 * i : .3 * i, dy = projective ? -.8 * i : -.2 * i;
            if (foreshortened)
                h = multiply(h, Homography{1, 0, dx, 0, 1, dy, 0, 0, 1});
            else
                for (std::size_t j = 0; j < 3; ++j) {
                    h[j] += dx * truth[i][6 + j];
                    h[3 + j] += dy * truth[i][6 + j];
                }
            initial.push_back(h);
            write_rgb_png(output / ("F" + std::to_string(i) + ".png"), images[i]);
        }
        std::vector<SeriesEdge> edges;
        std::vector<std::uint8_t> eligible;
        std::vector<SeriesFrame> frames;
        for (const auto &image : images)
            frames.push_back({image.width, image.height});
        for (std::size_t a = 0; a < images.size(); ++a)
            for (std::size_t b = a + 1; b < images.size(); ++b) {
                SeriesEdge e;
                e.source = a;
                e.target = b;
                e.mandatory_pair_gates_passed = true;
                edges.push_back(e);
                eligible.push_back(1);
            }
        // The optimizer gets RGB and perturbed initialization; no exact matrix,
        // exact correspondence, clean target panorama or evaluation error.
        SeriesDirectConfig configuration;
        if (angular)
            configuration.sampling = DirectSampling::gradient_field;
        if (quality_constraint)
            configuration.normalization_stddev_floor = configuration.patches.minimum_stddev;
        const auto direct = refine_series_direct(images, edges, eligible, initial, 0, configuration);
        if (foreshortened) {
            SeriesDirectConfig selection_check;
            selection_check.sampling = configuration.sampling;
            selection_check.maximum_iterations = 0;
            selection_check.normalization_stddev_floor = selection_check.patches.minimum_stddev;
            const auto unchanged_selection =
                refine_series_direct(images, edges, eligible, initial, 0, selection_check);
            if (unchanged_selection.samples.size() != direct.samples.size() ||
                std::abs(unchanged_selection.fit.initial_cost - direct.fit.initial_cost) > 1e-10)
                throw std::runtime_error("Normalization floor changed the initial fitting evidence");
            for (std::size_t i = 0; i < direct.samples.size(); ++i)
                if (unchanged_selection.samples[i].selected != direct.samples[i].selected)
                    throw std::runtime_error("Normalization floor pruned selected patches");
        }
        std::cout << output << " " << direct.fit.status << " cost " << direct.fit.initial_cost << " -> "
                  << direct.fit.final_cost << ", patches=" << direct.fit.matches << std::endl;
        double minimum_target_stddev = 1;
        for (const auto &s : direct.samples)
            if (s.selected)
                minimum_target_stddev = std::min(minimum_target_stddev, s.target_stddev_after);
        std::cout << std::setprecision(17)
                  << "Rejected trial steps: contrast=" << direct.rejected_low_contrast_steps
                  << ", bounds=" << direct.rejected_patch_bounds_steps
                  << ", footprint=" << direct.rejected_footprint_steps
                  << ", minimum final target stddev=" << minimum_target_stddev << std::endl;
        if (direct.fit.proposed.size() != images.size())
            throw std::runtime_error("Direct control lost a frame");
        // Reference evaluation only AFTER estimation, on the full fixed grid.
        std::ofstream evaluation(output / "reference-evaluation.csv"), samples(output / "direct-samples.csv"),
            steps(output / "direct-steps.csv");
        evaluation << std::setprecision(17) << "frame,max_before,max_after,p95_after\n";
        double maximum = 0;
        for (std::size_t i = 0; i < images.size(); ++i) {
            const auto inverse_before = verification::inverse_reference_homography(initial[i]);
            const auto inverse_after = verification::inverse_reference_homography(direct.fit.proposed[i]);
            std::vector<double> errors;
            double before = 0;
            for (std::size_t y = 16; y + 16 < images[i].height; y += 32)
                for (std::size_t x = 16; x + 16 < images[i].width; x += 32) {
                    const Point2d p{double(x), double(y)};
                    const auto expected = reference_project(truth[i], p);
                    before =
                        std::max(before, verification::reference_transfer_error(
                                             initial[i], inverse_before, p.x, p.y, expected.x, expected.y));
                    errors.push_back(verification::reference_transfer_error(
                        direct.fit.proposed[i], inverse_after, p.x, p.y, expected.x, expected.y));
                }
            if (errors.empty())
                throw std::runtime_error("Empty direct control grid");
            std::sort(errors.begin(), errors.end());
            maximum = std::max(maximum, errors.back());
            evaluation << i << ',' << before << ',' << errors.back() << ','
                       << errors[std::size_t(.95 * (errors.size() - 1))] << '\n';
            std::cout << "Control evaluation F" << i << " maximum " << before << " -> " << errors.back()
                      << std::endl;
        }
        samples << std::setprecision(17)
                << "edge,source,target,x,y,selected,distance_before,distance_after,source_stddev,target_"
                   "stddev_before,"
                   "target_stddev_after,decision\n";
        for (const auto &s : direct.samples)
            samples << s.edge << ',' << s.source << ',' << s.target << ',' << s.centre.x << ',' << s.centre.y
                    << ',' << s.selected << ',' << s.distance_before << ',' << s.distance_after << ','
                    << s.source_stddev << ',' << s.target_stddev_before << ',' << s.target_stddev_after << ','
                    << s.decision << '\n';
        steps << std::setprecision(17) << "iteration,trial,damping,cost,increment,accepted\n";
        for (const auto &s : direct.fit.steps)
            steps << s.iteration << ',' << s.damping_trial << ',' << s.damping << ',' << s.cost << ','
                  << s.increment << ',' << s.accepted << '\n';
        // Exact correspondences belong ONLY to this post-estimation control.
        for (auto &e : edges) {
            const auto mapping =
                multiply(verification::inverse_reference_homography(truth[e.target]), truth[e.source]);
            for (std::size_t y = 24; y + 24 < images[e.source].height; y += 48)
                for (std::size_t x = 24; x + 24 < images[e.source].width; x += 48) {
                    const Point2d p{double(x), double(y)};
                    const auto q = reference_project(mapping, p);
                    if (q.x >= 0 && q.y >= 0 && q.x <= images[e.target].width - 1 &&
                        q.y <= images[e.target].height - 1)
                        e.claims.push_back({{p, q}, 1});
                }
        }
        SeriesGraph graph;
        graph.eligible_edges = eligible;
        SeriesPoseHypothesis a, b;
        a.to_reference = initial;
        b.to_reference = direct.fit.proposed;
        graph.hypotheses = {a, b};
        const auto pixels = evaluate_series_images(images, edges, graph);
        const auto guard =
            assess_series_update(frames, edges, eligible, eligible, initial, direct.fit.proposed, pixels);
        verification::save_series_update_evidence(output, images, edges, pixels, guard);
        const double limit = projective ? .75 : .1;
        std::ofstream report(output / "verification.json");
        report << std::setprecision(17) << "{\"kind\":\""
               << (foreshortened ? "controlled_foreshortened_resampling_of_real_photo"
                   : projective  ? "controlled_projective_resampling_of_real_photo"
                                 : "controlled_crops_of_real_photo")
               << "\",\"independent_captures\":false,\"initializer_from_known_geometry_with_injected_error\":"
                  "true,"
                  "\"estimator_recovery_test\":true,\"exact_matrices_in_optimizer\":false,\"frames\":"
               << images.size() << ",\"maximum_error_limit_px\":" << limit
               << ",\"maximum_error_after_px\":" << maximum
               << ",\"accuracy_passed\":" << (maximum < limit ? "true" : "false")
               << ",\"guard_adoptable\":" << (guard.adoptable_update ? "true" : "false")
               << ",\"guard_uses_post_estimation_known_correspondences\":true"
               << ",\"selection_stddev_floor\":" << configuration.patches.minimum_stddev
               << ",\"normalization_stddev_floor\":" << configuration.normalization_stddev_floor
               << ",\"quality_threshold_in_objective_ablation\":" << (quality_constraint ? "true" : "false")
               << ",\"gradient_field_objective\":" << (angular ? "true" : "false")
               << ",\"rejected_contrast_steps\":" << direct.rejected_low_contrast_steps
               << ",\"error_metric\":\"maximum_of_forward_and_backward_pixel_errors\",\"initialization_shift_"
                  "coordinates\":\""
               << (foreshortened ? "image" : "reference") << '"'
               << ",\"initial_cost\":" << direct.fit.initial_cost
               << ",\"final_cost\":" << direct.fit.final_cost
               << ",\"training_run\":false,\"final_panorama_written\":false}\n";
        report.flush();
        evaluation.flush();
        samples.flush();
        steps.flush();
        if (!report || !evaluation || !samples || !steps)
            throw std::runtime_error("Cannot save direct photo control");
        if (!direct.fit.improved_fit || maximum >= limit)
            throw std::runtime_error("Direct photo recovery exceeded its unchanged control accuracy limit");
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
