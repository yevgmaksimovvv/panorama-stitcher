#include "mixed_quality_oracle.hpp"
#include "native_guard_diagnostics.hpp"
#include "panorama/codecs.hpp"
#include "panorama/native_image_geometry_io.hpp"
#include "panorama/series_mesh_registration.hpp"
#include "panorama/series_visualization.hpp"
#include "panorama/series_photometry_visualization.hpp"
#include "panorama/series_composition_visualization.hpp"
#include <stb_image_write.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
using namespace panorama;
namespace fs = std::filesystem;
using namespace verification::mixed;
void write_native_decision(const fs::path &root, std::span<const RgbImage> images,
                           const SeriesPipelineResult &initial, const SeriesMeshRegistration &native) {
    std::ostringstream log;
    std::ofstream attempts(root / "native-attempts.csv"),
        pairs(root / "native-model-guard-pairs.csv");
    log << std::boolalpha << "stage=initial status=" << initial.status << " supported=" << initial.geometry_supported
        << " first_reason=" << (initial.rejection_reasons.empty() ? "none" : initial.rejection_reasons.front()) << '\n';
    attempts << "stage,pair,first,second,unobserved,failed_attempts,measured,measured_over_limit,"
                "matched_forward,matched_reverse,unproved_mappings,unproved_sampling\n";
    const std::string_view selected = !native.audit.processing_completed ? "none" : native.uses_source_mesh ? "mesh"
                                        : native.global_refinement_adopted ? "global" : "baseline";
    const auto audit = [&](std::string_view stage, std::string_view path, const NativeImageGeometryAudit &a) {
        log << "stage=" << stage << " completed=" << a.processing_completed;
        if (!a.processing_completed) {
            log << '\n';
            return;
        }
        // native-geometry already contains the selected model, even on refusal.
        if (stage == selected) path = "native-geometry";
        else write_native_image_geometry(root / path, images, a.original_poses, a, a.configuration, false);
        std::string first;
        for (std::size_t i = 0; i < a.pairs.size(); ++i) {
            const auto &p = a.pairs[i];
            attempts << stage << ',' << i << ',' << p.first << ',' << p.second << ',' << p.planned - p.eligible
                     << ',' << p.eligible - p.matched << ',' << p.matched << ',' << p.drift_exceeded
                     << ',' << p.matched_direction[0] << ',' << p.matched_direction[1] << ',' << p.unproved_mappings
                     << ',' << p.unproved_sampling << '\n';
            if (first.empty() && (p.required || p.assessable) && !p.supported)
                first = std::string(p.reasons.at(0)) + ":" + std::to_string(i);
        }
        if (first.empty() && !a.required_graph_connected) first = "missing_required_connected_graph";
        log << " path=" << path << " image_alignment_supported=" << a.image_alignment_supported
            << " graph_connected=" << a.required_graph_connected
            << " first_image_failure=" << (first.empty() ? "none" : first) << '\n';
    };
    audit("baseline", "native-global-baseline", native.baseline_audit);
    audit("global", "native-global-proposal", native.global_audit);
    audit("mesh", "native-mesh-proposal", native.proposed_audit);
    pairs << std::setprecision(17)
          << "scope,pair,first,second,points,missing_eligible,missing_matches,lost_projections,newly_exceeded,"
             "median_before,median_after,p95_before,p95_after,median_regressed,p95_regressed,"
             "median_gain,p95_gain,regressed\n";
    const auto compare = [&](std::string_view scope, const NativeImageGeometryAudit &base,
                             const NativeImageGeometryAudit &after, const NativeRefinementGuard &guard) {
        const auto report = verification::native_guard::inspect(base, after, guard);
        for (const auto &p : guard.pairs) {
            const auto &row = report.pairs.at(p.pair);
            const auto &edge = base.pairs.at(p.pair);
            pairs << scope << ',' << p.pair << ',' << edge.first << ',' << edge.second << ',' << p.points << ','
                  << row.missing_eligible << ',' << row.missing_matches << ',' << row.lost_projections << ','
                  << row.exceeded << ',' << p.median_before << ',' << p.median_after << ',' << p.p95_before << ','
                  << p.p95_after << ',' << row.median_regressed << ',' << row.tail_regressed << ','
                  << row.median_gain << ',' << row.tail_gain << ',' << p.regressed << '\n';
        }
        log << "scope=" << scope << " nonregressing=" << guard.nonregressing
            << " frozen_targets_nonregressing=" << guard.frozen_targets_nonregressing
            << " material_gain=" << guard.material_gain << " regressed_pairs=" << guard.regressed_pairs
            << " missing_eligible=" << guard.missing_eligible << " missing_matches=" << guard.missing_matches
            << " newly_exceeded=" << guard.newly_exceeded_frozen_points
            << " first_frozen_failure=" << (report.first_frozen_failure.empty() ? "none" : report.first_frozen_failure)
            << " first_strict_failure=" << (report.first_failure.empty() ? "none" : report.first_failure) << '\n';
        return report.first_failure;
    };
    if (native.global_guard)
        compare("global_from_initial", native.baseline_audit, native.global_audit, *native.global_guard);
    std::string first;
    if (native.mesh_guard_from_baseline && native.mesh_guard) {
        const auto &before_mesh = native.global_refinement_adopted ? native.global_audit : native.baseline_audit;
        const auto cumulative = compare("mesh_from_initial", native.baseline_audit, native.proposed_audit,
                                        *native.mesh_guard_from_baseline);
        const auto incremental = compare("mesh_from_selected", before_mesh, native.proposed_audit, *native.mesh_guard);
        if (!cumulative.empty()) first = "mesh_from_initial:" + cumulative;
        else if (!incremental.empty()) first = "mesh_from_selected:" + incremental;
        require(native.uses_source_mesh == first.empty(), "Mesh diagnostic disagrees with selection");
    }
    log << "stage=decision status=" << native.status << " construction=" << native.construction.status
        << " global_adopted=" << native.global_refinement_adopted << " mesh_adopted=" << native.uses_source_mesh
        << " first_mesh_failure=" << (!native.mesh_guard ? "not_evaluated" : first.empty() ? "none" : first)
        << " selected=" << selected << " supported=" << native.geometry_supported << '\n';
    std::cout << log.str();
    std::ofstream decision(root / "native-decision.log");
    decision << log.str();
    for (auto *file : {&decision, &attempts, &pairs}) {
        file->close();
        require(bool(*file), "Could not save mixed-quality geometry diagnostics");
    }
}
int main(int argc, char **argv) {
    try {
        require(argc == 3 || (argc == 4 && (std::string_view(argv[3]) == "--quality-only" ||
                    std::string_view(argv[3]) == "--expect-colour-refusal" ||
                    std::string_view(argv[3]) == "--expect-geometry-refusal")),
                "Expected real photograph and evidence root [--quality-only|--expect-colour-refusal|--expect-geometry-refusal]");
        const bool quality_only = argc == 4 && std::string_view(argv[3]) == "--quality-only";
        const bool expect_refusal = argc == 4 && std::string_view(argv[3]) == "--expect-colour-refusal";
        const bool geometry_refusal = argc == 4 && std::string_view(argv[3]) == "--expect-geometry-refusal";
        const auto &captures = quality_only || geometry_refusal ? stressed : mild;
        const auto photo = read_rgb8(argv[1]);
        require(photo.width >= 352 && photo.height >= 272, "Mixed-quality real photograph too small");
        const auto root = fs::path(argv[2]) / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(root / "input");
        constexpr std::size_t width = 320, height = 256;
        const auto base_x = (photo.width - 352) / 2, base_y = (photo.height - 272) / 2;
        std::vector<RgbImage> images;
        std::vector<std::string> names;
        std::ofstream manifest(root / "input-qualities.csv");
        manifest << "slot,crop_x,crop_y,jpeg_quality,oracle_annotation_only\n";
        const auto altered_block = [](std::size_t x, std::size_t y) { return (x / 32 + y / 32) % 4 == 0; };
        for (std::size_t f = 0; f < captures.size(); ++f) {
            const auto c = captures[f];
            RgbImage image{width, height, std::vector<std::uint8_t>(3 * width * height)};
            for (std::size_t y = 0; y < height; ++y)
                std::copy_n(photo.pixels.begin() + std::ptrdiff_t(3 * ((base_y + c.y + y) * photo.width + base_x + c.x)),
                            3 * width, image.pixels.begin() + std::ptrdiff_t(3 * y * width));
            // A known colour inconsistency, confined to the lossless crop.
            // Validation membership is decided by the actual photometry fit.
            if (expect_refusal && f == 1)
                for (std::size_t y = 0; y < height; ++y)
                    for (std::size_t x = 0; x < width; ++x)
                        if (altered_block(x, y)) {
                            auto &blue = image.pixels[3 * (y * width + x) + 2];
                            const double changed = std::min(1., srgb_to_linear(blue / 255.) + .06);
                            blue = std::uint8_t(std::lround(255 * linear_to_srgb(changed)));
                        }
            const auto path = root / "input" / ("F" + std::to_string(f) + (c.quality ? ".jpg" : ".png"));
            if (c.quality) {
                require(stbi_write_jpg(path.string().c_str(), int(width), int(height), 3, image.pixels.data(), c.quality),
                        "Cannot encode controlled JPEG input");
                image = read_rgb8(path);
            } else write_rgb_png(path, image);
            names.push_back(fs::absolute(path).string());
            images.push_back(std::move(image));
            manifest << f << ',' << c.x << ',' << c.y << ',' << c.quality << ",true\n";
        }
        manifest.close();
        std::vector<std::string_view> name_views;
        for (const auto &name : names) name_views.push_back(name);
        SeriesPipelineConfig initial_config;
        initial_config.maximum_refinement_attempts = 0;
        const auto callback = [](const SeriesPipelineProgress &p) {
            std::cout << p.phase << ' ' << p.completed << '/' << p.total << ' ' << p.status << std::endl;
        };
        const auto initial = [&] {
            if (!quality_only) return align_series(images, initial_config, callback);
            SeriesPipelineResult known;
            known.geometry_supported = known.initial.graph.accepted = true;
            known.initial.graph.reference = 3;
            known.status = "analytical_geometry_source_quality_component_control";
            for (std::size_t f = 0; f < captures.size(); ++f) {
                known.initial.frames.push_back({width, height});
                auto h = identity_homography;
                h[2] = captures[f].x - captures[3].x;
                h[5] = captures[f].y - captures[3].y;
                known.diagnostic_poses.push_back(h);
            }
            for (std::size_t a = 0; a < captures.size(); ++a)
                for (std::size_t b = a + 1; b < captures.size(); ++b) {
                    SeriesEdge edge; edge.source = a; edge.target = b;
                    known.initial.edges.push_back(edge);
                    known.protected_edges.push_back(1);
                }
            return known;
        }();
        const SeriesMeshRegistrationConfig native_config;
        const auto native = [&] {
            if (!quality_only) return register_series_source_meshes(images, initial, native_config, callback);
            SeriesMeshRegistration known;
            known.geometry_supported = true;
            known.status = "known_geometry_component_control_not_image_derived";
            return known;
        }();
        auto geometry = initial;
        geometry.geometry_supported = native.geometry_supported;
        geometry.status = native.status;
        if (native.geometry_supported) geometry.rejection_reasons.clear();
        else geometry.rejection_reasons.push_back(native.status);
        if (native.audit.processing_completed) geometry.diagnostic_poses = native.audit.original_poses;
        const auto meshes = native.uses_source_mesh ? std::span<const ForwardSourceMesh>(native.construction.meshes)
                                                    : std::span<const ForwardSourceMesh>{};
        const SeriesPhotometryConfig photo_config;
        const auto colour = [&] {
            if (!quality_only) return estimate_series_photometry(images, geometry, photo_config, {}, meshes);
            SeriesPhotometry identity;
            identity.supported = true;
            identity.reference = identity.canonical_anchor = 3;
            identity.status = "known_identity_colour_component_control_not_estimated";
            for (const auto &image : images) {
                SeriesColourFrame f;
                f.native_measured = true;
                f.measurements = width * height;
                f.stable_key = rgb8_fingerprint(image);
                f.canonical_quantization_sigma = .001;
                f.matched_information_penalty = 1;
                identity.frames.push_back(f);
            }
            return identity;
        }();
        SeriesCompositionConfig config;
        config.projection = SeriesProjectionMode::planar;
        config.pixel_support = PixelSupport::complete_pixels;
        const auto quality = compose_series(images, geometry, colour, config, {}, meshes,
                                             native.audit.processing_completed ? &native.audit : nullptr);
        fs::create_directories(root / "result");
        if (!quality_only) write_series_geometry(root / "result", images, name_views, initial, initial_config);
        if (native.audit.processing_completed)
            write_native_image_geometry(root / "result/native-geometry", images, native.audit.original_poses,
                                         native.audit, native_config.audit);
        if (!quality_only) write_native_decision(root / "result", images, initial, native);
        if (!quality_only) write_series_photometry(root / "result/photometry", images, geometry, colour, photo_config);
        write_series_composition(root / "result/composition", quality, images.size(), config);
        std::ofstream state(root / "state.json");
        state << std::boolalpha << "{\"known_geometry_identity_colour_component_only\":" << quality_only
              << (expect_refusal ? ",\"injected_blue_conflict_in_F1\":true" : "")
              << ",\"initial_geometry_supported\":" << initial.geometry_supported
              << ",\"initial_graph_accepted\":" << initial.initial.graph.accepted
              << ",\"native_geometry_supported\":" << native.geometry_supported
              << ",\"native_status\":\"" << native.status << "\",\"colour_supported\":" << colour.supported
              << ",\"colour_status\":\"" << colour.status << "\",\"composition_status\":\"" << quality.status
              << "\",\"candidate_written\":" << series_panorama_permitted(quality) << "}\n";
        state.close();
        std::cout << "Mixed-quality pipeline " << root << ": " << native.status << ", " << colour.status
                  << ", " << quality.status << std::endl;
        require(initial.initial.graph.accepted && initial.geometry_supported,
                "Mixed-quality initial registration did not succeed");
        if (!quality_only)
            require(native.completed && quality.native_geometry_checked && native.audit.required_graph_connected,
                    "Mixed-quality registration did not complete the required native audit");
        const auto reference = initial.initial.graph.reference;
        std::ofstream geometry_oracle(root / "geometry-oracle.csv");
        geometry_oracle << std::setprecision(17) << "slot,quality,samples,median_native_px,p95_native_px,maximum_native_px\n";
        for (std::size_t f = 0; f < images.size(); ++f) {
            std::vector<double> errors;
            for (unsigned y = 0; y <= 20; ++y)
                for (unsigned x = 0; x <= 20; ++x) {
                    const Point2d p{-.5 + 16. * x, -.5 + 12.8 * y};
                    const auto q = meshes.empty() ? project(geometry.diagnostic_poses[f], p) : meshes[f].original_to_reference(p);
                    require(q.has_value(), "Mixed-quality source geometry lost its original domain");
                    errors.push_back(std::hypot(q->x - p.x - captures[f].x + captures[reference].x,
                                               q->y - p.y - captures[f].y + captures[reference].y));
                }
            const auto median = quantile(errors, .5), p95 = quantile(errors, .95);
            geometry_oracle << f << ',' << captures[f].quality << ',' << errors.size() << ',' << median << ',' << p95
                            << ',' << *std::max_element(errors.begin(), errors.end()) << '\n';
            require(median <= native_config.audit.maximum_median_drift && p95 <= native_config.audit.maximum_p95_drift,
                    "Mixed-quality geometry failed independent original-coordinate accuracy gates");
        }
        geometry_oracle.close();
        require(bool(geometry_oracle) && bool(state) && bool(manifest), "Incomplete mixed-quality diagnostic files");
        if (!quality_only)
            check_geometry(root, images, captures, native.audit, geometry_refusal ? Expect::compression : Expect::supported);
        const auto candidate = root / "result/composition/planar-panorama.png";
        if (geometry_refusal) {
            require(!native.geometry_supported && !quality.native_geometry_supported &&
                        !colour.supported && colour.status == "refused_geometry_not_supported" && colour.edges.empty() &&
                        quality.status == "refused_series_geometry" && !series_panorama_permitted(quality) &&
                        quality.panorama.pixels.empty() && !fs::exists(candidate),
                    "Insufficient local evidence must stop publication before colour fitting");
            std::cout << "Measured loss of local support retained at exact crop poses; colour not evaluated\n";
            return 0;
        }
        require(native.geometry_supported && (quality_only || quality.native_geometry_supported),
                "Ordinary mixed-quality geometry was refused");
        if (expect_refusal) {
            require(!colour.supported && colour.status == "refused_photometric_evidence" && colour.edges.size() == 10 &&
                        quality.status == "refused_series_photometry" && !series_panorama_permitted(quality) &&
                        quality.panorama.pixels.empty() && !fs::exists(candidate),
                    "Contradictory held-out colour was published as a supported panorama");
            std::size_t witnesses = 0;
            std::ofstream proof(root / "negative-colour-witness.csv");
            proof << std::setprecision(17) << "edge,source,target,channel,training,validation,p95_source,p95_target,p95_limit,altered_validation_over_limit,reason\n";
            for (std::size_t e = 0; e < colour.edges.size(); ++e)
                for (std::size_t c = 0; c < 3; ++c) {
                    const auto &edge = colour.edges[e];
                    const auto &fit = edge.channels[c];
                    if (fit.reason != "contradictory_validation_residual" || c != 2 ||
                        (edge.source != 1 && edge.target != 1)) continue;
                    const auto p95 = fit.fitted_source_to_target ? fit.validation_p95_target : fit.validation_p95_source;
                    const auto &errors = fit.fitted_source_to_target ? fit.target_residuals : fit.source_residuals;
                    std::size_t altered = 0;
                    for (std::size_t j = 0; j < edge.observations.size(); ++j) {
                        const auto &point = edge.observations[j];
                        const auto pos = edge.source == 1 ? point.source : point.target;
                        if (point.validation && altered_block(std::size_t(pos.x), std::size_t(pos.y)) &&
                            errors.at(j) > fit.validation_p95_limit) ++altered;
                    }
                    require(altered && edge.critical_conflict && !fit.supported && p95 > fit.validation_p95_limit &&
                                fit.candidate_available && fit.training >= photo_config.fit.minimum_training &&
                                fit.validation >= photo_config.fit.minimum_validation,
                            "Negative colour control passed through missing observations instead of a measured contradiction");
                    ++witnesses;
                    proof << e << ',' << edge.source << ',' << edge.target << ',' << c << ',' << fit.training
                          << ',' << fit.validation << ',' << fit.validation_p95_source << ',' << fit.validation_p95_target
                          << ',' << fit.validation_p95_limit << ',' << altered << ',' << fit.reason << '\n';
                }
            proof.close();
            require(bool(proof) && witnesses > 0, "Negative control has no measured held-out colour contradiction");
            auto review_config = config;
            review_config.colour_policy = SeriesColourPolicy::original_colours_for_review;
            const auto review = compose_series(images, geometry, colour, review_config, {}, meshes, &native.audit);
            require(!series_panorama_permitted(review), "Original-colour review bypassed strict publication");
            write_series_composition(root / "result/colour-refusal-review", review, images.size(), review_config);
            std::cout << "Measured colour contradiction retained; original-RGB review status " << review.status << std::endl;
            return 0;
        }
        if (!colour.supported) {
            auto raw_config = photo_config;
            raw_config.require_native_correspondences = false;
            const auto raw_colour = estimate_series_photometry(images, geometry, raw_config, {}, meshes);
            write_series_photometry(root / "result/fixed-overlap-colour-ablation", images, geometry, raw_colour, raw_config);
            std::cout << "Fixed-overlap colour ablation: " << raw_colour.status << std::endl;
        }
        require(colour.supported && series_panorama_permitted(quality) && fs::is_regular_file(candidate),
                "Ordinary mixed-quality pipeline did not produce a verified candidate");
        config.quality_aware = false;
        const auto disabled = compose_series(images, geometry, colour, config, {}, meshes,
            native.audit.processing_completed ? &native.audit : nullptr);
        write_series_composition(root / "result/quality-disabled", disabled, images.size(), config);
        require(series_panorama_permitted(disabled), "Quality ablation changed strict panorama permission");
        require(disabled.coverage.pixels == quality.coverage.pixels, "Quality selection changed source coverage");
        long double a = 0, b = 0, overlap_a = 0, overlap_b = 0;
        std::size_t samples = 0, overlap_samples = 0, false_observed = 0;
        std::array<std::size_t, 5> primary_counts{};
        for (std::size_t y = 0; y < quality.panorama.height; ++y)
            for (std::size_t x = 0; x < quality.panorama.width; ++x) {
                const auto p = y * quality.panorama.width + x;
                if (quality.source_index[p] == 255) continue;
                const auto wx = quality.origin_x + static_cast<long long>(x), wy = quality.origin_y + static_cast<long long>(y);
                std::size_t observers = 0;
                bool clean_available = false;
                for (const auto &capture : captures) {
                    const auto xx = wx - capture.x + captures[reference].x, yy = wy - capture.y + captures[reference].y;
                    if (xx >= 0 && xx < 320 && yy >= 0 && yy < 256) {
                        ++observers;
                        clean_available |= capture.quality == 0;
                    }
                }
                if (!observers) { ++false_observed; continue; }
                const auto px = static_cast<long long>(base_x) + captures[reference].x + wx;
                const auto py = static_cast<long long>(base_y) + captures[reference].y + wy;
                require(px >= 0 && py >= 0 && px < static_cast<long long>(photo.width) && py < static_cast<long long>(photo.height),
                        "Mixed-quality truth lookup left the original real photograph");
                ++primary_counts[quality.source_index[p]];
                for (unsigned channel = 0; channel < 3; ++channel) {
                    const auto truth = srgb_to_linear(photo.pixels[3 * (std::size_t(py) * photo.width + std::size_t(px)) + channel] / 255.);
                    const auto qa = quality.linear_rgb[p][channel] - truth, qb = disabled.linear_rgb[p][channel] - truth;
                    a += qa * qa; b += qb * qb; ++samples;
                    if (observers >= 2 && clean_available) { overlap_a += qa * qa; overlap_b += qb * qb; ++overlap_samples; }
                }
            }
        require(samples && overlap_samples, "Mixed-quality oracle has no measured real-photo overlap");
        std::ofstream comparison(root / "quality-oracle.csv");
        comparison << std::setprecision(17) << "quality_linear_mse,disabled_linear_mse,clean_overlap_quality_mse,clean_overlap_disabled_mse,channels,clean_overlap_channels,observed_outside_true_union\n"
                   << double(a / samples) << ',' << double(b / samples) << ',' << double(overlap_a / overlap_samples)
                   << ',' << double(overlap_b / overlap_samples) << ',' << samples << ',' << overlap_samples << ',' << false_observed << '\n';
        comparison.close();
        std::ofstream owners(root / "primary-quality-counts.csv");
        owners << "slot,jpeg_quality,primary_pixels\n";
        for (std::size_t f = 0; f < 5; ++f) owners << f << ',' << captures[f].quality << ',' << primary_counts[f] << '\n';
        owners.close();
        std::cout << "Independent mixed-quality linear MSE aware/off: " << double(a / samples) << '/' << double(b / samples)
                  << "; clean-overlap " << double(overlap_a / overlap_samples) << '/' << double(overlap_b / overlap_samples) << std::endl;
        require(a <= b + 1e-12L * samples && overlap_a <= overlap_b + 1e-12L * overlap_samples,
                "Adaptive source quality worsened the real-photo JPEG control versus the explicit ablation");
    } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
