#include "panorama/series_photometry_visualization.hpp"
#include "panorama/mesh_io.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/series_canvas.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>
namespace panorama {
namespace {
void finish(std::ofstream &out) {
    out.flush();
    if (!out)
        throw std::runtime_error("Cannot write series photometry evidence");
}
void strings(std::ostream &out, std::span<const std::string_view> values) {
    out << '[';
    for (std::size_t i = 0; i < values.size(); ++i)
        out << (i ? ",\"" : "\"") << values[i] << '"';
    out << ']';
}
RgbImage corrected_native(const RgbImage &image, const SeriesColourMap &map) {
    auto out = image;
    std::array<double, 256> lut;
    for (std::size_t i = 0; i < 256; ++i)
        lut[i] = srgb_to_linear(i / 255.);
    for (std::size_t i = 0; i < out.pixels.size(); ++i) {
        const auto c = i % 3;
        const double value = map.gain[c] * lut[image.pixels[i]] + map.bias[c];
        out.pixels[i] = std::uint8_t(std::lround(255 * linear_to_srgb(std::clamp(value, 0., 1.))));
    }
    return out;
}
} // namespace
void write_series_photometry(const std::filesystem::path &root, std::span<const RgbImage> images,
                             const SeriesPipelineResult &geometry, const SeriesPhotometry &r,
                             const SeriesPhotometryConfig &config) {
    namespace fs = std::filesystem;
    validate_series_photometry_config(config);
    if (config.require_native_correspondences != (r.correspondence_policy == "native_adaptive_geometry"))
        throw std::invalid_argument(
            "Photometry evidence configuration differs from its correspondence policy");
    if (config.require_native_correspondences &&
        (r.correspondence_descriptor != (config.match_colour_window_means ? "colour_window_means_v1" : "pixel_values") ||
         r.correspondence_window_radius != (config.match_colour_window_means ? config.patch_radius : 0)))
        throw std::invalid_argument("Photometry geometry descriptor differs from its measurement support");
    if (r.cohort_selection != (!config.require_native_correspondences ? "none"
        : config.training_colour_consistency ? "training_colour_consistency_v2" : "geometry_only_v1"))
        throw std::invalid_argument("Photometry colour cohort selection differs from its recorded configuration");
    if (images.size() != r.frames.size() || images.size() < 5 || images.size() > 15 ||
        (fs::exists(root) && (!fs::is_directory(root) || !fs::is_empty(root))))
        throw std::invalid_argument("Series photometry output must match frames and be new or empty");
    for (const auto &image : images)
        if (checked_area(image.width, image.height) > 8000000 || image.pixels.size() != 3 * image.width * image.height)
            throw std::invalid_argument("Invalid photometric evidence RGB buffer");
    if (!r.sampling_poses.empty() &&
        !series_photometry_geometry_matches(r, geometry.diagnostic_poses, r.source_deformations,r.source_meshes) &&
        r.sampling_geometry != "direct_pairs")
        throw std::invalid_argument("Photometry evidence geometry differs from measured observations");
    const auto maps = r.supported ? supported_series_colour_maps(r) : std::vector<SeriesColourMap>{};
    fs::create_directories(root);
    if(!r.source_meshes.empty()) write_source_meshes(root/"source-mesh",r.source_meshes);
    if (r.correspondence_policy == "native_adaptive_geometry") {
        std::ofstream proposals(root / "training-colour-proposals.csv");
        proposals << std::setprecision(17) << "edge,channel,supported,inner_training,inner_validation,gain,bias,validation_correlation,median_limit,p95_limit,reason\n";
        for (std::size_t e = 0; e < r.edges.size(); ++e)
            for (std::size_t c = 0; c < 3; ++c) {
                const auto &p = r.edges[e].training_colour_proposals[c];
                proposals << e << ',' << c << ',' << p.supported << ',' << p.training << ',' << p.validation << ','
                          << p.gain << ',' << p.bias << ',' << p.validation_correlation << ','
                          << p.validation_median_limit << ',' << p.validation_p95_limit << ',' << p.reason << '\n';
            }
        finish(proposals);
        std::ofstream evidence(root / "correspondence-geometry.csv");
        evidence
            << std::setprecision(17)
            << "edge,index,channel,tx,ty,validation,clipping_valid,calibration_admitted,eligible,match_valid,"
               "predicted_distance,best_distance,second_distance,roundtrip,symmetric_drift,status\n";
        for (std::size_t e = 0; e < r.edges.size(); ++e) {
            const auto &edge = r.edges[e];
            for (std::size_t c = 0; c < 3; ++c) {
                if (edge.correspondence_geometry[c].size() != edge.observations.size())
                    throw std::invalid_argument("Photometry lost per-channel geometric cohort evidence");
                for (std::size_t k = 0; k < edge.observations.size(); ++k) {
                    const auto &n = edge.correspondence_geometry[c][k];
                    const auto &p = edge.observations[k];
                    evidence << e << ',' << k << ',' << c << ',' << p.target.x << ',' << p.target.y << ','
                             << p.validation << ',' << bool(p.valid_channels & (1U << c)) << ','
                             << bool(p.geometry_channels & (1U << c)) << ',' << n.eligible << ','
                             << n.match_valid << ',' << n.predicted_distance << ',' << n.best_distance << ','
                             << n.second_distance << ',' << n.roundtrip << ',' << n.symmetric_drift << ','
                             << n.status << '\n';
                }
            }
        }
        finish(evidence);
    }
    if (!r.sampling_poses.empty()) {
        std::ofstream poses(root / "sampling-poses.csv");
        poses << std::setprecision(17) << "frame,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
        for (std::size_t i = 0; i < r.sampling_poses.size(); ++i) {
            poses << i;
            for (auto x : r.sampling_poses[i])
                poses << ',' << x;
            poses << '\n';
        }
        finish(poses);
    }
    if (!r.source_deformations.empty()) {
        std::ofstream fields(root / "deformation-frames.csv"),
            coefficients(root / "deformation-coefficients.csv");
        fields << std::setprecision(17) << "frame,controls,radius,lipschitz_bound,extent_u,extent_v\n";
        coefficients << std::setprecision(17) << "frame,control,u,v,du,dv\n";
        for (std::size_t i = 0; i < r.source_deformations.size(); ++i) {
            const auto &d = r.source_deformations[i];
            if (!d) {
                fields << i << ",0,0,0,0,0\n";
                continue;
            }
            fields << i << ',' << d->centres.size() << ',' << d->radius << ',' << d->lipschitz_bound << ','
                   << d->displacement_bound.x << ',' << d->displacement_bound.y << '\n';
            for (std::size_t k = 0; k < d->centres.size(); ++k)
                coefficients << i << ',' << k << ',' << d->centres[k].x << ',' << d->centres[k].y << ','
                             << d->coefficients[k].x << ',' << d->coefficients[k].y << '\n';
        }
        finish(fields);
        finish(coefficients);
    }
    {
        std::ofstream matched_frames(root / "reference-information-frames.csv"),
            matched_edges(root / "reference-information-edges.csv");
        matched_frames << std::setprecision(17) << "frame,matched_information_penalty\n";
        for (std::size_t i = 0; i < r.frames.size(); ++i)
            matched_frames << i << ',' << r.frames[i].matched_information_penalty << '\n';
        matched_edges << std::setprecision(17) << "edge,source,target,measured,log_noise_ratio_canonical\n";
        for (std::size_t i = 0; i < r.edges.size(); ++i) {
            const auto &e = r.edges[i];
            matched_edges << i << ',' << e.source << ',' << e.target << ',' << bool(e.matched_information_log_ratio)
                          << ',' << e.matched_information_log_ratio.value_or(0) << '\n';
        }
        finish(matched_frames);
        finish(matched_edges);
    }
    if (r.supported) {
        std::ofstream accepted(root / "maps.csv");
        accepted << std::setprecision(17) << "frame,gain_r,gain_g,gain_b,bias_r,bias_g,bias_b\n";
        for (std::size_t i = 0; i < maps.size(); ++i) {
            accepted << i;
            for (auto value : maps[i].gain)
                accepted << ',' << value;
            for (auto value : maps[i].bias)
                accepted << ',' << value;
            accepted << '\n';
        }
        finish(accepted);
    }
    std::ofstream frames(root / "frames.csv"), edges(root / "edges.csv"), channels(root / "channels.csv"),
        observations(root / "observations.csv"), attempts(root / "attempts.csv"), models(root / "sampling-models.csv"),
        candidates(root / "reference-candidates.csv");
    for (auto *stream : {&frames, &edges, &channels, &observations, &attempts, &models, &candidates})
        *stream << std::setprecision(17);
    frames << "frame,stable_key,native_measured,measurements,native_clipped,reference,introduced_clipping,canonical_"
              "quantization_proxy,minimum_evidence_snr\n";
    for (std::size_t i = 0; i < r.frames.size(); ++i) {
        const auto &f = r.frames[i];
        frames << i << ',' << f.stable_key << ',' << f.native_measured << ',' << f.measurements << ','
               << f.native_clipped << ',' << (r.supported && i == r.reference) << ',' << f.introduced_clipping << ','
               << f.canonical_quantization_sigma << ',' << f.minimum_evidence_snr;
        frames << '\n';
    }
    candidates << "candidate,source,admissible,max_introduced_fraction,unpaired_sigma_proxy,matched_information_"
                  "penalty,status";
    for (std::size_t i = 0; i < images.size(); ++i)
        candidates << ",introduced_F" << i;
    candidates << '\n';
    for (std::size_t i = 0; i < r.reference_candidates.size(); ++i) {
        const auto &c = r.reference_candidates[i];
        candidates << i << ',' << c.frame << ',' << c.admissible << ',' << c.maximum_introduced_fraction << ','
                   << c.information_proxy << ',' << c.matched_information_penalty << ',' << c.status;
        for (auto count : c.introduced_clipping)
            candidates << ',' << count;
        candidates << '\n';
    }
    edges << "edge,geometry_edge,source,target,eligible,critical,joint_validated,grid_step,attempts,observations,"
             "status\n";
    channels << "edge,channel,supported,candidate_available,fitted_source_to_target,training,validation,gain,bias,"
                "validation_correlation,median_limit,p95_limit,"
                "joint_median,joint_p95,raw_supported,reason\n";
    observations << "edge,index,validation,sx,sy,tx,ty,channel,source_mean,target_mean,source_raw,target_raw,source_"
                    "native_quantization,target_native_quantization,fit_source_error,fit_target_error,channel_valid\n";
    attempts << "edge,index,tx,ty,validation,status\n";
    models << "edge,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
    for (std::size_t e = 0; e < r.edges.size(); ++e) {
        const auto &edge = r.edges[e];
        edges << e << ',' << edge.geometric_edge << ',' << edge.source << ',' << edge.target << ',' << edge.eligible
              << ',' << edge.critical_conflict << ',' << edge.joint_validated << ',' << edge.grid_step << ','
              << edge.attempts.size() << ',' << edge.observations.size() << ',' << edge.status << '\n';
        if (edge.sampling_model) {
            models << e;
            for (auto value : *edge.sampling_model)
                models << ',' << value;
            models << '\n';
        }
        for (std::size_t k = 0; k < edge.attempts.size(); ++k) {
            const auto &p = edge.attempts[k];
            attempts << e << ',' << k << ',' << p.target.x << ',' << p.target.y << ',' << p.validation << ','
                     << p.status << '\n';
        }
        for (std::size_t c = 0; c < 3; ++c) {
            const auto &fit = edge.channels[c];
            channels << e << ',' << c << ',' << fit.supported << ',' << fit.candidate_available << ','
                     << fit.fitted_source_to_target << ',' << fit.training << ',' << fit.validation << ','
                     << fit.proposed_gain << ',' << fit.proposed_bias << ',' << fit.validation_correlation << ','
                     << fit.validation_median_limit << ',' << fit.validation_p95_limit << ','
                     << edge.joint_validation_median[c] << ',' << edge.joint_validation_p95[c] << ','
                     << edge.raw_channels[c].supported << ',' << fit.reason << '\n';
            for (std::size_t k = 0; k < edge.observations.size(); ++k) {
                const auto &p = edge.observations[k];
                observations << e << ',' << k << ',' << p.validation << ',' << p.source.x << ',' << p.source.y << ','
                             << p.target.x << ',' << p.target.y << ',' << c << ',' << p.source_mean[c] << ','
                             << p.target_mean[c] << ',' << p.source_raw[c] << ',' << p.target_raw[c] << ','
                             << p.source_native_quantization[c] << ',' << p.target_native_quantization[c] << ','
                             << fit.source_residuals.at(k) << ',' << fit.target_residuals.at(k) << ','
                             << ((p.valid_channels & (1U << c)) != 0) << '\n';
            }
        }
    }
    using namespace detail::raster;
    const auto rows = (images.size() + 2) / 3;
    const auto group = int(rows * 410 + 40);
    Canvas sheet(1800, std::size_t(180 + 2 * group + 60));
    sheet.rectangle(0, 0, 1800, 100, ink);
    sheet.text(24, 20, "SERIES PHOTOMETRY / ORIGINAL RGB / OWN C++ / NOT A FINAL PANORAMA", 3, white);
    sheet.text(24, 65,
               r.supported ? "SHARED COLOUR MAPS / FULL EVIDENCE AND WARNINGS RETAINED"
                           : "REFUSED / NO CORRECTED FRAMES OR FINAL PANORAMA",
               2, white);
    sheet.text(24, 112, "ORIGINAL NATIVE FRAMES / INPUT ORDER", 2);
    sheet.text(24, 112 + group, "CORRECTED NATIVE FRAMES / NO RESAMPLED RGB8 INTERMEDIATE USED FOR WARP", 2);
    for (std::size_t i = 0; i < images.size(); ++i) {
        const auto x = int(24 + i % 3 * 592);
        const auto y = int(164 + i / 3 * 410);
        sheet.text(x, y - 20, "F" + std::to_string(i), 2);
        sheet.fit(images[i], x, y, 568, 378, true);
        if (r.supported) {
            const auto corrected = corrected_native(images[i], r.frames[i].map);
            write_rgb_png(root / ("corrected-native-F" + std::to_string(i) + ".png"), corrected);
            sheet.text(x, y + group - 20,
                       "F" + std::to_string(i) + (i == r.reference ? " / REFERENCE" : " / SHARED GAUGE"), 2);
            sheet.fit(corrected, x, y + group, 568, 378, true);
        } else {
            sheet.rectangle(x, y + group, 568, 378, ink);
            sheet.text(x + 20, y + group + 170, "REFUSED / SEE EDGE EVIDENCE", 2, white);
        }
    }
    sheet.text(24, 180 + 2 * group + 10,
               "UNKNOWN IS NOT ZERO ERROR / NO TRAINING / NO INPUT REFERENCE H / SEMANTIC OBJECTS NOT CERTIFIED", 2);
    sheet.save(root / "native-colour-sheet.png");
    bool checker_written = false, raw_checker_written = false;
    std::string_view preview_status = "unavailable_geometry";
    if (geometry.geometry_supported) {
        const auto before = preview_series_canvas(images, geometry.diagnostic_poses, 8000000, 32, {},
                                                  SeriesSurface{}, r.source_deformations,PixelSupport::sample_centres,r.source_meshes);
        preview_status = before.status;
        if (before.written) {
            raw_checker_written = true;
            std::ofstream canvas(root / "canvas.csv");
            canvas << "width,height,origin_x,origin_y,covered,overlap,tile_size\n"
                   << before.checkerboard.width << ',' << before.checkerboard.height << ',' << before.origin_x << ','
                   << before.origin_y << ',' << before.covered_pixels << ',' << before.overlap_pixels << ",32\n";
            finish(canvas);
            write_rgb_png(root / "before-colour-checkerboard.png", before.checkerboard);
            write_rgb_png(root / "coverage.png", before.coverage);
            RgbImage source{before.checkerboard.width, before.checkerboard.height,
                            std::vector<std::uint8_t>(before.checkerboard.pixels.size())};
            for (std::size_t i = 0; i < before.source_index.size(); ++i)
                for (std::size_t c = 0; c < 3; ++c)
                    source.pixels[3 * i + c] = before.source_index[i];
            write_rgb_png(root / "source-index.png", source);
            if (r.supported) {
                const auto after = preview_series_canvas(images, geometry.diagnostic_poses, 8000000, 32, maps,
                                                         SeriesSurface{}, r.source_deformations,PixelSupport::sample_centres,r.source_meshes);
                if (!after.written || before.coverage.pixels != after.coverage.pixels ||
                    before.source_index != after.source_index || before.covered_pixels != after.covered_pixels)
                    throw std::logic_error("Colour correction changed full series geometry or coverage");
                write_rgb_png(root / "after-colour-checkerboard.png", after.checkerboard);
                write_coverage_png(root / "after-colour-checkerboard-transparent.png", after.checkerboard,
                                   after.coverage);
                checker_written = true;
            }
        }
    }
    std::ofstream json(root / "metrics.json");
    json << std::setprecision(17)
         << "{\"implementation\":\"own C++20\",\"photometry_supported\":" << (r.supported ? "true" : "false")
         << ",\"geometry_supported\":" << (geometry.geometry_supported ? "true" : "false")
         << ",\"frames\":" << images.size() << ",\"status\":\"" << r.status << "\",\"sampling_geometry\":\""
         << r.sampling_geometry << "\",\"clipping_policy\":\"" << r.clipping_policy
         << "\",\"correspondence_policy\":\"" << r.correspondence_policy
         << "\",\"correspondence_descriptor\":\"" << r.correspondence_descriptor
         << "\",\"correspondence_window_radius\":" << r.correspondence_window_radius
         << ",\"cohort_selection\":\"" << r.cohort_selection << '"'
         << ",\"native_correspondences_required\":"
         << (config.require_native_correspondences ? "true" : "false")
         << ",\"deformation_slots\":" << r.source_deformations.size()
         << ",\"source_mesh_slots\":" << r.source_meshes.size()
         << ",\"sampling_poses\":" << r.sampling_poses.size() << ",\"reference\":" << r.reference
         << ",\"canonical_anchor\":" << r.canonical_anchor << ",\"attempts\":" << r.attempts
         << ",\"patch_radius\":" << config.patch_radius
         << ",\"original_rgb_warped_once\":" << (raw_checker_written ? "true" : "false")
         << ",\"rgb8_intermediate_warped\":false,\"corrected_checkerboard_written\":"
         << (checker_written ? "true" : "false") << ",\"preview_status\":\"" << preview_status
         << "\",\"final_panorama_written\":false,\"training_run\":false,\"reference_geometry_loaded\":false,"
            "\"spherical_coverage_assessed\":false,\"series_reliability_calibrated\":false,\"reasons\":";
    strings(json, r.reasons);
    json << ",\"configuration\":{\"grid_step\":" << config.grid_step
         << ",\"refine_sparse_training\":" << (config.refine_sparse_training ? "true" : "false")
         << ",\"training_colour_consistency\":" << (config.training_colour_consistency ? "true" : "false")
         << ",\"joint_rgb_clipping\":" << (config.joint_rgb_clipping ? "true" : "false")
         << ",\"maximum_samples_per_edge\":" << config.maximum_samples_per_edge
         << ",\"maximum_total_attempts\":" << config.maximum_total_attempts
         << ",\"graph_iterations\":" << config.graph_iterations
         << ",\"minimum_training\":" << config.fit.minimum_training
         << ",\"minimum_validation\":" << config.fit.minimum_validation
         << ",\"minimum_correlation\":" << config.fit.minimum_correlation
         << ",\"maximum_pair_gain\":" << config.fit.maximum_gain << ",\"maximum_map_gain\":" << config.maximum_map_gain
         << ",\"maximum_introduced_clipping_fraction\":" << config.maximum_introduced_clipping_fraction
         << ",\"maximum_reference_clipped_fraction\":" << config.maximum_reference_clipped_fraction
         << ",\"minimum_reference_snr\":" << config.minimum_reference_snr
         << ",\"reference_information_equivalence_ratio\":1.01,\"log_gain_huber\":0.05,\"offset_huber\":0.01}";
    json << ",\"reference_ranking\":\"matched_overlap_log_noise_ratio_graph\",\"warnings\":";
    strings(json, r.warnings);
    json << ",\"notes\":\"Colour maps and checkerboards are intermediate evidence. No multiframe seam, surface "
            "visibility, "
            "semantic object integrity, held-out scene accuracy or calibrated success probability is certified. "
            "Reference ordering uses original RGB hashes only for deterministic ties, not as a quality score. "
            "The information proxy measures nominal native-code quantization, not measured sensor noise.\"}\n";
    for (auto *stream : {&frames, &edges, &channels, &observations, &attempts, &models, &candidates, &json})
        finish(*stream);
}
} // namespace panorama
