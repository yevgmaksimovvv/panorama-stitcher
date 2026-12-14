#include "series_cli.hpp"
#include "panorama/codecs.hpp"
#include "panorama/series_composition_visualization.hpp"
#include "panorama/series_photometry_visualization.hpp"
#include "panorama/series_visualization.hpp"
#include "panorama/series_mesh_registration.hpp"
#include "panorama/native_image_geometry_io.hpp"
#include "panorama/series_area_borders.hpp"
#include "panorama/rotation_camera_io.hpp"
#include "panorama/rotation_loop.hpp"
#include "panorama/rotation_sensor_refinement.hpp"
#include "panorama/spherical_composition.hpp"
#include "panorama/scene_geometry_io.hpp"
#include "panorama/native_geometry.hpp"
#include "panorama/resampling.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <ostream>
#include <stdexcept>
namespace {
std::size_t number(std::string_view text) {
    std::size_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size())
        throw std::invalid_argument("Invalid series budget value");
    return value;
}
void write_sensor_refinement(const std::filesystem::path &root, std::span<const panorama::RgbImage> images,
                             const panorama::RotationSensorRefinementReview &review) {
    std::filesystem::create_directory(root);
    std::ofstream metrics(root / "metrics.json");
    const auto &fit = review.fitting;
    metrics << std::boolalpha << std::setprecision(17)
            << "{\"status\":\"" << review.status << "\",\"training_status\":\"" << fit.status
            << "\",\"training_stop\":\"" << fit.optimization_status
            << "\",\"training_rows\":" << review.fitting_rows << ",\"unknowns\":" << fit.unknowns
            << ",\"accepted_steps\":" << fit.iterations << ",\"certified_fields\":" << review.certified_fields
            << ",\"initial_training_objective\":" << fit.initial_objective
            << ",\"final_training_objective\":" << fit.final_objective
            << ",\"native_audit_performed\":" << review.native.has_value()
            << ",\"native_image_alignment_supported\":" << (review.native && review.native->image_alignment_supported)
            << ",\"image_supported\":" << review.image_supported;
    if (review.native)
        panorama::write_native_image_geometry(root / "native-audit", images, review.native->original_poses,
                                              *review.native, review.native->configuration, false);
    if (review.frozen) {
        const auto &guard = *review.frozen;
        metrics << ",\"frozen_nonregressing\":" << guard.nonregressing
                << ",\"frozen_material_gain\":" << guard.material_gain
                << ",\"frozen_points\":" << guard.points.size()
                << ",\"missing_eligible\":" << guard.missing_eligible
                << ",\"missing_matches\":" << guard.missing_matches
                << ",\"regressed_pairs\":" << guard.regressed_pairs
                << ",\"newly_exceeded_frozen_points\":" << guard.newly_exceeded_frozen_points;
        std::ofstream frozen(root / "frozen-pairs.csv");
        frozen << std::setprecision(17) << "pair,points,median_before,median_after,p95_before,p95_after,regressed\n";
        for (const auto &pair : guard.pairs)
            frozen << pair.pair << ',' << pair.points << ',' << pair.median_before << ',' << pair.median_after
                   << ',' << pair.p95_before << ',' << pair.p95_after << ',' << int(pair.regressed) << '\n';
        frozen.close();
        if (!frozen)
            throw std::runtime_error("Cannot write frozen sensor-pair evidence");
    }
    metrics << ",\"adopted\":false,\"panorama_permitted\":false}\n";
    metrics.close();
    if (!metrics)
        throw std::runtime_error("Cannot write sensor refinement metrics");
}
void usage(std::ostream &out) {
    out << "Usage: panorama_align_series OUTPUT_DIR INPUT1.png ... INPUT5.png [up to 15 inputs] [--attempts 0..3] "
           "[--grid-rounds 1..3] [--direct] [--photometry] [--photometry-direct-pairs] [--photometry-rgb-joint] "
           "[--spatial-features] [--gradient-features] [--legacy-features] [--native-mesh] [--native-common-global] [--native-area-borders] [--rotation-camera-review] [--rotation-camera-auto|--rotation-camera-pinhole|--rotation-camera-division] [--compose] [--review-original-colours] [--source-quality pairwise|focus|off] [--projection auto|planar|cylindrical] "
           "[--projection-focal PIXELS]\n"
        << "Own C++ RGB-only pair matching, graph and guarded geometry updates. No reference files or pretrained "
           "models.\n"
        << "OUTPUT_DIR must be new or empty. PNG/JPEG sRGB8, <=8M pixels each / <=32M total.\n"
        << "--scene-geometry-review also accepts originals <=16M pixels each / <=96M total. "
           "Above the regular limits, matching uses <=1M pixels per frame and RGB audit uses the originals.\n"
        << "--rotation-loop-review accepts the same source sizes and requires capture order. "
           "The first/last pair is measured on original RGB and excluded from camera fitting. "
           "Use --loop-optics auto|pinhole|division to declare the optical model policy.\n"
        << "--loop-fit-closure jointly refines the closed graph with reserved audit centres. "
           "This separate experiment requires fixed pinhole or division loop optics.\n"
        << "--loop-shared-focal fits a common normalized focal length for a fixed-zoom sequence.\n"
        << "--loop-shared-division fits one normalized distortion coefficient for fixed loop optics in division mode.\n"
        << "--loop-refine-anchors remeasures working descriptor anchors on reserved original-RGB fitting points.\n"
        << "--loop-weight-working-anchors scales remaining working-grid precisions to original-pixel units.\n"
        << "--loop-local-geometry-review fits bounded sensor deformations on the loop bundle rows and audits them "
           "separately on the original RGB.\n"
        << "--loop-spherical-review writes a periodic 2:1 composition diagnostic for the bound loop cameras.\n"
        << "Default source features: exact Harris ANMS (9/10) and our 128-component gradient descriptor. "
           "--legacy-features restores strongest-response selection and intensity patches for comparison.\n"
        << "Diagnostic geometry only: no final panorama, spherical coverage or calibrated series reliability.\n"
        << "--direct enables an experimental third proposal; every update still requires both guards.\n"
        << "--native-mesh validates global source maps first, then proposes local-projective meshes only if needed. "
           "A mesh must improve frozen native evidence without regression. The selected model is reported.\n"
        << "--native-common-global is an explicit experiment: image-derived common-footprint Gaussian features, "
           "8px search and global bundle only. It keeps all ordinary native acceptance gates.\n"
        << "--gradient-features uses our 4x4x8 gradient-histogram descriptor with the existing source Harris "
           "pyramid and unchanged mutual/ratio/geometry gates. It does not use an initial pose for matching.\n"
        << "--spatial-features uses exact source-only adaptive suppression at the same absolute response floor "
           "and point budget. Matching and geometry acceptance gates are unchanged.\n"
        << "--photometry estimates a common RGB gauge and writes photometry/ evidence; still no final panorama.\n"
        << "--photometry-direct-pairs is an explicit calibration-geometry experiment, not an automatic fallback.\n"
        << "--photometry-rgb-joint replays the legacy joint RGB clipping policy; per-channel validity is the default.\n"
        << "--projection auto uses a cylindrical chart if a finite planar canvas exceeds its budget; no input is "
           "cropped.\n"
        << "--compose also estimates photometry and renders a guarded full-union projected candidate with multi-source "
           "seams.\n"
        << "--review-original-colours composes the ORIGINAL RGB with a mandatory risk map. It still requires "
           "supported geometry and safe seams; it NEVER grants calibrated panorama publication.\n"
        << "--source-quality pairwise uses native-guarded coherent quality repair (default); focus replays the "
           "normalized-focus ablation, off disables quality-driven source changes.\n"
        << "--native-area-borders adds a guarded area-border review after composition; it requests native meshes, "
           "uses a no-feather baseline and preserves the original geometry/publication gates. Planar exact global homographies and native meshes are supported.\n"
        << "--rotation-camera-review selects pinhole or division lenses by grouped spatial out-of-fit validation, "
           "then jointly refines centred square-pixel cameras and per-source focals on all image matches, "
           "tests existing graph hypotheses as bounded training starts when projective geometry is refused, "
           "rechecks ORIGINAL RGB and positive depth, and writes a sampled-direction diagnostic. "
           "It never grants spherical coverage, colour/seam certification or panorama publication.\n"
        << "Refused geometry, colour or seam gates never write a permitted panorama candidate. No 360 coverage is "
           "implied.\n"
        << "--rotation-camera-auto explicitly requests that automatic family choice (the review default). "
           "No qualified validation means refusal, with no RGB search over families.\n"
        << "--scene-geometry-review compares rotation and projective plane families with/without division lenses "
           "on the same held-out tracks, then audits one selected model. It writes exact-map diagnostic views; "
           "final parametric colour/seam composition is not integrated and cannot be combined with other rendering modes.\n"
        << "--rotation-camera-pinhole fixes zero distortion for an explicit comparison; "
           "--rotation-camera-division fixes the family and fits one invertible division-lens coefficient per source. "
           "It uses the same image correspondences, fixed native gates and one training-selected RGB audit; "
           "it does not calibrate fisheye cameras or grant panorama publication.\n"
        << "composition/panorama-framed.png is an exact rectangular presentation crop; the full union, float RGB "
           "and source/coverage evidence remain separate and unchanged.\n"
        << "Exit 0 means processing completed, not that geometry was accepted; inspect root geometry_supported in "
           "geometry.json.\n";
}
} // namespace
int panorama::run_align_series(std::span<const std::string_view> args, std::ostream &out, std::ostream &err) {
    namespace fs = std::filesystem;
    try {
        if (args.size() == 2 && args[1] == "--help") {
            usage(out);
            return 0;
        }
        if (args.size() < 7) {
            usage(err);
            return 2;
        }
        SeriesPipelineConfig config;
        bool photometry_enabled = false;
        bool composition_enabled = false;
        bool native_mesh_enabled = false;
        bool area_borders_enabled = false;
        bool camera_review_enabled = false;
        bool scene_review_enabled = false;
        bool loop_review_enabled = false;
        bool loop_spherical_review = false;
        bool loop_local_geometry_review = false;
        bool loop_fit_closure = false;
        bool loop_shared_focal = false;
        bool loop_shared_division = false;
        bool loop_refine_anchors = false;
        bool loop_weight_working = false;
        std::string_view loop_optics = "auto";
        bool automatic_camera_model = true;
        RotationCameraBundleConfig camera_bundle_config;
        SeriesMeshRegistrationConfig native_config;
        SeriesCompositionConfig composition_config;
        SeriesPhotometryConfig colour_config;
        std::vector<std::string_view> names;
        const fs::path output(args[1]);
        for (std::size_t i = 2; i < args.size(); ++i) {
            const auto option = args[i];
            if (option == "--rotation-camera-review") {
                camera_review_enabled = true;
            } else if (option == "--scene-geometry-review") {
                scene_review_enabled = true;
            } else if (option == "--rotation-loop-review") {
                loop_review_enabled = true;
            } else if (option == "--loop-spherical-review") {
                loop_spherical_review = true;
            } else if (option == "--loop-local-geometry-review") {
                loop_local_geometry_review = true;
            } else if (option == "--loop-fit-closure") {
                loop_fit_closure = true;
            } else if (option == "--loop-shared-focal") {
                loop_shared_focal = true;
            } else if (option == "--loop-shared-division") {
                loop_shared_division = true;
            } else if (option == "--loop-refine-anchors") {
                loop_refine_anchors = true;
            } else if (option == "--loop-weight-working-anchors") {
                loop_weight_working = true;
            } else if (option == "--loop-optics") {
                if (++i == args.size() || (args[i] != "auto" && args[i] != "pinhole" && args[i] != "division"))
                    throw std::invalid_argument("Loop optics must be auto, pinhole or division");
                loop_optics = args[i];
            } else if (option == "--rotation-camera-division") {
                camera_review_enabled = true;
                automatic_camera_model = false;
                camera_bundle_config.refine_division_lenses = true;
            } else if (option == "--rotation-camera-pinhole") {
                camera_review_enabled = true;
                automatic_camera_model = false;
                camera_bundle_config.refine_division_lenses = false;
            } else if (option == "--rotation-camera-auto") {
                camera_review_enabled = true;
                automatic_camera_model = true;
                camera_bundle_config.refine_division_lenses = false;
            } else if (option == "--native-area-borders") {
                area_borders_enabled = native_mesh_enabled = composition_enabled = photometry_enabled = true;
                composition_config.feather_radius = 0;
                composition_config.pixel_support = PixelSupport::complete_pixels;
                composition_config.subpixel_bridge_evidence = true;
                composition_config.convex_handoff_repair = true;
                composition_config.prove_coverage_gaps = true;
                composition_config.review_forced_native_border_conflicts = true;
            } else if (option == "--gradient-features") {
                config.pairs.base.features.descriptor = OrientedDescriptor::gradient_histogram;
            } else if (option == "--legacy-features") {
                config.pairs.base.features.selection = OrientedSelection::strongest_response;
                config.pairs.base.features.descriptor = OrientedDescriptor::intensity_patch;
            } else if (option == "--spatial-features") {
                config.pairs.base.features.selection = OrientedSelection::adaptive_spatial;
            } else if (option == "--source-quality") {
                if (++i == args.size())
                    throw std::invalid_argument("Missing source-quality mode");
                if (args[i] == "pairwise") {
                    composition_config.quality_aware = true;
                    composition_config.source_quality_mode = SeriesSourceQualityMode::pairwise_detail;
                } else if (args[i] == "focus") {
                    composition_config.quality_aware = true;
                    composition_config.source_quality_mode = SeriesSourceQualityMode::normalized_focus;
                } else if (args[i] == "off")
                    composition_config.quality_aware = false;
                else
                    throw std::invalid_argument("Unknown source-quality mode");
                composition_enabled = photometry_enabled = true;
            } else if (option == "--projection") {
                if (++i == args.size())
                    throw std::invalid_argument("Missing projection mode");
                const auto mode = args[i];
                if (mode == "auto")
                    composition_config.projection = SeriesProjectionMode::automatic;
                else if (mode == "planar")
                    composition_config.projection = SeriesProjectionMode::planar;
                else if (mode == "cylindrical")
                    composition_config.projection = SeriesProjectionMode::cylindrical;
                else
                    throw std::invalid_argument("Unknown projection mode");
                composition_enabled = photometry_enabled = true;
            } else if (option == "--projection-focal") {
                if (++i == args.size())
                    throw std::invalid_argument("Missing projection focal parameter");
                std::size_t used = 0;
                const std::string text(args[i]);
                composition_config.projection_focal = std::stod(text, &used);
                if (used != text.size() || !std::isfinite(composition_config.projection_focal) ||
                    composition_config.projection_focal <= 0)
                    throw std::invalid_argument("Invalid projection focal parameter");
                composition_enabled = photometry_enabled = true;
            } else if (option == "--native-mesh") {
                native_mesh_enabled = true;
            } else if (option == "--native-common-global") {
                native_mesh_enabled = true;
                native_config.features.matching.sampling = NativePatchSampling::common_footprint;
                native_config.features.matching.descriptor = NativePatchDescriptor::gaussian_grid;
                native_config.features.matching.search_radius = native_config.features.wider_search_radius = 8;
                native_config.propose_local_mesh = false;
            } else if (option == "--compose") {
                composition_enabled = true;
                photometry_enabled = true;
            } else if (option == "--review-original-colours") {
                composition_enabled = photometry_enabled = true;
                composition_config.colour_policy = SeriesColourPolicy::original_colours_for_review;
            } else if (option == "--photometry")
                photometry_enabled = true;
            else if (option == "--photometry-rgb-joint") {
                photometry_enabled = true;
                colour_config.joint_rgb_clipping = true;
            } else if (option == "--photometry-direct-pairs") {
                photometry_enabled = true;
                colour_config.sampling_geometry = SeriesPhotometryGeometry::direct_pairs;
            } else if (option == "--direct")
                config.enable_experimental_direct = true;
            else if (option == "--attempts" || option == "--grid-rounds") {
                if (++i == args.size())
                    throw std::invalid_argument("Missing series option value");
                const auto value = number(args[i]);
                if (option == "--attempts")
                    config.maximum_refinement_attempts = value;
                else
                    config.grid_rounds = value;
            } else if (option.starts_with("--"))
                throw std::invalid_argument("Unknown series option");
            else
                names.push_back(option);
        }
        validate_series_pipeline_config(config);
        if(scene_review_enabled&&(composition_enabled||native_mesh_enabled||camera_review_enabled||photometry_enabled))
            throw std::invalid_argument("Scene geometry diagnostics must run separately; exact parametric colour/seam composition is not integrated yet");
        if (loop_review_enabled && (scene_review_enabled || camera_review_enabled || native_mesh_enabled ||
                                    photometry_enabled || composition_enabled))
            throw std::invalid_argument("Ordered rotation loop review must run separately");
        if (loop_optics != "auto" && !loop_review_enabled)
            throw std::invalid_argument("Fixed loop optics requires ordered rotation loop review");
        if (loop_fit_closure && (!loop_review_enabled || loop_optics == "auto"))
            throw std::invalid_argument("Closing-edge fitting requires ordered loop review and fixed optics");
        if (loop_shared_focal && !loop_review_enabled)
            throw std::invalid_argument("Shared loop focal length requires ordered loop review");
        if (loop_spherical_review && !loop_review_enabled)
            throw std::invalid_argument("Spherical composition review requires ordered loop review");
        if (loop_local_geometry_review && !loop_review_enabled)
            throw std::invalid_argument("Sensor refinement review requires ordered loop review");
        if (loop_shared_division && (!loop_review_enabled || loop_optics != "division"))
            throw std::invalid_argument("Shared loop distortion requires ordered loop review and division optics");
        if (loop_refine_anchors && !loop_review_enabled)
            throw std::invalid_argument("Original descriptor anchor refinement requires ordered loop review");
        if (loop_weight_working && !loop_review_enabled)
            throw std::invalid_argument("Working anchor weights require ordered loop review");
        validate_series_composition_config(composition_config);
        validate_series_mesh_registration_config(native_config);
        if (native_mesh_enabled && colour_config.sampling_geometry == SeriesPhotometryGeometry::direct_pairs)
            throw std::invalid_argument("Native mesh photometry requires the same series source maps");
        if (native_mesh_enabled && (composition_config.projection == SeriesProjectionMode::cylindrical ||
                                    composition_config.projection_focal > 0))
            throw std::invalid_argument("Native source meshes currently require a planar projection");
        if (native_mesh_enabled)
            composition_config.pixel_support = PixelSupport::complete_pixels;
        if (names.size() < 5 || names.size() > 15)
            throw std::invalid_argument("Series requires 5..15 input images");
        const auto target = fs::weakly_canonical(output);
        if (fs::exists(target) && (!fs::is_directory(target) || !fs::is_empty(target)))
            throw std::invalid_argument("Series output must be a new or empty directory");
        std::vector<fs::path> paths;
        for (auto name : names) {
            const auto path = fs::weakly_canonical(fs::path(name));
            if (path.parent_path() == target)
                throw std::invalid_argument("Series output cannot be a source image directory");
            if (std::find(paths.begin(), paths.end(), path) != paths.end())
                throw std::invalid_argument("Duplicate series input path");
            paths.push_back(path);
        }
        std::vector<RgbImage> images;
        std::vector<RgbImage> originals;
        std::vector<NativePixelGrid> grids;
        std::vector<std::uint64_t> original_fingerprints;
        constexpr std::size_t regular_per_image = 8'000'000, regular_total = 32'000'000;
        constexpr std::size_t native_per_image = 16'000'000, native_total = 96'000'000;
        const bool native_input = scene_review_enabled || loop_review_enabled;
        std::size_t total = 0;
        bool reduced_working_grid = false;
        for (const auto &path : paths) {
            auto image = read_rgb8(path, native_input ? native_per_image : regular_per_image);
            const auto area = checked_area(image.width, image.height);
            if (area > (native_input ? native_total : regular_total) - total)
                throw std::invalid_argument("Series total image budget exceeded");
            total += area;
            reduced_working_grid |= area > regular_per_image || total > regular_total;
            images.push_back(std::move(image));
        }
        if (reduced_working_grid) {
            originals = std::move(images);
            for (std::size_t i = 0; i < originals.size(); ++i) {
                const auto &original = originals[i];
                auto working = prepare_working_rgb(original);
                grids.push_back({{original.width, original.height}, {working.image.width, working.image.height}});
                original_fingerprints.push_back(rgb8_fingerprint(original));
                out << "scene_source F" << i << " original " << original.width << 'x' << original.height
                    << " matching " << working.image.width << 'x' << working.image.height << '\n';
                images.push_back(std::move(working.image));
            }
            // Matching retains many dense work buffers. Release original RGB
            // before it starts and bind the subsequent decode to these pixels.
            originals.clear();
            out.flush();
        }
        fs::create_directories(target);
        const auto result = loop_review_enabled ? SeriesPipelineResult{} :
            align_series(images, config, [&](const SeriesPipelineProgress &p) {
            out << p.phase << ' ' << p.completed << '/' << p.total << ' ' << p.strategy << ' ' << p.status;
            if (p.phase == "pairs")
                out << " F" << p.source << " -> F" << p.target;
            out << '\n';
            out.flush();
        });
        std::optional<RotationLoopTraining> loop_training;
        std::vector<PointPair> closure_candidates;
        if (loop_review_enabled) {
            loop_training = match_rotation_loop(images, config.pairs, [&](auto done, auto count) {
                out << "loop_adjacent_pairs " << done << '/' << count << '\n';
                out.flush();
            });
            if (loop_fit_closure && std::ranges::count(loop_training->adjacent_inliers, std::size_t{0}) <= 1)
                closure_candidates = match_rotation_closure(images.front(), images.back(), config.pairs.base);
        }
        if (reduced_working_grid) {
            for (std::size_t i = 0; i < paths.size(); ++i) {
                auto image = read_rgb8(paths[i], native_per_image);
                if (image.width != grids[i].original.width || image.height != grids[i].original.height ||
                    rgb8_fingerprint(image) != original_fingerprints[i])
                    throw std::runtime_error("Original RGB changed after matching-grid preparation");
                originals.push_back(std::move(image));
            }
        }
        std::optional<SeriesMeshRegistration> native;
        auto render_geometry = result;
        if (native_mesh_enabled) {
            native = register_series_source_meshes(images, result, native_config,
                [&](const SeriesPipelineProgress &p) {
                    out << p.phase << ' ' << p.completed << '/' << p.total << ' ' << p.strategy
                        << ' ' << p.status << '\n';
                    out.flush();
                });
            render_geometry.geometry_supported = native->geometry_supported;
            render_geometry.status = native->status;
            if (native->geometry_supported) render_geometry.rejection_reasons.clear();
            else render_geometry.rejection_reasons.push_back(native->status);
            if (native->audit.processing_completed)
                render_geometry.diagnostic_poses = native->audit.original_poses;
            out << "Native mesh geometry: " << native->status << '\n';
        }
        const auto meshes = native && native->uses_source_mesh
            ? std::span<const ForwardSourceMesh>(native->construction.meshes)
            : std::span<const ForwardSourceMesh>{};
        std::optional<SeriesPhotometry> colour;
        if (photometry_enabled) {
            out << "photometry started "
                << (colour_config.sampling_geometry == SeriesPhotometryGeometry::series_poses ? "series_poses"
                                                                                              : "direct_pairs")
                << '\n';
            out.flush();
            colour = estimate_series_photometry(images, render_geometry, colour_config, {}, meshes);
        }
        std::optional<RotationCameraImageReview> camera_review;
        if (camera_review_enabled) {
            const auto fitting_matches = collect_series_fit_matches(render_geometry.initial);
            if (!meshes.empty() || render_geometry.diagnostic_poses.size() != images.size() ||
                fitting_matches.empty()) {
                camera_review.emplace();
                camera_review->completed = true;
                camera_review->model.original_poses = render_geometry.diagnostic_poses;
                camera_review->status = !meshes.empty() ? "refused_camera_nonrigid_source_model"
                                                        : "refused_camera_initial_geometry";
            } else {
                std::vector<NativeGeometryPair> camera_pairs;
                for (std::size_t i = 0; i < render_geometry.initial.edges.size(); ++i) {
                    const auto &e = render_geometry.initial.edges[i];
                    // A supported projective family is not an accepted camera
                    // baseline. All independently accepted direct links remain
                    // mandatory for this new physical family in either case.
                    camera_pairs.push_back({std::min(e.source, e.target), std::max(e.source, e.target),
                                            e.mandatory_pair_gates_passed});
                }
                const auto progress = [&](auto done, auto total) {
                    out << "rotation_camera_native_rgb " << done << '/' << total << '\n';
                    out.flush();
                };
                std::vector<std::vector<Homography>> seeds;
                if (render_geometry.geometry_supported)
                    seeds.push_back(render_geometry.diagnostic_poses);
                else
                    for (const auto &hypothesis : render_geometry.initial.graph.hypotheses)
                        seeds.push_back(hypothesis.to_reference);
                out << "rotation_camera_training_starts " << seeds.size() << " / fixed matches "
                    << fitting_matches.size() << '\n';
                out.flush();
                camera_review = review_rotation_camera_hypotheses(
                    images, seeds, render_geometry.diagnostic_poses, camera_pairs, fitting_matches,
                    render_geometry.initial.graph.reference, progress, camera_bundle_config, automatic_camera_model);
            }
        }
        std::optional<SceneGeometryReview> scene_review;
        const auto &scene_images = reduced_working_grid ? originals : images;
        std::vector<Homography> to_original;
        for (const auto &grid : grids)
            to_original.push_back(working_to_native_grid(grid));
        const auto points_on_originals = [&](auto a, auto b, const PointPair &p) {
            const auto left = project(to_original.at(a), p.left);
            const auto right = project(to_original.at(b), p.right);
            if (!left || !right)
                throw std::logic_error("Could not lift working point pair to the originals");
            return PointPair{*left, *right};
        };
        std::optional<RotationCameraImageReview> loop_cameras;
        RotationSensorRefinementReview sensor_review;
        std::optional<RotationClosureTraining> closure_training;
        std::vector<RotationAnchorWeight> loop_working_weights;
        bool loop_seed_uses_closure = false;
        RotationLoopEvidence loop_evidence;
        if (loop_training) {
            auto &training = *loop_training;
            auto seed = training.open_chain;
            if (loop_fit_closure && std::ranges::count(training.adjacent_inliers, std::size_t{0}) <= 1) {
                const auto grid = [&](std::size_t f) -> NativePixelGrid {
                    if (reduced_working_grid)
                        return grids[f];
                    const SeriesFrame size{scene_images[f].width, scene_images[f].height};
                    return {size, size};
                };
                closure_training = prepare_rotation_closure(scene_images, {grid(0), grid(images.size() - 1)},
                                                            closure_candidates, config.pairs.base.geometry);
                out << "loop_closure_training " << closure_training->matches.size() << " / "
                    << closure_training->descriptor_matches << " descriptor candidates\n";
                if (seed.empty() && closure_training->first_to_last_working) {
                    seed = seed_rotation_loop_with_closure(training, *closure_training->first_to_last_working);
                    loop_seed_uses_closure = !seed.empty();
                    if (loop_seed_uses_closure)
                        out << "loop_seed_connected_by_closing_edge\n";
                }
                out.flush();
            }
            if (!seed.empty() && (!loop_fit_closure || (closure_training && !closure_training->matches.empty()))) {
                if (reduced_working_grid) {
                    seed = lift_native_coordinates(grids, seed).poses;
                    for (auto &match : training.matches)
                        match.points = points_on_originals(match.source, match.target, match.points);
                }
                const std::array seeds{seed};
                const auto progress = [&](auto done, auto count) {
                    out << "loop_native_rgb " << done << '/' << count << '\n';
                    out.flush();
                };
                add_rotation_loop_patches(training, scene_images, [&](auto done, auto count) {
                    out << "loop_training_patches " << done << '/' << count << '\n';
                    out.flush();
                }, seed);
                if (loop_refine_anchors) {
                    refine_rotation_loop_anchors(training, scene_images, seed);
                    out << "loop_anchors_refined " << std::ranges::count_if(training.anchor_updates,
                        [](const RotationAnchorUpdate &row){return row.used;}) << '/'
                        << training.anchor_updates.size() << '\n';
                }
                if (closure_training)
                    training.matches.insert(training.matches.end(), closure_training->matches.begin(),
                                            closure_training->matches.end());
                if (loop_weight_working && reduced_working_grid) {
                    loop_working_weights=weight_working_rotation_anchors(training,grids,
                        closure_training?closure_training->matches.size():0,
                        closure_training?closure_training->seed_inliers:0);
                    out << "loop_working_weights_scaled " << loop_working_weights.size() << '\n';
                }
                out << "loop_camera_training " << training.matches.size()
                    << (loop_fit_closure ? " / closure audit centres reserved\n" : " / first-last pair withheld\n");
                out.flush();
                RotationCameraBundleConfig loop_model;
                loop_model.refine_division_lenses = loop_optics == "division";
                loop_model.shared_normalized_focal = loop_shared_focal;
                loop_model.shared_division_coefficient = loop_shared_division;
                loop_cameras = review_rotation_camera_hypotheses(scene_images, seeds, seed,
                    training.pairs, training.matches, 0, progress, loop_model, loop_optics == "auto");
                loop_evidence = assess_rotation_loop(*loop_cameras);
                if (loop_local_geometry_review) {
                    out << "loop_sensor_training\n";
                    out.flush();
                    sensor_review = review_rotation_sensor_refinement(scene_images, *loop_cameras,
                        [&](auto done, auto count) {
                            out << "loop_sensor_native_rgb " << done << '/' << count << '\n';
                            out.flush();
                        });
                    out << "loop_sensor_result " << sensor_review.status << '\n';
                }
            }
        }
        if(scene_review_enabled) {
            auto matches=collect_series_fit_matches(result.initial);
            if(!matches.empty()&&result.diagnostic_poses.size()==images.size()) {
                std::vector<std::vector<Homography>> seeds;
                if(result.geometry_supported)seeds.push_back(result.diagnostic_poses);
                else for(const auto &h:result.initial.graph.hypotheses)seeds.push_back(h.to_reference);
                if(!seeds.empty()) {
                    std::vector<NativeGeometryPair> pairs;for(const auto &e:result.initial.edges)pairs.push_back({std::min(e.source,e.target),std::max(e.source,e.target),e.mandatory_pair_gates_passed});
                    const auto progress = [&](auto done, auto count) {
                        out << "scene_native_rgb " << done << '/' << count << '\n';
                        out.flush();
                    };
                    const auto reference = result.initial.graph.reference;
                    if (reduced_working_grid) {
                        for (auto &seed : seeds)
                            seed = lift_native_coordinates(grids, seed, {}, reference).poses;
                        const auto sampling = lift_native_coordinates(grids, result.diagnostic_poses, {}, reference);
                        for (auto &match : matches)
                            match.points = points_on_originals(match.source, match.target, match.points);
                        auto edges = result.initial.edges;
                        for (auto &edge : edges) {
                            edge.model.reset(); // Working model belongs to the coarse diagnostic.
                            for (auto &claim : edge.claims)
                                claim.points = points_on_originals(edge.source, edge.target, claim.points);
                        }
                        scene_review = review_scene_geometry(scene_images, seeds, sampling.poses, pairs, matches,
                                                             reference, progress, edges);
                    } else {
                        scene_review = review_scene_geometry(scene_images, seeds, result.diagnostic_poses, pairs,
                                                             matches, reference, progress, result.initial.edges);
                    }
                }
            }
        }
        if (!fs::is_empty(target))
            throw std::runtime_error("Series output changed during processing; no files overwritten");
        if (!loop_training)
            write_series_geometry(reduced_working_grid ? target / "working-geometry" : target, images, names, result, config);
        if (reduced_working_grid) {
            std::ofstream source_grids(target / "source-grids.csv");
            source_grids << std::setprecision(17)
                         << "frame,original_width,original_height,original_rgb8_fingerprint,"
                            "working_width,working_height,original_to_working_sx,original_to_working_sy,"
                            "original_to_working_tx,original_to_working_ty\n";
            for (std::size_t f = 0; f < grids.size(); ++f) {
                const auto &g = grids[f];
                const auto h = native_to_working_grid(g);
                source_grids << f << ',' << g.original.width << ',' << g.original.height << ','
                             << original_fingerprints[f] << ',' << g.working.width << ',' << g.working.height
                             << ',' << h[0] << ',' << h[4] << ',' << h[2] << ',' << h[5] << '\n';
            }
            source_grids.close();
            if (!source_grids)
                throw std::runtime_error("Cannot write original and working source grids");
        }
        if(scene_review_enabled) {
            if(scene_review){write_scene_geometry_review(target/"scene-geometry",scene_images,*scene_review);out<<"Scene geometry review: "<<scene_review->status<<"; publication not upgraded.\n";}
            else{fs::create_directories(target/"scene-geometry");std::ofstream meta(target/"scene-geometry/metrics.json");meta<<"{\"completed\":true,\"status\":\"refused_initial_image_geometry\",\"native_image_supported\":false,\"publication_permitted\":false}\n";meta.close();if(!meta)throw std::runtime_error("Cannot write scene geometry refusal");}
        }
        if (loop_training) {
            const auto folder = target / "rotation-loop";
            fs::create_directory(folder);
            if (loop_cameras)
                write_rotation_camera_review(folder / "cameras", scene_images, *loop_cameras);
            if (loop_spherical_review)
                write_spherical_loop_review(folder / "spherical-review", scene_images,
                                            loop_cameras ? &*loop_cameras : nullptr);
            if (loop_local_geometry_review)
                write_sensor_refinement(folder / "sensor-refinement", scene_images, sensor_review);
            std::ofstream edges(folder / "links.csv"), review(folder / "metrics.json");
            edges << "first,second,training_inliers,pair_geometry_accepted,held_out\n";
            for (std::size_t i = 0; i < loop_training->adjacent_inliers.size(); ++i)
                edges << i << ',' << i + 1 << ',' << loop_training->adjacent_inliers[i] << ','
                      << loop_training->adjacent_pair_geometry_accepted[i] << ",0\n";
            const auto closing_matches = closure_training ? closure_training->matches.size() : 0;
            edges << "0," << images.size() - 1 << ',' << closing_matches << ','
                  << bool(closing_matches) << ',' << !closing_matches << "\n";
            std::ofstream patches(folder / "training-patches.csv");
            patches << std::setprecision(17)
                    << "source,target,cell,sx,sy,tx,ty,match_valid,used,distance,roundtrip,status\n";
            const auto write_patches = [&](std::span<const RotationLoopPatchAttempt> attempts) {
                for (const auto &attempt : attempts) {
                    const auto &o = attempt.observation;
                    patches << o.source << ',' << o.target << ',' << o.cell << ',' << o.source_point.x << ','
                            << o.source_point.y << ',' << o.matched.x << ',' << o.matched.y << ','
                            << o.match_valid << ',' << attempt.used << ',' << o.best_distance << ','
                            << o.roundtrip << ',' << o.status << '\n';
                }
            };
            write_patches(loop_training->patch_attempts);
            if (closure_training)
                write_patches(closure_training->patch_attempts);
            if (loop_refine_anchors) {
                std::ofstream anchors(folder/"anchor-updates.csv");
                anchors << std::setprecision(17)
                        << "row,old_x,old_y,measured_x,measured_y,patch_distance,roundtrip,used,status\n";
                for (const auto &a : loop_training->anchor_updates)
                    anchors << a.row << ',' << a.old_target.x << ',' << a.old_target.y << ','
                            << a.measured_target.x << ',' << a.measured_target.y << ','
                            << a.patch_distance << ',' << a.roundtrip << ',' << a.used << ',' << a.status << '\n';
                anchors.close();
                if (!anchors)
                    throw std::runtime_error("Cannot write original descriptor anchor evidence");
            }
            if (loop_weight_working) {
                std::ofstream weights(folder/"working-anchor-weights.csv");
                weights << std::setprecision(17) << "row,precision_multiplier\n";
                for (const auto &a : loop_working_weights)
                    weights << a.row << ',' << a.multiplier << '\n';
                weights.close();
                if (!weights)
                    throw std::runtime_error("Cannot write working-pixel uncertainty evidence");
            }
            const auto status = closure_training && !closing_matches ? "refused_missing_reserved_closure_matches" :
                !loop_cameras ? "refused_missing_open_chain_proposal" :
                loop_evidence.supported ? "ordered_rotation_loop_supported" :
                loop_cameras->image_supported ? "refused_horizon_or_winding" : loop_cameras->status;
            review << std::boolalpha << "{\"status\":\"" << status
                   << "\",\"optics_policy\":\"" << loop_optics
                   << "\",\"closed_loop_supported\":" << loop_evidence.supported
                   << ",\"closure_fit_requested\":" << loop_fit_closure
                   << ",\"shared_normalized_focal\":" << loop_shared_focal
                   << ",\"shared_division_coefficient\":" << loop_shared_division
                   << ",\"seed_used_closing_edge\":" << loop_seed_uses_closure
                   << ",\"first_last_pair_excluded_from_camera_fitting\":" << !closing_matches
                   << ",\"closure_fitting_matches\":" << closing_matches
                   << ",\"closing_pair_supported\":" << loop_evidence.closing_pair_supported
                   << ",\"camera_native_audit_performed\":" << (loop_cameras && loop_cameras->native.processing_completed)
                   << ",\"sensor_refinement_requested\":" << loop_local_geometry_review
                   << ",\"training_matches\":" << loop_training->matches.size()
                   << ",\"native_anchor_refinement_requested\":" << loop_refine_anchors
                   << ",\"native_anchor_rows\":" << loop_training->anchor_updates.size()
                   << ",\"native_anchor_updates\":" << std::ranges::count_if(loop_training->anchor_updates,
                        [](const RotationAnchorUpdate &row){return row.used;})
                   << ",\"working_anchor_weighting_requested\":" << loop_weight_working
                   << ",\"working_anchor_weights_scaled\":" << loop_working_weights.size()
                   << ",\"winding\":" << loop_evidence.winding
                   << ",\"supported_neighbours\":" << loop_evidence.supported_neighbours
                   << ",\"horizon_samples\":" << loop_evidence.horizon_samples
                   << ",\"horizon_covered\":" << loop_evidence.horizon_covered
                   << ",\"horizon_continuously_covered\":" << loop_evidence.horizon_continuously_covered
                   << ",\"horizon_empty_segments\":" << loop_evidence.horizon_empty_segments
                   << ",\"horizon_unproved_segments\":" << loop_evidence.horizon_unproved_segments;
            if (closure_training)
                review << ",\"closure_descriptor_matches\":" << closure_training->descriptor_matches
                       << ",\"closure_matches_in_reserved_neighbourhoods\":" << closure_training->reserved_matches
                       << ",\"closure_descriptor_inliers\":" << closure_training->seed_inliers
                       << ",\"closure_reserved_first_centres\":" << closure_training->reserved_first_centres
                       << ",\"closure_reserved_last_centres\":" << closure_training->reserved_last_centres
                       << ",\"closure_reserved_radius_px\":" << closure_training->reserved_radius;
            review << ",\"panorama_permitted\":false}\n";
            edges.close();
            patches.close();
            review.close();
            if (!edges || !patches || !review)
                throw std::runtime_error("Cannot write ordered loop evidence");
            out << "Ordered rotation loop: " << status << '\n';
        }
        if (camera_review) {
            write_rotation_camera_review(target / "rotation-camera-review", images, *camera_review);
            out << "Rotation camera review: " << camera_review->status
                << "; no panorama publication upgrade.\n";
            if (camera_review->bundle)
                out << "Camera bundle: " << camera_review->bundle_status << "; cost "
                    << camera_review->bundle->initial_cost << " -> " << camera_review->bundle->final_cost
                    << ".\n";
        }
        if (native) {
            std::ofstream state(target / "native-mesh.json");
            state << std::boolalpha << "{\"status\":\"" << native->status
                  << "\",\"processing_completed\":" << native->completed
                  << ",\"geometry_supported\":" << native->geometry_supported
                  << ",\"selected_geometry_model\":\""
                  << (!native->audit.processing_completed ? "none"
                      : native->uses_source_mesh          ? "source_mesh"
                                                          : "global_homographies")
                  << '"' << ",\"global_refinement_adopted\":" << native->global_refinement_adopted
                  << ",\"source_mesh_complete\":"
                  << (native->uses_source_mesh && native->construction.complete)
                  << ",\"source_mesh_proposal_complete\":" << native->construction.complete
                  << ",\"source_vertices\":"
                  << (native->uses_source_mesh ? native->construction.source_vertices : 0)
                  << ",\"mesh_proposal_vertices\":" << native->construction.source_vertices
                  << ",\"lattice_vertices\":" << native->construction.lattice_vertices
                  << ",\"image_only_observations\":" << native->features.observations.size()
                  << ",\"reference\":" << native->features.reference
                  << ",\"planned_feature_queries\":" << native->features.planned_queries
                  << ",\"native_descriptor_operator\":\""
                  << (native_config.audit.descriptor == NativePatchDescriptor::gaussian_grid
                          ? "gaussian_grid_v1"
                          : "pixel_values")
                  << '"' << ",\"native_query_placement\":\""
                  << (native_config.audit.query_placement == NativeQueryPlacement::source_harris_positive
                          ? "source_harris_positive_v1"
                      : native_config.audit.query_placement == NativeQueryPlacement::source_harris
                          ? "source_harris_v1"
                          : "grid_centres")
                  << '"' << ",\"landmark_support_is_dense_pixel_certification\":false"
                  << ",\"native_feature_operator\":\""
                  << (native_config.features.matching.sampling == NativePatchSampling::common_footprint
                          ? "common_footprint_gaussian_v1"
                          : "point_pixel_values")
                  << "\",\"local_mesh_proposal_enabled\":" << native_config.propose_local_mesh
                  << ",\"source_grid_step_px\":" << native_config.mesh.grid_step
                  << ",\"numerical_mesh_warm_start\":\""
                  << (native_config.mesh.warm_start == NativeMeshWarmStart::global_projective
                          ? "global_projective"
                          : "common_lattice")
                  << '"' << ",\"maximum_frame_vertices\":" << native_config.mesh.maximum_frame_vertices
                  << ",\"maximum_lattice_vertices\":" << native_config.mesh.maximum_lattice_vertices
                  << ",\"source_solver_iterations\":" << native_config.mesh.maximum_iterations
                  << ",\"source_solver_tolerance_px\":" << native_config.mesh.tolerance_pixels
                  << ",\"reference_files_loaded\":false,\"independent_scene_"
                     "accuracy_claimed\":false}\n";
            state.flush();
            if (!state)
                throw std::runtime_error("Cannot write native mesh state");
            std::ofstream observations(target / "native-features.csv");
            if (native->construction.failure) {
                const auto &f = *native->construction.failure;
                std::ofstream detail(target / "native-mesh-failure.json");
                detail << std::setprecision(17) << "{\"frame\":" << f.frame << ",\"vertex\":" << f.vertex
                       << ",\"source_x\":" << f.source_point.x << ",\"source_y\":" << f.source_point.y
                       << ",\"iterations\":" << f.iterations << ",\"last_fixed_point_update\":" << f.residual
                       << ",\"solver_status\":\"" << f.solver_status
                       << "\",\"partial_mesh_adopted\":false}\n";
                detail.flush();
                if (!detail)
                    throw std::runtime_error("Cannot write native mesh failure witness");
            }
            observations << std::setprecision(17) << "source,target,sx,sy,tx,ty\n";
            for (const auto &o : native->features.observations)
                observations << o.source << ',' << o.target << ',' << o.source_point.x << ','
                             << o.source_point.y << ',' << o.target_point.x << ',' << o.target_point.y
                             << '\n';
            observations.flush();
            if (!observations)
                throw std::runtime_error("Cannot write native feature observations");
            std::ofstream attempts(target / "native-feature-attempts.csv");
            attempts << std::setprecision(17)
                     << "source,target,cell,search_radius,sx,sy,mx,my,eligible,"
                        "match_valid,roundtrip,best_distance,status\n";
            for (const auto &attempt : native->features.attempts) {
                const auto &o = attempt.measurement;
                attempts << attempt.source << ',' << attempt.target << ',' << attempt.cell << ','
                         << attempt.search_radius << ',' << o.source_point.x << ',' << o.source_point.y << ','
                         << o.matched.x << ',' << o.matched.y << ',' << o.eligible << ',' << o.match_valid
                         << ',' << o.roundtrip << ',' << o.best_distance << ',' << o.status << '\n';
            }
            attempts.flush();
            if (!attempts)
                throw std::runtime_error("Cannot write native feature attempts");
            if (native->audit.processing_completed) {
                write_native_image_geometry(target / "native-geometry", images, native->audit.original_poses,
                                            native->audit, native_config.audit);
                if (!native->audit.image_alignment_supported) {
                    const auto regions=target/"native-geometry/failure-regions.csv";
                    write_native_failure_regions(regions,native->audit);
                    out<<"Native RGB failure regions: "<<regions<<'\n';
                }
            }
            if ((native->global_guard || native->mesh_guard) && native->baseline_audit.processing_completed)
                write_native_image_geometry(target / "native-global-baseline", images,
                                            native->baseline_audit.original_poses, native->baseline_audit,
                                            native_config.audit, false);
            if (native->global_audit.processing_completed &&
                (native->uses_source_mesh ||
                 native->audit.original_poses != native->global_audit.original_poses))
                write_native_image_geometry(target / "native-global-proposal", images,
                                            native->global_audit.original_poses, native->global_audit,
                                            native_config.audit, false);
            if (!native->uses_source_mesh && native->proposed_audit.processing_completed)
                write_native_image_geometry(target / "native-mesh-proposal", images,
                                            native->proposed_audit.original_poses, native->proposed_audit,
                                            native_config.audit, false);
            if (native->mesh_guard || native->global_guard) {
                const auto &guard = native->mesh_guard ? *native->mesh_guard : *native->global_guard;
                std::ofstream decision(target / "native-model-guard.json");
                decision << std::boolalpha << "{\"mesh_adopted\":" << native->uses_source_mesh
                         << ",\"global_refinement_adopted\":" << native->global_refinement_adopted
                         << ",\"guard_scope\":\"" << (native->mesh_guard ? "mesh" : "global") << '"'
                         << ",\"nonregressing\":" << guard.nonregressing
                         << ",\"frozen_targets_nonregressing\":" << guard.frozen_targets_nonregressing
                         << ",\"newly_exceeded_frozen_points\":" << guard.newly_exceeded_frozen_points
                         << ",\"frozen_points\":" << guard.points.size()
                         << ",\"material_gain\":" << guard.material_gain
                         << ",\"regressed_pairs\":" << guard.regressed_pairs
                         << ",\"missing_eligible\":" << guard.missing_eligible
                         << ",\"missing_matches\":" << guard.missing_matches << ",\"global_nonregressing\":"
                         << (native->global_guard && native->global_guard->nonregressing)
                         << ",\"global_frozen_targets_nonregressing\":"
                         << (native->global_guard && native->global_guard->frozen_targets_nonregressing)
                         << ",\"global_newly_exceeded_frozen_points\":"
                         << (native->global_guard ? native->global_guard->newly_exceeded_frozen_points : 0)
                         << ",\"global_material_gain\":"
                         << (native->global_guard && native->global_guard->material_gain)
                         << ",\"global_regressed_pairs\":"
                         << (native->global_guard ? native->global_guard->regressed_pairs : 0)
                         << ",\"global_missing_eligible\":"
                         << (native->global_guard ? native->global_guard->missing_eligible : 0)
                         << ",\"global_missing_matches\":"
                         << (native->global_guard ? native->global_guard->missing_matches : 0) << "}\n";
                decision.flush();
                if (!decision)
                    throw std::runtime_error("Cannot write native model guard decision");
                std::ofstream pair_guard(target / "native-model-guard-pairs.csv");
                pair_guard << std::setprecision(17)
                           << "scope,pair,points,median_before,median_after,p95_"
                              "before,p95_after,regressed\n";
                const auto rows = [&](std::string_view scope, const auto &value) {
                    if (value)
                        for (const auto &p : value->pairs)
                            pair_guard << scope << ',' << p.pair << ',' << p.points << ',' << p.median_before
                                       << ',' << p.median_after << ',' << p.p95_before << ',' << p.p95_after
                                       << ',' << p.regressed << '\n';
                };
                rows("global", native->global_guard);
                rows("mesh_from_selected", native->mesh_guard);
                rows("mesh_from_initial", native->mesh_guard_from_baseline);
                pair_guard.flush();
                if (!pair_guard)
                    throw std::runtime_error("Cannot write frozen model guard pairs");
            }
        }
        if (colour) {
            write_series_photometry(target / "photometry", images, render_geometry, *colour, colour_config);
            out << "Series photometry: " << colour->status << "; final panorama not permitted by this stage.\n";
        }
        bool composition_completed = false, panorama_permitted = false, review_available = false;
        bool area_review_completed = false, area_transitions_supported = false,area_review_available=false;
        std::string_view area_review_status = "not_requested";
        std::string_view composition_status = "not_requested";
        if (composition_enabled) {
            const auto composed = compose_series(images, render_geometry, *colour, composition_config,
                {}, meshes, native && native->audit.processing_completed ? &native->audit : nullptr);
            write_series_composition(target / "composition", composed, images.size(), composition_config);
            if (area_borders_enabled) {
                const auto area_review = review_series_area_borders(
                    images, composed, *colour, composition_config.conflict_threshold);
                write_series_area_border_review(target / "area-border-review", area_review);
                area_review_completed = area_review.completed;
                area_review_available=area_review.review_available;
                area_transitions_supported = area_review.transitions_supported;
                area_review_status = area_review.status;
                out << "Series area borders: " << area_review.status
                    << "; review only, no geometry/publication upgrade.\n";
            }
            composition_completed = composed.completed;
            panorama_permitted = series_panorama_permitted(composed);
            review_available = composed.completed && !panorama_permitted;
            composition_status = composed.status;
            out << "Series composition: " << composed.status << "; guarded projected candidate "
                << (series_panorama_permitted(composed) ? "written" : "refused") << ".\n";
            if (series_panorama_permitted(composed))
                out << "Rectangular view: " << (target / "composition/panorama-framed.png").string()
                    << "; full observed union preserved separately.\n";
            else if (composed.completed && composed.original_colours_for_review)
                out << "Original-colour REVIEW: " << (target / "composition/panorama-review.png").string()
                    << "; mandatory risk map, no calibrated panorama permission.\n";
        }
        // One final application-facing decision. Stage-local geometry.json is
        // initial matching evidence, not the selected native/colour/export
        // decision. Commit this marker only after every requested writer has
        // finished, so an interrupted run is never reported as completed.
        {
            const auto scene_source_map = !scene_review ? "none" :
                scene_review->rotation && !selected_rotation_cameras(*scene_review->rotation).empty() ? "rotation_camera" :
                !scene_review->native.source_meshes.empty() ? "local_source_mesh" :
                scene_review->projective ? "projective_lens" : "none";
            const auto pending = target / "pipeline-state.partial.json";
            std::ofstream state(pending);
            state << std::boolalpha << "{\"schema_version\":1,\"processing_completed\":true"
                  << ",\"frames\":" << images.size()
                  << ",\"reduced_matching_grid\":" << reduced_working_grid
                  << ",\"initial_geometry_supported\":" << result.geometry_supported
                  << ",\"native_geometry_requested\":" << native_mesh_enabled
                  << ",\"native_geometry_supported\":";
            if (native) state << native->geometry_supported; else state << "null";
            state << ",\"selected_geometry_model\":\""
                  << (loop_review_enabled ? loop_cameras && loop_cameras->model.available ? "rotation_camera" : "none" :
                      reduced_working_grid ? scene_source_map : native && native->uses_source_mesh ? "source_mesh" :
                      native && native->global_refinement_adopted ? "refined_homographies" : "global_homographies")
                  << "\",\"geometry_supported\":"
                  << (loop_review_enabled ? loop_evidence.supported :
                      reduced_working_grid ? (scene_review && scene_review->image_supported)
                                           : render_geometry.geometry_supported)
                  << ",\"photometry_requested\":" << photometry_enabled
                  << ",\"photometry_supported\":";
            if (colour) state << colour->supported; else state << "null";
            state << ",\"composition_requested\":" << composition_enabled
                  << ",\"composition_completed\":" << composition_completed
                  << ",\"composition_status\":\"" << composition_status << '"'
                  << ",\"panorama_permitted\":" << panorama_permitted
                  << ",\"review_available\":" << review_available
                  << ",\"native_area_borders_requested\":" << area_borders_enabled
                  << ",\"native_area_review_completed\":" << area_review_completed
                  << ",\"native_area_data_review_available\":"<<area_review_available
                  << ",\"native_area_transitions_supported\":" << area_transitions_supported
                  << ",\"native_area_review_status\":\"" << area_review_status << '"'
                  << ",\"rotation_camera_review_requested\":" << camera_review_enabled
                  << ",\"scene_geometry_review_requested\":" << scene_review_enabled
                  << ",\"rotation_loop_review_requested\":" << loop_review_enabled
                  << ",\"rotation_loop_supported\":" << loop_evidence.supported
                  << ",\"scene_geometry_review_completed\":" << (scene_review_enabled&&(!scene_review||scene_review->completed))
                  << ",\"scene_geometry_native_image_supported\":" << (scene_review&&scene_review->image_supported)
                  << ",\"scene_geometry_local_refinement_attempted\":" << (scene_review&&bool(scene_review->local_refinement))
                  << ",\"scene_geometry_local_refinement_adopted\":" << (scene_review&&scene_review->local_adopted)
                  << ",\"scene_geometry_selected_source_map\":\"" << scene_source_map << '"'
                  << ",\"rotation_camera_division_requested\":" << camera_bundle_config.refine_division_lenses
                  << ",\"rotation_camera_automatic_model_requested\":" << (camera_review_enabled && automatic_camera_model)
                  << ",\"rotation_camera_review_completed\":" << (camera_review&&camera_review->completed)
                  << ",\"rotation_camera_native_image_supported\":" << (camera_review&&camera_review->image_supported)
                  << ",\"spherical_direction_review_available\":" << (camera_review&&camera_review->model.available)
                  << ",\"original_colour_review_requested\":"
                  << (composition_config.colour_policy == SeriesColourPolicy::original_colours_for_review)
                  << ",\"spherical_coverage_assessed\":false,\"series_reliability_calibrated\":false}\n";
            state.close();
            if (!state) throw std::runtime_error("Cannot commit final pipeline decision");
            fs::rename(pending, target / "pipeline-state.json");
        }
        if (!loop_training)
            out << "Series geometry: " << result.status << "; diagnostics in " << target.string()
                << "; spherical panorama and independent-scene validation are not completed by this command.\n";
        return 0;
    } catch (const std::exception &e) {
        err << "panorama_align_series: " << e.what() << '\n';
        return 2;
    }
}
