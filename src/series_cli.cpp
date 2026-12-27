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
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace panorama {
namespace {
namespace fs = std::filesystem;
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

// All options and their dependencies are resolved before touching either directory.
struct SeriesCommand {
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
    fs::path output;

    explicit SeriesCommand(std::span<const std::string_view> args);
    void validate() const;
};

SeriesCommand::SeriesCommand(std::span<const std::string_view> args) : output(args[1]) {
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
    validate();
    if (native_mesh_enabled)
        composition_config.pixel_support = PixelSupport::complete_pixels;
}

void SeriesCommand::validate() const {
    validate_series_pipeline_config(config);
    if (scene_review_enabled && (composition_enabled || native_mesh_enabled || camera_review_enabled || photometry_enabled))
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
    validate_series_photometry_config(colour_config);
    if (names.size() < 5 || names.size() > 15)
        throw std::invalid_argument("Series requires 5..15 input images");
}

struct SeriesPaths {
    fs::path target;
    std::vector<fs::path> inputs;
};

SeriesPaths resolve_paths(const SeriesCommand &cmd) {
    const auto target = fs::weakly_canonical(cmd.output);
    if (fs::exists(target) && (!fs::is_directory(target) || !fs::is_empty(target)))
        throw std::invalid_argument("Series output must be a new or empty directory");
    std::vector<fs::path> paths;
    for (auto name : cmd.names) {
        const auto path = fs::weakly_canonical(fs::path(name));
        if (path.parent_path() == target)
            throw std::invalid_argument("Series output cannot be a source image directory");
        if (std::find(paths.begin(), paths.end(), path) != paths.end())
            throw std::invalid_argument("Duplicate series input path");
        paths.push_back(path);
    }
    return {target, std::move(paths)};
}

struct SeriesInputs {
    std::vector<RgbImage> images;
    std::vector<RgbImage> originals;
    std::vector<NativePixelGrid> grids;
    std::vector<std::uint64_t> original_fingerprints;
    std::vector<Homography> to_original;
    bool reduced() const { return !grids.empty(); }
    std::span<const RgbImage> scene_images() const { return reduced() ? originals : images; }

    void reload_originals(std::span<const fs::path> paths);
    PointPair points_on_originals(std::size_t a, std::size_t b, const PointPair &p) const;
};

constexpr std::size_t native_per_image = 16'000'000;

SeriesInputs load_sources(std::span<const fs::path> paths, bool native_input, std::ostream &out) {
    SeriesInputs input;
    auto &images = input.images;
    constexpr std::size_t regular_per_image = 8'000'000, regular_total = 32'000'000;
    constexpr std::size_t native_total = 96'000'000;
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
        // Release original RGB before dense matching. Verify it again when reloading.
        auto originals = std::exchange(images, {});
        for (std::size_t i = 0; i < originals.size(); ++i) {
            const auto &original = originals[i];
            auto working = prepare_working_rgb(original);
            input.grids.push_back({{original.width, original.height}, {working.image.width, working.image.height}});
            input.original_fingerprints.push_back(rgb8_fingerprint(original));
            out << "scene_source F" << i << " original " << original.width << 'x' << original.height
                << " matching " << working.image.width << 'x' << working.image.height << '\n';
            images.push_back(std::move(working.image));
        }
        out.flush();
    }
    return input;
}

void SeriesInputs::reload_originals(std::span<const fs::path> paths) {
    if (!reduced())
        return;
    for (std::size_t i = 0; i < paths.size(); ++i) {
        auto image = read_rgb8(paths[i], native_per_image);
        if (image.width != grids[i].original.width || image.height != grids[i].original.height ||
            rgb8_fingerprint(image) != original_fingerprints[i])
            throw std::runtime_error("Original RGB changed after matching-grid preparation");
        originals.push_back(std::move(image));
    }
    for (const auto &grid : grids)
        to_original.push_back(working_to_native_grid(grid));
}

PointPair SeriesInputs::points_on_originals(std::size_t a, std::size_t b, const PointPair &p) const {
    const auto left = project(to_original.at(a), p.left);
    const auto right = project(to_original.at(b), p.right);
    if (!left || !right)
        throw std::logic_error("Could not lift working point pair to the originals");
    return PointPair{*left, *right};
}

struct LoopResult {
    RotationLoopTraining training;
    std::optional<RotationCameraImageReview> cameras;
    RotationSensorRefinementReview sensor_review;
    std::optional<RotationClosureTraining> closure_training;
    std::vector<RotationAnchorWeight> working_weights;
    bool seed_uses_closure = false;
    RotationLoopEvidence evidence;
};

struct SeriesResult {
    SeriesPipelineResult initial;
    std::optional<SeriesMeshRegistration> native;
    std::optional<SeriesPipelineResult> native_geometry;
    std::optional<SeriesPhotometry> colour;
    std::optional<RotationCameraImageReview> camera_review;
    std::optional<SceneGeometryReview> scene_review;
    std::optional<LoopResult> loop;

    const SeriesPipelineResult &render_geometry() const {
        return native_geometry ? *native_geometry : initial;
    }

    std::span<const ForwardSourceMesh> meshes() const {
        if (native && native->uses_source_mesh)
            return native->construction.meshes;
        return {};
    }
};

std::vector<std::vector<Homography>> camera_seeds(const SeriesPipelineResult &geometry) {
    std::vector<std::vector<Homography>> seeds;
    if (geometry.geometry_supported)
        seeds.push_back(geometry.diagnostic_poses);
    else
        for (const auto &hypothesis : geometry.initial.graph.hypotheses)
            seeds.push_back(hypothesis.to_reference);
    return seeds;
}

std::vector<NativeGeometryPair> camera_links(const SeriesPipelineResult &geometry) {
    std::vector<NativeGeometryPair> pairs;
    // Accepted direct links remain mandatory for the physical model.
    for (const auto &e : geometry.initial.edges)
        pairs.push_back({std::min(e.source, e.target), std::max(e.source, e.target), e.mandatory_pair_gates_passed});
    return pairs;
}

RotationCameraImageReview run_camera_review(const SeriesCommand &cmd, std::span<const RgbImage> images,
                                             const SeriesResult &result, std::ostream &out) {
    const auto &render_geometry = result.render_geometry();
    const auto meshes = result.meshes();
    const auto fitting_matches = collect_series_fit_matches(render_geometry.initial);
    if (!meshes.empty() || render_geometry.diagnostic_poses.size() != images.size() ||
        fitting_matches.empty()) {
        RotationCameraImageReview camera_review;
        camera_review.completed = true;
        camera_review.model.original_poses = render_geometry.diagnostic_poses;
        camera_review.status = !meshes.empty() ? "refused_camera_nonrigid_source_model"
                                                : "refused_camera_initial_geometry";
        return camera_review;
    }
    const auto camera_pairs = camera_links(render_geometry);
    const auto seeds = camera_seeds(render_geometry);
    const auto progress = [&](auto done, auto total) {
        out << "rotation_camera_native_rgb " << done << '/' << total << '\n';
        out.flush();
    };
    out << "rotation_camera_training_starts " << seeds.size() << " / fixed matches "
        << fitting_matches.size() << '\n';
    out.flush();
    return review_rotation_camera_hypotheses(
        images, seeds, render_geometry.diagnostic_poses, camera_pairs, fitting_matches,
        render_geometry.initial.graph.reference, progress, cmd.camera_bundle_config, cmd.automatic_camera_model);
}

std::optional<SceneGeometryReview> run_scene_review(const SeriesInputs &input, const SeriesPipelineResult &result,
                                                    std::ostream &out) {
    auto matches = collect_series_fit_matches(result.initial);
    if (matches.empty() || result.diagnostic_poses.size() != input.images.size())
        return std::nullopt;
    auto seeds = camera_seeds(result);
    if (seeds.empty())
        return std::nullopt;
    const auto pairs = camera_links(result);
    const auto scene_images = input.scene_images();
    const auto progress = [&](auto done, auto count) {
        out << "scene_native_rgb " << done << '/' << count << '\n';
        out.flush();
    };
    const auto reference = result.initial.graph.reference;
    if (input.reduced()) {
        for (auto &seed : seeds)
            seed = lift_native_coordinates(input.grids, seed, {}, reference).poses;
        const auto sampling = lift_native_coordinates(input.grids, result.diagnostic_poses, {}, reference);
        for (auto &match : matches)
            match.points = input.points_on_originals(match.source, match.target, match.points);
        auto edges = result.initial.edges;
        for (auto &edge : edges) {
            edge.model.reset(); // Working model belongs to the coarse diagnostic.
            for (auto &claim : edge.claims)
                claim.points = input.points_on_originals(edge.source, edge.target, claim.points);
        }
        return review_scene_geometry(scene_images, seeds, sampling.poses, pairs, matches,
                                     reference, progress, edges);
    }
    return review_scene_geometry(scene_images, seeds, result.diagnostic_poses, pairs,
                                 matches, reference, progress, result.initial.edges);
}

LoopResult run_ordered_loop(const SeriesCommand &cmd, SeriesInputs &input, std::span<const fs::path> paths,
                            std::ostream &out) {
    LoopResult loop;
    const auto &images = input.images;
    auto &training = loop.training;
    training = match_rotation_loop(images, cmd.config.pairs, [&](auto done, auto count) {
        out << "loop_adjacent_pairs " << done << '/' << count << '\n';
        out.flush();
    });
    const bool fit_closure = cmd.loop_fit_closure && std::ranges::count(training.adjacent_inliers, std::size_t{0}) <= 1;
    std::vector<PointPair> closure_candidates;
    if (fit_closure)
        closure_candidates = match_rotation_closure(images.front(), images.back(), cmd.config.pairs.base);

    input.reload_originals(paths);
    const auto scene_images = input.scene_images();
    const auto &grids = input.grids;
    auto seed = training.open_chain;
    if (fit_closure) {
        const auto grid = [&](std::size_t f) -> NativePixelGrid {
            if (input.reduced())
                return grids[f];
            const SeriesFrame size{scene_images[f].width, scene_images[f].height};
            return {size, size};
        };
        loop.closure_training = prepare_rotation_closure(scene_images, {grid(0), grid(images.size() - 1)},
                                                         closure_candidates, cmd.config.pairs.base.geometry);
        out << "loop_closure_training " << loop.closure_training->matches.size() << " / "
            << loop.closure_training->descriptor_matches << " descriptor candidates\n";
        if (seed.empty() && loop.closure_training->first_to_last_working) {
            seed = seed_rotation_loop_with_closure(training, *loop.closure_training->first_to_last_working);
            loop.seed_uses_closure = !seed.empty();
            if (loop.seed_uses_closure)
                out << "loop_seed_connected_by_closing_edge\n";
        }
        out.flush();
    }
    if (seed.empty() || (cmd.loop_fit_closure && (!loop.closure_training || loop.closure_training->matches.empty())))
        return loop;
    if (input.reduced()) {
        seed = lift_native_coordinates(grids, seed).poses;
        for (auto &match : training.matches)
            match.points = input.points_on_originals(match.source, match.target, match.points);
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
    if (cmd.loop_refine_anchors) {
        refine_rotation_loop_anchors(training, scene_images, seed);
        out << "loop_anchors_refined " << std::ranges::count_if(training.anchor_updates,
            [](const RotationAnchorUpdate &row) { return row.used; }) << '/'
            << training.anchor_updates.size() << '\n';
    }
    if (loop.closure_training)
        training.matches.insert(training.matches.end(), loop.closure_training->matches.begin(),
                                loop.closure_training->matches.end());
    if (cmd.loop_weight_working && input.reduced()) {
        loop.working_weights = weight_working_rotation_anchors(training, grids,
            loop.closure_training ? loop.closure_training->matches.size() : 0,
            loop.closure_training ? loop.closure_training->seed_inliers : 0);
        out << "loop_working_weights_scaled " << loop.working_weights.size() << '\n';
    }
    out << "loop_camera_training " << training.matches.size()
        << (cmd.loop_fit_closure ? " / closure audit centres reserved\n" : " / first-last pair withheld\n");
    out.flush();
    RotationCameraBundleConfig loop_model;
    loop_model.refine_division_lenses = cmd.loop_optics == "division";
    loop_model.shared_normalized_focal = cmd.loop_shared_focal;
    loop_model.shared_division_coefficient = cmd.loop_shared_division;
    loop.cameras = review_rotation_camera_hypotheses(scene_images, seeds, seed,
        training.pairs, training.matches, 0, progress, loop_model, cmd.loop_optics == "auto");
    loop.evidence = assess_rotation_loop(*loop.cameras);
    if (cmd.loop_local_geometry_review) {
        out << "loop_sensor_training\n";
        out.flush();
        loop.sensor_review = review_rotation_sensor_refinement(scene_images, *loop.cameras,
            [&](auto done, auto count) {
                out << "loop_sensor_native_rgb " << done << '/' << count << '\n';
                out.flush();
            });
        out << "loop_sensor_result " << loop.sensor_review.status << '\n';
    }
    return loop;
}

void register_native_geometry(const SeriesMeshRegistrationConfig &native_config, std::span<const RgbImage> images,
                              SeriesResult &result, std::ostream &out) {
    auto &native = result.native;
    native = register_series_source_meshes(images, result.initial, native_config,
        [&](const SeriesPipelineProgress &p) {
            out << p.phase << ' ' << p.completed << '/' << p.total << ' ' << p.strategy
                << ' ' << p.status << '\n';
            out.flush();
        });
    auto &render_geometry = result.native_geometry.emplace(result.initial);
    render_geometry.geometry_supported = native->geometry_supported;
    render_geometry.status = native->status;
    if (native->geometry_supported)
        render_geometry.rejection_reasons.clear();
    else
        render_geometry.rejection_reasons.push_back(native->status);
    if (native->audit.processing_completed)
        render_geometry.diagnostic_poses = native->audit.original_poses;
    out << "Native mesh geometry: " << native->status << '\n';
}

SeriesResult process_series(const SeriesCommand &cmd, SeriesInputs &input, std::span<const fs::path> paths,
                            std::ostream &out) {
    SeriesResult result;
    if (cmd.loop_review_enabled) {
        result.loop = run_ordered_loop(cmd, input, paths, out);
        return result;
    }

    const auto &images = input.images;
    result.initial = align_series(images, cmd.config, [&](const SeriesPipelineProgress &p) {
        out << p.phase << ' ' << p.completed << '/' << p.total << ' ' << p.strategy << ' ' << p.status;
        if (p.phase == "pairs")
            out << " F" << p.source << " -> F" << p.target;
        out << '\n';
        out.flush();
    });
    input.reload_originals(paths);
    if (cmd.native_mesh_enabled)
        register_native_geometry(cmd.native_config, images, result, out);
    if (cmd.photometry_enabled) {
        out << "photometry started "
            << (cmd.colour_config.sampling_geometry == SeriesPhotometryGeometry::series_poses ? "series_poses"
                                                                                          : "direct_pairs")
            << '\n';
        out.flush();
        result.colour = estimate_series_photometry(images, result.render_geometry(), cmd.colour_config, {}, result.meshes());
    }
    if (cmd.camera_review_enabled)
        result.camera_review = run_camera_review(cmd, images, result, out);
    if (cmd.scene_review_enabled)
        result.scene_review = run_scene_review(input, result.initial, out);
    return result;
}


void write_source_grids(const fs::path &target, const SeriesInputs &input) {
    std::ofstream source_grids(target / "source-grids.csv");
    source_grids << std::setprecision(17)
                 << "frame,original_width,original_height,original_rgb8_fingerprint,"
                    "working_width,working_height,original_to_working_sx,original_to_working_sy,"
                    "original_to_working_tx,original_to_working_ty\n";
    for (std::size_t f = 0; f < input.grids.size(); ++f) {
        const auto &g = input.grids[f];
        const auto h = native_to_working_grid(g);
        source_grids << f << ',' << g.original.width << ',' << g.original.height << ','
                     << input.original_fingerprints[f] << ',' << g.working.width << ',' << g.working.height
                     << ',' << h[0] << ',' << h[4] << ',' << h[2] << ',' << h[5] << '\n';
    }
    source_grids.close();
    if (!source_grids)
        throw std::runtime_error("Cannot write original and working source grids");
}

void write_scene_result(const fs::path &folder, std::span<const RgbImage> images,
                        const std::optional<SceneGeometryReview> &review, std::ostream &out) {
    if (review) {
        write_scene_geometry_review(folder, images, *review);
        out << "Scene geometry review: " << review->status << "; publication not upgraded.\n";
        return;
    }
    fs::create_directories(folder);
    std::ofstream meta(folder / "metrics.json");
    meta << R"({"completed":true,"status":"refused_initial_image_geometry","native_image_supported":false,"publication_permitted":false})" << '\n';
    meta.close();
    if (!meta)
        throw std::runtime_error("Cannot write scene geometry refusal");
}

void write_loop_result(const fs::path &folder, const SeriesCommand &cmd, std::span<const RgbImage> scene_images,
                       const LoopResult &loop, std::ostream &out) {
    fs::create_directory(folder);
    if (loop.cameras)
        write_rotation_camera_review(folder / "cameras", scene_images, *loop.cameras);
    if (cmd.loop_spherical_review)
        write_spherical_loop_review(folder / "spherical-review", scene_images,
                                    loop.cameras ? &*loop.cameras : nullptr);
    if (cmd.loop_local_geometry_review)
        write_sensor_refinement(folder / "sensor-refinement", scene_images, loop.sensor_review);
    std::ofstream edges(folder / "links.csv"), review(folder / "metrics.json");
    edges << "first,second,training_inliers,pair_geometry_accepted,held_out\n";
    for (std::size_t i = 0; i < loop.training.adjacent_inliers.size(); ++i)
        edges << i << ',' << i + 1 << ',' << loop.training.adjacent_inliers[i] << ','
              << loop.training.adjacent_pair_geometry_accepted[i] << ",0\n";
    const auto closing_matches = loop.closure_training ? loop.closure_training->matches.size() : 0;
    edges << "0," << scene_images.size() - 1 << ',' << closing_matches << ','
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
    write_patches(loop.training.patch_attempts);
    if (loop.closure_training)
        write_patches(loop.closure_training->patch_attempts);
    if (cmd.loop_refine_anchors) {
        std::ofstream anchors(folder / "anchor-updates.csv");
        anchors << std::setprecision(17)
                << "row,old_x,old_y,measured_x,measured_y,patch_distance,roundtrip,used,status\n";
        for (const auto &a : loop.training.anchor_updates)
            anchors << a.row << ',' << a.old_target.x << ',' << a.old_target.y << ','
                    << a.measured_target.x << ',' << a.measured_target.y << ','
                    << a.patch_distance << ',' << a.roundtrip << ',' << a.used << ',' << a.status << '\n';
        anchors.close();
        if (!anchors)
            throw std::runtime_error("Cannot write original descriptor anchor evidence");
    }
    if (cmd.loop_weight_working) {
        std::ofstream weights(folder / "working-anchor-weights.csv");
        weights << std::setprecision(17) << "row,precision_multiplier\n";
        for (const auto &a : loop.working_weights)
            weights << a.row << ',' << a.multiplier << '\n';
        weights.close();
        if (!weights)
            throw std::runtime_error("Cannot write working-pixel uncertainty evidence");
    }
    const auto status = loop.closure_training && !closing_matches ? "refused_missing_reserved_closure_matches" :
        !loop.cameras ? "refused_missing_open_chain_proposal" :
        loop.evidence.supported ? "ordered_rotation_loop_supported" :
        loop.cameras->image_supported ? "refused_horizon_or_winding" : loop.cameras->status;
    review << std::boolalpha << "{\"status\":\"" << status
           << "\",\"optics_policy\":\"" << cmd.loop_optics
           << "\",\"closed_loop_supported\":" << loop.evidence.supported
           << ",\"closure_fit_requested\":" << cmd.loop_fit_closure
           << ",\"shared_normalized_focal\":" << cmd.loop_shared_focal
           << ",\"shared_division_coefficient\":" << cmd.loop_shared_division
           << ",\"seed_used_closing_edge\":" << loop.seed_uses_closure
           << ",\"first_last_pair_excluded_from_camera_fitting\":" << !closing_matches
           << ",\"closure_fitting_matches\":" << closing_matches
           << ",\"closing_pair_supported\":" << loop.evidence.closing_pair_supported
           << ",\"camera_native_audit_performed\":" << (loop.cameras && loop.cameras->native.processing_completed)
           << ",\"sensor_refinement_requested\":" << cmd.loop_local_geometry_review
           << ",\"training_matches\":" << loop.training.matches.size()
           << ",\"native_anchor_refinement_requested\":" << cmd.loop_refine_anchors
           << ",\"native_anchor_rows\":" << loop.training.anchor_updates.size()
           << ",\"native_anchor_updates\":" << std::ranges::count_if(loop.training.anchor_updates,
                [](const RotationAnchorUpdate &row) { return row.used; })
           << ",\"working_anchor_weighting_requested\":" << cmd.loop_weight_working
           << ",\"working_anchor_weights_scaled\":" << loop.working_weights.size()
           << ",\"winding\":" << loop.evidence.winding
           << ",\"supported_neighbours\":" << loop.evidence.supported_neighbours
           << ",\"horizon_samples\":" << loop.evidence.horizon_samples
           << ",\"horizon_covered\":" << loop.evidence.horizon_covered
           << ",\"horizon_continuously_covered\":" << loop.evidence.horizon_continuously_covered
           << ",\"horizon_empty_segments\":" << loop.evidence.horizon_empty_segments
           << ",\"horizon_unproved_segments\":" << loop.evidence.horizon_unproved_segments;
    if (loop.closure_training)
        review << ",\"closure_descriptor_matches\":" << loop.closure_training->descriptor_matches
               << ",\"closure_matches_in_reserved_neighbourhoods\":" << loop.closure_training->reserved_matches
               << ",\"closure_descriptor_inliers\":" << loop.closure_training->seed_inliers
               << ",\"closure_reserved_first_centres\":" << loop.closure_training->reserved_first_centres
               << ",\"closure_reserved_last_centres\":" << loop.closure_training->reserved_last_centres
               << ",\"closure_reserved_radius_px\":" << loop.closure_training->reserved_radius;
    review << ",\"panorama_permitted\":false}\n";
    edges.close();
    patches.close();
    review.close();
    if (!edges || !patches || !review)
        throw std::runtime_error("Cannot write ordered loop evidence");
    out << "Ordered rotation loop: " << status << '\n';
}

void write_native_state(const fs::path &target, const SeriesMeshRegistration &native,
                        const SeriesMeshRegistrationConfig &native_config) {
    std::ofstream state(target / "native-mesh.json");
    state << std::boolalpha << "{\"status\":\"" << native.status
          << "\",\"processing_completed\":" << native.completed
          << ",\"geometry_supported\":" << native.geometry_supported
          << ",\"selected_geometry_model\":\""
          << (!native.audit.processing_completed ? "none"
              : native.uses_source_mesh          ? "source_mesh"
                                                  : "global_homographies")
          << '"' << ",\"global_refinement_adopted\":" << native.global_refinement_adopted
          << ",\"source_mesh_complete\":"
          << (native.uses_source_mesh && native.construction.complete)
          << ",\"source_mesh_proposal_complete\":" << native.construction.complete
          << ",\"source_vertices\":"
          << (native.uses_source_mesh ? native.construction.source_vertices : 0)
          << ",\"mesh_proposal_vertices\":" << native.construction.source_vertices
          << ",\"lattice_vertices\":" << native.construction.lattice_vertices
          << ",\"image_only_observations\":" << native.features.observations.size()
          << ",\"reference\":" << native.features.reference
          << ",\"planned_feature_queries\":" << native.features.planned_queries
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
}

void write_native_features(const fs::path &target, const SeriesMeshRegistration &native) {
    std::ofstream observations(target / "native-features.csv");
    if (native.construction.failure) {
        const auto &f = *native.construction.failure;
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
    for (const auto &o : native.features.observations)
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
    for (const auto &attempt : native.features.attempts) {
        const auto &o = attempt.measurement;
        attempts << attempt.source << ',' << attempt.target << ',' << attempt.cell << ','
                 << attempt.search_radius << ',' << o.source_point.x << ',' << o.source_point.y << ','
                 << o.matched.x << ',' << o.matched.y << ',' << o.eligible << ',' << o.match_valid
                 << ',' << o.roundtrip << ',' << o.best_distance << ',' << o.status << '\n';
    }
    attempts.flush();
    if (!attempts)
        throw std::runtime_error("Cannot write native feature attempts");
}

void write_native_guards(const fs::path &target, const SeriesMeshRegistration &native) {
    const auto &guard = native.mesh_guard ? *native.mesh_guard : *native.global_guard;
    std::ofstream decision(target / "native-model-guard.json");
    decision << std::boolalpha << "{\"mesh_adopted\":" << native.uses_source_mesh
             << ",\"global_refinement_adopted\":" << native.global_refinement_adopted
             << ",\"guard_scope\":\"" << (native.mesh_guard ? "mesh" : "global") << '"'
             << ",\"nonregressing\":" << guard.nonregressing
             << ",\"frozen_targets_nonregressing\":" << guard.frozen_targets_nonregressing
             << ",\"newly_exceeded_frozen_points\":" << guard.newly_exceeded_frozen_points
             << ",\"frozen_points\":" << guard.points.size()
             << ",\"material_gain\":" << guard.material_gain
             << ",\"regressed_pairs\":" << guard.regressed_pairs
             << ",\"missing_eligible\":" << guard.missing_eligible
             << ",\"missing_matches\":" << guard.missing_matches << ",\"global_nonregressing\":"
             << (native.global_guard && native.global_guard->nonregressing)
             << ",\"global_frozen_targets_nonregressing\":"
             << (native.global_guard && native.global_guard->frozen_targets_nonregressing)
             << ",\"global_newly_exceeded_frozen_points\":"
             << (native.global_guard ? native.global_guard->newly_exceeded_frozen_points : 0)
             << ",\"global_material_gain\":"
             << (native.global_guard && native.global_guard->material_gain)
             << ",\"global_regressed_pairs\":"
             << (native.global_guard ? native.global_guard->regressed_pairs : 0)
             << ",\"global_missing_eligible\":"
             << (native.global_guard ? native.global_guard->missing_eligible : 0)
             << ",\"global_missing_matches\":"
             << (native.global_guard ? native.global_guard->missing_matches : 0) << "}\n";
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
    rows("global", native.global_guard);
    rows("mesh_from_selected", native.mesh_guard);
    rows("mesh_from_initial", native.mesh_guard_from_baseline);
    pair_guard.flush();
    if (!pair_guard)
        throw std::runtime_error("Cannot write frozen model guard pairs");
}

void write_native_result(const fs::path &target, std::span<const RgbImage> images,
                         const SeriesMeshRegistration &native, const SeriesMeshRegistrationConfig &native_config) {
    write_native_state(target, native, native_config);
    write_native_features(target, native);
    if (native.audit.processing_completed)
        write_native_image_geometry(target / "native-geometry", images, native.audit.original_poses,
                                    native.audit, native_config.audit);
    if ((native.global_guard || native.mesh_guard) && native.baseline_audit.processing_completed)
        write_native_image_geometry(target / "native-global-baseline", images,
                                    native.baseline_audit.original_poses, native.baseline_audit,
                                    native_config.audit, false);
    if (native.global_audit.processing_completed &&
        (native.uses_source_mesh ||
         native.audit.original_poses != native.global_audit.original_poses))
        write_native_image_geometry(target / "native-global-proposal", images,
                                    native.global_audit.original_poses, native.global_audit,
                                    native_config.audit, false);
    if (!native.uses_source_mesh && native.proposed_audit.processing_completed)
        write_native_image_geometry(target / "native-mesh-proposal", images,
                                    native.proposed_audit.original_poses, native.proposed_audit,
                                    native_config.audit, false);
    if (native.mesh_guard || native.global_guard)
        write_native_guards(target, native);
}

void write_diagnostics(const fs::path &target, const SeriesCommand &cmd, const SeriesInputs &input,
                       const SeriesResult &result, std::ostream &out) {
    if (!fs::is_empty(target))
        throw std::runtime_error("Series output changed during processing; no files overwritten");
    if (!result.loop)
        write_series_geometry(input.reduced() ? target / "working-geometry" : target, input.images,
                              cmd.names, result.initial, cmd.config);
    if (input.reduced())
        write_source_grids(target, input);
    if (cmd.scene_review_enabled)
        write_scene_result(target / "scene-geometry", input.scene_images(), result.scene_review, out);
    if (result.loop)
        write_loop_result(target / "rotation-loop", cmd, input.scene_images(), *result.loop, out);
    const auto &camera_review = result.camera_review;
    if (camera_review) {
        write_rotation_camera_review(target / "rotation-camera-review", input.images, *camera_review);
        out << "Rotation camera review: " << camera_review->status
            << "; no panorama publication upgrade.\n";
        if (camera_review->bundle)
            out << "Camera bundle: " << camera_review->bundle_status << "; cost "
                << camera_review->bundle->initial_cost << " -> " << camera_review->bundle->final_cost
                << ".\n";
    }
    if (result.native)
        write_native_result(target, input.images, *result.native, cmd.native_config);
    if (result.colour) {
        write_series_photometry(target / "photometry", input.images, result.render_geometry(),
                                *result.colour, cmd.colour_config);
        out << "Series photometry: " << result.colour->status << "; final panorama not permitted by this stage.\n";
    }
}

struct CompositionDecision {
    bool composition_completed = false, panorama_permitted = false, review_available = false;
    bool area_review_completed = false, area_transitions_supported = false, area_review_available = false;
    std::string area_review_status = "not_requested";
    std::string composition_status = "not_requested";
};

CompositionDecision render_and_save(const fs::path &target, const SeriesCommand &cmd,
                                    std::span<const RgbImage> images, const SeriesResult &result,
                                    std::ostream &out) {
    CompositionDecision decision;
    const auto &native = result.native;
    const auto *audit = native && native->audit.processing_completed ? &native->audit : nullptr;
    const auto &colour = result.colour.value();
    const auto &composition_config = cmd.composition_config;
    const auto composed = compose_series(images, result.render_geometry(), colour, composition_config,
                                         {}, result.meshes(), audit);
    write_series_composition(target / "composition", composed, images.size(), composition_config);
    if (cmd.area_borders_enabled) {
        const auto area_review = review_series_area_borders(
            images, composed, colour, composition_config.conflict_threshold);
        write_series_area_border_review(target / "area-border-review", area_review);
        decision.area_review_completed = area_review.completed;
        decision.area_review_available = area_review.review_available;
        decision.area_transitions_supported = area_review.transitions_supported;
        decision.area_review_status = area_review.status;
        out << "Series area borders: " << area_review.status
            << "; review only, no geometry/publication upgrade.\n";
    }
    decision.composition_completed = composed.completed;
    decision.panorama_permitted = series_panorama_permitted(composed);
    decision.review_available = composed.completed && !decision.panorama_permitted;
    decision.composition_status = composed.status;
    out << "Series composition: " << composed.status << "; guarded projected candidate "
        << (decision.panorama_permitted ? "written" : "refused") << ".\n";
    if (decision.panorama_permitted)
        out << "Rectangular view: " << (target / "composition/panorama-framed.png").string()
            << "; full observed union preserved separately.\n";
    else if (composed.completed && composed.original_colours_for_review)
        out << "Original-colour REVIEW: " << (target / "composition/panorama-review.png").string()
            << "; mandatory risk map, no calibrated panorama permission.\n";
    return decision;
}

struct GeometryDecision {
    std::string_view model;
    bool supported;
};

std::string_view scene_source_model(const std::optional<SceneGeometryReview> &scene) {
    if (!scene)
        return "none";
    if (scene->rotation && !selected_rotation_cameras(*scene->rotation).empty())
        return "rotation_camera";
    if (!scene->native.source_meshes.empty())
        return "local_source_mesh";
    return scene->projective ? "projective_lens" : "none";
}

GeometryDecision selected_geometry(const SeriesResult &result, bool reduced) {
    if (result.loop) {
        const auto &cameras = result.loop->cameras;
        return {cameras && cameras->model.available ? "rotation_camera" : "none",
                result.loop->evidence.supported};
    }
    if (reduced)
        return {scene_source_model(result.scene_review), result.scene_review && result.scene_review->image_supported};

    const auto &native = result.native;
    const auto model = native && native->uses_source_mesh ? "source_mesh" :
                       native && native->global_refinement_adopted ? "refined_homographies" : "global_homographies";
    return {model, result.render_geometry().geometry_supported};
}

// Publish completion only after all requested outputs have been written.
void commit_pipeline_state(const fs::path &target, const SeriesCommand &cmd, const SeriesInputs &input,
                           const SeriesResult &result, const CompositionDecision &decision) {
    const auto &scene_review = result.scene_review;
    const auto &camera_review = result.camera_review;
    const auto &native = result.native;
    const auto &colour = result.colour;
    const auto geometry = selected_geometry(result, input.reduced());
    const auto pending = target / "pipeline-state.partial.json";
    std::ofstream state(pending);
    state << std::boolalpha << "{\"schema_version\":1,\"processing_completed\":true"
          << ",\"frames\":" << input.images.size()
          << ",\"reduced_matching_grid\":" << input.reduced()
          << ",\"initial_geometry_supported\":" << result.initial.geometry_supported
          << ",\"native_geometry_requested\":" << cmd.native_mesh_enabled
          << ",\"native_geometry_supported\":";
    if (native)
        state << native->geometry_supported;
    else
        state << "null";
    state << ",\"selected_geometry_model\":\"" << geometry.model
          << "\",\"geometry_supported\":" << geometry.supported
          << ",\"photometry_requested\":" << cmd.photometry_enabled
          << ",\"photometry_supported\":";
    if (colour)
        state << colour->supported;
    else
        state << "null";
    state << ",\"composition_requested\":" << cmd.composition_enabled
          << ",\"composition_completed\":" << decision.composition_completed
          << ",\"composition_status\":\"" << decision.composition_status << '"'
          << ",\"panorama_permitted\":" << decision.panorama_permitted
          << ",\"review_available\":" << decision.review_available
          << ",\"native_area_borders_requested\":" << cmd.area_borders_enabled
          << ",\"native_area_review_completed\":" << decision.area_review_completed
          << ",\"native_area_data_review_available\":" << decision.area_review_available
          << ",\"native_area_transitions_supported\":" << decision.area_transitions_supported
          << ",\"native_area_review_status\":\"" << decision.area_review_status << '"'
          << ",\"rotation_camera_review_requested\":" << cmd.camera_review_enabled
          << ",\"scene_geometry_review_requested\":" << cmd.scene_review_enabled
          << ",\"rotation_loop_review_requested\":" << cmd.loop_review_enabled
          << ",\"rotation_loop_supported\":" << (result.loop && result.loop->evidence.supported)
          << ",\"scene_geometry_review_completed\":" << (cmd.scene_review_enabled && (!scene_review || scene_review->completed))
          << ",\"scene_geometry_native_image_supported\":" << (scene_review && scene_review->image_supported)
          << ",\"scene_geometry_local_refinement_attempted\":" << (scene_review && bool(scene_review->local_refinement))
          << ",\"scene_geometry_local_refinement_adopted\":" << (scene_review && scene_review->local_adopted)
          << ",\"scene_geometry_selected_source_map\":\"" << scene_source_model(scene_review) << '"'
          << ",\"rotation_camera_division_requested\":" << cmd.camera_bundle_config.refine_division_lenses
          << ",\"rotation_camera_automatic_model_requested\":" << (cmd.camera_review_enabled && cmd.automatic_camera_model)
          << ",\"rotation_camera_review_completed\":" << (camera_review && camera_review->completed)
          << ",\"rotation_camera_native_image_supported\":" << (camera_review && camera_review->image_supported)
          << ",\"spherical_direction_review_available\":" << (camera_review && camera_review->model.available)
          << ",\"original_colour_review_requested\":"
          << (cmd.composition_config.colour_policy == SeriesColourPolicy::original_colours_for_review)
          << ",\"spherical_coverage_assessed\":false,\"series_reliability_calibrated\":false}\n";
    state.close();
    if (!state)
        throw std::runtime_error("Cannot commit final pipeline decision");
    fs::rename(pending, target / "pipeline-state.json");
}
} // namespace

int run_align_series(std::span<const std::string_view> args, std::ostream &out, std::ostream &err) {
    try {
        if (args.size() == 2 && args[1] == "--help") {
            usage(out);
            return 0;
        }
        if (args.size() < 7) {
            usage(err);
            return 2;
        }
        const SeriesCommand cmd(args);
        const auto paths = resolve_paths(cmd);
        auto input = load_sources(paths.inputs, cmd.scene_review_enabled || cmd.loop_review_enabled, out);
        fs::create_directories(paths.target);
        const auto result = process_series(cmd, input, paths.inputs, out);
        write_diagnostics(paths.target, cmd, input, result, out);
        const auto decision = cmd.composition_enabled ? render_and_save(paths.target, cmd, input.images, result, out)
                                                      : CompositionDecision{};
        commit_pipeline_state(paths.target, cmd, input, result, decision);
        if (!result.loop)
            out << "Series geometry: " << result.initial.status << "; diagnostics in " << paths.target.string()
                << "; spherical panorama and independent-scene validation are not completed by this command.\n";
        return 0;
    } catch (const std::exception &e) {
        err << "panorama_align_series: " << e.what() << '\n';
        return 2;
    }
}
} // namespace panorama
