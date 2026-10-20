#include "stitch_cli.hpp"
#include "adaptive_cli.hpp"
#include "alignment_cli.hpp"
#include "panorama/codecs.hpp"
#include "panorama/composition.hpp"
#include "panorama/radiometry_evidence.hpp"
#include "panorama/region_visualization.hpp"
#include "panorama/source_quality_visualization.hpp"
#include "regional_stitch_cli.hpp"
#include <charconv>
#include <fstream>
#include <iomanip>
#include <ostream>
#include <stdexcept>

namespace panorama {
namespace {
void finish(std::ofstream &out) {
    out.flush();
    if (!out)
        throw std::runtime_error("Cannot write panorama output");
}
void usage(std::ostream &out) {
    out << "Usage: panorama_stitch_pair LEFT.png RIGHT.png NEW_OUTPUT_DIR [--seed INTEGER] [--no-regions] "
           "[--no-quality] [--no-adaptive] [--no-adaptive-photometry] [--photometry-rgb-joint] "
           "[--no-local-photometry-shape] [--regional|--no-regional] [--review-with-risk]\n"
           "Own C++ alignment, full projected union, robust exposure fit, graph-cut seam, conflict-safe "
           "feathering.\n"
           "Automatic spatial/conditional model checks are enabled by default. --regional explicitly "
           "requests the "
           "same guarded controller; --no-regional is the legacy single-homography ablation.\n"
           "No generated pixels, cropping or reference homography input. Read accepted in metrics.json.\n";
}
} // namespace
int run_stitch_pair(std::span<const std::string_view> args, std::ostream &out, std::ostream &err,
                    const RegionalStitchObserver &observer) {
    try {
        if (args.size() == 2 && args[1] == "--help") {
            usage(out);
            return 0;
        }
        if (args.size() < 4) {
            usage(out);
            return 2;
        }
        AlignmentConfig config;
        config.robust_geometric_refinement = false;
        bool adaptive_enabled = true, regional_enabled = true, review_with_risk = false;
        std::string_view model_policy = "automatic";
        CompositionConfig composition_config;
        for (std::size_t i = 4; i < args.size(); ++i) {
            if (args[i] == "--review-with-risk") {
                review_with_risk = true;
                continue;
            }
            if (args[i] == "--photometry-rgb-joint") {
                composition_config.joint_rgb_photometry = true;
                continue;
            }
            if (args[i] == "--no-local-photometry-shape") {
                composition_config.local_photometry_shape = false;
                continue;
            }
            if (args[i] == "--regional") {
                regional_enabled = true;
                model_policy = "regional_requested";
                continue;
            }
            if (args[i] == "--no-regional") {
                regional_enabled = false;
                model_policy = "single_homography_ablation";
                continue;
            }
            if (args[i] == "--no-adaptive-photometry") {
                composition_config.adaptive_photometry = false;
                continue;
            }
            if (args[i] == "--no-adaptive") {
                adaptive_enabled = false;
                continue;
            }
            if (args[i] == "--no-regions") {
                composition_config.region_aware = false;
                continue;
            }
            if (args[i] == "--no-quality") {
                composition_config.quality_aware = false;
                continue;
            }
            if (args[i] != "--seed" || i + 1 >= args.size())
                throw std::invalid_argument("Unknown panorama option");
            const auto value = args[++i];
            const auto [p, e] =
                std::from_chars(value.data(), value.data() + value.size(), config.geometry.seed);
            if (e != std::errc{} || p != value.data() + value.size())
                throw std::invalid_argument("Invalid panorama seed");
        }
        const std::filesystem::path left = args[1], right = args[2], root = args[3];
        if (review_with_risk)
            config.robust_geometric_refinement = true;
        if (review_with_risk && (!regional_enabled || !composition_config.adaptive_photometry))
            throw std::invalid_argument(
                "Risk review requires guarded regional geometry and active photometry checks");
        const auto canonical = std::filesystem::weakly_canonical(root);
        if (canonical == std::filesystem::weakly_canonical(left).parent_path() ||
            canonical == std::filesystem::weakly_canonical(right).parent_path())
            throw std::invalid_argument("Panorama output must not be a source directory");
        if (std::filesystem::exists(root) && !std::filesystem::is_empty(root))
            throw std::invalid_argument("Panorama output directory must be new or empty");
        const auto a = read_rgb8(left, 8'000'000), b = read_rgb8(right, 8'000'000);
        PairAlignment alignment;
        std::optional<AdaptivePairAlignment> adaptive;
        AdaptiveAlignmentConfig ac;
        ac.base = config;
        if (adaptive_enabled) {
            adaptive = align_pair_adaptive(a, b, ac);
            alignment = selected_alignment_view(*adaptive);
            config = adaptive->attempts[adaptive->selected_attempt].config;
        } else
            alignment = align_pair(a, b, config);
        if (std::filesystem::exists(root) && !std::filesystem::is_empty(root))
            throw std::invalid_argument("Panorama output became nonempty during processing");
        if (regional_enabled)
            return run_regional_stitch(root, a, b, std::move(alignment), config,
                                       adaptive ? &*adaptive : nullptr, ac, composition_config, out, observer,
                                       model_policy, review_with_risk);
        write_alignment(root / "alignment", a, b, alignment, config);
        if (adaptive)
            write_adaptive_alignment(root / "adaptive", a, b, *adaptive, ac);
        if (adaptive) {
            out << "Adaptive alignment: " << adaptive->status << ", attempt " << adaptive->selected_attempt
                << "/" << adaptive->attempts.size() << '\n';
            for (const auto reason : adaptive->warnings)
                out << "  warning: " << reason << '\n';
        }
        if (!alignment.accepted) {
            std::ofstream json(root / "metrics.json");
            json << "{\"implementation\":\"C++20\",\"model_selection_policy\":\"single_homography_ablation\","
                    "\"accepted\":false,\"reason\":\"alignment_refused\",\"panorama_"
                    "written\":false,\"adaptive_alignment\":"
                 << (adaptive_enabled ? "true" : "false") << ",\"alignment_status\":\""
                 << (adaptive ? adaptive->status : "legacy") << "\"}\n";
            finish(json);
            out << "Panorama refused: unsupported image geometry. See alignment/metrics.json\n";
            return 0;
        }
        const auto result = compose_pair(a, b, accepted_alignment(alignment), composition_config);
        write_radiometry(root / "radiometry", result, composition_config);
        out << "Photometry: " << result.radiometry.status << ", reference=" << result.radiometry.reference
            << '\n';
        if (result.amplified_quantization_pixels)
            out << "  warning: amplified quantization in " << result.amplified_quantization_pixels
                << " retained pixels; see radiometry/quantization-floor.png\n";
        if (result.region_guidance)
            write_region_guidance(root / "regions", a, b, result.panorama, *result.region_guidance);
        if (result.quality_guidance)
            write_source_quality(root / "source-quality", result, composition_config);
        if (!result.radiometry.allow_render) {
            write_rgb_png(root / "diagnostic-composition.png", result.panorama);
            write_rgb_png(root / "coverage.png", result.coverage);
            std::ofstream json(root / "metrics.json");
            json << "{\"implementation\":\"C++20\",\"model_selection_policy\":\"single_homography_ablation\","
                    "\"accepted\":false,\"geometry_accepted\":true,"
                    "\"reason\":\"photometric_relation_refused\",\"panorama_written\":false,\"photometry_"
                    "status\":\""
                 << result.radiometry.status << "\"}\n";
            finish(json);
            out << "Panorama refused: unsupported photometric relation. Diagnostic composition is not a "
                   "final "
                   "panorama.\n";
            return 0;
        }
        write_rgb_png(root / "panorama.png", renderable_panorama(result));
        write_coverage_png(root / "panorama-transparent.png", renderable_panorama(result), result.coverage);
        write_rgb_png(root / "before-checkerboard.png", result.naive_checkerboard);
        write_rgb_png(root / "coverage.png", result.coverage);
        write_rgb_png(root / "origins.png", result.source_map);
        write_rgb_png(root / "conflicts.png", result.conflict_map);
        write_rgb_png(root / "seam.png", result.seam_overlay);
        write_pfm(root / "source-weight.pfm", result.source_weight);
        write_pfm(root / "disagreement.pfm", result.disagreement);
        std::ofstream csv(root / "composition.csv");
        csv << std::setprecision(17)
            << "width,height,origin_x,origin_y,covered,overlap,source_only,target_only,source_pixels,target_"
               "pixels,"
               "blended,conflict_pixels,seam_edges,conflicting_seam_edges,coarse_energy,final_energy\n"
            << result.panorama.width << ',' << result.panorama.height << ',' << result.origin_x << ','
            << result.origin_y << ',' << result.covered_pixels << ',' << result.overlap_pixels << ','
            << result.source_only << ',' << result.target_only << ',' << result.source_pixels << ','
            << result.target_pixels << ',' << result.blended_pixels << ',' << result.conflict_pixels << ','
            << result.seam_edges << ',' << result.conflicting_seam_edges << ',' << result.coarse_energy << ','
            << result.final_energy << '\n';
        finish(csv);
        std::ofstream photo(root / "photometric.csv");
        photo << std::setprecision(17)
              << "gain_r,gain_g,gain_b,bias_r,bias_g,bias_b,highlight_r,highlight_g,highlight_b,samples_r,"
                 "samples_g,"
                 "samples_b\n"
              << result.gain[0] << ',' << result.gain[1] << ',' << result.gain[2] << ',' << result.bias[0]
              << ',' << result.bias[1] << ',' << result.bias[2] << ',' << result.highlight_endpoint[0] << ','
              << result.highlight_endpoint[1] << ',' << result.highlight_endpoint[2] << ','
              << result.highlight_samples[0] << ',' << result.highlight_samples[1] << ','
              << result.highlight_samples[2] << '\n';
        finish(photo);
        std::ofstream json(root / "metrics.json");
        json << std::setprecision(17)
             << "{\n\"implementation\":\"C++20\",\"model_selection_policy\":\"single_homography_ablation\","
                "\"accepted\":true,\"panorama_written\":true,\"reference_geometry_"
                "used\":false,\n"
             << "\"canvas\":{\"width\":" << result.panorama.width << ",\"height\":" << result.panorama.height
             << ",\"origin_x\":" << result.origin_x << ",\"origin_y\":" << result.origin_y
             << ",\"coverage\":\"full projected footprint union\",\"covered_pixels\":"
             << result.covered_pixels << ",\"overlap_pixels\":" << result.overlap_pixels
             << ",\"source_only_pixels\":" << result.source_only
             << ",\"target_only_pixels\":" << result.target_only << "},\n"
             << "\"selection\":{\"source_pixels\":" << result.source_pixels
             << ",\"target_pixels\":" << result.target_pixels
             << ",\"blended_pixels\":" << result.blended_pixels
             << ",\"conflict_pixels\":" << result.conflict_pixels << ",\"seam_edges\":" << result.seam_edges
             << ",\"conflicting_seam_edges\":" << result.conflicting_seam_edges << "},\n"
             << "\"solver\":{\"algorithm\":\"own iterative Dinic min-cut\",\"coarse_step\":"
             << result.coarse_step_used << ",\"coarse_nodes\":" << result.coarse_nodes
             << ",\"refine_nodes\":" << result.refine_nodes
             << ",\"coarse_full_resolution_energy\":" << result.coarse_energy
             << ",\"final_energy\":" << result.final_energy << "},\n"
             << "\"configuration\":{\"conflict_threshold_linear_rgb\":"
             << composition_config.conflict_threshold
             << ",\"feather_radius\":" << composition_config.feather_radius
             << ",\"refine_radius\":" << composition_config.refine_radius
             << ",\"maximum_canvas_pixels\":" << composition_config.maximum_canvas_pixels << "},\n"
             << "\"region_aware\":" << (composition_config.region_aware ? "true" : "false") << ",\n"
             << "\"quality_aware\":" << (composition_config.quality_aware ? "true" : "false") << ",\n"
             << "\"adaptive_alignment\":" << (adaptive_enabled ? "true" : "false") << ",\n"
             << "\"adaptive_photometry\":" << (composition_config.adaptive_photometry ? "true" : "false")
             << ",\n"
             << "\"photometry_examined\":" << (result.radiometry.examined ? "true" : "false") << ",\n"
             << "\"photometry_status\":\"" << result.radiometry.status << "\",\n"
             << "\"photometric_reference\":\"" << result.radiometry.reference << "\",\n"
             << "\"panorama_status\":\""
             << ((result.amplified_quantization_pixels || (adaptive && !adaptive->warnings.empty()))
                     ? "accepted_with_warnings"
                     : "accepted")
             << "\",\n\"amplified_quantization_pixels\":" << result.amplified_quantization_pixels
             << ",\n\"photometric_warnings\":"
             << (result.amplified_quantization_pixels ? "[\"amplified_quantization_in_retained_coverage\"]"
                                                      : "[]")
             << ",\n"
             << "\"alignment_status\":\"" << (adaptive ? adaptive->status : "legacy") << "\",\n"
             << "\"generated_pixels\":0,\"hidden_crop\":false,\"blend_in_conflict_regions\":false,\n"
             << "\"notes\":\"Black outside the coverage mask is unobserved data. Geometry and local "
                "photometric "
                "conflict are separate diagnostics. "
                "The compositor selects source imagery, not a 3D reconstruction or local-parallax warp. Both "
                "image "
                "gain/bias mappings are recorded in radiometry/maps.csv.\"\n}\n";
        finish(json);
        out << "Panorama: " << result.panorama.width << 'x' << result.panorama.height << ", full union "
            << result.covered_pixels << " pixels, " << result.source_only << '/' << result.target_only
            << " unique pixels retained, " << result.conflicting_seam_edges << " conflicting seam edges\n";
        return 0;
    } catch (const std::exception &e) {
        err << "panorama_stitch_pair: " << e.what() << '\n';
        return 2;
    }
}
} // namespace panorama
