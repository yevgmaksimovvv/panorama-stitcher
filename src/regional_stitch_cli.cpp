#include "regional_stitch_cli.hpp"
#include "adaptive_cli.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/radiometry_evidence.hpp"
#include "panorama/region_visualization.hpp"
#include "panorama/source_quality_visualization.hpp"
#include "regional_cli.hpp"
#include <fstream>
#include <iomanip>
#include <ostream>
#include <stdexcept>
namespace panorama {
namespace {
void finish(std::ofstream &stream) {
    stream.flush();
    if (!stream)
        throw std::runtime_error("Cannot write regional stitch evidence");
}
void reasons(std::ostream &out, std::span<const std::string_view> values) {
    out << '[';
    for (std::size_t i = 0; i < values.size(); ++i)
        out << (i ? "," : "") << '"' << values[i] << '"';
    out << ']';
}
RgbImage mask(const RegionalCanvas &canvas, std::span<const std::uint8_t> values) {
    if (values.size() != canvas.width * canvas.height)
        throw std::invalid_argument("Regional stitch mask dimensions differ");
    RgbImage out{canvas.width, canvas.height, std::vector<std::uint8_t>(3 * values.size())};
    for (std::size_t i = 0; i < values.size(); ++i)
        for (std::size_t c = 0; c < 3; ++c)
            out.pixels[3 * i + c] = values[i] ? 255 : 0;
    return out;
}
void write_result(const std::filesystem::path &root, const RgbImage &a, const RgbImage &b,
                  const RegionalComposition &r, const RegionalPairAlignment &alignment,
                  const RegionalCompositionConfig &config, std::string_view model_policy) {
    if (r.canvas.available) {
        write_rgb_png(root / "before-checkerboard.png", r.canvas.checkerboard);
        write_rgb_png(root / "reference-only.png", mask(r.canvas, r.reference_only));
        write_rgb_png(root / "source-eligible.png", mask(r.canvas, r.source_allowed));
    }
    if (r.composition) {
        const auto &p = *r.composition;
        write_rgb_png(root / "diagnostic-composition.png", p.panorama);
        write_rgb_png(root / "coverage.png", p.coverage);
        write_rgb_png(root / "conflicts.png", p.conflict_map);
        write_pfm(root / "disagreement.pfm", p.disagreement);
        write_radiometry(root / "radiometry", p, config.colour);
        std::ofstream photo(root / "photometric.csv");
        photo << std::setprecision(17)
              << "gain_r,gain_g,gain_b,bias_r,bias_g,bias_b,highlight_r,highlight_g,highlight_b,samples_r,"
                 "samples_g,"
                 "samples_b\n";
        bool first = true;
        for (const auto &values : {p.gain, p.bias, p.highlight_endpoint})
            for (auto value : values) {
                photo << (first ? "" : ",") << value;
                first = false;
            }
        for (auto value : p.highlight_samples)
            photo << ',' << value;
        photo << '\n';
        finish(photo);
        if (p.region_guidance)
            write_region_guidance(root / "regions", a, b, p.panorama, *p.region_guidance);
        if (p.quality_guidance)
            write_source_quality(root / "source-quality", p, config.colour);
        if (p.seam_constraints_satisfied) {
            write_rgb_png(root / "seam.png", p.seam_overlay);
            write_pfm(root / "source-weight.pfm", p.source_weight);
            RgbImage origin = p.source_map;
            for (std::size_t i = 0; i < r.source_component.size(); ++i)
                if (p.coverage.pixels[3 * i]) {
                    const auto weight = p.source_weight.pixels()[i];
                    const std::array<std::uint8_t, 3> colour =
                        weight == 0                  ? std::array<std::uint8_t, 3>{150, 155, 165}
                        : weight != 1                ? std::array<std::uint8_t, 3>{180, 80, 220}
                        : r.source_component[i] == 0 ? std::array<std::uint8_t, 3>{30, 155, 235}
                                                     : std::array<std::uint8_t, 3>{245, 145, 25};
                    for (std::size_t c = 0; c < 3; ++c)
                        origin.pixels[3 * i + c] = colour[c];
                }
            write_rgb_png(root / "selected-observations.png", origin);
        }
        if (r.accepted) {
            const auto &panorama = renderable_regional_panorama(r);
            write_rgb_png(root / "panorama.png", panorama);
            write_coverage_png(root / "panorama-transparent.png", panorama, p.coverage);
        }
        if (r.reviewable) {
            const auto &panorama = reviewable_regional_panorama(r);
            write_rgb_png(root / "panorama-review.png", panorama);
            write_coverage_png(root / "panorama-review-transparent.png", panorama, p.coverage);
            RgbImage risk = panorama, bits = panorama;
            for (std::size_t i = 0; i < r.review_risk.size(); ++i) {
                const auto flags = r.review_risk[i];
                const std::array<std::uint8_t, 3> colour =
                    (flags & 4)   ? std::array<std::uint8_t, 3>{255, 50, 65}
                    : (flags & 1) ? std::array<std::uint8_t, 3>{50, 150, 255}
                                  : std::array<std::uint8_t, 3>{255, 180, 35};
                for (std::size_t c = 0; c < 3; ++c) {
                    bits.pixels[3 * i + c] = flags;
                    if (flags)
                        risk.pixels[3 * i + c] =
                            std::uint8_t((unsigned(panorama.pixels[3 * i + c]) + colour[c]) / 2);
                }
            }
            write_rgb_png(root / "risk-overlay.png", risk);
            write_rgb_png(root / "risk-bits.png", bits);
        }
        using namespace detail::raster;
        Canvas sheet(1680, 1180);
        sheet.rectangle(0, 0, 1680, 120, ink);
        sheet.text(24, 20, "REGIONAL COMPOSITOR / ORIGINAL RGB / OWN MIN-CUT", 3, white);
        sheet.text(24, 70,
                   r.reviewable ? "REVIEW REQUIRED / ORIGINAL COLOURS / RISK MAP REQUIRED / NOT CERTIFIED"
                   : r.accepted ? "RENDERABLE PAIR WITH WARNINGS / NOT CALIBRATED SERIES RELIABILITY"
                                : "REFUSED / DIAGNOSTIC ONLY / CRITICAL CONSTRAINTS RETAINED",
                   2, white);
        sheet.text(24, 144, "BEFORE / ALL RAW MODEL OBSERVATIONS", 2);
        sheet.text(864, 144,
                   (r.accepted || r.reviewable) ? "AFTER / SELECTED ORIGINAL RGB"
                                                : "REFUSED / ELIGIBLE RGB DIAGNOSTIC",
                   2);
        sheet.fit(r.canvas.checkerboard, 24, 178, 792, 620, true);
        sheet.fit(p.panorama, 864, 178, 792, 620, true);
        sheet.text(24, 830, "REFERENCE ONLY / VISIBILITY GUARD", 2);
        sheet.text(864, 830, "RED / RAW RGB MISMATCH / NOT SEAM ACCEPTANCE", 2);
        sheet.fit(mask(r.canvas, r.reference_only), 24, 866, 792, 220, true);
        sheet.fit(p.conflict_map, 864, 866, 792, 220, true);
        sheet.text(24, 1110,
                   "FULL COVERAGE " + std::to_string(p.covered_pixels) + " / UNIQUE SOURCE " +
                       std::to_string(r.canvas.source_only) + " / REFERENCE GUARD " +
                       std::to_string(r.reference_guard_pixels),
                   2);
        sheet.text(
            24, 1142,
            "NO INTERMEDIATE RGB8 WARP / NO BRANCH CHOSEN BY APPEARANCE / BOTH RAW BRANCHES IN ALIGNMENT", 2,
            muted);
        sheet.save(root / "composition-sheet.png");
    }
    std::ofstream json(root / "metrics.json");
    json << std::setprecision(17)
         << "{\"implementation\":\"own C++20\",\"accepted\":" << (r.accepted ? "true" : "false")
         << ",\"panorama_written\":" << (r.accepted ? "true" : "false") << ",\"model_selection_policy\":\""
         << model_policy << '"' << ",\"review_panorama_written\":" << (r.reviewable ? "true" : "false")
         << ",\"fully_certified\":false,\"risk_mask_required\":" << (r.reviewable ? "true" : "false")
         << ",\"risk_bits\":{\"single_view\":1,\"uncalibrated_colour\":2,\"raw_rgb_disagreement\":4,\"local_"
            "geometry_unverified\":8,\"mixed\":16}"
         << ",\"regional_mode\":true,\"multiple_motion_selected\":"
         << (alignment.selected_candidate ? "true" : "false")
         << ",\"geometry_supported\":" << (alignment.geometry_supported ? "true" : "false")
         << ",\"geometry_status\":\"" << alignment.status << "\",\"composition_status\":\"" << r.status
         << "\",\"original_rgb_sampled\":" << (r.composition ? "true" : "false")
         << ",\"rgb8_warp_used_for_colour\":false,\"reference_geometry_used\":false,"
            "\"training_run\":false,\"calibrated_series_reliability_assessed\":false,\"surface_visibility_"
            "reconstructed\":false,\"semantic_object_integrity_certified\":false,\"generated_pixels\":0,"
            "\"hidden_"
            "crop\":false,\"canvas\":{\"available\":"
         << (r.canvas.available ? "true" : "false") << ",\"width\":" << r.canvas.width
         << ",\"height\":" << r.canvas.height << ",\"origin_x\":" << r.canvas.origin_x
         << ",\"origin_y\":" << r.canvas.origin_y << ",\"raw_covered_pixels\":" << r.canvas.covered_pixels
         << ",\"raw_source_only_pixels\":" << r.canvas.source_only
         << ",\"raw_target_only_pixels\":" << r.canvas.target_only
         << ",\"raw_overlap_pixels\":" << r.canvas.overlap_pixels
         << "},\"visibility_selection\":{\"ambiguous_reference_pixels\":" << r.ambiguous_reference_pixels
         << ",\"model_boundary_seed_pixels\":" << r.boundary_seed_pixels
         << ",\"reference_guard_pixels\":" << r.reference_guard_pixels
         << ",\"missing_reference_pixels\":" << r.missing_reference_pixels << "},\"reasons\":";
    reasons(json, r.reasons);
    json << ",\"warnings\":";
    reasons(json, r.warnings);
    json << ",\"composition\":";
    if (r.composition) {
        const auto &p = *r.composition;
        json << "{\"coverage_preserved\":" << (p.covered_pixels == r.canvas.covered_pixels ? "true" : "false")
             << ",\"covered_pixels\":" << p.covered_pixels
             << ",\"eligible_overlap_pixels\":" << p.overlap_pixels
             << ",\"eligible_source_only_pixels\":" << p.source_only
             << ",\"eligible_target_only_pixels\":" << p.target_only
             << ",\"source_pixels\":" << p.source_pixels << ",\"target_pixels\":" << p.target_pixels
             << ",\"blended_pixels\":" << p.blended_pixels
             << ",\"seam_available\":" << (p.seam_constraints_satisfied ? "true" : "false")
             << ",\"seam_constraint_status\":\"" << p.seam_constraint_status
             << "\",\"protected_conflict_edges\":" << p.protected_conflict_edges
             << ",\"combined_protected_seam_groups\":" << p.protected_seam_groups
             << ",\"unexplained_protected_seam_edges\":" << p.unexplained_protected_seam_edges
             << ",\"feather_safety_fallback\":" << (p.feather_safety_fallback ? "true" : "false")
             << ",\"seam_safety_rule\":\"selected linear RGB contrast <= observed one-step local contrast + "
                "configured "
                "mismatch threshold\""
             << ",\"photometry_allow_render\":" << (p.radiometry.allow_render ? "true" : "false")
             << ",\"photometry_status\":\"" << p.radiometry.status
             << "\",\"source_maps_shared_between_components\":true,\"seam_attempts\":[";
        for (std::size_t i = 0; i < p.seam_attempts.size(); ++i) {
            const auto &s = p.seam_attempts[i];
            json << (i ? "," : "") << "{\"radius\":" << s.radius << ",\"nodes\":" << s.nodes
                 << ",\"regions\":" << (s.regions ? "true" : "false") << ",\"status\":\"" << s.status
                 << "\"}";
        }
        json << "]}";
    } else
        json << "null";
    json << ",\"notes\":\"Reference-only selection uses actual target observations, not inferred surface "
            "visibility. "
            "Raw A0/A1 observations remain under alignment/full-union. Photometric maps are shared by both "
            "source "
            "components. Accepted rendering is not a calibrated panorama reliability guarantee.\"}\n";
    finish(json);
}
} // namespace
int run_regional_stitch(const std::filesystem::path &root, const RgbImage &a, const RgbImage &b,
                        PairAlignment baseline, const AlignmentConfig &config,
                        const AdaptivePairAlignment *adaptive, const AdaptiveAlignmentConfig &adaptive_config,
                        const CompositionConfig &colour, std::ostream &output,
                        const RegionalStitchObserver &observer, std::string_view model_policy,
                        bool review_with_risk) {
    RegionalPairConfig pair_config;
    pair_config.comparison.point_policy = RegionalPointPolicy::geometry_and_spatial;
    const auto extra = adaptive ? std::span<const AlignmentAuditPoint>(adaptive->audit_points)
                                : std::span<const AlignmentAuditPoint>{};
    const auto alignment = refine_pair_regional(a, b, std::move(baseline), config, pair_config, extra);
    RegionalCompositionConfig composite_config;
    composite_config.colour = colour;
    composite_config.permit_uncalibrated_review = review_with_risk;
    RegionalComposition composed;
    if (alignment.geometry_supported) {
        std::optional<RegionalMotionMap> motion;
        if (alignment.selected_candidate)
            motion = accepted_regional_motion(alignment);
        else {
            RegionalGeometrySplit split;
            split.full_models = {accepted_regional_global(alignment), accepted_regional_global(alignment)};
            split.partition = 3;
            motion = make_regional_motion(split, a.width, a.height, b.width, b.height);
        }
        if (motion)
            composed = compose_regional_pair(a, b, *motion, composite_config);
        else {
            composed.status = "refused_motion_footprint";
            composed.reasons.push_back("unsupported_motion_footprint");
        }
    } else {
        composed.status = "refused_alignment";
        composed.reasons.push_back("alignment_not_supported");
    }
    if (observer)
        observer(alignment, composed);
    if (std::filesystem::exists(root) && !std::filesystem::is_empty(root))
        throw std::invalid_argument("Regional panorama output became nonempty during processing");
    write_regional_alignment(root / "alignment", a, b, alignment, pair_config);
    if (adaptive)
        write_adaptive_alignment(root / "adaptive", a, b, *adaptive, adaptive_config);
    write_result(root, a, b, composed, alignment, composite_config, model_policy);
    output << "Regional panorama: " << composed.status << ", geometry=" << alignment.status
           << ", reference guard=" << composed.reference_guard_pixels
           << ", missing reference=" << composed.missing_reference_pixels << '\n';
    for (auto reason : composed.reasons)
        output << "  refusal: " << reason << '\n';
    return 0;
}
} // namespace panorama
