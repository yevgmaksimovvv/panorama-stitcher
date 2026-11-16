#include "panorama/series_composition_visualization.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/framing.hpp"
#include "panorama/mesh_io.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace panorama {
void write_series_composition(const std::filesystem::path &output, const SeriesComposition &r,
                              std::size_t frames, const SeriesCompositionConfig &config) {
    namespace fs = std::filesystem;
    validate_series_composition_config(config);
    if (frames < 5 || frames > 15)
        throw std::invalid_argument("Invalid composition source frame count");
    if (fs::exists(output) && (!fs::is_directory(output) || !fs::is_empty(output)))
        throw std::invalid_argument("Composition output must be a new or empty directory");
    const auto area = r.completed ? checked_area(r.panorama.width, r.panorama.height) : 0;
    if (!r.source_deformations.empty() && r.source_deformations.size() != frames)
        throw std::invalid_argument("Local deformation slots differ from original input frames");
    if(!r.source_meshes.empty() && r.source_meshes.size()!=frames)
        throw std::invalid_argument("Source mesh slots differ from original input frames");
    std::size_t deformed_sources = 0;
    for (const auto &d : r.source_deformations)
        if (d) {
            (void)local_displacement(*d, {.5, .5});
            ++deformed_sources;
        }
    if (deformed_sources && !r.original_colours_for_review)
        throw std::invalid_argument("Local geometry cannot reuse undeformed colour certification");
    if (r.completed && (r.source_index.size() != area || r.selected_source_pixels.size() != frames ||
                        r.linear_rgb.size() != area || r.coverage.width != r.panorama.width ||
                        r.coverage.height != r.panorama.height || r.coverage.pixels.size() != 3 * area))
        throw std::invalid_argument("Incomplete original-source/float composition provenance");
    if(r.completed&&!r.source_poses.empty()){
        if(r.source_poses.size()!=frames)throw std::invalid_argument("Owned global pose slots differ from source frames");
        for(const auto &h:r.source_poses)for(auto v:h)if(!std::isfinite(v))throw std::invalid_argument("Nonfinite owned global source pose");
    }
    double display_min = 0, display_max = 1;
    std::size_t outside_values = 0;
    for (std::size_t p = 0; p < area; ++p) {
        const auto observed = r.source_index[p] != 255;
        for (std::size_t c = 0; c < 3; ++c) {
            if (r.coverage.pixels[3 * p + c] != (observed ? 255 : 0))
                throw std::invalid_argument("Coverage and original source disagree");
            const auto value = r.linear_rgb[p][c];
            if (!std::isfinite(value) || (!observed && value != 0))
                throw std::invalid_argument("Invalid/unobserved floating composition colour");
            if (observed) {
                display_min = std::min(display_min, double(value));
                display_max = std::max(display_max, double(value));
                outside_values += value < 0 || value > 1;
            }
        }
    }
    const auto display_gain = 1 / (display_max - display_min), display_bias = -display_min * display_gain;
    fs::create_directories(output);
    if(!r.source_meshes.empty()) write_source_meshes(output/"source-mesh",r.source_meshes);
    if(r.completed&&!r.source_poses.empty()){
        std::ofstream poses(output/"source-poses.csv");poses<<std::setprecision(17)<<"source,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
        for(std::size_t f=0;f<r.source_poses.size();++f){poses<<f;for(auto v:r.source_poses[f])poses<<','<<v;poses<<'\n';}poses.close();if(!poses)throw std::runtime_error("Cannot write owned global source poses");
    }
    const bool permitted = series_panorama_permitted(r);
    std::optional<PixelRectangle> frame;
    std::vector<std::size_t> frame_sources(frames);
    if (permitted) {
        std::vector<std::uint8_t> observed(area);
        std::size_t measured = 0;
        for (std::size_t p = 0; p < area; ++p) {
            observed[p] = r.source_index[p] != 255;
            measured += observed[p];
        }
        if (measured != r.covered_pixels)
            throw std::invalid_argument("Reported coverage differs from frame provenance");
        frame = maximum_observed_rectangle(r.panorama.width, r.panorama.height, observed);
        if (!frame)
            throw std::invalid_argument("Accepted composition has no observed presentation frame");
        for (std::size_t y = frame->y; y < frame->y + frame->height; ++y)
            for (std::size_t x = frame->x; x < frame->x + frame->width; ++x) {
                const auto source = r.source_index[y * r.panorama.width + x];
                if (source >= frames)
                    throw std::invalid_argument("Presentation frame contains an unobserved source");
                ++frame_sources[source];
            }
    }
    const bool cylindrical = r.surface.kind == SeriesSurfaceKind::cylindrical;
    const bool range_preview = permitted && (display_min < 0 || display_max > 1);
    const std::string prefix = cylindrical ? "cylindrical-panorama" : "planar-panorama";
    std::ostringstream json;
    json << std::setprecision(17) << "{\"implementation\":\"own C++20\",\"source_frames\":" << frames
         << ",\"status\":\"" << r.status << "\",\"completed\":" << (r.completed ? "true" : "false")
         << ",\"seam_supported\":" << (r.seam_supported ? "true" : "false")
         << ",\"review_atlas_optimized\":" << (r.review_atlas_optimized ? "true" : "false")
         << ",\"forced_native_border_conflicts\":" << r.forced_native_border_conflicts.size()
         << ",\"source_mesh_slots\":" << r.source_meshes.size()
         << ",\"owned_global_pose_slots\":"<<r.source_poses.size()
         << ",\"native_geometry_checked\":"<<(r.native_geometry_checked?"true":"false")
         << ",\"native_geometry_supported\":"<<(r.native_geometry_supported?"true":"false")
         << ",\"native_geometry_review\":"<<(r.native_geometry_review?"true":"false")
         << ",\"original_colours_for_review\":" << (r.original_colours_for_review ? "true" : "false")
         << ",\"locally_deformed_sources\":" << deformed_sources << ",\"source_pixel_support\":\""
         << (r.pixel_support == PixelSupport::complete_pixels ? "complete_pixels" : "sample_centres") << '"'
         << ",\"subpixel_bridge_evidence_enabled\":" << (config.subpixel_bridge_evidence ? "true" : "false")
         << ",\"subpixel_observed_seam_edges\":" << r.subpixel_seams.size()
         << ",\"convex_handoff_pixels\":" << r.convex_handoffs.size()
         << ",\"maximum_convex_handoff_work_pixels\":" << config.maximum_convex_handoffs
         << ",\"convex_handoff_repair_enabled\":" << (config.convex_handoff_repair ? "true" : "false")
         << ",\"convex_review_fine_label_optimum_claimed\":false"
         << ",\"proved_estimated_coverage_gap_edges\":" << r.coverage_gaps.size()
         << ",\"coverage_gaps_are_not_certified_joins\":true"
         << ",\"review_risk_map_required\":" << (!r.review_risk.empty() ? "true" : "false")
         << ",\"review_risk_bits\":{\"single_view\":1,\"uncalibrated_colour\":2,\"rgb_disagreement\":4,"
            "\"unverified_geometry\":8,\"mixed_observations\":16,\"unverified_detail_ranking\":32,"
            "\"estimated_coverage_gap\":64,\"forced_native_border_conflict\":128}"
         << ",\"local_geometry_independently_certified\":false"
         << ",\"cross_frame_information_ranking_abstained\":"
         << (r.original_colours_for_review ? "true" : "false")
         << ",\"constraint_atlas_attempts\":" << r.constraint_atlas_attempts
         << ",\"constraint_atlas_revisions\":" << r.constraint_atlas_revisions
         << ",\"constraint_atlas_decisions\":" << r.constraint_atlas_decisions
         << ",\"constraint_atlas_status\":\"" << r.constraint_atlas_status << '"'
         << ",\"constraint_atlas_core_nodes\":" << r.constraint_atlas_core_nodes
         << ",\"constraint_atlas_core_edges\":" << r.constraint_atlas_core_edges
         << ",\"graph_converged\":" << (r.graph_converged ? "true" : "false")
         << ",\"candidate_written\":" << (permitted ? "true" : "false")
         << ",\"scientific_union_cropped\":false,\"presentation_frame_written\":"
         << (frame ? "true" : "false") << ",\"presentation_crop_is_lossless_pixel_copy\":true"
         << ",\"presentation_crop_x\":" << (frame ? frame->x : 0)
         << ",\"presentation_crop_y\":" << (frame ? frame->y : 0)
         << ",\"presentation_width\":" << (frame ? frame->width : 0)
         << ",\"presentation_height\":" << (frame ? frame->height : 0)
         << ",\"presentation_discarded_observed_pixels\":"
         << (frame ? r.covered_pixels - frame->width * frame->height : 0)
         << ",\"floating_computed_rgb_preserved\":" << (r.completed ? "true" : "false")
         << ",\"sensor_hdr_recovered\":false,\"display_window_uses_validation_to_fit_colour\":false"
         << ",\"range_preserved_preview_written\":" << (range_preview ? "true" : "false")
         << ",\"display_window_minimum\":" << display_min << ",\"display_window_maximum\":" << display_max
         << ",\"display_window_gain\":" << display_gain << ",\"display_window_bias\":" << display_bias
         << ",\"computed_values_outside_unit_interval\":" << outside_values
         << ",\"planar_candidate_written\":" << (permitted && !cylindrical ? "true" : "false")
         << ",\"cylindrical_candidate_written\":" << (permitted && cylindrical ? "true" : "false")
         << ",\"projection\":\"" << (cylindrical ? "cylindrical" : "planar")
         << "\",\"projection_focal_pixels\":" << r.surface.focal
         << ",\"projection_principal_x\":" << r.surface.principal.x
         << ",\"projection_principal_y\":" << r.surface.principal.y
         << ",\"projection_focal_estimated\":" << (r.projection_focal_estimated ? "true" : "false")
         << ",\"rotation_hypothesis_compatible\":"
         << (r.projection_focal_fit.rotation_compatible ? "true" : "false")
         << ",\"camera_calibrated\":false,\"focal_profile_curvature\":"
         << r.projection_focal_fit.profile_curvature
         << ",\"rotation_model_orthogonality_error\":" << r.projection_focal_fit.maximum_orthogonality_error
         << ",\"final_panorama_written\":false,\"spherical_coverage_assessed\":false,\"series_reliability_"
            "calibrated\":"
            "false"
         << ",\"original_rgb_warped_once\":" << (r.completed ? "true" : "false")
         << ",\"rgb8_intermediate_warped\":false,\"holes_filled\":false,\"training_"
            "run\":false"
         << ",\"width\":" << r.panorama.width << ",\"height\":" << r.panorama.height
         << ",\"origin_x\":" << r.origin_x << ",\"origin_y\":" << r.origin_y
         << ",\"covered\":" << r.covered_pixels << ",\"overlap\":" << r.overlap_pixels
         << ",\"cached_pixels\":" << r.cached_pixels << ",\"coarse_step_used\":" << r.coarse_step_used
         << ",\"coarse_nodes\":" << r.coarse_nodes << ",\"refine_nodes\":" << r.refine_nodes
         << ",\"atlas_seed_attempts\":" << r.atlas_seed_attempts
         << ",\"atlas_resolution_refinements\":" << r.atlas_resolution_refinements
         << ",\"atlas_blocked_nodes\":" << r.atlas_blocked_nodes
         << ",\"refine_band_nodes\":" << r.refine_band_nodes
         << ",\"refine_work_nodes\":" << r.refine_work_nodes << ",\"refine_cuts\":" << r.refine_cuts
         << ",\"refine_sweeps\":" << r.refine_sweeps
         << ",\"tiled_refinement\":" << (r.tiled_refinement ? "true" : "false")
         << ",\"seam_edges\":" << r.seam_edges << ",\"conflicting_seam_edges\":" << r.conflicting_seam_edges
         << ",\"seam_metric\":\"directed_channelwise_excess_over_observed_native_contrast\""
         << ",\"seam_excess_threshold\":" << config.conflict_threshold
         << ",\"source_costs_normalized_by_support_area\":"
         << (config.normalize_window_costs ? "true" : "false")
         << ",\"matched_information_weight\":" << config.information_strength
         << ",\"information_proxy_is_sensor_noise\":false"
         << ",\"source_quality_uses_unclipped_common_window\":true"
         << ",\"source_quality_window_minimum\":" << r.quality_window.minimum
         << ",\"source_quality_window_maximum\":" << r.quality_window.maximum
         << ",\"source_quality_radius\":" << config.quality.radius
         << ",\"source_quality_smoothing_sigma\":" << config.quality.smoothing_sigma
         << ",\"source_quality_minimum_structure\":" << config.quality.minimum_structure
         << ",\"source_quality_contrast_regularizer\":" << config.quality.contrast_regularizer
         << ",\"source_quality_mode\":\""
         << (config.source_quality_mode == SeriesSourceQualityMode::pairwise_detail ? "pairwise_detail"
                                                                                    : "normalized_focus")
         << '"' << ",\"source_quality_pairs\":" << r.source_quality_pairs
         << ",\"source_quality_pair_pixels\":" << r.source_quality_pair_pixels
         << ",\"source_quality_compared_points\":" << r.source_quality_compared_points
         << ",\"source_quality_complete_pixels\":" << r.source_quality_complete_pixels
         << ",\"source_quality_abstained_overlap_pixels\":" << r.source_quality_abstained_overlap_pixels
         << ",\"source_quality_unknown_is_good\":false"
         << ",\"source_quality_change_policy\":\"shared_detail_multiview_or_explanatory_pair_v3\""
         << ",\"quality_aware_source_choice\":" << (config.quality_aware ? "true" : "false")
         << ",\"quality_repair_adopted\":" << (r.quality_repair_adopted ? "true" : "false")
         << ",\"quality_repair_converged\":" << (r.quality_repair_converged ? "true" : "false")
         << ",\"quality_repair_budget_limited\":" << (r.quality_repair_budget_limited ? "true" : "false")
         << ",\"maximum_quality_rounds\":" << config.maximum_quality_rounds
         << ",\"quality_repair_status\":\"" << r.quality_repair_status << '"'
         << ",\"quality_repair_eligible_pixels\":" << r.quality_repair_eligible_pixels
         << ",\"quality_repair_changed_pixels\":" << r.quality_repair_changed_pixels
         << ",\"quality_repair_support_reverted_pixels\":" << r.quality_repair_support_reverted_pixels
         << ",\"quality_repair_initial_energy\":" << r.quality_repair_initial_energy
         << ",\"quality_repair_final_energy\":" << r.quality_repair_final_energy
         << ",\"quality_repair_objective_is_separate\":true"
         << ",\"quality_repair_boundary_scale\":"
         << (config.normalize_window_costs ? 1. / (2 * config.quality.radius + 1) : 1.)
         << ",\"float_colour_blending\":" << (config.float_colour_blending ? "true" : "false")
         << ",\"display_clipping_penalized_in_source_cost\":"
         << (config.penalize_display_clipping ? "true" : "false")
         << ",\"radiometric_band_blending\":" << (config.radiometric_band_blending ? "true" : "false")
         << ",\"radiometric_band_operator\":\"primary_high_plus_convex_full_observed_box_low\""
         << ",\"radiometric_band_radius\":" << config.radiometric_feather_radius
         << ",\"radiometric_band_pixels\":" << r.radiometric_band_pixels
         << ",\"wide_blend_uses_smoothed_rgb_structure\":true"
         << ",\"low_frequency_feather_radius\":" << config.radiometric_feather_radius
         << ",\"low_frequency_blended_pixels\":" << r.low_frequency_blended_pixels
         << ",\"refused_blend_edges\":" << r.refused_blend_edges
         << ",\"locally_reverted_blend_pixels\":" << r.locally_reverted_blend_pixels
         << ",\"maximum_actual_blend_excess\":" << r.maximum_rendered_excess
         << ",\"maximum_seam_excess\":" << r.maximum_seam_excess
         << ",\"same_location_radiance_disagreements\":" << r.seam_radiance_disagreements
         << ",\"maximum_same_location_radiance_difference\":" << r.maximum_seam_radiance_difference
         << ",\"unknown_seam_edges\":" << r.unknown_seam_edges << ",\"blended_pixels\":" << r.blends.size()
         << ",\"selected_quality_unknown\":" << r.selected_quality_unknown
         << ",\"selected_introduced_clipping\":" << r.selected_introduced_clipping
         << ",\"selected_would_clip_in_unit_png\":" << r.selected_introduced_clipping
         << ",\"selected_native_low_information_proxy_pixels\":" << r.selected_native_low_information
         << ",\"initial_energy\":" << r.initial_energy << ",\"coarse_energy\":" << r.coarse_energy
         << ",\"final_energy\":" << r.final_energy
         << ",\"source_slot_encoding\":\"0 unobserved, original frame index plus one otherwise\""
         << ",\"selected_source_pixels\":[";
    for (std::size_t f = 0; f < r.selected_source_pixels.size(); ++f)
        json << (f ? "," : "") << r.selected_source_pixels[f];
    json << "],\"framed_primary_source_pixels\":[";
    for (std::size_t f = 0; f < frames; ++f)
        json << (f ? "," : "") << frame_sources[f];
    json << "],\"atlas_source_order\":[";
    for (std::size_t i = 0; i < r.atlas_source_order.size(); ++i)
        json << (i ? "," : "") << r.atlas_source_order[i];
    json << "],\"hard_observed_transition_constraints\":true,\"notes\":\"Conditional projected composition "
            "only. The "
            "focal parameter is a chart estimate, not a "
            "camera certificate. Local visibility, semantic object integrity, sphere coverage and calibrated "
            "success "
            "probability are not certified.\"}\n";
    const auto commit_state = [&] {
        const auto temporary = output / "metrics.json.pending";
        std::ofstream state(temporary);
        state << json.str();
        state.close();
        if (!state)
            throw std::runtime_error("Cannot save complete series composition state");
        // The success marker is committed only AFTER all image/provenance I/O.
        fs::rename(temporary, output / "metrics.json");
    };
    if (!r.completed) {
        commit_state();
        return;
    }
    if (deformed_sources) {
        std::ofstream slots(output / "deformation-frames.csv"),
            coefficients(output / "deformation-coefficients.csv");
        slots << std::setprecision(17) << "frame,controls,radius,lipschitz_bound,extent_u,extent_v\n";
        coefficients << std::setprecision(17)
                     << "frame,control,centre_u,centre_v,coefficient_u,coefficient_v\n";
        for (std::size_t frame = 0; frame < frames; ++frame) {
            const auto &d = r.source_deformations[frame];
            slots << frame << ',' << (d ? d->centres.size() : 0) << ',' << (d ? d->radius : 0) << ','
                  << (d ? d->lipschitz_bound : 0) << ',' << (d ? d->displacement_bound.x : 0) << ','
                  << (d ? d->displacement_bound.y : 0) << '\n';
            if (d)
                for (std::size_t i = 0; i < d->centres.size(); ++i)
                    coefficients << frame << ',' << i << ',' << d->centres[i].x << ',' << d->centres[i].y
                                 << ',' << d->coefficients[i].x << ',' << d->coefficients[i].y << '\n';
        }
        slots.close();
        coefficients.close();
        if (!slots || !coefficients)
            throw std::runtime_error("Cannot save complete source-deformation provenance");
    }
    {
        std::ofstream rows(output / "raw-seam-observations.csv");
        rows << std::setprecision(17)
             << "first,second,source,first_observed,second_observed,pr,pg,pb,qr,qg,qb\n";
        for (const auto &r : r.raw_seam_samples) {
            rows << r.first << ',' << r.second << ',' << r.source << ',' << r.first_observed << ','
                 << r.second_observed;
            for (auto c : r.first_rgb)
                rows << ',' << c;
            for (auto c : r.second_rgb)
                rows << ',' << c;
            rows << '\n';
        }
        rows.close();
        if (!rows)
            throw std::runtime_error("Cannot save complete immutable seam observations");
    }
    if (!r.convex_handoffs.empty()) {
        std::ofstream handoffs(output / "convex-handoffs.csv");
        handoffs << std::setprecision(17) << "pixel";
        for (std::size_t f = 0; f < frames; ++f)
            handoffs << ",weight_" << f;
        handoffs << ",r,g,b\n";
        for (const auto &row : r.convex_handoffs) {
            if (row.pixel >= r.linear_rgb.size())
                throw std::invalid_argument("Convex handoff export lost float master pixel");
            handoffs << row.pixel;
            for (std::size_t f = 0; f < frames; ++f)
                handoffs << ',' << row.weights[f];
            for (auto c : r.linear_rgb[row.pixel])
                handoffs << ',' << c;
            handoffs << '\n';
        }
        handoffs.close();
        if (!handoffs)
            throw std::runtime_error("Cannot save original convex handoff provenance");
    }
    if (!r.coverage_gaps.empty()) {
        const bool mesh_proofs=!r.source_meshes.empty();
        std::ofstream rows(output / (mesh_proofs?"coverage-gap-mesh-proofs.csv":"coverage-gap-proofs.csv"));
        rows << std::setprecision(17)
             << (mesh_proofs?"first,second,begin,end,intervals,source,normal_x,normal_y,support_upper,minimum_projection,maximum_projection\n":
                             "first,second,begin,end,intervals,source,min_u,max_u,min_v,max_v,outside_side\n");
        for (const auto &g : r.coverage_gaps)
            for (std::size_t f = 0; f < g.proof.sources.size(); ++f) {
                const auto &s = g.proof.sources[f];
                rows << g.first << ',' << g.second << ',' << g.proof.begin << ',' << g.proof.end << ','
                     << g.proof.intervals << ',' << f;
                if(mesh_proofs) {
                    if(!s.separating_plane)throw std::invalid_argument("Mesh gap export lost its complete separating witness");
                    const auto&p=*s.separating_plane;
                    rows<<','<<p.normal.x<<','<<p.normal.y<<','<<p.upper_bound<<','<<s.minimum_projection<<','<<s.maximum_projection<<'\n';
                } else rows<<','<<s.min_u<<','<<s.max_u<<','<<s.min_v<<','<<s.max_v<<','<<s.outside_side<<'\n';
            }
        rows.close();
        if (!rows)
            throw std::runtime_error("Cannot save all-source interval proof");
    }
    if(!r.forced_native_border_conflicts.empty()) {
        std::ofstream joins(output/"forced-native-border-conflicts.csv");
        joins<<std::setprecision(17)<<"first,second,first_source,second_source,ax,ay,bx,by,measured,excess,cross_jump\n";
        for(const auto&j:r.forced_native_border_conflicts)
            joins<<j.first<<','<<j.second<<','<<j.first_source<<','<<j.second_source<<','<<j.first_original.x<<','<<j.first_original.y<<','<<j.second_original.x<<','<<j.second_original.y<<','<<j.measured<<','<<j.excess<<','<<j.cross_jump<<'\n';
        joins.close();if(!joins)throw std::runtime_error("Cannot save immutable native border conflict ledger");
    }
    if (r.original_colours_for_review || !r.coverage_gaps.empty() || !r.convex_handoffs.empty() || !r.forced_native_border_conflicts.empty()) {
        if (r.review_risk.size() != area)
            throw std::invalid_argument("Source reconstruction omitted its mandatory risk map");
        auto bits = r.panorama, overlay = r.panorama;
        for (std::size_t p = 0; p < area; ++p) {
            for (std::size_t c = 0; c < 3; ++c)
                bits.pixels[3 * p + c] = r.review_risk[p];
            if (!r.review_risk[p])
                continue;
            const std::array<unsigned, 3> colour =
                (r.review_risk[p] & 128)  ? std::array<unsigned, 3>{255, 50, 30}
                : (r.review_risk[p] & 64) ? std::array<unsigned, 3>{255, 0, 255}
                : (r.review_risk[p] & 16) ? std::array<unsigned, 3>{0, 230, 255}
                : (r.review_risk[p] & 4)  ? std::array<unsigned, 3>{255, 120, 0}
                                          : std::array<unsigned, 3>{60, 130, 220};
            for (std::size_t c = 0; c < 3; ++c)
                overlay.pixels[3 * p + c] =
                    std::uint8_t((2 * unsigned(overlay.pixels[3 * p + c]) + colour[c]) / 3);
        }
        write_rgb_png(output / "review-risk-bits.png", bits);
        write_rgb_png(output / "review-risk-overlay.png", overlay);
        if (r.seam_supported && r.graph_converged && !r.conflicting_seam_edges && !r.unknown_seam_edges)
            write_rgb_png(output / "panorama-review.png", r.panorama);
    }
    if (!r.subpixel_seams.empty()) {
        std::ofstream bridges(output / "subpixel-seam-observations.csv");
        bridges << std::setprecision(17)
                << "first,second,source,target,fraction,queries,mismatch,excess,native_r,native_g,native_b";
        for (const auto name : {"ap", "at", "bt", "bq"})
            for (const auto c : {"r", "g", "b"})
                bridges << ',' << name << '_' << c;
        bridges << '\n';
        for (const auto &edge : r.subpixel_seams) {
            const auto &o = edge.observation;
            if (!o.observed)
                throw std::logic_error("A final subpixel seam lost its observed source evidence");
            bridges << edge.first << ',' << edge.second << ',' << edge.first_source << ','
                    << edge.second_source << ',' << o.fraction << ',' << o.queries << ',' << o.mismatch << ','
                    << o.excess;
            for (auto v : o.native_contrast)
                bridges << ',' << v;
            for (const auto &rgb : o.colours)
                for (auto v : rgb)
                    bridges << ',' << v;
            bridges << '\n';
        }
        bridges.close();
        if (!bridges)
            throw std::runtime_error("Cannot save complete original subpixel seam evidence");
    }
    std::ofstream refinement(output / "atlas-refinement.csv");
    refinement << "attempt,nodes,root_core_nodes,root_core_edges,maximum_core_cell_side,status\n";
    for (const auto &step : r.atlas_refinement_log)
        refinement << step.attempt << ',' << step.nodes << ',' << step.core_nodes << ',' << step.core_edges
                   << ',' << step.maximum_core_cell_side << ',' << step.status << '\n';
    refinement.close();
    if (!refinement)
        throw std::runtime_error("Cannot save bounded atlas-refinement evidence");
    if (!r.atlas_constraint_core.empty()) {
        std::ofstream proof(output / "atlas-constraint-core.csv");
        proof << "a_x,a_y,a_width,a_height,b_x,b_y,b_width,b_height,a_sources,b_sources";
        for (std::size_t f = 0; f < frames; ++f)
            proof << ",allowed_to_" << f;
        proof << '\n';
        auto overlay = r.checkerboard;
        for (const auto &edge : r.atlas_constraint_core) {
            for (const auto &cell : {edge.first_cell, edge.second_cell})
                for (std::size_t y = cell[1]; y < cell[1] + cell[3]; ++y)
                    for (std::size_t x = cell[0]; x < cell[0] + cell[2]; ++x) {
                        if (x >= overlay.width || y >= overlay.height)
                            throw std::logic_error(
                                "Constraint proof cell is outside the original output union");
                        const auto p = 3 * (y * overlay.width + x);
                        overlay.pixels[p] = 255;
                        overlay.pixels[p + 1] /= 3;
                        overlay.pixels[p + 2] /= 3;
                    }
            bool first = true;
            for (const auto &cell : {edge.first_cell, edge.second_cell})
                for (auto v : cell) {
                    proof << (first ? "" : ",") << v;
                    first = false;
                }
            proof << ',' << edge.first_sources << ',' << edge.second_sources;
            for (std::size_t f = 0; f < frames; ++f)
                proof << ',' << edge.allowed_target[f];
            proof << '\n';
        }
        proof.close();
        if (!proof)
            throw std::runtime_error("Cannot save original-source constraint proof");
        write_rgb_png(output / "atlas-constraint-core.png", overlay);
    }
    std::ofstream blockers(output / "atlas-blockers.csv");
    blockers << std::setprecision(17)
             << "canvas_x,canvas_y,first_original_source,second_original_source,linear_rgb_max_difference\n";
    for (const auto &w : r.atlas_witnesses)
        blockers << w.x << ',' << w.y << ',' << w.first_source << ',' << w.second_source << ','
                 << w.colour_difference << '\n';
    blockers.close();
    if (!blockers)
        throw std::runtime_error("Cannot save atlas hard-constraint diagnostics");
    std::ofstream surface(output / "surface.csv");
    surface << std::setprecision(17)
            << "projection,focal,principal_x,principal_y,origin_x,origin_y,width,height\n"
            << (cylindrical ? "cylindrical" : "planar") << ',' << r.surface.focal << ','
            << r.surface.principal.x << ',' << r.surface.principal.y << ',' << r.origin_x << ',' << r.origin_y
            << ',' << r.panorama.width << ',' << r.panorama.height << '\n';
    surface.close();
    if (!surface)
        throw std::runtime_error("Cannot save original-source projection coordinates");
    write_rgb_png(output / (permitted ? prefix + ".png" : "refused-candidate.png"),
                  permitted ? renderable_series_panorama(r) : r.panorama);
    if (frame) {
        write_rgb_png(output / "panorama-framed.png", crop_rgb(r.panorama, *frame));
        std::ofstream coordinates(output / "frame.csv");
        coordinates << "x,y,width,height,full_width,full_height,surface_origin_x,surface_origin_y,discarded_"
                       "observed_pixels\n"
                    << frame->x << ',' << frame->y << ',' << frame->width << ',' << frame->height << ','
                    << r.panorama.width << ',' << r.panorama.height << ','
                    << r.origin_x + static_cast<long long>(frame->x) << ','
                    << r.origin_y + static_cast<long long>(frame->y) << ','
                    << r.covered_pixels - frame->width * frame->height << '\n';
        coordinates.close();
        if (!coordinates)
            throw std::runtime_error("Cannot save exact presentation frame coordinates");
    }
    write_rgb_pfm(output / (permitted ? prefix + "-linear.pfm" : "refused-linear.pfm"), r.panorama.width,
                  r.panorama.height, r.linear_rgb);
    if (range_preview) {
        RgbImage preview{r.panorama.width, r.panorama.height, std::vector<std::uint8_t>(3 * area)};
        for (std::size_t p = 0; p < area; ++p)
            if (r.source_index[p] != 255)
                for (std::size_t c = 0; c < 3; ++c)
                    preview.pixels[3 * p + c] = std::uint8_t(
                        std::lround(255 * linear_to_srgb(std::clamp(
                                              display_gain * r.linear_rgb[p][c] + display_bias, 0., 1.))));
        write_rgb_png(output / (prefix + "-range-preserved.png"), preview);
        if (frame)
            write_rgb_png(output / "panorama-framed-range-preserved.png", crop_rgb(preview, *frame));
    }
    if (permitted)
        write_coverage_png(output / (prefix + "-transparent.png"), r.panorama, r.coverage);
    write_rgb_png(output / "before-checkerboard.png", r.checkerboard);
    write_rgb_png(output / "coverage.png", r.coverage);
    write_rgb_png(output / "source-map.png", r.source_map);
    write_rgb_png(output / "seams.png", r.seam_overlay);
    RgbImage slots{r.panorama.width, r.panorama.height, std::vector<std::uint8_t>(3 * area)};
    for (std::size_t p = 0; p < area; ++p) {
        if (r.source_index[p] != 255 && r.source_index[p] >= frames)
            throw std::invalid_argument("Invalid original source in composition output");
        for (std::size_t c = 0; c < 3; ++c)
            slots.pixels[3 * p + c] = r.source_index[p] == 255 ? 0 : std::uint8_t(r.source_index[p] + 1);
    }
    write_rgb_png(output / "source-slots.png", slots);
    std::ofstream weights(output / "blend-weights.csv");
    std::ofstream bands(output / "band-blends.csv");
    bands << "pixel\n";
    weights << std::setprecision(9) << "pixel,original_source,weight\n";
    for (const auto &blend : r.blends) {
        if (blend.pixel >= area)
            throw std::invalid_argument("Blend provenance outside composition canvas");
        if (blend.radiometric_band) {
            if (!config.radiometric_band_blending)
                throw std::invalid_argument("Unreported low-band reconstruction operator");
            bands << blend.pixel << '\n';
        }
        for (std::size_t f = 0; f < frames; ++f)
            if (blend.weights[f] > 0)
                weights << blend.pixel << ',' << f << ',' << blend.weights[f] << '\n';
    }
    weights.close();
    bands.close();
    if (!weights || !bands)
        throw std::runtime_error("Cannot save native-source feather provenance");
    using namespace detail::raster;
    Canvas sheet(1800, 1050);
    sheet.rectangle(0, 0, 1800, 100, ink);
    sheet.text(24, 20, "MULTIFRAME COMPOSITION / OWN C++ / ORIGINAL RGB SOURCES", 3, white);
    const bool safe_seams = r.seam_supported && !r.conflicting_seam_edges && !r.unknown_seam_edges;
    const std::string qualification = permitted ? " / SEAM GATES PASS"
        : !safe_seams ? " / REFUSED SEAM CANDIDATE"
        : r.native_geometry_review ? " / GEOMETRY REVIEW / SEAM GATES PASS"
        : r.original_colours_for_review ? " / ORIGINAL COLOUR REVIEW" : " / REFUSED QUALIFICATION";
    sheet.text(24, 66,
               "FRAMES " + std::to_string(frames) + (cylindrical ? " / CYLINDRICAL" : " / PLANAR") +
                   qualification +
                   " / NOT A 360 DEGREE SPHERE",
               2, white);
    sheet.text(24, 124, "BEFORE / COMMON COLOUR CHECKERBOARD", 2);
    sheet.text(924, 124, permitted ? "PANORAMA / GUARDED SEAMS"
        : safe_seams && r.native_geometry_review ? "REVIEW / GEOMETRY UNCONFIRMED"
        : "REFUSED CANDIDATE / DO NOT PUBLISH", 2);
    sheet.fit(r.checkerboard, 24, 158, 850, 360, true);
    sheet.fit(r.panorama, 924, 158, 850, 360, true);
    sheet.text(24, 548, "SEAMS / GREEN TESTED / RED CONFLICT / ORANGE UNKNOWN", 2);
    sheet.text(924, 548, "ORIGINAL SOURCES / BLACK IS UNOBSERVED", 2);
    sheet.fit(r.seam_overlay, 24, 580, 850, 350, true);
    sheet.fit(r.source_map, 924, 580, 850, 350, true);
    sheet.text(24, 960,
               "COVERED " + std::to_string(r.covered_pixels) + " / SEAMS " + std::to_string(r.seam_edges) +
                   " / CONFLICTS " + std::to_string(r.conflicting_seam_edges) + " / UNKNOWN " +
                   std::to_string(r.unknown_seam_edges),
               2);
    sheet.text(24, 1005, "NO REWARPED RGB8 INTERMEDIATE / NO HALLUCINATED COVERAGE / NO NEURAL TRAINING", 2);
    sheet.save(output / "composition-sheet.png");
    commit_state();
}
} // namespace panorama
