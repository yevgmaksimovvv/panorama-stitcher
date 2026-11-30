#include "panorama/codecs.hpp"
#include "panorama/mesh_io.hpp"
#include "panorama/series_area_borders.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace panorama {
void write_series_area_border_review(const std::filesystem::path &root, const SeriesAreaBorderReview &r) {
    namespace fs = std::filesystem;
    if (fs::exists(root) && (!fs::is_directory(root) || !fs::is_empty(root)))
        throw std::invalid_argument("Area review output must be new or empty");
    if (r.transitions_supported && !r.completed)
        throw std::invalid_argument("Unsupported incomplete area review state");
    if (r.review_available && !r.completed)
        throw std::invalid_argument("Incomplete area data cannot provide a review");
    fs::create_directories(root);
    const auto finish = [](std::ofstream &out) {
        out.flush();
        if (!out)
            throw std::runtime_error("Cannot write complete area review evidence");
    };
    std::ofstream meta(root / "metrics.json.tmp");
    const auto preferred_components =
        std::count(r.selected_primary_weights.begin(), r.selected_primary_weights.end(), 1.F);
    const auto mixed_components = r.selected_primary_weights.size() - std::size_t(preferred_components);
    meta << std::setprecision(17) << "{\"completed\":" << (r.completed ? "true" : "false") << ",\"status\":\""
         << r.status << "\",\"transitions_supported\":" << (r.transitions_supported ? "true" : "false")
         << ",\"source_model_kind\":\""
         << (r.source_kind == SeriesAreaSourceKind::native_mesh  ? "native_mesh"
             : r.source_kind == SeriesAreaSourceKind::homography ? "exact_homography"
                                                                 : "unavailable")
         << '"' << ",\"review_available\":" << (r.review_available ? "true" : "false")
         << ",\"strict_preference_guard_feasible\":" << (r.preference.feasible ? "true" : "false")
         << ",\"baseline_rgb_channels_checked\":" << r.baseline_rgb_channels_checked
         << ",\"maximum_baseline_rgb_error\":" << r.maximum_baseline_rgb_error
         << ",\"covered_pixels\":" << r.original_covered << ",\"width\":" << r.width
         << ",\"height\":" << r.height << ",\"origin_x\":" << r.origin_x << ",\"origin_y\":" << r.origin_y
         << ",\"acquired_area_covered_pixels\":" << r.acquired_coverage.covered_pixels
         << ",\"area_only_pixels_added\":" << r.area_only_pixels_added
         << ",\"geometry_operator_closure_pixels_added\":" << r.operator_closure_pixels_added
         << ",\"acquired_union_area\":" << r.acquired_coverage.acquired_union_area
         << ",\"maximum_area_partition_error\":" << r.maximum_area_partition_error
         << ",\"native_fragment_count\":" << r.native_fragments
         << ",\"changed_area_border_pixels\":" << r.reconstruction.changed_pixels
         << ",\"unrepresented_area_only_pixels\":" << r.reconstruction.unrepresented_area_pixels
         << ",\"all_actual_transition_edges_checked\":" << r.edges.size() << ",\"conflicts\":" << r.conflicts
         << ",\"unknown\":" << r.unknown << ",\"maximum_excess\":" << r.maximum_excess
         << ",\"unproved_transitions\":" << r.unproved_transitions
         << ",\"absolute_jump_upper_bound_edges\":" << r.absolute_jump_bound_edges
         << ",\"area_bridge_edges\":" << r.area_bridges.size() << ",\"area_bridge_probes\":"<<r.area_bridge_probes
         << ",\"priority_repair_pixels\":" << r.priority_repairs.size()
         << ",\"native_detail_tiles\":" << r.detail_tiles.size()
         << ",\"maximum_area_overlap_disagreement\":" << r.maximum_overlap_disagreement
         << ",\"maximum_excess_includes_unobserved_upper_bounds\":true,\"overlap_diagnostics_scope\":\"area_"
            "operator_pixels\""
         << ",\"unchanged_threshold\":" << r.threshold
         << ",\"primary_only_components\":" << preferred_components
         << ",\"mixed_components\":" << mixed_components
         << ",\"strict_guard_partial_primary_components\":" << r.preference.primary_only_components
         << ",\"strict_guard_partial_mixed_components\":" << r.preference.mixed_components
         << ",\"source_area_samples\":" << r.area_samples.size()
         << ",\"publication_permitted\":false,\"geometry_upgraded\":false,\"complete_area_export_certified\":"
         << (r.complete_area_export ? "true" : "false")
         << ",\"risk_codes\":{\"measured_excess\":1,\"unproved_aperture\":2,\"overlap_view_disagreement\":4,"
            "\"absolute_bound_without_native_observation\":8}"
         << ",\"coverage_is_conditional_on_bound_meshes\":true,\"sample_support_codes\":{\"no_data\":0,"
            "\"baseline_point\":1,\"area_stage_only\":2},\"quality_policy\":\"preferred_visible_source_then_"
            "constrained_overlap_mix\"}\n";
    finish(meta);
    if (!r.completed || !r.review_available) {
        fs::rename(root / "metrics.json.tmp", root / "metrics.json");
        return;
    }
    const auto area = checked_area(r.width, r.height);
    if (area > 8'000'000 || r.reconstruction.rgb.size() != area || r.reconstruction.changed.size() != area ||
        r.reconstruction.contributors.size() != area || r.primary.size() != area ||
        r.preference.component.size() != area || r.colour_maps.size() != r.frames ||
        r.original_fingerprints.size() != r.frames ||
        (r.source_kind == SeriesAreaSourceKind::native_mesh
             ? r.source_meshes.size() != r.frames
             : r.source_kind != SeriesAreaSourceKind::homography ||
                   r.source_homographies.size() != r.frames) ||
        r.acquired_coverage.coverage.size() != area || r.area_only.size() != area || r.risk.size() != area)
        throw std::invalid_argument("Incomplete area review RGB or provenance");
    if((r.source_kind==SeriesAreaSourceKind::homography&&!r.source_meshes.empty())||(r.source_kind==SeriesAreaSourceKind::native_mesh&&!r.source_homographies.empty()))throw std::invalid_argument("Ambiguous source model types in area review");
    RgbImage rgb{r.width, r.height, std::vector<std::uint8_t>(3 * area)},
        coverage = rgb, changed = rgb, slots = rgb, support = rgb, added = rgb, risk = rgb, overlay = rgb;
    FloatImage float_coverage(r.width, r.height);
    for (std::size_t p = 0; p < area; ++p)
        for (unsigned c = 0; c < 3; ++c) {
            const auto value = r.reconstruction.rgb[p][c];
            if (!std::isfinite(value))
                throw std::invalid_argument("Nonfinite area review RGB");
            rgb.pixels[3 * p + c] =
                std::uint8_t(std::lround(255 * linear_to_srgb(std::clamp(double(value), 0., 1.))));
            const auto alpha = r.acquired_coverage.coverage[p];
            if (!std::isfinite(alpha) || alpha < 0 || alpha > 1)
                throw std::invalid_argument("Invalid acquired coverage alpha");
            coverage.pixels[3 * p + c] = std::uint8_t(std::lround(255 * alpha));
            changed.pixels[3 * p + c] = r.reconstruction.changed[p] ? 255 : 0;
            slots.pixels[3 * p + c] = r.primary[p] == 255 ? 0 : r.primary[p] + 1;
            support.pixels[3 * p + c] = alpha <= 0 ? 0 : r.area_only[p] ? 2 : 1;
            added.pixels[3 * p + c] = r.area_only[p] ? 255 : 0;
            float_coverage.pixels()[p] = float(alpha);
            risk.pixels[3 * p + c] = r.risk[p];
        }
    overlay = rgb;
    for (std::size_t p = 0; p < area; ++p) {
        const auto code = r.risk[p];
        if (!code)
            continue;
        const std::array<std::uint8_t, 3> colour = (code & 1)   ? std::array<std::uint8_t, 3>{255, 30, 30}
                                                   : (code & 2) ? std::array<std::uint8_t, 3>{255, 150, 20}
                                                   : (code & 4) ? std::array<std::uint8_t, 3>{230, 40, 220}
                                                                : std::array<std::uint8_t, 3>{30, 150, 255};
        std::copy(colour.begin(), colour.end(), overlay.pixels.begin() + std::ptrdiff_t(3 * p));
    }
    write_rgb_png(root / "review.png", rgb);
    write_rgb_png(root / "risk-bits.png", risk);
    write_rgb_png(root / "review-risk-overlay.png", overlay);
    write_fractional_coverage_png(root / "review-covered.png", rgb, r.acquired_coverage.coverage);
    write_rgb_png(root / "coverage.png", coverage);
    write_pfm(root / "acquired-coverage.pfm", float_coverage);
    write_rgb_png(root / "source-slots.png", slots);
    write_rgb_png(root / "sample-support.png", support);
    write_rgb_png(root / "area-only-pixels.png", added);
    write_rgb_png(root / "changed-border-pixels.png", changed);
    write_rgb_pfm(root / "review-linear.pfm", r.width, r.height, r.reconstruction.rgb);
    if (r.source_kind == SeriesAreaSourceKind::native_mesh)
        write_source_meshes(root / "source-mesh", r.source_meshes);
    else {
        std::ofstream poses(root / "source-poses.csv");
        poses << std::setprecision(17) << "source,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
        for (std::size_t f = 0; f < r.source_homographies.size(); ++f) {
            poses << f;
            for (auto v : r.source_homographies[f])
                poses << ',' << v;
            poses << '\n';
        }
        finish(poses);
    }
    std::ofstream colours(root / "colour-maps.csv"), weights(root / "reconstruction-weights.csv"),
        samples(root / "native-area-samples.csv"), edges(root / "transition-evidence.csv"),
        ownership(root / "source-ownership.csv");
    colours << std::setprecision(17) << "source,original_fingerprint,g0,g1,g2,b0,b1,b2\n";
    for (std::size_t f = 0; f < r.frames; ++f) {
        colours << f << ',' << r.original_fingerprints[f];
        for (auto v : r.colour_maps[f].gain)
            colours << ',' << v;
        for (auto v : r.colour_maps[f].bias)
            colours << ',' << v;
        colours << '\n';
    }
    weights << std::setprecision(17)
            << "pixel,component,primary,retained_primary_weight,contributors,area_only,coverage\n";
    for (std::size_t p = 0; p < area; ++p)
        if (r.reconstruction.changed[p]) {
            const auto id = r.preference.component[p];
            if (id >= r.selected_primary_weights.size())
                throw std::invalid_argument("Area reconstruction lost component weight");
            weights << p << ',' << id << ',' << unsigned(r.primary[p]) << ','
                    << r.selected_primary_weights[id] << ',' << r.reconstruction.contributors[p] << ','
                    << unsigned(r.area_only[p]) << ',' << r.acquired_coverage.coverage[p] << '\n';
        }
    samples << std::setprecision(17)
            << "pixel,source,coverage,raw_linear_integral_r,raw_linear_integral_g,raw_linear_integral_b\n";
    for (const auto &s : r.area_samples)
        samples << s.pixel << ',' << s.source << ',' << s.coverage << ',' << s.native_linear_integral[0]
                << ',' << s.native_linear_integral[1] << ',' << s.native_linear_integral[2] << '\n';
    ownership << std::setprecision(17)
              << "pixel,source,preferred_mass,uniform_mass,preferred_raw_r,preferred_raw_g,preferred_raw_b,"
                 "uniform_raw_r,uniform_raw_g,uniform_raw_b\n";
    for (const auto &s : r.ownership) {
        ownership << s.pixel << ',' << s.source << ',' << s.preferred_mass << ',' << s.uniform_mass;
        for (auto v : s.preferred_raw_integral)
            ownership << ',' << v;
        for (auto v : s.uniform_raw_integral)
            ownership << ',' << v;
        ownership << '\n';
    }
    edges << std::setprecision(17)
          << "first,second,native_observed,native_r,native_g,native_b,excess_or_upper_bound,absolute_bound_"
             "only\n";
    for (const auto &e : r.edges)
        edges << e.first << ',' << e.second << ',' << e.known << ',' << e.native_contrast[0] << ','
              << e.native_contrast[1] << ',' << e.native_contrast[2] << ',' << e.excess << ','
              << e.absolute_jump_bound << '\n';
    finish(colours);
    finish(weights);
    finish(samples);
    finish(edges);
    finish(ownership);
    if (!r.area_bridges.empty()) {
        std::ofstream bridges(root/"area-bridge-evidence.csv");
        bridges<<std::setprecision(17)<<"first,second,anchor_x,anchor_y,sources,colour_gap,replay_error\n";
        for (const auto &b:r.area_bridges)
            bridges<<b.first<<','<<b.second<<','<<b.shared_point.x<<','<<b.shared_point.y<<','
                   <<b.sources<<','<<b.colour_gap<<','<<b.maximum_replay_error<<'\n';
        finish(bridges);
        if (std::ranges::any_of(r.area_bridges,[](const auto &b){return b.overlap_piece_area>0;})) {
            std::ofstream overlaps(root/"area-bridge-overlap.csv");
            overlaps<<std::setprecision(17)<<"first,second,shared_mesh_piece_area\n";
            for (const auto &b:r.area_bridges)
                if (b.overlap_piece_area>0)
                    overlaps<<b.first<<','<<b.second<<','<<b.overlap_piece_area<<'\n';
            finish(overlaps);
        }
    }
    if (!r.priority_repairs.empty()) {
        std::ofstream repairs(root/"area-priority-repairs.csv"),seams(root/"area-repaired-seams.csv");
        repairs<<std::setprecision(17)<<"pixel,previous_source,selected_source,repaired_edges,worst_new_excess\n";
        seams<<std::setprecision(17)<<"first,second,original_source_colour_gap,rendered_colour_gap\n";
        for (const auto &edit:r.priority_repairs)
            repairs<<edit.pixel<<','<<edit.previous_source<<','<<edit.selected_source<<','
                   <<edit.repaired_edges<<','<<edit.worst_new_excess<<'\n';
        for (const auto &b:r.area_bridges)
            if (b.selected_mixture_checked)
                seams<<b.first<<','<<b.second<<','<<b.colour_gap<<','<<b.rendered_colour_gap<<'\n';
        finish(repairs);
        finish(seams);
    }
    if (!r.detail_tiles.empty()) {
        std::ofstream details(root/"area-detail-tiles.csv");
        details<<std::setprecision(17)<<"first,second,source,scale,common_face_length,paired_cells,"
                                      "alpha_replay_error,rgb_replay_error,image\n";
        for (const auto &tile:r.detail_tiles) {
            const bool horizontal=tile.first/r.width==tile.second/r.width;
            const auto scale=tile.scale,w=horizontal ? 2*scale:scale,h=horizontal ? scale:2*scale;
            RgbImage image{w,h,std::vector<std::uint8_t>(3*w*h)};
            std::vector<double> coverage(w*h);
            for (std::size_t side=0;side<tile.cells.size();++side)
                for (std::size_t y=0;y<scale;++y)
                    for (std::size_t x=0;x<scale;++x) {
                        const auto &sample=tile.cells[side][y*scale+x];
                        const auto q=(y+(horizontal ? 0:side*scale))*w+x+(horizontal ? side*scale:0);
                        coverage[q]=sample.coverage;
                        for (std::size_t c=0;c<3;++c)
                            image.pixels[3*q+c]=std::uint8_t(std::lround(255*linear_to_srgb(
                                std::clamp(sample.rgb[c],0.,1.))));
                    }
            const auto path="area-detail-"+std::to_string(tile.first)+"-"+std::to_string(tile.second)+".png";
            write_fractional_coverage_png(root/path,image,coverage);
            details<<tile.first<<','<<tile.second<<','<<tile.source<<','<<scale<<','<<tile.common_face_length<<','
                   <<tile.paired_cells<<','<<tile.alpha_replay_error<<','<<tile.rgb_replay_error<<','<<path<<'\n';
        }
        finish(details);
    }
    std::ofstream overlap(root / "overlap-evidence.csv");
    overlap << std::setprecision(17)
            << "pixel,coobserved_area,kernel_disagreement_integral,maximum_kernel_disagreement\n";
    for (const auto &e : r.overlap)
        overlap << e.pixel << ',' << e.area << ',' << e.disagreement_integral << ',' << e.maximum_disagreement
                << '\n';
    finish(overlap);
    fs::rename(root / "metrics.json.tmp", root / "metrics.json");
}
} // namespace panorama
