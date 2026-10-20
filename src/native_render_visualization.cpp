#include "panorama/native_render_visualization.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/framing.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <optional>
#include <stdexcept>

namespace panorama {
namespace {
void finish(std::ofstream &out) {
    out.flush();
    if (!out)
        throw std::runtime_error("Cannot save native diagnostic evidence");
}
} // namespace
void write_native_primary(const std::filesystem::path &root, const NativePrimaryComposition &r) {
    namespace fs = std::filesystem;
    if (fs::exists(root) && (!fs::is_directory(root) || !fs::is_empty(root)))
        throw std::invalid_argument("Native diagnostic output must be new or empty");
    const auto count = r.coordinates.grids.size();
    if (r.completed &&
        (!r.canvas.available || count < 5 || count > 15 || r.coordinates.poses.size() != count ||
         r.colour_maps.size() != count || r.original_fingerprints.size() != count ||
         r.working_fingerprints.size() != count || r.selected_source_pixels.size() != count))
        throw std::invalid_argument("Incomplete native source identity evidence");
    std::optional<PixelRectangle> framed;
    double low = 0, high = 1;
    std::size_t frame_area = 0;
    fs::create_directories(root);
    if (r.completed) {
        const auto width = r.canvas.width, height = r.canvas.height, area = checked_area(width, height);
        if (area > 32'000'000 || r.linear_rgb.size() != area || r.coverage_bits.size() != area ||
            r.source_index.size() != area || r.seam_problem_pixels.size() != area)
            throw std::invalid_argument("Native output raster dimensions differ");
        RgbImage display{width, height, std::vector<std::uint8_t>(3 * area)}, auxiliary = display;
        std::vector<std::uint8_t> observed(area);
        std::size_t covered = 0;
        for (std::size_t p = 0; p < area; ++p) {
            const auto bits = r.coverage_bits[p];
            const auto source = r.source_index[p];
            if ((bits >> count) != 0 || (bits == 0) != (source == 255) ||
                (bits && (source >= count || !(bits & (1U << source)))) || r.seam_problem_pixels[p] > 3)
                throw std::invalid_argument("Native output source/coverage provenance is inconsistent");
            observed[p] = bits != 0;
            covered += bits != 0;
            for (std::size_t c = 0; c < 3; ++c) {
                const auto value = r.linear_rgb[p][c];
                if (!std::isfinite(value) || (!bits && value != 0))
                    throw std::invalid_argument("Invalid native float data");
                if (bits) {
                    low = std::min(low, double(value));
                    high = std::max(high, double(value));
                }
                display.pixels[3 * p + c] =
                    bits ? std::uint8_t(std::lround(255 * linear_to_srgb(std::clamp(double(value), 0., 1.))))
                         : 0;
                auxiliary.pixels[3 * p + c] = source;
            }
        }
        if (covered != r.covered_pixels)
            throw std::invalid_argument("Native covered-pixel count changed during export");
        write_rgb_pfm(root / "native-linear.pfm", width, height, r.linear_rgb);
        write_rgb_png(root / "diagnostic-primary.png", display);
        write_rgb_png(root / "source-id.png", auxiliary);
        for (std::size_t p = 0; p < area; ++p) {
            auxiliary.pixels[3 * p] = std::uint8_t(r.coverage_bits[p] & 255);
            auxiliary.pixels[3 * p + 1] = std::uint8_t(r.coverage_bits[p] >> 8);
            auxiliary.pixels[3 * p + 2] = 0;
        }
        write_rgb_png(root / "coverage-bits.png", auxiliary);
        for (std::size_t p = 0; p < area; ++p)
            for (std::size_t c = 0; c < 3; ++c)
                auxiliary.pixels[3 * p + c] = observed[p] ? 255 : 0;
        write_rgb_png(root / "coverage.png", auxiliary);
        if (r.original_colours_for_review) {
            if (r.review_risk.size() != area)
                throw std::invalid_argument("Native review omitted its risk map");
            for (std::size_t p = 0; p < area; ++p)
                for (std::size_t c = 0; c < 3; ++c)
                    auxiliary.pixels[3 * p + c] = r.review_risk[p];
            write_rgb_png(root / "review-risk-bits.png", auxiliary);
        }
        framed = maximum_observed_rectangle(width, height, observed);
        if (framed) {
            frame_area = framed->width * framed->height;
            write_rgb_png(root / "diagnostic-primary-framed.png", crop_rgb(display, *framed));
        }
        for (std::size_t p = 0; p < area; ++p)
            for (std::size_t c = 0; c < 3; ++c)
                auxiliary.pixels[3 * p + c] =
                    observed[p]
                        ? std::uint8_t(std::lround(
                              255 *
                              linear_to_srgb(std::clamp((r.linear_rgb[p][c] - low) / (high - low), 0., 1.))))
                        : 0;
        write_rgb_png(root / "diagnostic-range-preserved.png", auxiliary);
        auxiliary.pixels = display.pixels;
        for (std::size_t p = 0; p < area; ++p)
            if (r.seam_problem_pixels[p]) {
                const std::array<std::uint8_t, 3> colour = (r.seam_problem_pixels[p] & 1)
                                                               ? std::array<std::uint8_t, 3>{255, 20, 20}
                                                               : std::array<std::uint8_t, 3>{230, 40, 245};
                std::copy(colour.begin(), colour.end(), auxiliary.pixels.begin() + std::ptrdiff_t(3 * p));
            }
        write_rgb_png(root / "native-seam-problems.png", auxiliary);
        using namespace detail::raster;
        Canvas sheet(1680, 940);
        sheet.rectangle(0, 0, 1680, 120, ink);
        sheet.text(24, 20, "NATIVE ORIGINAL RGB / PRIMARY-ONLY DIAGNOSTIC", 3, white);
        sheet.text(24, 72, "ONE ORIGINAL SAMPLE PER SOURCE / WORKING RGB IS NOT ENLARGED", 2, white);
        sheet.fit(auxiliary, 24, 150, 1632, 610, true);
        sheet.text(24, 790,
                   "NATIVE " + std::to_string(width) + " X " + std::to_string(height) +
                       " / ORIGINAL PIXELS " + std::to_string(r.original_pixels) + " / OBSERVED OUTPUT " +
                       std::to_string(r.covered_pixels),
                   2);
        sheet.text(24, 822,
                   "SEAM EXCEEDED " + std::to_string(r.conflicting_seam_edges) + " / UNKNOWN " +
                       std::to_string(r.unknown_seam_edges) + " / ALL PROBLEM ENDPOINTS SHOWN",
                   2);
        sheet.text(24, 854, "RED / NATIVE EDGE EXCESS ABOVE 0.06 / MAGENTA / NO OBSERVED COMMON GRADIENT", 2);
        sheet.text(24, 894,
                   "NO FINAL PANORAMA / NATIVE GEOMETRY-COLOUR-QUALITY NOT VALIDATED / WORKING BLENDS NOT "
                   "TRANSFERRED",
                   2, muted);
        sheet.save(root / "native-sheet.png");
        std::ofstream poses(root / "poses.csv"), maps(root / "maps.csv"), grids(root / "grids.csv");
        poses << std::setprecision(17) << "frame,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
        maps << std::setprecision(17) << "frame,gain_r,gain_g,gain_b,bias_r,bias_g,bias_b\n";
        grids << std::setprecision(17)
              << "frame,native_width,native_height,working_width,working_height,original_key,working_key,"
                 "h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
        for (std::size_t i = 0; i < count; ++i) {
            poses << i;
            for (auto v : r.coordinates.poses[i])
                poses << ',' << v;
            poses << '\n';
            maps << i;
            for (const auto &values : {r.colour_maps[i].gain, r.colour_maps[i].bias})
                for (auto v : values)
                    maps << ',' << v;
            maps << '\n';
            const auto &g = r.coordinates.grids[i];
            grids << i << ',' << g.original.width << ',' << g.original.height << ',' << g.working.width << ','
                  << g.working.height << ',' << r.original_fingerprints[i] << ','
                  << r.working_fingerprints[i];
            for (auto v : native_to_working_grid(g))
                grids << ',' << v;
            grids << '\n';
        }
        finish(poses);
        finish(maps);
        finish(grids);
        if (!r.coordinates.source_deformations.empty()) {
            if (r.coordinates.source_deformations.size() != count)
                throw std::invalid_argument("Native deformation export lost original source slots");
            std::ofstream slots(root / "deformation-frames.csv"),
                coefficients(root / "deformation-coefficients.csv");
            slots << std::setprecision(17) << "frame,controls,radius,lipschitz_bound,extent_u,extent_v\n";
            coefficients << std::setprecision(17)
                         << "frame,control,centre_u,centre_v,coefficient_u,coefficient_v\n";
            for (std::size_t frame = 0; frame < count; ++frame) {
                const auto &d = r.coordinates.source_deformations[frame];
                if (d)
                    (void)local_displacement(*d, {.5, .5});
                slots << frame << ',' << (d ? d->centres.size() : 0) << ',' << (d ? d->radius : 0) << ','
                      << (d ? d->lipschitz_bound : 0) << ',' << (d ? d->displacement_bound.x : 0) << ','
                      << (d ? d->displacement_bound.y : 0) << '\n';
                if (d)
                    for (std::size_t i = 0; i < d->centres.size(); ++i)
                        coefficients << frame << ',' << i << ',' << d->centres[i].x << ',' << d->centres[i].y
                                     << ',' << d->coefficients[i].x << ',' << d->coefficients[i].y << '\n';
            }
            finish(slots);
            finish(coefficients);
        }
        std::ofstream canvas(root / "canvas.csv"), framing(root / "framing.csv");
        canvas << std::setprecision(17)
               << "width,height,origin_x,origin_y,reference,kind,focal,principal_x,principal_y,threshold\n"
               << width << ',' << height << ',' << r.canvas.origin_x << ',' << r.canvas.origin_y << ','
               << r.coordinates.reference << ','
               << (r.coordinates.surface.kind == SeriesSurfaceKind::cylindrical ? 1 : 0) << ','
               << r.coordinates.surface.focal << ',' << r.coordinates.surface.principal.x << ','
               << r.coordinates.surface.principal.y << ',' << r.conflict_threshold << '\n';
        framing << "x,y,width,height,observed_outside_crop\n";
        if (framed)
            framing << framed->x << ',' << framed->y << ',' << framed->width << ',' << framed->height << ','
                    << (r.covered_pixels - frame_area) << '\n';
        finish(canvas);
        finish(framing);
    }
    std::ofstream json(root / "metrics.json");
    json << std::setprecision(17)
         << "{\"format_version\":1,\"implementation\":\"own C++20 original RGB streaming\",\"completed\":"
         << (r.completed ? "true" : "false") << ",\"status\":\"" << r.status
         << "\",\"source_pixel_support\":\""
         << (r.pixel_support == PixelSupport::complete_pixels ? "complete_pixels" : "sample_centres")
         << "\",\"original_colours_for_review\":" << (r.original_colours_for_review ? "true" : "false")
         << ",\"review_is_not_colour_certification\":true,\"risk_bits\":{\"single_view\":1,\"unsupported_"
            "colour\":2,\"rgb_disagreement\":4,\"unverified_geometry\":8,\"unverified_detail_ranking\":32},"
            "\"native_status\":\""
         << r.status
         << "\",\"native_primary_only\":true,"
            "\"final_panorama_written\":false,\"native_geometry_validated\":false,\"native_photometry_"
            "validated\":false,"
            "\"native_quality_validated\":false,\"working_blends_transferred\":false,\"camera_calibrated\":"
            "false,"
            "\"spherical_coverage_assessed\":false,\"calibrated_reliability\":false,\"working_rgb8_enlarged_"
            "for_"
            "colour\":false,"
            "\"all_native_problem_endpoints_shown\":true,\"seam_supported\":"
         << (r.seam_supported ? "true" : "false") << ",\"width\":" << r.canvas.width
         << ",\"height\":" << r.canvas.height << ",\"origin_x\":" << r.canvas.origin_x
         << ",\"origin_y\":" << r.canvas.origin_y << ",\"reference\":" << r.coordinates.reference
         << ",\"projection\":\""
         << (r.coordinates.surface.kind == SeriesSurfaceKind::cylindrical ? "cylindrical" : "planar")
         << "\",\"focal\":" << r.coordinates.surface.focal
         << ",\"principal_x\":" << r.coordinates.surface.principal.x
         << ",\"principal_y\":" << r.coordinates.surface.principal.y
         << ",\"original_pixels\":" << r.original_pixels << ",\"covered_pixels\":" << r.covered_pixels
         << ",\"overlap_pixels\":" << r.overlap_pixels
         << ",\"initial_working_primary_pixels\":" << r.working_primary_pixels
         << ",\"initial_fallback_pixels\":" << r.fallback_pixels
         << ",\"untransferred_working_blend_pixels\":" << r.untransferred_working_blend_pixels
         << ",\"native_clipped_tap_pixels\":" << r.selected_native_clipped_taps
         << ",\"display_clipped_pixels\":" << r.display_clipped_pixels
         << ",\"row_cache_bytes\":" << r.row_cache_bytes << ",\"seam_edges\":" << r.seam_edges
         << ",\"conflicting_seam_edges\":" << r.conflicting_seam_edges
         << ",\"unknown_seam_edges\":" << r.unknown_seam_edges
         << ",\"maximum_seam_excess\":" << r.maximum_seam_excess
         << ",\"conflict_threshold\":" << r.conflict_threshold
         << ",\"emitted_seam_observations\":" << r.emitted_seam_observations
         << ",\"native_repair\":{\"status\":\"" << r.repair.status
         << "\",\"initial_conflicts\":" << r.repair.initial_conflicts
         << ",\"initial_unknown\":" << r.repair.initial_unknown << ",\"rounds\":" << r.repair.rounds
         << ",\"attempted_cuts\":" << r.repair.attempted_cuts
         << ",\"feasible_cuts\":" << r.repair.feasible_cuts
         << ",\"infeasible_cuts\":" << r.repair.infeasible_cuts
         << ",\"budget_refusals\":" << r.repair.budget_refusals << ",\"work_nodes\":" << r.repair.work_nodes
         << ",\"maximum_cut_nodes\":" << r.repair.maximum_cut_nodes
         << ",\"source_changes\":" << r.repair.source_changes
         << ",\"changed_pixels\":" << r.repair.changed_pixels
         << ",\"maximum_radius_used\":" << r.repair.maximum_radius_used << '}'
         << ",\"coverage_bits_encoding\":\"unsigned16_little_endian_in_red_green\",\"source_id_encoding\":"
            "\"original_"
            "slot_or_255\","
            "\"canonical_float_preserved\":true,\"display_window_min\":"
         << low << ",\"display_window_max\":" << high
         << ",\"framing_is_exact_presentation_crop\":true,\"observed_pixels_outside_crop\":"
         << (r.covered_pixels - frame_area) << ",\"framing\":";
    if (framed)
        json << "{\"x\":" << framed->x << ",\"y\":" << framed->y << ",\"width\":" << framed->width
             << ",\"height\":" << framed->height << '}';
    else
        json << "null";
    json << "}\n";
    finish(json);
}
} // namespace panorama
