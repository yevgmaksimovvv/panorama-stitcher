#include "regional_canvas_cli.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include <fstream>
#include <iomanip>
#include <stdexcept>
namespace panorama {
namespace {
RgbImage blank(std::size_t w, std::size_t h) { return {w, h, std::vector<std::uint8_t>(3 * checked_area(w, h))}; }
RgbImage mask(std::size_t w, std::size_t h, std::span<const std::uint8_t> values) {
    if (values.size() != checked_area(w, h))
        throw std::invalid_argument("Regional layer mask shape invalid");
    auto out = blank(w, h);
    for (std::size_t i = 0; i < values.size(); ++i)
        for (std::size_t c = 0; c < 3; ++c)
            out.pixels[3 * i + c] = values[i] ? 255 : 0;
    return out;
}
void finish(std::ofstream &out) {
    out.flush();
    if (!out)
        throw std::runtime_error("Cannot save full-union evidence");
}
} // namespace
void write_regional_canvas(const std::filesystem::path &root, const RgbImage &source, const RegionalCanvas &r) {
    std::filesystem::create_directories(root);
    if (!r.source_domain_state.empty()) {
        if (r.source_domain_state.size() != checked_area(source.width, source.height))
            throw std::invalid_argument("Source-domain mask differs from original frame");
        auto domain = source;
        for (std::size_t i = 0; i < r.source_domain_state.size(); ++i) {
            const auto state = r.source_domain_state[i];
            const std::array<std::uint8_t, 3> colour = state == 1   ? std::array<std::uint8_t, 3>{35, 205, 95}
                                                       : state == 2 ? std::array<std::uint8_t, 3>{230, 40, 200}
                                                                    : std::array<std::uint8_t, 3>{135, 140, 150};
            for (std::size_t c = 0; c < 3; ++c)
                domain.pixels[3 * i + c] = colour[c];
        }
        write_rgb_png(root / "source-domain-state.png", domain);
    }
    std::ofstream vertices(root / "footprints.csv");
    vertices << std::setprecision(17) << "footprint,component,coordinate_system,vertex,x,y\n";
    for (std::size_t i = 0; i < r.footprints.size(); ++i) {
        const auto &f = r.footprints[i];
        for (bool world : {false, true}) {
            const auto &points = world ? f.world : f.source;
            for (std::size_t k = 0; k < points.size(); ++k)
                vertices << i << ',' << f.component << ',' << (world ? "world" : "source") << ',' << k << ','
                         << points[k].x << ',' << points[k].y << '\n';
        }
    }
    finish(vertices);
    if (r.available) {
        auto observed = blank(r.width, r.height), availability = observed, ambiguous = observed, selected = observed;
        const std::array<std::array<std::uint8_t, 3>, 8> palette{{{0, 0, 0},
                                                                  {30, 155, 235},
                                                                  {245, 145, 25},
                                                                  {230, 40, 200},
                                                                  {150, 155, 165},
                                                                  {35, 205, 205},
                                                                  {125, 205, 65},
                                                                  {180, 70, 230}}};
        for (std::size_t i = 0; i < r.coverage_bits.size(); ++i)
            for (std::size_t c = 0; c < 3; ++c) {
                observed.pixels[3 * i + c] = r.coverage_bits[i] ? 255 : 0;
                availability.pixels[3 * i + c] = palette[r.coverage_bits[i]][c];
                ambiguous.pixels[3 * i + c] = r.source_multiplicity[i] == 2 ? 255 : 0;
                selected.pixels[3 * i + c] = r.source_index[i] == 255 ? 0 : palette[1U << r.source_index[i]][c];
            }
        write_rgb_png(root / "checkerboard.png", r.checkerboard);
        write_rgb_png(root / "observed-coverage.png", observed);
        write_coverage_png(root / "covered-rgb.png", r.checkerboard, observed);
        write_rgb_png(root / "availability.png", availability);
        write_rgb_png(root / "ambiguous-source.png", ambiguous);
        write_rgb_png(root / "selected-layer.png", selected);
        for (std::size_t i = 0; i < 3; ++i) {
            const auto stem = "layer-" + std::to_string(i);
            const auto coverage = mask(r.width, r.height, r.layers[i].valid);
            write_rgb_png(root / (stem + ".png"), r.layers[i].rgb);
            write_rgb_png(root / (stem + "-mask.png"), coverage);
            write_coverage_png(root / (stem + "-covered.png"), r.layers[i].rgb, coverage);
        }
        using namespace detail::raster;
        Canvas sheet(1680, 1270);
        sheet.rectangle(0, 0, 1680, 120, ink);
        sheet.text(24, 20, "FULL UNION / TWO SOURCE COMPONENTS + TARGET", 3, white);
        sheet.text(24, 70, "UNBLENDED OBSERVATIONS / ALL BRANCHES RETAINED / NO CROP / NOT A FINAL PANORAMA", 2, white);
        sheet.text(24, 144, "CHECKERBOARD / COMPLETE GEOMETRIC UNION", 2);
        sheet.fit(r.checkerboard, 24, 178, 1632, 620, true);
        sheet.text(24, 830, "AVAILABILITY / BLUE A0 ORANGE A1 GREY B", 2);
        sheet.text(864, 830, "WHITE / AMBIGUOUS SOURCE INVERSE", 2);
        sheet.fit(availability, 24, 866, 792, 280, true);
        sheet.fit(ambiguous, 864, 866, 792, 280, true);
        sheet.text(24, 1172,
                   "CANVAS " + std::to_string(r.width) + "X" + std::to_string(r.height) + " / ORIGIN " +
                       std::to_string(r.origin_x) + "," + std::to_string(r.origin_y) + " / SOURCE ONLY " +
                       std::to_string(r.source_only) + " / TARGET ONLY " + std::to_string(r.target_only),
                   2);
        sheet.text(24, 1204,
                   "AMBIGUOUS INVERSE PIXELS " + std::to_string(r.ambiguous_inverse_pixels) + " / COVERED " +
                       std::to_string(r.covered_pixels) + " / GAPS " +
                       std::to_string(r.width * r.height - r.covered_pixels),
                   2);
        sheet.text(24, 1236, "A0 AND A1 ARE THE SAME PHOTO UNDER DIFFERENT MODELS / NO VISIBILITY OR SEAM DECISION", 2,
                   muted);
        sheet.save(root / "canvas-sheet.png");
    }
    std::ofstream out(root / "metrics.json");
    out << std::setprecision(17)
        << "{\"implementation\":\"own C++20\",\"available\":" << (r.available ? "true" : "false") << ",\"status\":\""
        << r.status << "\",\"source_domain_complete\":" << (r.source_domain_complete ? "true" : "false")
        << ",\"final_panorama_written\":false,\"all_inverse_branches_retained\":true,\"semantic_objects_or_physical_"
           "visibility_inferred\":false,\"reference_matrices_loaded\":false,\"width\":"
        << r.width << ",\"height\":" << r.height << ",\"origin_x\":" << r.origin_x << ",\"origin_y\":" << r.origin_y
        << ",\"source_domain_mask_available\":" << (!r.source_domain_state.empty() ? "true" : "false")
        << ",\"source_area\":" << r.source_area << ",\"assigned_source_area\":" << r.assigned_source_area
        << ",\"unassigned_source_area\":" << r.unassigned_source_area
        << ",\"ambiguous_forward_source_area\":" << r.ambiguous_source_area
        << ",\"area_roundoff_tolerance\":" << r.area_roundoff_tolerance
        << ",\"unassigned_source_pixels\":" << r.unassigned_source_pixels
        << ",\"ambiguous_forward_source_pixels\":" << r.ambiguous_source_pixels
        << ",\"covered_pixels\":" << r.covered_pixels << ",\"source_only_pixels\":" << r.source_only
        << ",\"target_only_pixels\":" << r.target_only << ",\"overlap_pixels\":" << r.overlap_pixels
        << ",\"ambiguous_inverse_pixels\":" << r.ambiguous_inverse_pixels << ",\"layer_pixels\":[" << r.layer_pixels[0]
        << ',' << r.layer_pixels[1] << ',' << r.layer_pixels[2] << "],\"selected_layer_pixels\":["
        << r.selected_layer_pixels[0] << ',' << r.selected_layer_pixels[1] << ',' << r.selected_layer_pixels[2]
        << "],\"reasons\":[";
    for (std::size_t i = 0; i < r.reasons.size(); ++i)
        out << (i ? "," : "") << '"' << r.reasons[i] << '"';
    out << "],\"notes\":\"Pixel-centre geometric support and explicit observation masks; source-area units are "
           "continuous native pixels squared. Coverage is not confidence or a visibility solution. Checkerboard cycles "
           "actual available layers, not independent photos.\"}\n";
    finish(out);
}
} // namespace panorama
