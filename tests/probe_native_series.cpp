#include "evidence_space.hpp"
#include "pair_support.hpp"
#include "panorama/codecs.hpp"
#include "panorama/native_blend.hpp"
#include "panorama/native_render_visualization.hpp"
#include "panorama/resampling.hpp"
#include "panorama/series_composition_visualization.hpp"
#include "panorama/series_photometry_visualization.hpp"
#include "panorama/series_visualization.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {
using namespace panorama;
namespace fs = std::filesystem;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
void finish(std::ofstream &out) {
    out.flush();
    require(bool(out), "Cannot save native experiment evidence");
}
std::string quote(const std::string &s) {
    std::string out = "\"";
    for (char c : s) {
        out += c;
        if (c == '"')
            out += '"';
    }
    return out + '"';
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc >= 7, "Usage: panorama_probe_native_series NEW_OUTPUT [--repair | "
                           "--blend] ORIGINAL1 ... ORIGINAL5 [up to 15]");
        const bool review = std::string_view(argv[2]) == "--review-with-risk";
        const bool blend = std::string_view(argv[2]) == "--blend";
        const bool repair = review || blend || std::string_view(argv[2]) == "--repair";
        const int first = repair ? 3 : 2;
        require(argc - first >= 5 && argc - first <= 15, "Native experiment requires 5..15 originals");
        const auto root = fs::weakly_canonical(fs::path(argv[1]));
        require(!fs::exists(root), "Native experiment output already exists");
        verification::require_evidence_space(root, 2ULL * 1024 * 1024 * 1024);
        std::vector<fs::path> paths;
        std::vector<std::string> hashes, labels;
        std::vector<RgbImage> originals, working;
        NativeRenderConfig native_config;
        native_config.repair.enabled = repair;
        if (review)
            native_config.colour_policy = SeriesColourPolicy::original_colours_for_review;
        std::size_t original_pixels = 0;
        for (int i = first; i < argc; ++i) {
            const auto path = fs::canonical(fs::path(argv[i]));
            require(std::find(paths.begin(), paths.end(), path) == paths.end(),
                    "Duplicate native input file");
            const auto remaining = native_config.maximum_original_pixels - original_pixels;
            const auto image = path.extension() == ".ppm"
                                   ? verification::read_ppm(path)
                                   : read_rgb8(path, std::min<std::size_t>(32'000'000, remaining));
            require(checked_area(image.width, image.height) <= std::min<std::size_t>(32'000'000, remaining),
                    "Original PPM exceeds native input budget");
            original_pixels += checked_area(image.width, image.height);
            paths.push_back(path);
            hashes.push_back(verification::file_sha256(path));
            labels.push_back(path.string());
            originals.push_back(image);
            working.push_back(
                prepare_working_rgb(originals.back(), native_config.working_pixel_budget).image);
            std::cout << "source " << (i - first) << " original " << image.width << 'x' << image.height
                      << " working " << working.back().width << 'x' << working.back().height << std::endl;
        }
        fs::create_directories(root);
        SeriesPipelineConfig geometry_config;
        const auto geometry = align_series(working, geometry_config, [&](const SeriesPipelineProgress &p) {
            if (p.phase == "pairs" || p.completed == p.total)
                std::cout << p.phase << ' ' << p.completed << '/' << p.total << ' ' << p.status << std::endl;
        });
        SeriesPhotometryConfig colour_config;
        const auto colour = estimate_series_photometry(working, geometry, colour_config);
        SeriesCompositionConfig composition_config;
        composition_config.colour_policy = native_config.colour_policy;
        SeriesComposition composition;
        if (geometry.geometry_supported && (colour.supported || review))
            composition = compose_series(working, geometry, colour, composition_config);
        std::cout << "working geometry " << geometry.geometry_supported << " colour " << colour.supported
                  << " seams " << composition.seam_supported << std::endl;
        std::vector<std::string_view> names;
        for (const auto &s : labels)
            names.push_back(s);
        require(fs::is_empty(root), "Native output changed during working analysis");
        write_series_geometry(root / "working", working, names, geometry, geometry_config);
        write_series_photometry(root / "working/photometry", working, geometry, colour, colour_config);
        if (composition.completed)
            write_series_composition(root / "working/composition", composition, working.size(),
                                     composition_config);
        std::ofstream inputs(root / "inputs.csv");
        inputs << "frame,original_path,sha256\n";
        for (std::size_t i = 0; i < paths.size(); ++i)
            inputs << i << ',' << quote(paths[i].string()) << ',' << hashes[i] << '\n';
        finish(inputs);
        std::ofstream ledger(root / "native-seam-observations.csv.pending");
        ledger << std::setprecision(17)
               << "first,second,first_source,second_source,observed,excess,ap_r,ap_"
                  "g,ap_b,aq_r,aq_g,aq_b,bp_r,bp_g,bp_"
                  "b,bq_r,bq_g,bq_b\n";
        std::size_t records = 0;
        const auto native = render_native_primary(
            originals, working, geometry, colour, composition, native_config,
            [&](auto rows, auto total) {
                if (rows % 512 == 0 || rows == total)
                    std::cout << "native rows " << rows << '/' << total << std::endl;
            },
            [&](const NativeSeamObservation &o) {
                require(records < 1'000'000, "Native seam observation ledger budget "
                                             "exceeded; no final output permitted");
                ledger << o.first << ',' << o.second << ',' << o.first_source << ',' << o.second_source << ','
                       << unsigned(o.observed) << ',' << o.excess;
                for (const auto &rgb : o.colours)
                    for (auto v : rgb)
                        ledger << ',' << v;
                ledger << '\n';
                ++records;
            });
        finish(ledger);
        ledger.close();
        require(bool(ledger), "Native seam ledger close failed");
        for (std::size_t i = 0; i < paths.size(); ++i)
            require(verification::file_sha256(paths[i]) == hashes[i],
                    "Native experiment modified an original source file");
        require(native.emitted_seam_observations == records, "Native seam ledger lost an observation");
        fs::rename(root / "native-seam-observations.csv.pending", root / "native-seam-observations.csv");
        write_native_primary(root / "native", native);
        if (blend) {
            std::cout << "native low-texture weight transfer started" << std::endl;
            const auto mixed = blend_native_originals(originals, native, composition);
            require(mixed.completed && mixed.edges_supported, "Native blend remained unsupported");
            write_native_blend(root / "native-blend", native, composition, mixed);
            std::cout << "native blends " << mixed.blends.size() << " detail refused "
                      << mixed.detail_refusals << " restored " << mixed.restored_pixels << " audited edges "
                      << mixed.audited_edges << " fixed squared excess "
                      << mixed.fixed_primary_squared_excess_before << " -> "
                      << mixed.fixed_primary_squared_excess_after << std::endl;
        }
        std::ofstream state(root / "pipeline.json");
        state << "{\"processing_completed\":true,\"original_rgb_inputs_only\":true,"
                 "\"working_images_prepared_in_cpp\":"
                 "true,"
                 "\"reference_geometry_loaded\":false,\"pretrained_models_used\":"
                 "false,\"training_run\":false,"
                 "\"native_stage_primary_diagnostic_only\":true,\"native_geometry_"
                 "validated\":false,\"native_colour_"
                 "validated\":false,"
                 "\"native_quality_validated\":false,\"working_blends_"
                 "transferred\":false,\"final_panorama_written\":"
                 "false,"
                 "\"source_files_unchanged\":true,\"working_geometry_supported\":"
              << (geometry.geometry_supported ? "true" : "false")
              << ",\"working_photometry_supported\":" << (colour.supported ? "true" : "false")
              << ",\"working_seams_supported\":" << (composition.seam_supported ? "true" : "false")
              << ",\"native_completed\":" << (native.completed ? "true" : "false")
              << ",\"native_seams_supported\":" << (native.seam_supported ? "true" : "false")
              << ",\"native_width\":" << native.canvas.width << ",\"native_height\":" << native.canvas.height
              << ",\"native_seam_observations\":" << records << "}\n";
        finish(state);
        std::cout << "native " << native.canvas.width << 'x' << native.canvas.height << " observed "
                  << native.covered_pixels << " seams " << native.seam_edges << " conflicts "
                  << native.conflicting_seam_edges << " unknown " << native.unknown_seam_edges
                  << " row-cache " << native.row_cache_bytes << " status " << native.status << std::endl;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
