#include "series_cli.hpp"
#include "panorama/codecs.hpp"
#include "panorama/series_composition_visualization.hpp"
#include "panorama/series_photometry_visualization.hpp"
#include "panorama/series_visualization.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <filesystem>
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
void usage(std::ostream &out) {
    out << "Usage: panorama_align_series OUTPUT_DIR INPUT1.png ... INPUT5.png [up to 15 inputs] [--attempts 0..3] "
           "[--grid-rounds 1..3] [--direct] [--photometry] [--photometry-direct-pairs] [--photometry-rgb-joint] "
           "[--compose] [--source-quality pairwise|focus|off] [--projection auto|planar|cylindrical] "
           "[--projection-focal PIXELS]\n"
        << "Own C++ RGB-only pair matching, graph and guarded geometry updates. No reference files or pretrained "
           "models.\n"
        << "OUTPUT_DIR must be new or empty. PNG/JPEG sRGB8, <=8M pixels each / <=32M total.\n"
        << "Diagnostic geometry only: no final panorama, spherical coverage or calibrated series reliability.\n"
        << "--direct enables an experimental third proposal; every update still requires both guards.\n"
        << "--photometry estimates a common RGB gauge and writes photometry/ evidence; still no final panorama.\n"
        << "--photometry-direct-pairs is an explicit calibration-geometry experiment, not an automatic fallback.\n"
        << "--photometry-rgb-joint replays the legacy joint RGB clipping policy; per-channel validity is the default.\n"
        << "--projection auto uses a cylindrical chart if a finite planar canvas exceeds its budget; no input is "
           "cropped.\n"
        << "--compose also estimates photometry and renders a guarded full-union projected candidate with multi-source "
           "seams.\n"
        << "--source-quality pairwise uses native-guarded coherent quality repair (default); focus replays the "
           "normalized-focus ablation, off disables quality-driven source changes.\n"
        << "Refused geometry, colour or seam gates never write a permitted panorama candidate. No 360 coverage is "
           "implied.\n"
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
        SeriesCompositionConfig composition_config;
        SeriesPhotometryConfig colour_config;
        std::vector<std::string_view> names;
        const fs::path output(args[1]);
        for (std::size_t i = 2; i < args.size(); ++i) {
            const auto option = args[i];
            if (option == "--source-quality") {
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
            } else if (option == "--compose") {
                composition_enabled = true;
                photometry_enabled = true;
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
        validate_series_composition_config(composition_config);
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
        std::size_t total = 0;
        for (const auto &path : paths) {
            images.push_back(read_rgb8(path, 8000000));
            total += checked_area(images.back().width, images.back().height);
            if (total > 32000000)
                throw std::invalid_argument("Series total image budget exceeded");
        }
        fs::create_directories(target);
        const auto result = align_series(images, config, [&](const SeriesPipelineProgress &p) {
            out << p.phase << ' ' << p.completed << '/' << p.total << ' ' << p.strategy << ' ' << p.status;
            if (p.phase == "pairs")
                out << " F" << p.source << " -> F" << p.target;
            out << '\n';
            out.flush();
        });
        std::optional<SeriesPhotometry> colour;
        if (photometry_enabled) {
            out << "photometry started "
                << (colour_config.sampling_geometry == SeriesPhotometryGeometry::series_poses ? "series_poses"
                                                                                              : "direct_pairs")
                << '\n';
            out.flush();
            colour = estimate_series_photometry(images, result, colour_config);
        }
        if (!fs::is_empty(target))
            throw std::runtime_error("Series output changed during processing; no files overwritten");
        write_series_geometry(target, images, names, result, config);
        if (colour) {
            write_series_photometry(target / "photometry", images, result, *colour, colour_config);
            out << "Series photometry: " << colour->status << "; final panorama not permitted by this stage.\n";
        }
        if (composition_enabled) {
            const auto composed = compose_series(images, result, *colour, composition_config);
            write_series_composition(target / "composition", composed, images.size(), composition_config);
            out << "Series composition: " << composed.status << "; guarded projected candidate "
                << (composed.seam_supported ? "written" : "refused") << ".\n";
            if (composed.seam_supported)
                out << "Rectangular view: " << (target / "composition/panorama-framed.png").string()
                    << "; full observed union preserved separately.\n";
        }
        out << "Series geometry: " << result.status << "; diagnostics in " << target.string()
            << "; final panorama not written.\n";
        return 0;
    } catch (const std::exception &e) {
        err << "panorama_align_series: " << e.what() << '\n';
        return 2;
    }
}
