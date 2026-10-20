#include "evidence.hpp"
#include "json_root_flag.hpp"
#include "panorama/codecs.hpp"
#include "panorama/composition.hpp"
#include "panorama/radiometry_evidence.hpp"
#include "reference_geometry.hpp"
#include "sha256.hpp"
#include "stitch_cli.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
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
std::string read_text(const fs::path &path) {
    std::ifstream in(path);
    require(bool(in), "Missing photometry evidence");
    return {std::istreambuf_iterator<char>(in), {}};
}
std::vector<double> record(const fs::path &path, std::size_t fields) {
    std::ifstream in(path);
    std::string line;
    require(bool(std::getline(in, line)) && bool(std::getline(in, line)), "Missing numeric CSV record");
    std::istringstream row(line);
    std::vector<double> result;
    for (std::string value; std::getline(row, value, ',');) {
        std::size_t used = 0;
        const auto number = std::stod(value, &used);
        require(used == value.size() && std::isfinite(number), "Invalid photometry CSV value");
        result.push_back(number);
    }
    require(result.size() == fields, "Photometry CSV schema differs");
    return result;
}
RgbImage crop(const RgbImage &a, std::size_t offset, double contrast) {
    RgbImage b{480, a.height, std::vector<std::uint8_t>(480 * a.height * 3)};
    for (std::size_t y = 0; y < a.height; ++y)
        for (std::size_t x = 0; x < 480; ++x)
            for (std::size_t c = 0; c < 3; ++c) {
                const auto value = srgb_to_linear(a.pixels[3 * (y * a.width + x + offset) + c] / 255.);
                b.pixels[3 * (y * 480 + x) + c] =
                    static_cast<std::uint8_t>(std::lround(255 * linear_to_srgb(.24 + contrast * (value - .24))));
            }
    return b;
}
double mse(const RgbImage &a, const RgbImage &b, std::size_t begin, std::size_t end) {
    require(a.width == b.width && a.height == b.height, "Known-geometry MSE has inconsistent canvas");
    long double squared = 0;
    for (std::size_t y = 0; y < a.height; ++y)
        for (std::size_t x = begin; x < end; ++x)
            for (std::size_t c = 0; c < 3; ++c) {
                const auto i = 3 * (y * a.width + x) + c;
                const long double delta = (int(a.pixels[i]) - int(b.pixels[i])) / 255.L;
                squared += delta * delta;
            }
    return double(squared / (3 * (end - begin) * a.height));
}
void verify_cli_pixels(const fs::path &root, const RgbImage &a, const RgbImage &b) {
    const auto raw_h = record(root / "alignment/model.csv", 9), maps = record(root / "radiometry/maps.csv", 12),
               source_photo = record(root / "photometric.csv", 12);
    reference::Matrix3 h;
    std::copy(raw_h.begin(), raw_h.end(), h.begin());
    std::array<double, 3> ag, ab, bg, bb, highlights;
    std::array<std::size_t, 3> highlight_samples;
    for (std::size_t c = 0; c < 3; ++c) {
        ag[c] = maps[c];
        ab[c] = maps[c + 3];
        bg[c] = maps[c + 6];
        bb[c] = maps[c + 9];
        highlights[c] = source_photo[c + 6];
        highlight_samples[c] = static_cast<std::size_t>(source_photo[c + 9]);
        require(source_photo[c] == ag[c] && source_photo[c + 3] == ab[c], "Source-only CSV silently changed meaning");
    }
    const auto alpha = reference::read_pfm(root / "source-weight.pfm");
    const auto oracle = reference::composite_oracle(a.pixels, a.width, a.height, b.pixels, b.width, b.height, h, ag, ab,
                                                    alpha, highlights, highlight_samples, bg, bb);
    const auto result = read_rgb8(root / "panorama.png"), coverage = read_rgb8(root / "coverage.png"),
               conflicts = read_rgb8(root / "conflicts.png");
    require(result.width == oracle.width && result.height == oracle.height,
            "CLI cropped the independent footprint union");
    int maximum = 0;
    for (std::size_t i = 0; i < oracle.valid.size(); ++i) {
        for (std::size_t c = 0; c < 3; ++c) {
            maximum = std::max(maximum, std::abs(int(result.pixels[3 * i + c]) - int(oracle.rgb[3 * i + c])));
            require(coverage.pixels[3 * i + c] == (oracle.valid[i] ? 255 : 0),
                    "CLI fabricated or lost observed coverage");
        }
        if (conflicts.pixels[3 * i])
            require(alpha.pixels[i] == 0 || alpha.pixels[i] == 1, "CLI feathered a conflicting observation");
    }
    require(maximum <= 1, "CLI RGB does not reconstruct from both original views and their actual maps");
}
fs::path cli(const fs::path &run, std::string_view name, const RgbImage &a, const RgbImage &b, bool expected,
             bool old_photometry = false) {
    const auto dir = run / name;
    fs::create_directories(dir);
    write_rgb_png(dir / "left.png", a);
    write_rgb_png(dir / "right.png", b);
    const auto root = dir / (old_photometry ? "legacy" : "normal");
    std::vector<std::string> owned{"stitch", (dir / "left.png").string(), (dir / "right.png").string(), root.string(),
                                   "--no-regional"};
    if (old_photometry)
        owned.push_back("--no-adaptive-photometry");
    std::vector<std::string_view> args;
    for (const auto &s : owned)
        args.push_back(s);
    std::ostringstream out, err;
    require(run_stitch_pair(args, out, err) == 0 && err.str().empty(), "Normal photometry CLI execution failed");
    require(verification::json_root_flag(read_text(root / "metrics.json"), "accepted") == expected,
            "Normal photometry CLI acceptance differs from the chosen control");
    if (expected)
        verify_cli_pixels(root, a, b);
    else {
        require(verification::json_root_flag(read_text(root / "metrics.json"), "geometry_accepted"),
                "Photometric refusal was actually a geometric refusal");
        require(!fs::exists(root / "panorama.png") && !fs::exists(root / "panorama-transparent.png") &&
                    fs::exists(root / "diagnostic-composition.png"),
                "Photometric refusal retained a success-looking panorama");
    }
    return root;
}
// Luminance-preserving, deliberately nonphysical colour relation. The red
// channel is anticorrelated while geometric texture remains on the same scene.
std::pair<RgbImage, RgbImage> inconsistent_colour(const RgbImage &photo) {
    auto a = photo, b = photo;
    for (std::size_t i = 0; i < photo.width * photo.height; ++i) {
        const double r = srgb_to_linear(photo.pixels[3 * i] / 255.), g = srgb_to_linear(photo.pixels[3 * i + 1] / 255.),
                     blue = srgb_to_linear(photo.pixels[3 * i + 2] / 255.),
                     y = .32 + .35 * (.2126 * r + .7152 * g + .0722 * blue), ar = .38 + .15 * r, br = 1 - ar,
                     common_b = .36 + .08 * blue;
        for (const auto [image, red] : {std::pair{&a, ar}, std::pair{&b, br}}) {
            const std::array values{red, (y - .2126 * red - .0722 * common_b) / .7152, common_b};
            for (std::size_t c = 0; c < 3; ++c) {
                require(values[c] > 0 && values[c] < 1, "Negative colour control clipped away its geometric texture");
                image->pixels[3 * i + c] = static_cast<std::uint8_t>(std::lround(255 * linear_to_srgb(values[c])));
            }
        }
    }
    return {a, b};
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 3, "Usage: panorama_verify_photometry COFFEE.png OUTPUT");
        require(verification::file_sha256(argv[1]) == PANORAMA_COFFEE_SHA, "Photometry fixture hash differs");
        const auto photo = read_rgb8(argv[1]);
        require(photo.width == 600 && photo.height == 400, "Photometry fixture dimensions differ");
        const auto output = fs::path(argv[2]);
        const auto run =
            output / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(run);
        const auto good = crop(photo, 0, 1), weak = crop(photo, 120, .03);
        std::ostringstream report;
        report << std::setprecision(17)
               << "{\"status\":\"passed\",\"training_run\":false,\"controlled_crops_not_independent_views\":true,"
                  "\"component_geometry_supplied_for_photometry_isolation\":true,"
                  "\"automatic_cases_reference_geometry_used\":false,\"component_cases\":[";
        for (bool reversed : {false, true}) {
            const std::string name = reversed ? "reversed" : "direct";
            const auto folder = run / name;
            fs::create_directories(folder);
            const auto &a = reversed ? weak : good, &b = reversed ? good : weak;
            const Homography h{1, 0, reversed ? 120. : -120., 0, 1, 0, 0, 0, 1};
            CompositionConfig old;
            old.adaptive_photometry = false;
            const auto before = compose_pair(a, b, h, old), after = compose_pair(a, b, h);
            const double eb = mse(before.panorama, photo, 120, 480), ea = mse(after.panorama, photo, 120, 480);
            require(after.radiometry.allow_render && after.covered_pixels == 240000 && ea < .005 && ea < .1 * eb &&
                        mse(after.panorama, photo, 0, 120) == 0 && after.amplified_quantization_pixels >= 48000,
                    "Controlled photometric image does not demonstrate the required repair and retained uncertainty");
            write_rgb_png(folder / "before.png", before.panorama);
            write_rgb_png(folder / "after.png", after.panorama);
            write_radiometry(folder / "radiometry", after, {});
            verification::render_composition_comparison(output / (name + ".png"), folder / "before.png",
                                                        folder / "after.png", "PHOTOMETRY / " + name,
                                                        "KNOWN TRANSLATION / OWN C++ / NO TRAINING / FULL COVERAGE",
                                                        "BEFORE / LEGACY PHOTOMETRY", "AFTER / ADAPTIVE RGB REFERENCE");
            const std::vector<verification::MatchEvidencePanel> panels{
                {"ACTUAL PANORAMA / WEAK UNIQUE STRIP IS RETAINED", folder / "after.png"},
                {"NOMINAL QUANTIZATION PROXY / BLUE LOW - ORANGE HIGH - GREY UNOBSERVED",
                 folder / "radiometry/quantization-floor.png"}};
            verification::render_region_sheet(output / (name + "-uncertainty.png"), panels,
                                              "PHOTOMETRY / OBSERVED COVERAGE AND QUANTIZATION",
                                              "GEOMETRY AND PHOTOMETRY ARE SEPARATE / NO MISSING DETAILS GENERATED",
                                              "PROXY SCALE 0..0.05 LINEAR LUMINANCE / NOT A CONFIDENCE INTERVAL.");
            report << (reversed ? "," : "") << "{\"id\":\"" << name << "\",\"mse_overlap_before\":" << eb
                   << ",\"mse_overlap_after\":" << ea << ",\"good_unique_mse\":0,\"coverage\":" << after.covered_pixels
                   << ",\"amplified_quantization_pixels\":" << after.amplified_quantization_pixels << '}';
        }
        const auto direct = cli(run, "automatic-direct", good, weak, true),
                   legacy = cli(run, "automatic-direct", good, weak, true, true);
        require(verification::file_sha256(direct / "alignment/model.csv") ==
                    verification::file_sha256(legacy / "alignment/model.csv"),
                "Photometry changed estimated geometry instead of repairing colour");
        const auto reversed = cli(run, "automatic-reversed", weak, good, true);
        verification::render_composition_comparison(output / "automatic-direct.png", legacy / "panorama.png",
                                                    direct / "panorama.png", "NORMAL CLI / PHOTOMETRIC REPAIR",
                                                    "GEOMETRY ESTIMATED FROM IMAGES / IDENTICAL H BEFORE AND AFTER",
                                                    "BEFORE / LEGACY PHOTOMETRY", "AFTER / ADAPTIVE RGB REFERENCE");
        const std::vector<verification::MatchEvidencePanel> automatic_panels{
            {"AUTOMATIC REVERSED ORDER / ACTUAL PANORAMA", reversed / "panorama.png"},
            {"PROPAGATED QUANTIZATION / RETAINED OBSERVATIONS, NOT GENERATED DETAIL",
             reversed / "radiometry/quantization-floor.png"}};
        verification::render_region_sheet(
            output / "automatic-reversed.png", automatic_panels, "NORMAL CLI / REVERSED INPUT ORDER",
            "NO REFERENCE GEOMETRY IN PROCESSING",
            "SOME COVERAGE HAS ONLY THE WEAK OBSERVATION / IT IS NOT HIDDEN OR INVENTED.");
        const auto [colour_a, colour_b] = inconsistent_colour(photo);
        const auto refused = cli(run, "inconsistent-colour", crop(colour_a, 0, 1), crop(colour_b, 120, 1), false);
        const std::vector<verification::MatchEvidencePanel> negative_panels{
            {"GEOMETRY SUPPORTED / DIAGNOSTIC VIEW ONLY / FINAL PANORAMA REFUSED",
             refused / "diagnostic-composition.png"}};
        verification::render_region_sheet(
            output / "inconsistent-colour.png", negative_panels, "HARD PHOTOMETRIC REFUSAL / NOT A SUCCESSFUL PANORAMA",
            "GEOMETRIC TEXTURE RETAINED / RED CHANNEL ANTICORRELATED",
            "A GOOD GEOMETRIC SCORE CANNOT COMPENSATE FOR AN UNSUPPORTED COLOUR RELATION.");
        report << "],\"automatic_cases\":4,\"automatic_positive_runs\":3,\"automatic_photometric_refusal\":true,"
                  "\"both_view_rgb_provenance_checked\":true,\"source_only_csv_meaning_retained\":true,"
                  "\"automatic_forward_geometry_identical_between_modes\":true,\"run_directory\":\""
               << run.filename().string() << "\"}\n";
        std::ofstream saved(run / "verification.json");
        saved << report.str();
        saved.flush();
        require(bool(saved), "Cannot save photometry integration report");
        fs::copy_file(run / "verification.json", output / "verification.json", fs::copy_options::overwrite_existing);
        std::cout << "Photometry integration passed: exact-pose controls, both automatic input orders, both-view RGB "
                     "provenance and photometric-only refusal. "
                  << run << '\n';
    } catch (const std::exception &error) {
        std::cerr << "Photometry verification: " << error.what() << '\n';
        return 1;
    }
}
