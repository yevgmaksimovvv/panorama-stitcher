#include "json_root_flag.hpp"
#include "panorama/codecs.hpp"
#include "panorama/geometry.hpp"
#include "series_cli.hpp"
#include <array>
#include <cmath>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
namespace {
namespace fs = std::filesystem;
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
std::string read(const fs::path &path) {
    std::ifstream in(path);
    require(bool(in), "Missing series colour CLI artifact");
    return {std::istreambuf_iterator<char>(in), {}};
}
int run(const std::vector<std::string> &text) {
    std::vector<std::string_view> args;
    for (const auto &value : text)
        args.push_back(value);
    std::ostringstream out, err;
    const auto code = panorama::run_align_series(args, out, err);
    if (code)
        std::cout << err.str();
    return code;
}

// Five lossless crops of one texture. The shift is never passed to the CLI.
void translated_series(const fs::path &root) {
    constexpr std::size_t width = 128, height = 96, shift = 12;
    const auto target = root / "translated";
    std::vector<std::string> args{"panorama_align_series", target.string()};
    for (std::size_t f = 0; f < 5; ++f) {
        panorama::RgbImage image{width, height, std::vector<std::uint8_t>(3 * width * height)};
        for (std::size_t y = 0; y < height; ++y)
            for (std::size_t x = 0; x < width; ++x) {
                std::uint32_t k = (x + f * shift) / 2 + 4096 * (y / 2);
                k = (k ^ (k >> 16)) * 0x7feb352du;
                k = (k ^ (k >> 15)) * 0x846ca68bu;
                const auto grey = std::uint8_t(32 + (k ^ (k >> 16)) % 191);
                for (std::size_t c = 0; c < 3; ++c)
                    image.pixels[3 * (y * width + x) + c] = grey;
            }
        const auto path = root / "input" / ("crop-" + std::to_string(f) + ".png");
        panorama::write_rgb_png(path, image);
        args.push_back(path.string());
    }
    args.insert(args.end(), {"--attempts", "0", "--compose"});
    require(run(args) == 0, "CLI failed on translated crops");
    const auto state = read(target / "pipeline-state.json");
    for (const auto key : {"processing_completed", "initial_geometry_supported", "geometry_supported",
                           "photometry_requested", "photometry_supported", "composition_requested",
                           "composition_completed", "panorama_permitted"})
        require(verification::json_root_flag(state, key), "CLI lost an accepted stage on translated crops");
    require(verification::json_root_flag(read(target / "photometry/metrics.json"), "photometry_supported") &&
                verification::json_root_flag(read(target / "composition/metrics.json"), "candidate_written") &&
                fs::exists(target / "photometry/maps.csv") && fs::exists(target / "composition/coverage.png") &&
                fs::exists(target / "composition/planar-panorama.png") &&
                fs::exists(target / "composition/panorama-framed.png") &&
                !fs::exists(target / "pipeline-state.partial.json"),
            "Accepted pipeline decision disagrees with exported evidence");

    // Compare the same physical points without assuming which crop is the reference.
    std::istringstream poses(read(target / "diagnostic-poses.csv"));
    std::string header;
    std::getline(poses, header);
    std::array<panorama::Point2d, 3> points{{{60, 20}, {90, 72}, {105, 35}}}, reference{};
    for (std::size_t f = 0; f < 5; ++f) {
        std::size_t frame;
        require((poses >> frame) && frame == f, "Missing frame in CLI diagnostic poses");
        panorama::Homography h;
        for (double &v : h) {
            char comma;
            require((poses >> comma) && comma == ',' && (poses >> v), "Malformed CLI diagnostic pose");
        }
        for (std::size_t i = 0; i < points.size(); ++i) {
            const auto p = panorama::project(h, {points[i].x - f * shift, points[i].y});
            require(p.has_value(), "CLI pose failed on a shared point");
            if (f == 0)
                reference[i] = *p;
            require(std::hypot(p->x - reference[i].x, p->y - reference[i].y) < .25,
                    "CLI exported poses inconsistent with the known crop offsets");
        }
    }
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Expected series colour CLI output");
        const auto root =
            fs::path(argv[1]) / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(root / "input");
        std::vector<std::string> paths;
        for (std::size_t i = 0; i < 5; ++i) {
            const auto path = root / "input" / ("F" + std::to_string(i) + (i == 2 ? "-quoted\".png" : ".png"));
            panorama::write_rgb_png(path, {64, 64, std::vector<std::uint8_t>(3 * 64 * 64, 128)});
            paths.push_back(path.string());
        }
        const auto args = [&](const fs::path &output) {
            std::vector<std::string> text{"panorama_align_series", output.string()};
            text.insert(text.end(), paths.begin(), paths.end());
            text.push_back("--photometry");
            return text;
        };
        auto bad = args(root / "bad");
        bad.push_back("--reference-H");
        require(run(bad) == 2 && !fs::exists(root / "bad"),
                "Colour CLI accepted reference H or mutated output on parse failure");
        require(run(args(root / "input")) == 2, "Colour CLI wrote into its input directory");
        fs::create_directory(root / "existing");
        {
            std::ofstream file(root / "existing" / "keep.txt");
            file << "preserve";
        }
        require(run(args(root / "existing")) == 2 && read(root / "existing" / "keep.txt") == "preserve",
                "Colour CLI overwrote existing data");
        for (const auto mode : {"flat", "direct", "joint", "direct-joint", "compose"}) {
            auto text = args(root / mode);
            if (std::string_view(mode) == "compose")
                text.back() = "--compose";
            const bool direct = std::string_view(mode).starts_with("direct");
            const bool joint = std::string_view(mode).ends_with("joint");
            if (direct)
                text.push_back("--photometry-direct-pairs");
            if (joint)
                text.push_back("--photometry-rgb-joint");
            require(run(text) == 0, "Supported command data-refusal returned a command error");
            const auto folder = root / mode / "photometry";
            const auto json = read(folder / "metrics.json");
            const std::string expected_mode = direct ? "direct_pairs" : "series_poses";
            require(json.find("\"sampling_geometry\":\"" + expected_mode + "\"") != std::string::npos,
                    "CLI silently selected a different photometry sampling geometry mode");
            const std::string expected_clipping = joint ? "rgb_joint" : "per_channel";
            require(json.find("\"clipping_policy\":\"" + expected_clipping + "\"") != std::string::npos,
                    "CLI silently selected a different clipping policy");
            for (const auto flag : {"photometry_supported", "geometry_supported", "original_rgb_warped_once",
                                    "rgb8_intermediate_warped", "corrected_checkerboard_written",
                                    "final_panorama_written", "training_run", "reference_geometry_loaded"})
                require(!verification::json_root_flag(json, flag), "Flat colour refusal claimed completed work");
            require(!fs::exists(folder / "maps.csv") && !fs::exists(folder / "after-colour-checkerboard.png") &&
                        !fs::exists(root / mode / "panorama.png") && fs::exists(folder / "attempts.csv") &&
                        fs::exists(folder / "native-colour-sheet.png"),
                    "Refusal leaked maps/panorama or lost evidence");
            require(run(text) == 2, "Colour CLI reused previous evidence");
            if (std::string_view(mode) == "compose") {
                const auto state = read(root / mode / "composition/metrics.json");
                require(!verification::json_root_flag(state, "planar_candidate_written") &&
                            !verification::json_root_flag(state, "completed") &&
                            !fs::exists(root / mode / "composition/planar-panorama.png"),
                        "Normal --compose published refused geometry or colour");
            }
        }
        translated_series(root);
        std::cout << root << " series colour CLI contract passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
