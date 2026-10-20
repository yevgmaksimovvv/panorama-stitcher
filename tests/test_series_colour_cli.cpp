#include "json_root_flag.hpp"
#include "panorama/codecs.hpp"
#include "series_cli.hpp"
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
        std::cout << root << " series colour CLI contract passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
