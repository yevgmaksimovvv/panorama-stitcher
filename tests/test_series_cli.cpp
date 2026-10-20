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
void require(bool v, const char *m) {
    if (!v)
        throw std::runtime_error(m);
}
std::string read(const std::filesystem::path &p) {
    std::ifstream in(p);
    if (!in)
        throw std::runtime_error("Missing CLI evidence");
    return {std::istreambuf_iterator<char>(in), {}};
}
int run(const std::vector<std::string> &args, std::string &error) {
    std::vector<std::string_view> views;
    for (const auto &s : args)
        views.push_back(s);
    std::ostringstream out, err;
    const int code = panorama::run_align_series(views, out, err);
    error = err.str();
    return code;
}
} // namespace
int main(int argc, char **argv) {
    namespace fs = std::filesystem;
    try {
        require(argc == 2, "Expected CLI test output root");
        const auto root =
            fs::path(argv[1]) / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(root / "input");
        std::vector<std::string> sources;
        for (std::size_t i = 0; i < 5; ++i) {
            const auto p = root / "input" / (i == 0 ? "quoted-\"source.png" : "F" + std::to_string(i) + ".png");
            panorama::write_rgb_png(p, {64, 64, std::vector<std::uint8_t>(64 * 64 * 3, 137)});
            sources.push_back(p.string());
        }
        const auto args_for = [&](const fs::path &out) {
            std::vector<std::string> a{"panorama_align_series", out.string()};
            a.insert(a.end(), sources.begin(), sources.end());
            return a;
        };
        std::string error;
        require(run({"panorama_align_series", "--help"}, error) == 0, "Series CLI help failed");
        for (const auto mode : {"invalid", ""}) {
            auto invalid = args_for(root / "invalid-quality");
            invalid.push_back("--source-quality");
            if (*mode)
                invalid.push_back(mode);
            require(run(invalid, error) == 2 && error.find("source-quality") != std::string::npos &&
                        !fs::exists(root / "invalid-quality"),
                    "CLI accepted an unknown/missing source-quality mode or wrote before validation");
        }
        for (const auto mode : {"pairwise", "focus", "off"}) {
            auto quality = args_for(root / (std::string("quality-") + mode));
            quality.insert(quality.end(), {"--attempts", "0", "--source-quality", mode});
            require(run(quality, error) == 0, "CLI rejected an explicit source-quality ablation");
            const auto state = read(root / (std::string("quality-") + mode) / "composition/metrics.json");
            require(!verification::json_root_flag(state, "candidate_written"),
                    "Source-quality option bypassed the refused geometry gate");
        }
        auto args = args_for(root / "invalid-budget");
        args.insert(args.end(), {"--attempts", "4"});
        require(run(args, error) == 2 && error.find("budget") != std::string::npos &&
                    !fs::exists(root / "invalid-budget"),
                "CLI accepted a bad budget or created output before validation");
        args = args_for(root / "duplicate");
        args[3] = args[2];
        require(run(args, error) == 2 && error.find("Duplicate") != std::string::npos,
                "CLI accepted duplicate input paths");
        fs::create_directories(root / "existing");
        {
            std::ofstream sentinel(root / "existing" / "keep.txt");
            sentinel << "preserve";
        }
        require(run(args_for(root / "existing"), error) == 2 && read(root / "existing" / "keep.txt") == "preserve",
                "CLI overwrote a pre-existing output file");
        require(run(args_for(root / "input"), error) == 2 && fs::exists(sources[0]),
                "CLI wrote into a source directory");
        args = args_for(root / "flat");
        args.insert(args.end(), {"--attempts", "0"});
        require(run(args, error) == 0, "Valid flat-data refusal was reported as a CLI failure");
        const auto json = read(root / "flat" / "geometry.json");
        require(!verification::json_root_flag(json, "geometry_supported") &&
                    !verification::json_root_flag(json, "geometry_preview_written") &&
                    !verification::json_root_flag(json, "final_panorama_written") &&
                    !verification::json_root_flag(json, "reference_matrices_loaded"),
                "CLI confused successful processing with supported geometry/final panorama");
        require(json.find("quoted-\\\"source.png") != std::string::npos, "CLI source path was not JSON escaped");
        require(fs::exists(root / "flat" / "overview.png") && !fs::exists(root / "flat" / "panorama.png"),
                "CLI diagnostic image or refusal output contract changed");
        require(!fs::exists(root / "flat" / "diagnostic-canvas.png"),
                "Unsupported geometry produced a misleading canvas");
        std::cout << root << " CLI contract passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
