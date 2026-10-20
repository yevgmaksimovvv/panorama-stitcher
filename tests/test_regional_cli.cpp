#include "alignment_cli.hpp"
#include "json_root_flag.hpp"
#include "panorama/codecs.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
namespace {
namespace fs = std::filesystem;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
std::string read(const fs::path &p) {
    std::ifstream in(p);
    require(bool(in), "Missing regional CLI output");
    return {std::istreambuf_iterator<char>(in), {}};
}
int run(const std::vector<std::string> &arguments) {
    std::vector<std::string_view> args;
    for (const auto &s : arguments)
        args.push_back(s);
    std::ostringstream out, err;
    const auto code = panorama::run_align_pair(args, out, err);
    if (code)
        std::cout << err.str();
    return code;
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Expected regional CLI test output");
        const auto root =
            fs::path(argv[1]) / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(root / "input");
        const auto input = root / "input" / "quoted-\"source.png";
        panorama::write_rgb_png(input, {64, 64, std::vector<std::uint8_t>(64 * 64 * 3, 128)});
        const auto arguments = [&](const fs::path &output) {
            return std::vector<std::string>{"panorama_align_pair", input.string(), input.string(), output.string(),
                                            "--regional"};
        };
        auto invalid = arguments(root / "unknown");
        invalid.push_back("--reference-H");
        require(run(invalid) == 2 && !fs::exists(root / "unknown"), "Runtime accepted a reference input option");
        require(run(arguments(root / "input")) == 2 && fs::exists(input),
                "Regional mode wrote into a source directory");
        fs::create_directory(root / "existing");
        {
            std::ofstream sentinel(root / "existing" / "keep.txt");
            sentinel << "preserve";
        }
        require(run(arguments(root / "existing")) == 2 && read(root / "existing" / "keep.txt") == "preserve",
                "Regional mode overwrote an existing output");
        require(run(arguments(root / "flat")) == 0, "Valid regional data refusal was reported as command failure");
        const auto json = read(root / "flat" / "geometry.json");
        require(!verification::json_root_flag(json, "geometry_supported") &&
                    !verification::json_root_flag(json, "final_panorama_written") &&
                    !verification::json_root_flag(json, "reference_matrices_loaded"),
                "Flat regional mode claimed supported geometry or a final panorama");
        require(!fs::exists(root / "flat" / "registration-checkerboard.png") &&
                    !fs::exists(root / "flat" / "model.csv") && !fs::exists(root / "flat" / "panorama.png"),
                "Refusal left a misleading selected warp/H/panorama");
        require(fs::exists(root / "flat" / "global-baseline" / "stages.csv") &&
                    fs::exists(root / "flat" / "input-observations.csv"),
                "Regional refusal did not preserve its evidence");
        auto legacy = arguments(root / "flat-legacy");
        legacy.push_back("--no-adaptive");
        require(run(legacy) == 0, "Nonadaptive regional path failed a valid refusal");
        require(run(arguments(root / "flat")) == 2, "A second run reused regional evidence");
        std::cout << root << " regional CLI contract passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
