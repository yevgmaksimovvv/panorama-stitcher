#include "json_root_flag.hpp"
#include "panorama/codecs.hpp"
#include "panorama/regional_alignment.hpp"
#include "panorama/regional_composition.hpp"
#include "stitch_cli.hpp"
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
std::string read(const fs::path &path) {
    std::ifstream in(path);
    require(bool(in), "Missing regional stitch output");
    return {std::istreambuf_iterator<char>(in), {}};
}
int run(const std::vector<std::string> &arguments, const panorama::RegionalStitchObserver &observer = {}) {
    std::vector<std::string_view> args;
    for (const auto &value : arguments)
        args.push_back(value);
    std::ostringstream out, err;
    const auto code = panorama::run_stitch_pair(args, out, err, observer);
    if (code)
        std::cout << err.str();
    return code;
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Expected regional stitch contract output root");
        const auto root =
            fs::path(argv[1]) / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(root / "input");
        const auto input = root / "input" / "quoted-\"source.png";
        panorama::write_rgb_png(input, {64, 64, std::vector<std::uint8_t>(64 * 64 * 3, 128)});
        const auto arguments = [&](const fs::path &output) {
            return std::vector<std::string>{"panorama_stitch_pair", input.string(), input.string(), output.string()};
        };
        auto unknown = arguments(root / "unknown");
        unknown.push_back("--reference-H");
        require(run(unknown) == 2 && !fs::exists(root / "unknown"), "Regional stitch accepted reference geometry");
        auto seed = arguments(root / "seed");
        seed.insert(seed.end(), {"--seed", "not-an-integer"});
        require(run(seed) == 2 && !fs::exists(root / "seed"), "Regional stitch accepted an invalid seed");
        require(run(arguments(root / "input")) == 2 && fs::exists(input), "Regional stitch wrote into source folder");
        fs::create_directory(root / "existing");
        {
            std::ofstream sentinel(root / "existing" / "keep.txt");
            sentinel << "preserve";
        }
        require(run(arguments(root / "existing")) == 2 && read(root / "existing" / "keep.txt") == "preserve",
                "Regional stitch overwrote existing data");
        std::size_t observations = 0;
        const auto observer = [&](const panorama::RegionalPairAlignment &alignment,
                                  const panorama::RegionalComposition &composition) {
            ++observations;
            require(!alignment.geometry_supported && !composition.accepted && !composition.composition,
                    "Flat input acquired supported geometry or colour");
        };
        require(run(arguments(root / "flat"), observer) == 0 && observations == 1,
                "Data refusal failed or observer was not called exactly once");
        const auto json = read(root / "flat" / "metrics.json");
        require(json.find("\"model_selection_policy\":\"automatic\"") != std::string::npos,
                "Default pair CLI did not execute automatic guarded model selection");
        for (const auto key : {"accepted", "panorama_written", "geometry_supported", "reference_geometry_used",
                               "training_run", "semantic_object_integrity_certified", "original_rgb_sampled"})
            require(!verification::json_root_flag(json, key), "Refused regional stitch claimed a completed capability");
        require(!fs::exists(root / "flat" / "panorama.png") &&
                    !fs::exists(root / "flat" / "panorama-transparent.png") &&
                    !fs::exists(root / "flat" / "diagnostic-composition.png") &&
                    fs::exists(root / "flat" / "alignment" / "input-observations.csv"),
                "Flat refusal lost evidence or wrote a misleading result");
        require(run(arguments(root / "flat")) == 2, "Regional stitch reused old evidence");
        auto nonadaptive = arguments(root / "flat-nonadaptive");
        nonadaptive.push_back("--no-adaptive");
        require(run(nonadaptive, observer) == 0 && observations == 2, "Nonadaptive regional refusal failed");
        auto explicit_regional = arguments(root / "flat-explicit");
        explicit_regional.push_back("--regional");
        require(
            run(explicit_regional, observer) == 0 && observations == 3 &&
                read(root / "flat-explicit/metrics.json").find("\"model_selection_policy\":\"regional_requested\"") !=
                    std::string::npos,
            "Explicit regional mode changed the guarded refusal contract");
        auto legacy = arguments(root / "flat-legacy");
        legacy.push_back("--no-regional");
        require(run(legacy, observer) == 0 && observations == 3 &&
                    read(root / "flat-legacy/metrics.json")
                            .find("\"model_selection_policy\":\"single_homography_ablation\"") != std::string::npos,
                "Legacy single-H ablation was not explicit or bypassed refusal");
        // A concurrent writer must not be overwritten after computation either.
        require(run(arguments(root / "raced"),
                    [&](const auto &, const auto &) {
                        fs::create_directory(root / "raced");
                        std::ofstream sentinel(root / "raced" / "keep.txt");
                        sentinel << "concurrent";
                    }) == 2 &&
                    read(root / "raced" / "keep.txt") == "concurrent" && !fs::exists(root / "raced" / "alignment"),
                "Late output guard overwrote a concurrent writer");
        std::cout << root << " regional stitch CLI contract passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
