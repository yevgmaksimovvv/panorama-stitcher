#include "json_root_flag.hpp"
#include "panorama/codecs.hpp"
#include "series_cli.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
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
int run(const std::vector<std::string> &args, std::string &error,
        const std::function<void(std::string_view)> &progress = {}, bool flush_each_write = false) {
    std::vector<std::string_view> views;
    for (const auto &s : args)
        views.push_back(s);
    struct ProgressBuffer : std::stringbuf {
        const std::function<void(std::string_view)> &callback;
        explicit ProgressBuffer(const std::function<void(std::string_view)> &callback) : callback(callback) {}
        int sync() override {
            if (callback)
                callback(view());
            str(std::string{});
            return 0;
        }
    } buffer(progress);
    std::ostream out(&buffer);
    if (flush_each_write)
        out << std::unitbuf;
    std::ostringstream err;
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
        auto camera=args_for(root/"camera-flat");camera.insert(camera.end(),{"--attempts","0","--rotation-camera-review"});
        require(run(camera,error)==0,"Camera CLI refusal became a command error");
        const auto camera_state=read(root/"camera-flat/pipeline-state.json");
        require(verification::json_root_flag(camera_state,"rotation_camera_review_requested")&&
            verification::json_root_flag(camera_state,"rotation_camera_review_completed")&&
            !verification::json_root_flag(camera_state,"rotation_camera_native_image_supported")&&
            !verification::json_root_flag(camera_state,"spherical_direction_review_available")&&
            !verification::json_root_flag(camera_state,"panorama_permitted")&&
            !fs::exists(root/"camera-flat/rotation-camera-review/ray-preview-covered.png")&&
            !verification::json_root_flag(read(root/"camera-flat/rotation-camera-review/metrics.json"),"publication_permitted"),
            "Camera direction review bypassed missing original image geometry");
        auto gradient = args_for(root / "gradient-flat");
        auto scene = args_for(root / "scene-flat");
        scene.insert(scene.end(), {"--attempts", "0", "--scene-geometry-review"});
        require(run(scene,error)==0 &&
                    verification::json_root_flag(read(root/"scene-flat/pipeline-state.json"),"scene_geometry_review_completed") &&
                    !verification::json_root_flag(read(root/"scene-flat/pipeline-state.json"),"scene_geometry_native_image_supported") &&
                    !verification::json_root_flag(read(root/"scene-flat/scene-geometry/metrics.json"),"publication_permitted"),
                "Scene model review fabricated geometry from empty image evidence");
        auto unsupported = args_for(root/"scene-compose");
        unsupported.insert(unsupported.end(), {"--scene-geometry-review","--compose"});
        require(run(unsupported,error)==2 && !fs::exists(root/"scene-compose"),
                "Unimplemented exact parametric composition silently used an H-only fallback");
        auto loop = args_for(root / "loop-flat");
        loop.insert(loop.end(), {"--attempts", "0", "--rotation-loop-review"});
        require(run(loop,error)==0 &&
                    verification::json_root_flag(read(root/"loop-flat/pipeline-state.json"),"rotation_loop_review_requested") &&
                    !verification::json_root_flag(read(root/"loop-flat/pipeline-state.json"),"rotation_loop_supported") &&
                    !verification::json_root_flag(read(root/"loop-flat/rotation-loop/metrics.json"),"camera_native_audit_performed"),
                "Ordered loop mode claimed geometry on a flat series");
        loop[1] = (root / "loop-fixed-flat").string();
        loop.insert(loop.end(), {"--loop-optics", "pinhole", "--loop-spherical-review",
                                 "--loop-refine-anchors", "--loop-weight-working-anchors",
                                 "--loop-local-geometry-review"});
        require(run(loop, error) == 0 &&
                    read(root / "loop-fixed-flat/rotation-loop/metrics.json").find("\"optics_policy\":\"pinhole\"") !=
                        std::string::npos,
                "Explicit loop optics was lost");
        require(!verification::json_root_flag(
                    read(root / "loop-fixed-flat/rotation-loop/spherical-review/metrics.json"), "candidate_rendered") &&
                    !fs::exists(root / "loop-fixed-flat/rotation-loop/spherical-review/candidate-rgba.png"),
                "Flat inputs produced a spherical candidate without cameras");
        const auto sensor = read(root / "loop-fixed-flat/rotation-loop/sensor-refinement/metrics.json");
        require(!verification::json_root_flag(sensor, "native_audit_performed") &&
                    !verification::json_root_flag(sensor, "adopted") &&
                    !fs::exists(root / "loop-fixed-flat/rotation-loop/sensor-refinement/native-audit"),
                "Flat inputs produced a sensor refinement without fitted cameras");
        const auto large_input = root / "input/large-flat.png";
        panorama::write_rgb_png(large_input, {3200, 2600, std::vector<std::uint8_t>(3200 * 2600 * 3, 137)});
        auto large = args_for(root / "large-flat");
        large[2] = large_input.string();
        large.insert(large.end(), {"--attempts", "0"});
        require(run(large, error) == 2 && !fs::exists(root / "large-flat"),
                "Regular CLI silently accepted an input over its matching budget");
        large.push_back("--scene-geometry-review");
        require(run(large, error) == 0, "Scene CLI rejected a large original within its RGB budget");
        const auto large_state = read(root / "large-flat/pipeline-state.json");
        require(verification::json_root_flag(large_state, "reduced_matching_grid") &&
                    verification::json_root_flag(large_state, "scene_geometry_review_completed") &&
                    !verification::json_root_flag(large_state, "geometry_supported") &&
                    !verification::json_root_flag(large_state, "panorama_permitted") &&
                    read(root / "large-flat/source-grids.csv").find("\n0,3200,2600,") != std::string::npos &&
                    fs::exists(root / "large-flat/working-geometry/geometry.json"),
                "CLI lost original dimensions, coarse grid or native refusal");
        large[1] = (root / "changed-original").string();
        bool changed = false;
        const auto replacement = root / "input/replacement.png";
        panorama::write_rgb_png(replacement, {3200, 2600, std::vector<std::uint8_t>(3200 * 2600 * 3, 138)});
        const auto change_during_matching = [&](std::string_view message) {
            if (!changed && message.starts_with("pairs ")) {
                fs::rename(replacement, large_input);
                changed = true;
            }
        };
        require(run(large, error, change_during_matching) == 2 && changed &&
                    error.find("Original RGB changed") != std::string::npos &&
                    !fs::exists(root / "changed-original/pipeline-state.json"),
                "CLI accepted pixels different from those used to prepare the working grid");
        auto division = args_for(root / "division-flat");
        division.insert(division.end(), {"--attempts", "0", "--rotation-camera-division"});
        require(run(division, error) == 0 &&
                    verification::json_root_flag(read(root / "division-flat/pipeline-state.json"),
                                                 "rotation_camera_division_requested") &&
                    !verification::json_root_flag(read(root / "division-flat/pipeline-state.json"),
                                                  "panorama_permitted"),
                "Division-lens request bypassed missing image evidence or was lost");
        gradient.insert(gradient.end(), {"--attempts", "0", "--gradient-features"});
        require(run(gradient, error) == 0 &&
                    read(root / "gradient-flat/geometry.json").find("gradient_histogram_4x4x8_v1") != std::string::npos &&
                    !verification::json_root_flag(read(root / "gradient-flat/pipeline-state.json"), "geometry_supported"),
                "Gradient source features were not recorded or bypassed absent image evidence");
        require(read(root / "gradient-flat/coarse-fitting.csv") == "source,target,sx,sy,tx,ty,weight\n",
                "Unsupported flat images exported invented coarse fitting observations");
        auto review = args_for(root / "review-flat");
        review.insert(review.end(), {"--attempts", "0", "--review-original-colours"});
        require(run(review, error) == 0, "Explicit original-colour review was not parsed");
        const auto review_state = read(root / "review-flat/composition/metrics.json");
        require(verification::json_root_flag(review_state, "original_colours_for_review") &&
                    !verification::json_root_flag(review_state, "planar_candidate_written") &&
                    !fs::exists(root / "review-flat/composition/panorama-review.png"),
                "Original-colour review bypassed the unsupported geometry gate");
        const auto final_review = read(root / "review-flat/pipeline-state.json");
        require(verification::json_root_flag(final_review, "processing_completed") &&
                    verification::json_root_flag(final_review, "original_colour_review_requested") &&
                    !verification::json_root_flag(final_review, "geometry_supported") &&
                    !verification::json_root_flag(final_review, "review_available") &&
                    !verification::json_root_flag(final_review, "panorama_permitted") &&
                    !fs::exists(root / "review-flat/pipeline-state.partial.json"),
                "Final pipeline marker confused requested review with an available/accepted image");
        auto native = args_for(root / "native-flat");
        native.insert(native.end(), {"--attempts", "0", "--native-mesh", "--compose"});
        require(run(native, error) == 0, "Native-mesh flat-image refusal became a CLI failure");
        require(!verification::json_root_flag(read(root / "native-flat/native-mesh.json"), "geometry_supported") &&
                    !verification::json_root_flag(read(root / "native-flat/composition/metrics.json"), "candidate_written") &&
                    !fs::exists(root / "native-flat/composition/panorama.png"),
                "Native mesh refusal fell back to a permitted H-only panorama");
        const auto final_native = read(root / "native-flat/pipeline-state.json");
        require(verification::json_root_flag(final_native, "processing_completed") &&
                    verification::json_root_flag(final_native, "native_geometry_requested") &&
                    !verification::json_root_flag(final_native, "native_geometry_supported") &&
                    !verification::json_root_flag(final_native, "panorama_permitted"),
                "Final pipeline decision lost the native-geometry refusal");
        auto area = args_for(root / "native-area-flat");
        area.insert(area.end(), {"--attempts", "0", "--native-area-borders"});
        require(run(area, error) == 0, "Native area-border CLI option failed to process geometry refusal");
        const auto area_state = read(root / "native-area-flat/area-border-review/metrics.json");
        const auto final_area_state = read(root / "native-area-flat/pipeline-state.json");
        require(!verification::json_root_flag(area_state,"completed") &&
                    !verification::json_root_flag(area_state,"publication_permitted") &&
                    !fs::exists(root / "native-area-flat/area-border-review/review.png") &&
                    verification::json_root_flag(final_area_state,"native_area_borders_requested") &&
                    !verification::json_root_flag(final_area_state,"native_area_review_completed") &&
                    !verification::json_root_flag(final_area_state,"native_area_data_review_available") &&
                    !verification::json_root_flag(final_area_state,"panorama_permitted"),
                "Native area reconstruction bypassed unsupported geometry or wrote a false review");
        auto common = args_for(root / "common-global-flat");
        common.insert(common.end(), {"--attempts", "0", "--native-common-global", "--compose"});
        require(run(common, error) == 0, "Explicit common-footprint/global-only experiment was not parsed");
        const auto common_state = read(root / "common-global-flat/native-mesh.json");
        require(!verification::json_root_flag(common_state, "local_mesh_proposal_enabled") &&
                    !verification::json_root_flag(common_state, "geometry_supported") &&
                    !verification::json_root_flag(read(root / "common-global-flat/pipeline-state.json"), "panorama_permitted"),
                "Experimental feature mode constructed a disabled mesh or bypassed missing geometry");
        native = args_for(root / "native-direct");
        native.insert(native.end(), {"--native-mesh", "--photometry-direct-pairs"});
        require(run(native, error) == 2 && !fs::exists(root / "native-direct"),
                "Mesh rendering accepted independently fitted photometry geometry");
        native = args_for(root / "native-cylinder");
        native.insert(native.end(), {"--native-mesh", "--projection", "cylindrical"});
        require(run(native, error) == 2 && !fs::exists(root / "native-cylinder"),
                "Mesh rendering accepted an unsupported projection after creating output");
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
        // A bad option must win even if the first input cannot be decoded.
        args = args_for(root / "bad-options");
        args[2] = (root / "missing.png").string();
        args.insert(args.end(), {"--loop-optics", "pinhole"});
        require(run(args, error) == 2 &&
                    error == "panorama_align_series: Fixed loop optics requires ordered rotation loop review\n" &&
                    !fs::exists(root / "bad-options"),
                "Option validation happened after image access");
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
        // Inject a late failure without relying on directory permissions or timing.
        const auto retry = root / "retry";
        auto interrupted = args_for(retry);
        interrupted.insert(interrupted.end(), {"--attempts", "0", "--compose"});
        bool blocked = false;
        const auto block_commit = [&](std::string_view message) {
            if (!blocked && message.starts_with("Series photometry:")) {
                std::error_code ec;
                blocked = fs::create_directory(retry / "pipeline-state.partial.json", ec);
            }
        };
        require(run(interrupted, error, block_commit, true) == 2 && blocked &&
                    error == "panorama_align_series: Cannot commit final pipeline decision\n" &&
                    fs::exists(retry / "composition/metrics.json") && !fs::exists(retry / "pipeline-state.json"),
                "Interrupted export committed success or dropped the write error");
        require(run(interrupted, error) == 2 && !fs::exists(retry / "pipeline-state.json"),
                "Retry overwrote incomplete evidence");
        fs::rename(retry, root / "interrupted");
        require(run(interrupted, error) == 0 &&
                    verification::json_root_flag(read(retry / "pipeline-state.json"), "processing_completed") &&
                    !verification::json_root_flag(read(retry / "pipeline-state.json"), "panorama_permitted") &&
                    !fs::exists(retry / "pipeline-state.partial.json") &&
                    read(retry / "composition/metrics.json") == read(root / "interrupted/composition/metrics.json"),
                "Retry in a clean destination lost or changed the refusal");
        std::cout << root << " CLI contract passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
