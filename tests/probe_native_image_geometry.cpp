#include "evidence_space.hpp"
#include "native_probe_io.hpp"
#include "pair_support.hpp"
#include "panorama/native_geometry.hpp"
#include "panorama/native_image_geometry_io.hpp"
#include "panorama/resampling.hpp"
#include "panorama/series_visualization.hpp"
#include "sha256.hpp"
#include <iomanip>
#include <iostream>

namespace {
using namespace panorama;
using namespace verification::native_io;
RgbImage read_original(const fs::path &path) {
    return path.extension() == ".ppm" ? verification::read_ppm(path) : read_rgb8(path, 32'000'000);
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc >= 4, "Usage: panorama_probe_native_image_geometry --frozen NATIVE_RUN NEW_OUTPUT "
                           "[--bias FRAME DX DY] | --series NEW_OUTPUT ORIGINAL1 ... ORIGINAL5");
        const bool frozen = std::string_view(argv[1]) == "--frozen";
        require(frozen || std::string_view(argv[1]) == "--series",
                "Unknown native image geometry input mode");
        const auto root = fs::weakly_canonical(argv[frozen ? 3 : 2]);
        require(!fs::exists(root), "Native image geometry output already exists");
        verification::require_evidence_space(root, 1ULL * 1024 * 1024 * 1024);
        std::vector<RgbImage> originals;
        std::vector<Homography> poses;
        std::vector<std::string> paths, hashes;
        std::vector<std::uint8_t> required;
        std::optional<SeriesPipelineResult> cold;
        std::vector<RgbImage> working;
        SeriesPipelineConfig pipeline_config;
        if (frozen) {
            require(argc == 4 || argc == 8, "Bad frozen native geometry argument count");
            const auto input = fs::canonical(argv[2]);
            const auto inputs = csv(input / "inputs.csv", 3), models = csv(input / "native/poses.csv", 10),
                       edges = csv(input / "working/edges.csv", 12);
            require(inputs.size() >= 5 && inputs.size() <= 15 && models.size() == inputs.size(),
                    "Frozen native geometry source arrays differ");
            required.resize(inputs.size() * inputs.size());
            for (std::size_t i = 0; i < inputs.size(); ++i) {
                require(index(inputs[i][0]) == i && index(models[i][0]) == i &&
                            verification::file_sha256(inputs[i][1]) == inputs[i][2],
                        "Frozen native original/pose identity changed");
                paths.push_back(inputs[i][1]);
                hashes.push_back(inputs[i][2]);
                originals.push_back(read_original(paths.back()));
                Homography h;
                for (std::size_t k = 0; k < 9; ++k)
                    h[k] = number(models[i][k + 1]);
                poses.push_back(h);
            }
            for (const auto &e : edges) {
                auto a = index(e[1]), b = index(e[2]);
                require(a < originals.size() && b < originals.size() && a != b,
                        "Invalid frozen protected edge");
                if (a > b)
                    std::swap(a, b);
                required[a * originals.size() + b] = index(e[5]) != 0;
            }
            if (argc == 8) {
                require(std::string_view(argv[4]) == "--bias", "Unknown native geometry perturbation");
                const auto frame = index(argv[5]);
                const auto dx = number(argv[6]), dy = number(argv[7]);
                require(frame < poses.size() && std::abs(dx) <= 16 && std::abs(dy) <= 16,
                        "Native test perturbation outside budget");
                auto t = identity_homography;
                t[2] = dx;
                t[5] = dy;
                const auto h = multiply_homographies(poses[frame], t);
                require(bool(h), "Invalid native geometry perturbation");
                poses[frame] = *h;
            }
        } else {
            require(argc >= 8 && argc <= 18, "Native cold geometry requires 5..15 originals");
            std::size_t pixels = 0;
            for (int i = 3; i < argc; ++i) {
                paths.push_back(fs::canonical(argv[i]).string());
                hashes.push_back(verification::file_sha256(paths.back()));
                originals.push_back(read_original(paths.back()));
                pixels += originals.back().width * originals.back().height;
                require(pixels <= 256'000'000, "Native cold RGB budget exceeded");
                working.push_back(prepare_working_rgb(originals.back(), 1'000'000).image);
            }
            cold = align_series(working, pipeline_config, [&](const SeriesPipelineProgress &p) {
                if (p.phase == "pairs" || p.completed == p.total)
                    std::cout << p.phase << ' ' << p.completed << '/' << p.total << ' ' << p.status
                              << std::endl;
            });
            require(cold->diagnostic_poses.size() == originals.size(),
                    "Cold native geometry did not produce complete diagnostic poses");
            std::vector<NativePixelGrid> grids;
            for (std::size_t i = 0; i < originals.size(); ++i)
                grids.push_back(
                    {{originals[i].width, originals[i].height}, {working[i].width, working[i].height}});
            poses = lift_native_coordinates(grids, cold->diagnostic_poses, {}, cold->initial.graph.reference)
                        .poses;
            required.resize(originals.size() * originals.size());
            for (std::size_t i = 0; i < cold->initial.edges.size(); ++i) {
                const auto &e = cold->initial.edges[i];
                auto a = e.source, b = e.target;
                if (a > b)
                    std::swap(a, b);
                required[a * originals.size() + b] =
                    i < cold->protected_edges.size() && cold->protected_edges[i];
            }
        }
        std::vector<NativeGeometryPair> pairs;
        for (std::size_t i = 0; i < originals.size(); ++i)
            for (std::size_t j = i + 1; j < originals.size(); ++j)
                pairs.push_back({i, j, required[i * originals.size() + j] != 0});
        NativeImageGeometryConfig config;
        const auto audit =
            audit_native_image_geometry(originals, poses, pairs, config, [&](auto done, auto total) {
                std::cout << "native geometry pair " << done << '/' << total << std::endl;
            });
        write_native_image_geometry(root, originals, poses, audit, config);
        std::ofstream inputs(root / "inputs.csv");
        inputs << "frame,original_path,sha256\n";
        for (std::size_t i = 0; i < paths.size(); ++i) {
            require(verification::file_sha256(paths[i]) == hashes[i],
                    "Native geometry changed an original source file");
            inputs << i << ',' << quote(paths[i]) << ',' << hashes[i] << '\n';
        }
        finish(inputs);
        if (cold) {
            std::vector<std::string_view> labels;
            for (const auto &s : paths)
                labels.push_back(s);
            write_series_geometry(root / "working", working, labels, *cold, pipeline_config);
        }
        std::ofstream source(root / "input-mode.json");
        source
            << "{\"cold_rgb_alignment\":" << (!frozen ? "true" : "false")
            << ",\"working_geometry_supported\":"
            << (cold ? (cold->geometry_supported ? "true" : "false") : "null")
            << ",\"known_pose_bias_control\":" << (frozen && argc == 8 ? "true" : "false")
            << ",\"reference_geometry_loaded\":false,\"originals_unchanged\":true,\"training_run\":false}\n";
        finish(source);
        for (const auto &p : audit.pairs)
            if (p.required || p.assessable)
                std::cout << "F" << p.first << "-F" << p.second << " required " << p.required << " support "
                          << p.supported << " matched " << p.matched << '/' << p.eligible << " p95 "
                          << p.p95_drift << " cluster " << p.largest_failure_cluster << std::endl;
        std::cout << "native image geometry supported " << audit.image_alignment_supported
                  << " / all attempts " << audit.observations.size() << std::endl;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
