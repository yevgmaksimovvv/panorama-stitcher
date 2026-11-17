#include "evidence_space.hpp"
#include "native_probe_io.hpp"
#include "pair_support.hpp"
#include "panorama/native_geometry.hpp"
#include "panorama/native_image_geometry_io.hpp"
#include "panorama/resampling.hpp"
#include "panorama/series_visualization.hpp"
#include "sha256.hpp"
#include <iomanip>
#include "panorama/rotation_camera_validation.hpp"
#include <iostream>

namespace {
using namespace panorama;
using namespace verification::native_io;
RgbImage read_original(const fs::path &path) {
    return path.extension() == ".ppm" ? verification::read_ppm(path) : read_rgb8(path, 32'000'000);
}
std::vector<std::optional<LocalDeformation>> read_fields(const fs::path &root, std::size_t count) {
    const auto frames = csv(root / "deformation-frames.csv", 6),
               controls = csv(root / "deformation-coefficients.csv", 6);
    require(frames.size() == count, "Native deformation source slots differ");
    std::vector<std::optional<LocalDeformation>> fields(count);
    for (const auto &r : controls)
        require(index(r[0]) < count, "Native deformation has an unknown source");
    for (std::size_t i = 0; i < count; ++i) {
        require(index(frames[i][0]) == i, "Native deformation sources were reordered");
        LocalDeformation d;
        d.radius = number(frames[i][2]);
        d.lipschitz_bound = number(frames[i][3]);
        d.displacement_bound = {number(frames[i][4]), number(frames[i][5])};
        for (const auto &r : controls)
            if (index(r[0]) == i) {
                require(index(r[1]) == d.centres.size(), "Native deformation controls were reordered");
                d.centres.push_back({number(r[2]), number(r[3])});
                d.coefficients.push_back({number(r[4]), number(r[5])});
            }
        require(d.centres.size() == index(frames[i][1]), "Native deformation lost a control");
        if (!d.centres.empty()) {
            (void)local_displacement(d, {.5, .5});
            fields[i] = std::move(d);
        }
    }
    return fields;
}
} // namespace
int main(int argc, char **argv) {
    try {
        std::optional<std::size_t> channel;
        const bool common_operator=argc>2&&std::string_view(argv[argc-1])=="--camera-operator";
        if(common_operator)--argc;
        if (argc >= 4 && std::string_view(argv[argc - 2]) == "--channel") {
            channel = index(argv[argc - 1]);
            require(*channel < 3, "Native audit channel must be 0, 1 or 2");
            argc -= 2;
        }
        require(argc >= 4, "Usage: panorama_probe_native_image_geometry --frozen NATIVE_RUN NEW_OUTPUT "
                           "[--bias FRAME DX DY] | --deformed-working FROZEN_RUN FIELD_CONTEXT NEW_OUTPUT "
                           "| --reference-evaluation FROZEN_RUN REFERENCE_MANIFEST NEW_OUTPUT "
                           "| --series NEW_OUTPUT ORIGINAL1 ... ORIGINAL5");
        const bool deformed = std::string_view(argv[1]) == "--deformed-working";
        const bool reference_evaluation = std::string_view(argv[1]) == "--reference-evaluation";
        const bool context = deformed || reference_evaluation;
        const bool frozen = std::string_view(argv[1]) == "--frozen" || context;
        require(frozen || std::string_view(argv[1]) == "--series",
                "Unknown native image geometry input mode");
        require(!context || argc == 5, "Bad contextual native geometry argument count");
        const auto root = fs::weakly_canonical(argv[context ? 4 : frozen ? 3 : 2]);
        require(!fs::exists(root), "Native image geometry output already exists");
        verification::require_evidence_space(root, 1ULL * 1024 * 1024 * 1024);
        std::vector<RgbImage> originals;
        std::vector<Homography> poses;
        std::vector<std::string> paths, hashes;
        std::vector<std::uint8_t> required;
        std::vector<std::optional<LocalDeformation>> fields;
        std::vector<std::string> reference_paths, reference_hashes;
        bool candidate_poses_loaded=false;
        std::optional<SeriesPipelineResult> cold;
        std::vector<RgbImage> working;
        SeriesPipelineConfig pipeline_config;
        if (frozen) {
            require(context || argc == 4 || argc == 8, "Bad frozen native geometry argument count");
            const auto input = fs::canonical(argv[2]);
            const auto inputs = csv(input / "inputs.csv", 3),
                       models =
                           csv(input / (context ? "working/diagnostic-poses.csv" : "native/poses.csv"), 10),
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
                if (context) {
                    const auto work = read_rgb8(input / "working" / ("F" + std::to_string(i) + ".png"));
                    require(work.width == originals.back().width && work.height == originals.back().height &&
                                work.pixels == originals.back().pixels,
                            "Working maps cannot be called native without identical original grids and RGB");
                }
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
            if (deformed) {
                const auto field_context=fs::canonical(argv[3]);
                fields = read_fields(field_context, originals.size());
                if(fs::exists(field_context/"training-inputs.csv"))
                    require(csv(field_context/"training-inputs.csv",3)==inputs,"Candidate native original binding differs");
                if(fs::exists(field_context/"candidate-poses.csv")) {
                    const auto candidate=csv(field_context/"candidate-poses.csv",10);
                    require(candidate.size()==poses.size(),"Candidate native pose slots differ");
                    for(std::size_t f=0;f<candidate.size();++f) {
                        require(index(candidate[f][0])==f,"Candidate native pose order changed");
                        Homography h{};for(unsigned k=0;k<9;++k)h[k]=number(candidate[f][k+1]);
                        require(bool(invert_homography(h)),"Candidate native pose is singular");poses[f]=h;
                    }
                    candidate_poses_loaded=true;
                }
            }
            if (reference_evaluation) {
                const auto manifest = fs::canonical(argv[3]);
                const auto rows = csv(manifest, 2);
                require(rows.size() == originals.size(), "Evaluation reference source slots differ");
                for (std::size_t i = 0; i < rows.size(); ++i) {
                    require(index(rows[i][0]) == i, "Evaluation references were reordered");
                    poses[i] = identity_homography;
                    reference_paths.push_back("identity");
                    reference_hashes.push_back("identity");
                    if (rows[i][1] == "identity")
                        continue;
                    const auto file = fs::canonical(manifest.parent_path() / rows[i][1]);
                    const auto reference_to_original = verification::read_reference_homography(file);
                    const auto pose = invert_homography(reference_to_original);
                    require(bool(pose), "Singular evaluation reference");
                    poses[i] = *pose;
                    reference_paths.back() = file.string();
                    reference_hashes.back() = verification::file_sha256(file);
                }
            }
            if (!context && argc == 8) {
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
        NativeImageGeometryConfig config=common_operator?rotation_camera_native_config():NativeImageGeometryConfig{};
        config.channel = channel;
        const auto audit = audit_native_image_geometry(
            originals, poses, pairs, config,
            [&](auto done, auto total) {
                std::cout << "native geometry pair " << done << '/' << total << std::endl;
            },
            fields);
        write_native_image_geometry(root, originals, poses, audit, config, !reference_evaluation && !channel && !common_operator);
        if (reference_evaluation) {
            std::ofstream manifest(root / "evaluation-reference-sha256.csv");
            manifest << "frame,path,sha256\n";
            for (std::size_t i = 0; i < reference_paths.size(); ++i) {
                require(reference_paths[i] == "identity" ||
                            verification::file_sha256(reference_paths[i]) == reference_hashes[i],
                        "Evaluation reference changed during audit");
                manifest << i << ',' << quote(reference_paths[i]) << ',' << reference_hashes[i] << '\n';
            }
            finish(manifest);
        }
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
        source << "{\"cold_rgb_alignment\":" << (!frozen ? "true" : "false")
               << ",\"working_geometry_supported\":"
               << (cold ? (cold->geometry_supported ? "true" : "false") : "null")
               << ",\"known_pose_bias_control\":" << (frozen && argc == 8 ? "true" : "false")
               << ",\"reference_geometry_loaded\":" << (reference_evaluation ? "true" : "false")
               << ",\"evaluation_only\":" << (reference_evaluation ? "true" : "false")
               << ",\"candidate_poses_loaded\":" << (candidate_poses_loaded?"true":"false")
               << ",\"originals_unchanged\":true,\"training_run\":false,"
                  "\"field_context_measured_without_refitting\":"
               << (deformed ? "true" : "false") << "}\n";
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
