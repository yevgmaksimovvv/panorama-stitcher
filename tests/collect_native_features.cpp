#include "native_probe_io.hpp"
#include "pair_support.hpp"
#include "panorama/codecs.hpp"
#include "panorama/native_features.hpp"
#include "sha256.hpp"
#include <iomanip>
#include <iostream>

int main(int argc, char **argv) {
    using namespace panorama;
    using namespace verification::native_io;
    try {
        require(argc == 3 || (argc == 4 && std::string_view(argv[3]) == "--common-gaussian"),
                "Usage: panorama_collect_native_features INITIAL_IMAGE_RUN NEW_OUTPUT [--common-gaussian]");
        const auto input = fs::canonical(argv[1]), root = fs::weakly_canonical(argv[2]);
        require(!fs::exists(root), "Native feature output must be new");
        const auto inputs = csv(input / "inputs.csv", 3),
                   stored = csv(input / "working/diagnostic-poses.csv", 10);
        require(inputs.size() >= 2 && inputs.size() <= 15 && inputs.size() == stored.size(),
                "Native feature input slots differ");
        std::vector<RgbImage> originals, working;
        std::vector<Homography> poses;
        std::optional<std::size_t> reference;
        for (std::size_t f = 0; f < inputs.size(); ++f) {
            require(index(inputs[f][0]) == f && index(stored[f][0]) == f &&
                        verification::file_sha256(inputs[f][1]) == inputs[f][2],
                    "Native feature original identity changed");
            const fs::path path(inputs[f][1]);
            originals.push_back(path.extension() == ".ppm" ? verification::read_ppm(path) : read_rgb8(path));
            working.push_back(read_rgb8(input / "working" / ("F" + std::to_string(f) + ".png")));
            Homography h{};
            for (unsigned k = 0; k < 9; ++k)
                h[k] = number(stored[f][k + 1]);
            poses.push_back(h);
            bool identity = h[8] != 0;
            for (unsigned k = 0; k < 9 && identity; ++k)
                identity = std::abs(h[k] / h[8] - identity_homography[k]) < 1e-12;
            if (identity && !reference) {
                reference = f;
            }
        }
        if (!reference)
            reference = 0; // A deterministic common-chart gauge; relative maps are invariant.
        NativeFeatureConfig config;
        if (argc == 4) {
            config.matching.sampling = NativePatchSampling::common_footprint;
            config.matching.descriptor = NativePatchDescriptor::gaussian_grid;
            config.matching.search_radius = config.wider_search_radius = 8;
        }
        const auto result = collect_native_features(
            originals, working, poses, *reference, config, [](const NativeFeatureProgress &p) {
                std::cout << "Image-only native features " << p.completed << '/' << p.total << " F"
                          << p.source << "-F" << p.target << " total accepted " << p.accepted << std::endl;
            });
        for (const auto &r : inputs)
            require(verification::file_sha256(r[1]) == r[2],
                    "Native collector modified an original photograph");
        fs::create_directories(root);
        std::ofstream binding(root / "training-inputs.csv"), pose(root / "training-initial-poses.csv"),
            points(root / "native-anchor-training.csv"), attempts(root / "native-feature-attempts.csv");
        binding << "frame,path,sha256\n";
        pose << std::setprecision(17) << "frame,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
        for (std::size_t f = 0; f < inputs.size(); ++f) {
            binding << f << ',' << quote(inputs[f][1]) << ',' << inputs[f][2] << '\n';
            pose << f;
            for (auto h : result.native_poses[f])
                pose << ',' << h;
            pose << '\n';
        }
        points << std::setprecision(17) << "edge,claim,source,target,ax,ay,bx,by\n";
        for (std::size_t i = 0; i < result.observations.size(); ++i) {
            const auto &o = result.observations[i];
            points << o.source * inputs.size() + o.target << ',' << i << ',' << o.source << ',' << o.target
                   << ',' << o.source_point.x << ',' << o.source_point.y << ',' << o.target_point.x << ','
                   << o.target_point.y << '\n';
        }
        attempts << std::setprecision(17)
                 << "source,target,cell,search_radius,sx,sy,mx,my,eligible,match_valid,roundtrip,predicted_"
                    "distance,best_distance,status\n";
        for (const auto &a : result.attempts) {
            const auto &o = a.measurement;
            attempts << a.source << ',' << a.target << ',' << a.cell << ',' << a.search_radius << ','
                     << o.source_point.x << ',' << o.source_point.y << ',' << o.matched.x << ','
                     << o.matched.y << ',' << o.eligible << ',' << o.match_valid << ',' << o.roundtrip << ','
                     << o.predicted_distance << ',' << o.best_distance << ',' << o.status << '\n';
        }
        finish(binding);
        finish(pose);
        finish(points);
        finish(attempts);
        std::ofstream meta(root / "native-features.json");
        meta << "{\"image_only_native_features\":true,\"input_frames\":" << inputs.size()
             << ",\"reference\":" << result.reference << ",\"planned_queries\":" << result.planned_queries
             << ",\"observations\":" << result.observations.size()
             << ",\"attempts\":" << result.attempts.size()
             << ",\"maximum_observations\":" << config.maximum_observations
             << ",\"matching_operator\":\"" << (argc == 4 ? "common_footprint_gaussian_v1" : "point_pixel_values") << '"'
             << ",\"search_radius\":" << config.matching.search_radius
             << ",\"wider_search_radius\":" << config.wider_search_radius
             << ",\"input_pixels_available_for_registration\":true,\"evaluation_correspondences_consumed\":"
                "false,\"reference_geometry_loaded\":false"
                ",\"withheld_pixel_stress_test\":false,\"independent_scene_accuracy_claimed\":false,"
                "\"quality_thresholds_changed\":false,\"adopted\":false}\n";
        finish(meta);
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
