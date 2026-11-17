#include "native_probe_io.hpp"
#include "pair_support.hpp"
#include "reference_image_binding.hpp"
#include "sha256.hpp"
#include "panorama/native_image_geometry_io.hpp"
#include "panorama/rotation_camera_validation.hpp"
#include <iostream>

using namespace panorama;
using namespace verification::native_io;

int main(int argc, char **argv) {
    try {
        require(argc == 5, "Supply RGB series, completed native audit, Oxford reference directory and NEW EVALUATION-ONLY output");
        const auto series = fs::canonical(argv[1]);
        const auto before = fs::canonical(argv[2]);
        const auto references = fs::canonical(argv[3]);
        const auto output = fs::weakly_canonical(argv[4]);
        require(!fs::exists(output), "Reference evaluation output must be new");
        const auto sources = csv(before / "sources.csv", 4);
        const auto sampling_rows = csv(before / "sampling-poses.csv", 10);
        const auto pairs_rows = csv(before / "pairs.csv", 17);
        require(sources.size() == 6 && sampling_rows.size() == sources.size(),
                "Reference evaluation requires the full six-image Oxford series");
        std::vector<RgbImage> images, reference_images;
        std::vector<Homography> reference_poses;
        std::vector<std::pair<fs::path, std::string>> hashes;
        for (std::size_t f = 0; f < sources.size(); ++f) {
            images.push_back(read_rgb8(series / ("F" + std::to_string(f) + ".png")));
            require(index(sources[f][0]) == f && images[f].width == index(sources[f][1]) &&
                        images[f].height == index(sources[f][2]) &&
                        rgb8_fingerprint(images[f]) == std::stoull(sources[f][3]),
                    "Evaluation changed original image bytes");
            const auto image_file = references / ("img" + std::to_string(f + 1) + ".ppm");
            hashes.emplace_back(image_file, verification::file_sha256(image_file));
            reference_images.push_back(verification::read_ppm(image_file));
            auto h = identity_homography;
            if (f) {
                const auto file = references / ("H1to" + std::to_string(f + 1) + "p");
                hashes.emplace_back(file, verification::file_sha256(file));
                const auto inverse = invert_homography(verification::read_reference_homography(file));
                require(bool(inverse), "Singular evaluation homography");
                h = *inverse;
            }
            reference_poses.push_back(h);
        }
        const auto binding = verification::bind_reference_images(images, reference_images);
        std::vector<Homography> poses, sampling;
        for (std::size_t f = 0; f < sources.size(); ++f) {
            poses.push_back(reference_poses[binding[f]]);
            Homography s{};
            require(index(sampling_rows[f][0]) == f, "Evaluation sampling sources reordered");
            for (unsigned k = 0; k < 9; ++k)
                s[k] = number(sampling_rows[f][k + 1]);
            sampling.push_back(s);
            std::cout << "EVALUATION image F" << f << " = Oxford img" << binding[f] + 1 << std::endl;
        }
        std::vector<NativeGeometryPair> pairs;
        for (const auto &r : pairs_rows)
            pairs.push_back({index(r[1]), index(r[2]), bool(index(r[3]))});
        const auto config = rotation_camera_native_config();
        const auto audit = audit_native_image_geometry(
            images, poses, pairs, config,
            [&](auto n, auto total) { std::cout << "EVALUATION ONLY native reference " << n << '/' << total << std::endl; },
            {}, {}, sampling);
        write_native_image_geometry(output, images, poses, audit, config, false);
        // Only evaluation geometry changes: all source queries and statistics stay frozen.
        std::ifstream old(before / "observations.csv"), fresh(output / "observations.csv");
        std::string a, b;
        require(bool(std::getline(old, a)) && bool(std::getline(fresh, b)) && a == b,
                "Reference comparison schemas differ");
        std::size_t count = 0;
        while (std::getline(old, a)) {
            require(bool(std::getline(fresh, b)), "Evaluation lost a planned attempt");
            const auto x = row(a), y = row(b);
            require(x.size() == 26 && y.size() == 26, "Reference observation shape changed");
            for (unsigned k : {0u, 1u, 2u, 3u, 4u, 5u, 6u, 13u, 14u})
                require(x[k] == y[k], "Evaluation changed a source query or its source-only statistics");
            ++count;
        }
        require(!std::getline(fresh, b) && !old.bad() && !fresh.bad(), "Reference comparison ledgers differ in length");
        for (const auto &[file, sha] : hashes)
            require(verification::file_sha256(file) == sha, "Evaluation reference changed during measurement");
        std::ofstream identities(output / "reference-binding.csv");
        identities << "frame,reference_image,decoded_rgb_fingerprint\n";
        for (std::size_t f = 0; f < binding.size(); ++f)
            identities << f << ',' << binding[f] + 1 << ',' << rgb8_fingerprint(images[f]) << '\n';
        finish(identities);
        std::ofstream role(output / "EVALUATION-ONLY.json");
        role << "{\"evaluation_reference_geometry_loaded\":true,\"reference_bound_by_decoded_pixels\":true,"
                "\"used_for_training_or_model_selection\":false,\"same_frozen_sampling_reference\":true,"
                "\"all_source_queries_and_statistics_unchanged\":" << count <<
                ",\"same_pair_obligations\":true,\"rgb_thresholds_changed\":false,"
                "\"reference_is_a_planar_approximation_not_pixelwise_scene_truth\":true,\"panorama_adopted\":false}\n";
        finish(role);
        std::cout << "EVALUATION ONLY completed / source records unchanged " << count
                  << " / supported " << audit.image_alignment_supported << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
