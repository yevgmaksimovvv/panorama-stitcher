#include "native_probe_io.hpp"
#include "panorama/rotation_camera_io.hpp"
#include <iostream>

using namespace panorama;
using namespace verification::native_io;
int main(int argc, char **argv) {
    try {
        require(argc == 3 || (argc == 4 && std::string_view(argv[3]) == "--automatic"),
                "Supply saved ordinary series, new camera output and optional --automatic");
        const bool automatic = argc == 4;
        const auto input = fs::canonical(argv[1]), output = fs::weakly_canonical(argv[2]);
        require(!fs::exists(output), "Division-camera output must be new");
        const auto review = input / "rotation-camera-review", init = review / "initialization";
        const auto context = csv(init / "context.csv", 3), rows = csv(init / "seeds.csv", 11),
                   samples = csv(init / "frozen-sampling-poses.csv", 10),
                   fitting = csv(init / "fitting-matches.csv", 7),
                   sources = csv(review / "native-audit/sources.csv", 4),
                   pairs = csv(review / "native-audit/pairs.csv", 17), edges = csv(input / "edges.csv", 12);
        require(context.size() == 1, "Division-camera context absent");
        const auto reference = index(context[0][0]), frames = index(context[0][1]),
                   count = index(context[0][2]);
        require(frames >= 5 && frames <= 15 && reference < frames && count && count <= 32 &&
                    rows.size() == count * frames && sources.size() == frames && samples.size() == frames,
                "Division-camera source/seed dimensions differ");
        std::vector<RgbImage> images;
        std::vector<std::vector<Homography>> seeds(count, std::vector<Homography>(frames));
        std::vector<Homography> sampling;
        for (std::size_t f = 0; f < frames; ++f) {
            images.push_back(read_rgb8(input / ("F" + std::to_string(f) + ".png")));
            require(index(sources[f][0]) == f && index(sources[f][1]) == images[f].width &&
                        index(sources[f][2]) == images[f].height &&
                        std::stoull(sources[f][3]) == rgb8_fingerprint(images[f]),
                    "Division-camera original pixel binding changed");
            require(index(samples[f][0]) == f, "Frozen sampling source changed");
            Homography h{};
            for (unsigned k = 0; k < 9; ++k)
                h[k] = number(samples[f][k + 1]);
            sampling.push_back(h);
        }
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto &r = rows[i];
            require(index(r[0]) == i / frames && index(r[1]) == i % frames, "Division seed order changed");
            for (unsigned k = 0; k < 9; ++k)
                seeds[i / frames][i % frames][k] = number(r[k + 2]);
        }
        std::vector<SeriesFitMatch> matches;
        for (const auto &r : fitting)
            matches.push_back({index(r[0]),
                               index(r[1]),
                               {{number(r[2]), number(r[3])}, {number(r[4]), number(r[5])}},
                               number(r[6])});
        std::vector<NativeGeometryPair> obligations;
        require(edges.size() == pairs.size(), "Division-camera pair context changed");
        for (std::size_t i = 0; i < pairs.size(); ++i) {
            const auto &r = pairs[i];
            require(index(r[1]) == index(edges[i][1]) && index(r[2]) == index(edges[i][2]) &&
                        index(r[3]) == index(edges[i][3]),
                    "Division-camera direct obligations changed");
            obligations.push_back({index(r[1]), index(r[2]), bool(index(r[3]))});
        }
        RotationCameraBundleConfig config;
        config.refine_division_lenses = !automatic;
        std::cout << (automatic ? "Automatic" : "Division") << " camera: same " << matches.size()
                  << " training observations, " << count << " starts, " << frames << " original images"
                  << std::endl;
        std::size_t pair_callbacks = 0;
        const auto result = review_rotation_camera_hypotheses(
            images, seeds, sampling, obligations, matches, reference,
            [&](auto done, auto total) {
                ++pair_callbacks;
                std::cout << "Division native audit " << done << '/' << total << std::endl;
            },
            config, automatic);
        require(pair_callbacks == 0 || pair_callbacks == obligations.size(),
                "More than one camera family reached native RGB");
        write_rotation_camera_review(output / "review", images, result);
        fs::copy_file(input / "edges.csv", output / "edges.csv");
        for (std::size_t f = 0; f < frames; ++f)
            fs::create_symlink(fs::canonical(input / ("F" + std::to_string(f) + ".png")),
                               output / ("F" + std::to_string(f) + ".png"));
        std::ofstream provenance(output / "provenance.csv");
        provenance << "training_observations,starts,frames,reference,training_changed,originals_changed,"
                      "frozen_sampling_changed,obligations_changed,acceptance_limits_changed,panorama_"
                      "adopted,automatic_model_selection,native_pair_callbacks\n"
                   << matches.size() << ',' << count << ',' << frames << ',' << reference << ",0,0,0,0,0,0,"
                   << automatic << ',' << pair_callbacks << '\n';
        finish(provenance);
        std::cout << "Division camera completed: " << result.status << " / supported "
                  << result.image_supported << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
