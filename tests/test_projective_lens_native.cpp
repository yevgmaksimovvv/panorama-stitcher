#include "native_probe_io.hpp"
#include "panorama/native_image_geometry_io.hpp"
#include "panorama/native_refinement_guard.hpp"
#include "panorama/rotation_camera_validation.hpp"
#include <chrono>
#include <iostream>
using namespace panorama;
using namespace verification::native_io;
template <class F> void rejects(F f) {
    bool caught = false;
    try {
        f();
    } catch (const std::exception &) {
        caught = true;
    }
    require(caught, "Stale or ambiguous planar geometry was accepted");
}
int main(int argc, char **argv) {
    try {
        require(argc == 3, "Supply real photograph and native planar test mode");
        const auto photo = read_rgb8(argv[1]);
        const std::array<RgbImage, 2> images{photo, photo};
        std::vector<ProjectiveLensSource> maps;
        for (unsigned f = 0; f < 2; ++f)
            maps.emplace_back(SeriesFrame{photo.width, photo.height}, identity_homography,
                              std::string_view(argv[2]) == "zero" ? 0 : .05);
        const std::array<Homography, 2> poses{maps[0].homography(), maps[1].homography()};
        const std::array<NativeGeometryPair, 1> pairs{{{0, 1, true}}};
        const auto config = rotation_camera_native_config();
        const auto audit =
            audit_native_image_geometry(images, poses, pairs, config, {}, {}, {}, poses, {}, maps);
        require(audit.processing_completed && audit.image_alignment_supported &&
                    native_projective_lens_snapshot_matches(audit) && audit.observations.size() == 864,
                "Identical real photographs failed the exact planar native path");
        if (std::string_view(argv[2]) == "zero") {
            const auto plain = audit_native_image_geometry(images, poses, pairs, config, {}, {}, {}, poses);
            require(plain.pairs[0].matched == audit.pairs[0].matched &&
                        plain.pairs[0].eligible == audit.pairs[0].eligible,
                    "Zero lens changed ordinary native evidence counts");
            for (std::size_t i = 0; i < plain.observations.size(); ++i) {
                const auto &a = plain.observations[i], &b = audit.observations[i];
                require(a.source_point.x == b.source_point.x && a.source_point.y == b.source_point.y &&
                            a.source_stddev == b.source_stddev && a.corner_fraction == b.corner_fraction &&
                            a.match_valid == b.match_valid && a.symmetric_drift == b.symmetric_drift,
                        "Zero lens changed a source query or measured geometric result");
            }
        } else {
            const auto root = fs::temp_directory_path() /
                              ("panorama-planar-native-" +
                               std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
            write_native_image_geometry(root, images, poses, audit, config, false);
            require(csv(root / "source-projective-lenses.csv", 19).size() == 2,
                    "Native export lost exact planar/lens models");
            auto stale = audit;
            stale.source_projective_lenses[0] =
                ProjectiveLensSource({photo.width, photo.height}, poses[0], .06);
            rejects(
                [&] { write_native_image_geometry(root / "stale", images, poses, stale, config, false); });
            rejects([&] { assess_native_refinement(audit, stale); });
            require(!fs::exists(root / "stale"), "Stale source model created native output");
            rejects([&] {
                audit_native_image_geometry(
                    images, poses, pairs, config,
                    [&](auto, auto) {
                        maps[1] = ProjectiveLensSource({photo.width, photo.height}, poses[1], .06);
                    },
                    {}, {}, poses, {}, maps);
            });
            fs::remove_all(root);
        }
        std::cout << "Planar native path / real photograph / all864attempts retained\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
