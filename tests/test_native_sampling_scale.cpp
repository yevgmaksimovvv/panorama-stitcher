#include "panorama/codecs.hpp"
#include "panorama/native_image_geometry.hpp"
#include "panorama/resampling.hpp"
#include <iostream>
#include <stdexcept>
using namespace panorama;
void require(bool b, const char *m) {
    if (!b)
        throw std::runtime_error(m);
}
int main(int argc, char **argv) {
    try {
        require(argc == 2 || (argc == 3 && (std::string_view(argv[2]) == "--gaussian-grid" || std::string_view(argv[2]) == "--harris-gaussian")),
                "Expected one real input photograph [--gaussian-grid]");
        const auto original = read_rgb8(argv[1]);
        for (double scale : {.5, .25}) {
            const auto small =
                prepare_working_rgb(original, std::size_t(original.width * original.height * scale * scale));
            const auto sx = double(original.width) / small.image.width,
                       sy = double(original.height) / small.image.height;
            const std::array<RgbImage, 2> images{original, small.image};
            const std::array<Homography, 2> poses{
                identity_homography, Homography{sx, 0, (sx - 1) / 2, 0, sy, (sy - 1) / 2, 0, 0, 1}};
            const std::array<NativeGeometryPair, 1> pairs{{{0, 1, true}}};
            NativeImageGeometryConfig config;
            config.sampling = NativePatchSampling::common_footprint;
            if (argc == 3) config.descriptor = NativePatchDescriptor::gaussian_grid;
            if (argc == 3 && std::string_view(argv[2]) == "--harris-gaussian")
                config.query_placement = NativeQueryPlacement::source_harris;
            const auto measured = audit_native_image_geometry(images, poses, pairs, config);
            const auto &r = measured.pairs[0];
            require(measured.processing_completed && measured.observations.size() == 864 &&
                        measured.sampling_reference_poses ==
                            std::vector<Homography>(poses.begin(), poses.end()) &&
                        r.matched >= config.minimum_matches &&
                        r.match_fraction >= config.minimum_match_fraction &&
                        r.median_drift <= config.maximum_median_drift &&
                        r.p95_drift <= config.maximum_p95_drift && !r.unproved_sampling,
                    "Known-scale real-photo correspondence evidence failed unchanged native "
                    "count/fraction/drift gates");
            std::cout << "Known scale " << scale << " matched " << r.matched << '/' << r.eligible << " p95 "
                      << r.p95_drift << " strict pair supported " << r.supported
                      << " (unknown clusters are retained)\n";
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
