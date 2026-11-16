#pragma once
#include "json_root_flag.hpp"
#include "native_probe_io.hpp"
#include "pair_support.hpp"
#include "panorama/local_projective_model.hpp"
#include "sha256.hpp"
namespace verification {
struct ImageFeatureFixture {
    std::vector<panorama::RgbImage> images;
    std::vector<panorama::CoupledDeformationFrame> frames;
    std::vector<panorama::CoupledDeformationObservation> observations;
    std::size_t reference = 0;
};
inline ImageFeatureFixture image_feature_fixture(const std::filesystem::path &root) {
    using namespace panorama;
    using namespace native_io;
    std::ifstream meta(root / "native-features.json");
    const std::string text((std::istreambuf_iterator<char>(meta)), {});
    require(json_root_flag(text, "image_only_native_features"), "Expected complete-input image features");
    const auto inputs = csv(root / "training-inputs.csv", 3),
               poses = csv(root / "training-initial-poses.csv", 10),
               points = csv(root / "native-anchor-training.csv", 8);
    require(inputs.size() >= 2 && inputs.size() <= 15 && inputs.size() == poses.size(),
            "Feature frame binding differs");
    ImageFeatureFixture out;
    bool reference_found = false;
    for (std::size_t f = 0; f < inputs.size(); ++f) {
        require(index(inputs[f][0]) == f && index(poses[f][0]) == f &&
                    file_sha256(inputs[f][1]) == inputs[f][2],
                "Feature input source SHA binding differs");
        const fs::path path(inputs[f][1]);
        out.images.push_back(path.extension() == ".ppm" ? read_ppm(path) : read_rgb8(path));
        Homography h{};
        for (unsigned k = 0; k < 9; ++k)
            h[k] = number(poses[f][k + 1]);
        out.frames.push_back({out.images.back().width, out.images.back().height, h, {}});
        bool identity = h[8] != 0;
        for (unsigned k = 0; k < 9 && identity; ++k)
            identity = std::abs(h[k] / h[8] - identity_homography[k]) < 1e-12;
        if (identity && !reference_found) {
            out.reference = f;
            reference_found = true;
        }
    }
    for (const auto &r : points)
        out.observations.push_back(
            {index(r[2]), index(r[3]), {number(r[4]), number(r[5])}, {number(r[6]), number(r[7])}});
    return out;
}
} // namespace verification
