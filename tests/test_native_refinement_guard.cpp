#include "panorama/native_refinement_guard.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
namespace {
using namespace panorama;
void require(bool v, const char *m) {
    if (!v)
        throw std::runtime_error(m);
}
template <class F> void rejects(F fn) {
    bool bad = false;
    try {
        fn();
    } catch (const std::invalid_argument &) {
        bad = true;
    }
    require(bad, "Native update accepted incompatible audits");
}
struct Fixture {
    std::vector<RgbImage> images;
    std::vector<Homography> poses{identity_homography, identity_homography};
    std::vector<NativeGeometryPair> pairs{{0, 1, true}};
    NativeImageGeometryConfig config;
    Fixture() {
        RgbImage a{192, 160, std::vector<std::uint8_t>(192 * 160 * 3)};
        for (std::size_t y = 0; y < a.height; ++y)
            for (std::size_t x = 0; x < a.width; ++x) {
                const auto v = .45 + .12 * std::sin(.23 * x + .05 * y) + .10 * std::cos(.15 * y - .07 * x) +
                               .08 * std::sin(.11 * x + .31 * y) + .06 * std::cos(.53 * x - .17 * y);
                for (std::size_t c = 0; c < 3; ++c)
                    a.pixels[3 * (y * a.width + x) + c] = std::uint8_t(std::lround(255 * linear_to_srgb(v)));
            }
        images = {a, a};
        config.columns = 8;
        config.rows = 6;
    }
    NativeImageGeometryAudit run(double bias) {
        poses[1][2] = -bias;
        return audit_native_image_geometry(images, poses, pairs, config);
    }
};
void tests() {
    Fixture f;
    const auto bad = f.run(3.25), good = f.run(0);
    const auto fixed = assess_native_refinement(bad, good), broken = assess_native_refinement(good, bad),
               same = assess_native_refinement(good, good);
    require(fixed.nonregressing && fixed.material_gain && fixed.points.size() == bad.pairs[0].matched &&
                fixed.pairs[0].p95_before > 3 && fixed.pairs[0].p95_after < 1e-8,
            "Native update did not recover known original-pixel error on frozen targets");
    require(!broken.nonregressing && broken.regressed_pairs && same.nonregressing && !same.material_gain,
            "Native guard accepted harmful/no-gain geometry");
    auto tampered = good;
    tampered.pairs[0].matched = 0;
    tampered.pairs[0].p95_drift = 1e9;
    tampered.image_alignment_supported = false;
    const auto uncached = assess_native_refinement(bad, tampered);
    require(uncached.nonregressing == fixed.nonregressing && uncached.points.size() == fixed.points.size(),
            "Native incremental guard trusted cached aggregate statistics");
    tampered = good;
    tampered.observations[0].source_point.x += .1;
    rejects([&] { (void)assess_native_refinement(bad, tampered); });
    tampered = good;
    tampered.original_fingerprints[0] ^= 1;
    rejects([&] { (void)assess_native_refinement(bad, tampered); });
    tampered = good;
    tampered.configuration.maximum_p95_drift = 3;
    rejects([&] { (void)assess_native_refinement(bad, tampered); });
    tampered = good;
    tampered.observations.pop_back();
    rejects([&] { (void)assess_native_refinement(bad, tampered); });
    tampered = good;
    tampered.pairs[0].required = false;
    rejects([&] { (void)assess_native_refinement(bad, tampered); });
    tampered = good;
    tampered.observations[0].match_valid = false;
    require(!assess_native_refinement(bad, tampered).nonregressing,
            "Native update lost old measured target and still passed");
    tampered = good;
    tampered.observations[0].eligible = false;
    require(!assess_native_refinement(bad, tampered).nonregressing,
            "Native update escaped frozen overlap and still passed");
    auto shifted = good;
    const Homography gauge{1, 0, 17, 0, 1, -9, 0, 0, 1};
    for (auto &h : shifted.original_poses)
        h = *multiply_homographies(gauge, h);
    const auto rebased = assess_native_refinement(good, shifted);
    require(rebased.nonregressing && !rebased.material_gain,
            "Native frozen guard depends on reference coordinate gauge");
    tampered = good;
    tampered.original_poses[1] = {};
    require(!assess_native_refinement(good, tampered).nonregressing,
            "Native guard treated an undefined frozen projection as zero error");
    for (auto &image : f.images)
        std::fill(image.pixels.begin(), image.pixels.end(), 128);
    const auto unknown = f.run(0);
    const auto no_evidence = assess_native_refinement(unknown, unknown);
    require(!no_evidence.nonregressing && !no_evidence.material_gain && no_evidence.points.empty(),
            "Native guard treated missing image evidence as a safe geometry improvement");
    std::cout << "native refinement frozen-target guard controls passed\n";
}
} // namespace
int main() {
    try {
        tests();
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
