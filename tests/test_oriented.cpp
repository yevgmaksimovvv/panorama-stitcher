#include "oriented_support.hpp"
#include "panorama/oriented_matching.hpp"
#include "reference_oriented.hpp"
#include "step04_oriented_cli.hpp"
#include "step_cli_numbers.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <sstream>
#include <stdexcept>

namespace {
using namespace panorama;
void require(bool v, const char *s) {
    if (!v)
        throw std::runtime_error(s);
}
void near(double a, double b, double tolerance = 1e-6) {
    require(std::isfinite(a) && std::abs(a - b) <= tolerance, "Oriented numeric mismatch");
}
template <class F> void rejects(F f) {
    bool caught = false;
    try {
        f();
    } catch (const std::exception &) {
        caught = true;
    }
    require(caught, "Invalid oriented input accepted");
}
reference::Plane plane(const FloatImage &f) {
    return {f.width(), f.height(), std::vector<float>(f.pixels().begin(), f.pixels().end())};
}
FloatImage texture(std::size_t w = 97, std::size_t h = 97) {
    FloatImage f(w, h);
    for (std::size_t y = 0; y < h; ++y)
        for (std::size_t x = 0; x < w; ++x)
            f.at(x, y) =
                static_cast<float>(0.5 + 0.22 * std::sin(0.13 * x + 0.21 * y) + 0.13 * std::cos(0.31 * x - 0.17 * y));
    return f;
}
void pyramid_test() {
    const auto image = texture(81, 67);
    for (double scale : {1.0, std::sqrt(2.0), 2.0, 4.0}) {
        const auto actual = oriented_pyramid_level(image, scale);
        const auto expected = reference::pyramid_oracle(plane(image), scale);
        near(reference::maximum_error(plane(actual), expected), 0, 3e-7);
        require(actual.width() == static_cast<std::size_t>(image.width() / scale), "Pyramid extent convention wrong");
    }
    FloatImage ramp(81, 67);
    for (std::size_t y = 0; y < 67; ++y)
        for (std::size_t x = 0; x < 81; ++x)
            ramp.at(x, y) = static_cast<float>(0.1 + 0.002 * x + 0.003 * y);
    const auto level = oriented_pyramid_level(ramp, 2);
    near(level.at(12, 13), 0.1 + 0.002 * ((12 + 0.5) * 2 - 0.5) + 0.003 * ((13 + 0.5) * 2 - 0.5), 1e-7);
}
SobelResult constant_gradient(float x, float y) {
    return {FloatImage(65, 65, x), FloatImage(65, 65, y), FloatImage(65, 65), FloatImage(65, 65)};
}
void orientation_test() {
    for (double theta : {0.0, 0.4, std::numbers::pi / 2, std::numbers::pi, 5.8}) {
        const auto g = constant_gradient(static_cast<float>(std::cos(theta)), static_cast<float>(std::sin(theta)));
        const auto actual = dominant_patch_orientations(g, 32, 32),
                   expected = reference::orientation_oracle(g.x.pixels(), g.y.pixels(), 65, 65, 32, 32);
        require(actual.size() == 1 && actual.size() == expected.size(), "Dominant direction not isolated");
        near(std::remainder(actual[0] - expected[0], 2 * std::numbers::pi), 0, 1e-10);
        near(std::remainder(actual[0] - theta, 2 * std::numbers::pi), 0, 0.025);
        const auto rotated = constant_gradient(-g.y.at(0, 0), g.x.at(0, 0));
        const auto angle = dominant_patch_orientations(rotated, 32, 32);
        near(std::remainder(angle[0] - actual[0] - std::numbers::pi / 2, 2 * std::numbers::pi), 0, 1e-10);
    }
    require(dominant_patch_orientations(constant_gradient(0, 0), 32, 32).empty(),
            "Zero gradient acquired a fake orientation");
    auto two = constant_gradient(0, 0);
    for (std::size_t y = 0; y < 65; ++y)
        for (std::size_t x = 0; x < 65; ++x) {
            two.x.at(x, y) = (x + y) % 2 ? 1.0F : 0;
            two.y.at(x, y) = (x + y) % 2 ? 0 : 1.0F;
        }
    require(dominant_patch_orientations(two, 32, 32).size() == 2, "Secondary strong direction lost");
}
void rotation_test() {
    const auto a = texture();
    FloatImage b(a.height(), a.width());
    for (std::size_t y = 0; y < a.height(); ++y)
        for (std::size_t x = 0; x < a.width(); ++x)
            b.at(a.height() - 1 - y, x) = a.at(x, y);
    const auto da = sample_canonical_patch(a, 48, 48, 0.37),
               db = sample_canonical_patch(b, 48, 48, 0.37 + std::numbers::pi / 2);
    require(da.has_value() && db.has_value(), "Rotated canonical patch rejected");
    const auto ref = reference::canonical_oracle(plane(a), 48, 48, 0.37);
    require(ref.has_value(), "Canonical oracle rejected valid patch");
    double sum = 0, norm = 0;
    for (std::size_t i = 0; i < 81; ++i) {
        near(da->values[i], db->values[i], 3e-7);
        near(da->values[i], ref->values[i], 3e-7);
        sum += da->values[i];
        norm += static_cast<double>(da->values[i]) * da->values[i];
    }
    near(sum, 0, 2e-6);
    near(norm, 1, 3e-7);
    require(!sample_canonical_patch(a, 2, 2, 0.37).has_value(), "Rotated border patch must not use reflected pixels");
    require(!sample_canonical_patch(FloatImage(65, 65, 0.5F), 32, 32, 0).has_value(),
            "Flat canonical patch was normalized");
}
OrientedPatch patch(std::size_t group, double angle) {
    OrientedPatch d;
    d.group = group;
    d.patch.values[0] = static_cast<float>(std::cos(angle));
    d.patch.values[1] = static_cast<float>(std::sin(angle));
    return d;
}
OrientedFeatures pair_features(double shift = 0) {
    OrientedFeatures f;
    f.groups.resize(3);
    for (std::size_t g = 0; g < 3; ++g)
        f.descriptors.push_back(patch(g, g * 0.8 + shift));
    return f;
}
void grouping_test() {
    auto a = pair_features(), b = pair_features(0.02);
    const auto first = match_oriented_features(a, b);
    require(first.matches.size() == 3, "Simple grouped correspondence lost");
    for (int copy = 0; copy < 3; ++copy) {
        a.descriptors.push_back(a.descriptors[0]);
        b.descriptors.push_back(b.descriptors[0]);
    }
    const auto duplicate = match_oriented_features(a, b);
    require(duplicate.matches.size() == first.matches.size(),
            "Own orientation/scale copies became the second neighbour");
    for (std::size_t i = 0; i < first.matches.size(); ++i) {
        require(duplicate.matches[i].query_group == first.matches[i].query_group &&
                    duplicate.matches[i].train_group == first.matches[i].train_group,
                "Variant copies altered physical pair IDs");
        near(duplicate.matches[i].ratio, first.matches[i].ratio, 0);
    }
    b.descriptors[1].patch = b.descriptors[0].patch;
    require(match_oriented_features(a, b).proposals[0].decision == MatchDecision::ForwardRatio,
            "Distinct identical features were not marked ambiguous");
    OrientedFeatures singleton;
    singleton.groups.resize(1);
    singleton.descriptors = {patch(0, 0), patch(0, 1)};
    require(match_oriented_features(a, singleton).matches.empty(),
            "Many variants of one physical target faked a second neighbour");
}
void check_matrix(OrientedFeatures a, OrientedFeatures b, MatchConfig config = {}) {
    const auto prepare = [](OrientedFeatures &features, OrientedDescriptor kind) {
        features.descriptor = kind;
        std::vector<reference::GroupVector> result;
        for (auto &d : features.descriptors) {
            result.push_back({d.group, d.patch.values});
            if (kind == OrientedDescriptor::gradient_histogram) {
                // Embed the oracle's 81 coordinates in the last bins of a 128-D descriptor.
                auto &v = result.back().values;
                for (auto &x : v)
                    x = std::abs(x);
                std::copy(v.begin(), v.end(), d.gradient.values.rbegin());
                d.patch = {};
            }
        }
        return result;
    };
    const auto compare = [](const OrientedProposal &p, const reference::GroupProposal &r) {
        require(p.query_group == r.query && p.train_group == r.train && p.left_descriptor == r.left &&
                    p.right_descriptor == r.right && match_decision_name(p.decision) == r.decision,
                "Grouped matcher differs from full-matrix oracle");
        near(p.distance, r.distance, 1e-12);
        near(p.second_distance, r.second, 1e-12);
        near(p.ratio, r.ratio, 1e-12);
    };
    for (auto kind : {OrientedDescriptor::intensity_patch, OrientedDescriptor::gradient_histogram}) {
        const auto av = prepare(a, kind), bv = prepare(b, kind);
        const auto expected = reference::group_matching_oracle(a.groups.size(), av, b.groups.size(), bv,
                                                              config.ratio, config.maximum_distance);
        const auto actual = match_oriented_features(a, b, config);
        require(actual.proposals.size() == expected.size(), "Grouped proposal count mismatch");
        std::size_t accepted = 0;
        for (std::size_t i = 0; i < expected.size(); ++i) {
            compare(actual.proposals[i], expected[i]);
            if (expected[i].decision == "accepted")
                compare(actual.matches.at(accepted++), expected[i]);
        }
        require(actual.matches.size() == accepted, "Grouped match count mismatch");
    }
}
void oracle_test() {
    auto a = pair_features(), b = pair_features(0.03);
    a.descriptors.push_back(patch(0, 0.1));
    b.descriptors.push_back(patch(0, 0.14));
    check_matrix(a, b);

    a = {};
    b = {};
    check_matrix(a, b);
    a.groups.resize(5);
    a.descriptors = {patch(2, 0), patch(1, 0.6), patch(0, 0), patch(3, 1.5), patch(1, 0.8), patch(1, 0.8)};
    check_matrix(a, b);
    b.groups.resize(4);
    b.descriptors = {patch(2, 0.8), patch(2, 0.8)};
    check_matrix(a, b);
    check_matrix(b, a);
    b.descriptors.push_back(patch(0, 0));
    b.descriptors.push_back(patch(1, 0.2));
    check_matrix(a, b);
    check_matrix(a, b, {0.7, 0.1});
    b.descriptors.push_back(patch(3, 0));
    check_matrix(a, b);

    // All four million variant pairs, with the second orientation in a separate pass.
    a.groups.resize(1000);
    a.descriptors.clear();
    for (double offset : {0.0, 0.0002})
        for (std::size_t i = 0; i < a.groups.size(); ++i)
            a.descriptors.push_back(patch(i, 0.001 * i + offset));
    b = a;
    std::reverse(b.descriptors.begin(), b.descriptors.end());
    check_matrix(a, b);
    a.groups.emplace_back();
    rejects([&] { (void)match_oriented_features(a, b); });
    b.descriptors.push_back(patch(0, 0));
    rejects([&] { (void)match_oriented_features(b, b); });
}
void check_separate_passes(const FloatImage &input, const OrientedConfig &config) {
    const auto features = extract_oriented_features(input, config);
    std::size_t accepted = 0, rejected = 0;
    for (std::size_t level = 0; level < config.scales.size(); ++level) {
        const auto image = oriented_pyramid_level(input, config.scales[level]);
        const auto smooth = gaussian_blur(image, 1);
        const auto gradients = sobel(smooth);
        for (std::size_t i = 0; i < features.detections.size(); ++i) {
            const auto &p = features.detections[i];
            if (p.level != level)
                continue;
            const auto x = p.level_x, y = p.level_y, r = config.patch_radius;
            const auto angles = config.normalize_orientation
                                    ? dominant_patch_orientations(gradients, x, y, r, config.maximum_orientations)
                                    : std::vector<double>{0};
            require(!angles.empty(), "Expected an observable orientation on the test texture");
            for (double angle : angles) {
                const auto patch = sample_canonical_patch(smooth, x, y, angle, r, config.minimum_stddev);
                if (!patch) {
                    const auto &v = features.rejected.at(rejected++);
                    require(v.detection == i && v.angle == angle && v.reason == "low_contrast_or_boundary",
                            "Rejected variant differs from separate passes");
                    continue;
                }
                const auto &d = features.descriptors.at(accepted++);
                require(d.detection == i && d.angle == angle && d.patch.values == patch->values &&
                            d.patch.mean == patch->mean && d.patch.stddev == patch->stddev,
                        "Canonical patch differs from separate passes");
                if (config.descriptor == OrientedDescriptor::gradient_histogram) {
                    const auto gradient = sample_gradient_descriptor(gradients, x, y, angle, r);
                    require(gradient && d.gradient.values == gradient->values,
                            "Gradient descriptor differs from separate passes");
                }
            }
        }
    }
    require(accepted == features.descriptors.size() && rejected == features.rejected.size() && accepted + rejected > 0,
            "Variant count differs from separate passes");
}
void extraction_test() {
    const auto image = texture(129, 129);
    OrientedConfig config;
    config.maximum_detections = 90;
    config.patch_radius = 8;
    const auto a = extract_oriented_features(image, config), b = extract_oriented_features(image, config);
    require(a.pyramid.size() == 3 && a.detections.size() <= 90 && !a.descriptors.empty(),
            "Multiscale extraction empty or exceeds quota");
    require(a.descriptors.size() == b.descriptors.size(), "Extraction is not deterministic");
    for (std::size_t i = 0; i < a.descriptors.size(); ++i) {
        const auto &d = a.descriptors[i];
        require(d.group < a.groups.size() && d.detection < a.detections.size(),
                "Descriptor group/detection mapping invalid");
        const auto &p = a.detections[d.detection];
        near(d.x, (p.level_x + 0.5) * p.scale - 0.5, 0);
        near(d.y, (p.level_y + 0.5) * p.scale - 0.5, 0);
        require(d.patch.values == b.descriptors[i].patch.values && d.angle == b.descriptors[i].angle,
                "Extraction changed across repeated runs");
    }
    for (auto kind : {OrientedDescriptor::intensity_patch, OrientedDescriptor::gradient_histogram})
        for (bool normalize : {true, false}) {
            auto variant = config;
            variant.descriptor = kind;
            variant.normalize_orientation = normalize;
            check_separate_passes(image, variant);
            variant.minimum_stddev = 0.5;
            check_separate_passes(image, variant);
        }
    config.scales = {1};
    config.normalize_orientation = false;
    const auto axis = extract_oriented_features(image, config);
    for (const auto &d : axis.descriptors)
        near(d.angle, 0, 0);
    require(extract_oriented_features(FloatImage(1, 1, 0.5F)).descriptors.empty(), "Tiny image acquired descriptors");
}
void invalid_test() {
    auto c = OrientedConfig{};
    c.scales = {1, 1};
    rejects([&] { validate_oriented_config(c); });
    c = {};
    c.maximum_detections = 3;
    rejects([&] { validate_oriented_config(c); });
    c = {};
    c.patch_radius = 33;
    rejects([&] { validate_oriented_config(c); });
    c = {};
    c.minimum_stddev = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { validate_oriented_config(c); });
    rejects([] { (void)oriented_pyramid_level(FloatImage(2, 2, 0.3F), 0.5); });
    rejects([] { (void)extract_oriented_features(FloatImage(65, 65, -1)); });
    rejects([] { (void)sample_canonical_patch(FloatImage(65, 65), 32, 32, std::numeric_limits<double>::infinity()); });
    auto a = pair_features(), b = pair_features();
    a.descriptors[0].group = 9;
    rejects([&] { (void)match_oriented_features(a, b); });
    a = pair_features();
    a.descriptors[0].patch.values.fill(0);
    rejects([&] { (void)match_oriented_features(a, b); });
}
void cli_test() {
    constexpr auto matching_error = "Matching requires ratio in (0,1), maximum L2 distance in (0,2]";
    step_cli_test::check_numbers(panorama::run_step04_oriented,
                                 {"panorama_step04_oriented", "input/left.png", "input/right.png", "input"},
                                 "Invalid numeric option",
                                 "Output must not be either source directory",
                                 {{"--ratio", "1e-8", ".9999999999999999", matching_error},
                                  {"--max-distance", "1e-8", "2", matching_error},
                                  {"--max-detections", "4", "1000"},
                                  {"--radius", "4", "32"}});
    const auto call = [](std::vector<std::string_view> args) {
        std::ostringstream out, err;
        return run_step04_oriented(args, out, err);
    };
    require(call({"oriented", "--help"}) == 0 && call({"oriented"}) == 2, "Oriented CLI usage failed");
    for (const auto [option, value] : {std::pair{"--ratio", "1"},
                                       {"--radius", "0"},
                                       {"--max-detections", "1001"},
                                       {"--max-distance", "nan"},
                                       {"--unknown", "1"}})
        require(call({"oriented", "missing.png", "missing.png", "out", option, value}) == 2,
                "Invalid oriented CLI option accepted");
}
void repeatability_test() {
    const verification::ReferenceHomography h{1, 0, 4, 0, 1, 6, 0, 0, 1};
    const std::array a{PhysicalFeature{25, 25, 1, 1}, PhysicalFeature{40, 25, 1, 1}, PhysicalFeature{35, 40, 1, 1}};
    const std::array b{PhysicalFeature{29, 31, 1, 1}, PhysicalFeature{44, 31, 1, 1}, PhysicalFeature{39, 46, 1, 1}};
    const auto full = verification::centre_repeatability(a, b, h, 96, 96, 96, 96);
    require(full.unique_pairs == 3 && full.fraction == 1, "Repeatability failed known translation");
    const std::array duplicates{b[0], b[0]};
    const auto unique = verification::centre_repeatability(a, duplicates, h, 96, 96, 96, 96);
    require(unique.unique_pairs == 1 && unique.fraction == 0.5, "Repeatability double-counted one physical point");
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    try {
        const std::string_view name = argv[1];
        if (name == "pyramid")
            pyramid_test();
        else if (name == "orientation")
            orientation_test();
        else if (name == "rotation")
            rotation_test();
        else if (name == "grouping")
            grouping_test();
        else if (name == "oracle")
            oracle_test();
        else if (name == "extraction")
            extraction_test();
        else if (name == "invalid")
            invalid_test();
        else if (name == "cli")
            cli_test();
        else if (name == "repeatability")
            repeatability_test();
        else
            throw std::invalid_argument("Unknown oriented test");
        std::cout << "oriented." << name << ": passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "oriented." << argv[1] << ": " << e.what() << '\n';
        return 1;
    }
}
