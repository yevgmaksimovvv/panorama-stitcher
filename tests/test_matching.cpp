#include "pair_support.hpp"
#include "panorama/matching.hpp"
#include "reference_matching.hpp"
#include "step04_cli.hpp"
#include "step_cli_numbers.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace {
using namespace panorama;
void require(bool v, const char *s) {
    if (!v)
        throw std::runtime_error(s);
}
void near(double a, double b, double t = 1e-6) {
    require(std::isfinite(a) && std::abs(a - b) <= t, "Patch/matching numeric mismatch");
}
template <class F> void rejects(F f) {
    bool caught = false;
    try {
        f();
    } catch (const std::exception &) {
        caught = true;
    }
    require(caught, "Invalid matching input accepted");
}
FloatImage ramp() {
    FloatImage f(61, 61);
    for (std::size_t y = 0; y < 61; ++y)
        for (std::size_t x = 0; x < 61; ++x)
            f.at(x, y) = static_cast<float>(0.05 + 0.008 * x + 0.004 * y);
    return f;
}
PatchDescriptor angle(double value) {
    PatchDescriptor p;
    p.values[0] = static_cast<float>(std::cos(value));
    p.values[1] = static_cast<float>(std::sin(value));
    return p;
}
void normalization_test() {
    PatchConfig c;
    c.pre_sigma = 0;
    c.radius = 11;
    const std::array points{Keypoint{30, 30, 1}};
    const auto actual = describe_patches(ramp(), points, c);
    require(actual.descriptors.size() == 1, "Analytic ramp patch was rejected");
    const auto &d = actual.descriptors[0];
    double sum = 0, norm = 0;
    for (auto v : d.values) {
        sum += v;
        norm += static_cast<double>(v) * v;
    }
    near(sum, 0, 2e-6);
    near(norm, 1, 2e-7);
    near(d.mean, 0.41, 1e-7);
    long double energy = 0;
    std::array<long double, 81> expected{};
    for (int y = 0; y < 9; ++y)
        for (int x = 0; x < 9; ++x) {
            const auto v = 0.008L * 11 * (x - 4) / 4 + 0.004L * 11 * (y - 4) / 4;
            expected[static_cast<std::size_t>(9 * y + x)] = v;
            energy += v * v;
        }
    for (std::size_t i = 0; i < 81; ++i)
        near(d.values[i], static_cast<double>(expected[i] / std::sqrt(energy)), 3e-7);
}
void affine_test() {
    const auto input = ramp();
    auto changed = input;
    for (auto &v : changed.pixels())
        v = static_cast<float>(0.6 * v + 0.04);
    const std::array points{Keypoint{30, 30, 1}};
    const auto a = describe_patches(input, points), b = describe_patches(changed, points);
    require(a.descriptors.size() == 1 && b.descriptors.size() == 1, "Affine-brightness patch rejected");
    for (std::size_t i = 0; i < 81; ++i)
        near(a.descriptors[0].values[i], b.descriptors[0].values[i], 1e-6);
}
void borders_test() {
    const std::array points{Keypoint{0, 0, 1}, Keypoint{14, 30, 1}, Keypoint{15, 30, 1}, Keypoint{30, 30, 1}};
    const auto p = describe_patches(ramp(), points);
    require(p.descriptors.size() == 2 && p.rejected.size() == 2 && p.descriptors[0].keypoint_index == 2,
            "Patch support margin/index mapping is incorrect");
    const auto flat = describe_patches(FloatImage(61, 61, 0.3F), std::array{Keypoint{30, 30, 1}});
    require(flat.descriptors.empty() && flat.rejected.size() == 1 &&
                flat.rejected[0].reason == PatchRejection::LowContrast,
            "Flat patch must be rejected, not normalized to zero");
}
void ratio_test() {
    const std::array query{angle(0), angle(3.0)};
    auto b0 = angle(2 * std::asin(0.425)), b1 = angle(2 * std::asin(0.5));
    const std::array train{b0, b1};
    const auto result = match_patches(query, train, {0.8, 2});
    near(result.proposals[0].ratio, 0.85, 1e-6);
    require(result.proposals[0].decision == MatchDecision::ForwardRatio,
            "Ratio on squared distances forgot to square the threshold");
    const std::array good{angle(0.1), angle(1.7)};
    require(match_patches(query, good, {0.8, 2}).proposals[0].decision == MatchDecision::Accepted,
            "Unambiguous closest descriptor was rejected");
    require(match_patches(query, good, {0.8, 0.05}).proposals[0].decision == MatchDecision::Distance,
            "Absolute descriptor-distance gate missing");
}
void mutual_test() {
    const std::array query{angle(0), angle(0.1)}, train{angle(0.11), angle(1.5)};
    const auto r = match_patches(query, train);
    require(r.proposals[0].decision == MatchDecision::NotMutual && r.matches.size() == 1 && r.matches[0].query == 1,
            "Many-to-one proposal was not rejected by mutuality");
    const std::array ambiguous_query{angle(0), angle(0.02)}, ambiguous_train{angle(0.009), angle(1.5)};
    require(match_patches(ambiguous_query, ambiguous_train).proposals[0].decision == MatchDecision::ReverseRatio,
            "Reverse ambiguity was accepted");
}
void ambiguity_test() {
    const std::array same{angle(0), angle(0)};
    const auto duplicate = match_patches(same, same);
    require(duplicate.matches.empty() && duplicate.proposals[0].decision == MatchDecision::ForwardRatio,
            "Zero/zero distances must be ambiguous, not perfect");
    const std::array singleton{angle(0)};
    require(match_patches(singleton, singleton).matches.empty(),
            "Single target was accepted without second-neighbour evidence");
    require(match_patches(singleton, {}).proposals[0].decision == MatchDecision::NoTarget,
            "Empty train set has a false target");
    require(match_patches({}, same).matches.empty(), "Empty query set produced matches");
}
void invalid_test() {
    const auto input = ramp();
    const std::array points{Keypoint{30, 30, 1}};
    PatchConfig c;
    c.radius = 0;
    rejects([&] { (void)describe_patches(input, points, c); });
    c = {};
    c.minimum_stddev = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { (void)describe_patches(input, points, c); });
    rejects([&] { (void)describe_patches(input, std::array{Keypoint{100, 30, 1}}); });
    const std::array valid{angle(0), angle(1)};
    rejects([&] { (void)match_patches(valid, valid, {1, 0.8}); });
    rejects([&] { (void)match_patches(valid, valid, {0.8, 0}); });
    const std::array zero{PatchDescriptor{}};
    rejects([&] { (void)match_patches(zero, valid); });
    auto nan = angle(0);
    nan.values[1] = std::numeric_limits<float>::infinity();
    rejects([&] { (void)match_patches(std::array{nan}, valid); });
    const std::vector<PatchDescriptor> many(2001, angle(0));
    rejects([&] { (void)match_patches(many, many); });
}
void oracle_test() {
    auto image = ramp();
    for (std::size_t i = 0; i < image.pixels().size(); ++i)
        image.pixels()[i] = static_cast<float>(0.5 + 0.3 * std::sin(i * 0.73));
    const std::array points{Keypoint{20, 20, 1}, Keypoint{30, 30, 1}, Keypoint{40, 40, 1}};
    const reference::Plane plane{61, 61, std::vector<float>(image.pixels().begin(), image.pixels().end())};
    const std::array ref_points{reference::PatchPoint{20, 20}, reference::PatchPoint{30, 30},
                                reference::PatchPoint{40, 40}};
    const auto actual = describe_patches(image, points);
    const auto expected = reference::normalized_patches(plane, ref_points);
    require(actual.descriptors.size() == expected.descriptors.size(), "Patch oracle rejection mismatch");
    for (std::size_t p = 0; p < actual.descriptors.size(); ++p)
        for (std::size_t k = 0; k < 81; ++k)
            near(actual.descriptors[p].values[k], expected.descriptors[p].values[k], 2e-6);
    std::vector<PatchDescriptor> a, b;
    std::vector<std::array<float, 81>> av, bv;
    for (int i = 0; i < 11; ++i) {
        a.push_back(angle(i * 0.2));
        av.push_back(a.back().values);
        b.push_back(angle(i * 0.2 + 0.03));
        bv.push_back(b.back().values);
    }
    const auto match = match_patches(a, b);
    const auto ref = reference::sorted_match_oracle(av, bv);
    for (std::size_t i = 0; i < ref.size(); ++i) {
        require(match.proposals[i].train == ref[i].train &&
                    match_decision_name(match.proposals[i].decision) == ref[i].decision,
                "Streaming matcher disagrees with full-sort oracle");
        near(match.proposals[i].distance, ref[i].distance, 1e-12);
    }
}
void diagnostics_test() {
    const verification::ReferenceHomography h{1, 0, -120, 0, 1, -20, 0, 0, 1};
    const auto inverse = verification::inverse_reference_homography(h);
    near(verification::reference_transfer_error(h, inverse, 200, 100, 80, 80), 0, 0);
    near(verification::reference_transfer_error(h, inverse, 200, 100, 84, 80), 4, 0);
    require(verification::error_assessment(4) == LineAssessment::Borderline &&
                verification::error_assessment(8) == LineAssessment::Inconsistent,
            "Ground-truth error categories incorrect");
    const RgbImage a{8, 8, std::vector<std::uint8_t>(8 * 8 * 3, 80)}, b = a;
    const auto image =
        correspondence_image(a, b, std::array{CorrespondenceLine{3, 3, 3, 3, LineAssessment::Inconsistent}});
    require(image.width == 40 && image.pixels[3 * (3 * 40 + 3)] == 255, "Correspondence endpoint/colour is incorrect");
    rejects([&] { (void)correspondence_image(a, b, std::array{CorrespondenceLine{9, 3, 3, 3}}); });
}
void cli_test() {
    constexpr auto matching_error = "Matching requires ratio in (0,1), maximum L2 distance in (0,2]";
    constexpr auto patch_error = "Invalid patch radius, smoothing sigma or contrast floor";
    step_cli_test::check_numbers(panorama::run_step04,
                                 {"panorama_step04", "input/left.png", "input/right.png", "input"},
                                 "Invalid numeric option",
                                 "Output must not be either source image directory",
                                 {{"--ratio", "1e-8", ".9999999999999999", matching_error},
                                  {"--max-distance", "1e-8", "2", matching_error},
                                  {"--max-points", "1", "2000"},
                                  {"--patch-radius", "2", "64"},
                                  {"--patch-sigma", "0", "8", patch_error},
                                  {"--min-contrast", "1e-8", ".5", patch_error}});
    auto call = [](std::vector<std::string_view> argv) {
        std::ostringstream out, err;
        return run_step04(argv, out, err);
    };
    require(call({"step04", "--help"}) == 0 && call({"step04"}) == 2, "Matching CLI usage failed");
    for (auto [option, value] : {std::pair{"--ratio", "1"},
                                 {"--max-distance", "nan"},
                                 {"--max-points", "2001"},
                                 {"--patch-radius", "0"},
                                 {"--patch-sigma", "-1"},
                                 {"--min-contrast", "0"},
                                 {"--unknown", "1"}})
        require(call({"step04", "a.png", "b.png", "output", option, value}) == 2,
                "Invalid matching CLI option accepted");
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    try {
        const std::string_view name = argv[1];
        if (name == "normalization")
            normalization_test();
        else if (name == "affine")
            affine_test();
        else if (name == "borders")
            borders_test();
        else if (name == "ratio")
            ratio_test();
        else if (name == "mutual")
            mutual_test();
        else if (name == "ambiguity")
            ambiguity_test();
        else if (name == "invalid")
            invalid_test();
        else if (name == "oracle")
            oracle_test();
        else if (name == "diagnostics")
            diagnostics_test();
        else if (name == "cli")
            cli_test();
        else
            throw std::invalid_argument("Unknown matching test");
        std::cout << "matching." << name << ": passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "matching." << argv[1] << ": " << e.what() << '\n';
        return 1;
    }
}
