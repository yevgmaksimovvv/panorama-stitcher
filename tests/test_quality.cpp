#include "panorama/codecs.hpp"
#include "panorama/quality.hpp"
#include "reference_quality.hpp"
#include "step02_cli.hpp"
#include "step_cli_numbers.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace {
void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
void near(double a, double b, double tolerance = 1e-6) {
    require(std::isfinite(a) && std::abs(a - b) <= tolerance, "Quality analytic answer mismatch");
}
template <class F> void throws(F action) {
    bool caught = false;
    try {
        action();
    } catch (const std::exception &) {
        caught = true;
    }
    require(caught, "Quality input was not rejected");
}
panorama::RgbImage constant(std::size_t w, std::size_t h, std::uint8_t code) {
    return {w, h, std::vector<std::uint8_t>(3 * w * h, code)};
}
void constant_test() {
    for (auto [w, h] : {std::pair{1U, 1U}, {1U, 19U}, {19U, 1U}, {31U, 27U}, {128U, 96U}}) {
        const auto maps = panorama::analyze_quality(constant(w, h, 128));
        for (auto v : maps.mean_luminance.pixels())
            near(v, 0.21586050011389926, 1e-7);
        for (const auto *image : {&maps.local_contrast, &maps.gradient_energy, &maps.laplacian_variance,
                                  &maps.focus_response, &maps.focus_valid, &maps.shadow_fraction, &maps.white_fraction,
                                  &maps.channel_clip_fraction, &maps.high_frequency_rms})
            for (auto v : image->pixels())
                near(v, 0, 1e-6);
    }
}
void exposure_test() {
    for (auto code : {0, 8, 9, 246, 247, 249, 250, 255}) {
        const auto maps = panorama::analyze_quality(constant(3, 4, static_cast<std::uint8_t>(code)));
        for (auto v : maps.shadow_fraction.pixels())
            near(v, code <= 8 ? 1 : 0, 0);
        for (auto v : maps.white_fraction.pixels())
            near(v, code >= 247 ? 1 : 0, 0);
        for (auto v : maps.channel_clip_fraction.pixels())
            near(v, code >= 250 ? 1 : 0, 0);
        for (auto v : maps.focus_valid.pixels())
            near(v, 0, 0);
    }
    const panorama::RgbImage red{1, 1, {255, 0, 0}};
    const auto maps = panorama::analyze_quality(red);
    near(maps.white_fraction.at(0, 0), 0, 0);
    near(maps.channel_clip_fraction.at(0, 0), 1, 0);
}
void windows_test() {
    panorama::RgbImage input{3, 2, {0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 255, 0, 0, 0, 255, 128, 128, 128}};
    panorama::QualityConfig c;
    c.radius = 1;
    const auto maps = panorama::analyze_quality(input, c);
    near(maps.mean_luminance.at(0, 0), (0 + 1 + 0.7152 + 0.0722) / 4, 1e-7);
    near(maps.shadow_fraction.at(0, 0), 0.25, 0);
    near(maps.white_fraction.at(0, 0), 0.25, 0);
    c.radius = 64;
    const auto all = panorama::analyze_quality(input, c);
    for (auto v : all.shadow_fraction.pixels())
        near(v, 1.0 / 6, 1e-7);
}
void validity_test() {
    auto input = constant(17, 17, 120);
    for (std::size_t y = 0; y < 17; ++y)
        for (std::size_t x = 0; x < 17; ++x) {
            const auto code = static_cast<std::uint8_t>((x + y) % 2 ? 80 : 160);
            std::fill_n(input.pixels.begin() + static_cast<std::ptrdiff_t>(3 * (y * 17 + x)), 3, code);
        }
    const auto maps = panorama::analyze_quality(input);
    for (auto v : maps.focus_valid.pixels())
        near(v, 1, 0);
    require(maps.focus_response.at(8, 8) > 20, "Alternating texture lost high-frequency response");
    // A clipped checkerboard has many derivatives but no usable interior exposure support.
    for (auto &v : input.pixels)
        v = v == 80 ? 0 : 255;
    const auto clipped = panorama::analyze_quality(input);
    for (auto v : clipped.focus_valid.pixels())
        near(v, 0, 0);
}
void invalid_test() {
    const auto input = constant(2, 2, 128);
    auto check = [&](panorama::QualityConfig c) { throws([&] { (void)panorama::analyze_quality(input, c); }); };
    panorama::QualityConfig c;
    c.radius = 0;
    check(c);
    c.radius = 65;
    check(c);
    c = {};
    c.contrast_floor = std::numeric_limits<double>::quiet_NaN();
    check(c);
    c = {};
    c.variance_regularizer = 0;
    check(c);
    c = {};
    c.maximum_clipped_fraction = 1;
    check(c);
    c = {};
    c.shadow_threshold = 250;
    check(c);
    throws([] { (void)panorama::analyze_quality(panorama::RgbImage{2, 2, {1}}); });
    throws([] { (void)panorama::analyze_quality(panorama::RgbImage{8000001, 1, {}}); });
}
void oracle_test() {
    reference::quality_self_test();
    for (auto [w, h] : {std::pair{1U, 1U}, {1U, 7U}, {7U, 1U}, {2U, 3U}, {17U, 13U}})
        for (std::size_t radius : {1U, 7U, 64U}) {
            auto input = constant(w, h, 0);
            for (std::size_t i = 0; i < input.pixels.size(); ++i)
                input.pixels[i] = static_cast<std::uint8_t>((i * 73 + 19) % 256);
            panorama::QualityConfig c;
            c.radius = radius;
            const auto actual = panorama::analyze_quality(input, c);
            const auto fields = panorama::quality_fields(actual);
            const auto expected = reference::quality(input.pixels, w, h, radius);
            for (std::size_t i = 0; i < fields.size(); ++i) {
                const auto &f = *fields[i];
                const reference::Plane plane{w, h, std::vector<float>(f.pixels().begin(), f.pixels().end())};
                near(reference::maximum_error(plane, expected[i]), 0, i == 4 ? 1e-4 : 2e-6);
            }
        }
}
void cli_test() {
    constexpr auto contrast_error = "Invalid quality window, thresholds or numerical regularizer";
    step_cli_test::check_numbers(panorama::run_step02,
                                 {"panorama_step02", "input/photo.png", "input"},
                                 "Invalid numeric argument",
                                 "Output must not be the source image directory",
                                 {{"--radius", "1", "64"},
                                  {"--contrast-floor", "1e-8", ".5", contrast_error}});
    auto call = [](std::vector<std::string_view> args) {
        std::ostringstream out, err;
        return panorama::run_step02(args, out, err);
    };
    require(call({"step02", "--help"}) == 0, "Quality CLI help failed");
    require(call({"step02"}) == 2, "Quality CLI missing args failed");
    for (const auto value : {"0", "65", "-1", "nan"})
        require(call({"step02", "missing.png", "output", "--radius", value}) == 2, "Bad quality radius accepted");
    require(call({"step02", "missing.png", "output", "--contrast-floor", "nan"}) == 2, "NaN contrast floor accepted");
    require(call({"step02", "missing.png", "output", "--unknown", "1"}) == 2, "Unknown quality option accepted");
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    try {
        const std::string_view name = argv[1];
        if (name == "constant")
            constant_test();
        else if (name == "exposure")
            exposure_test();
        else if (name == "windows")
            windows_test();
        else if (name == "validity")
            validity_test();
        else if (name == "invalid")
            invalid_test();
        else if (name == "oracle")
            oracle_test();
        else if (name == "cli")
            cli_test();
        else
            throw std::invalid_argument("Unknown quality test");
        std::cout << "quality." << name << ": passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "quality." << argv[1] << ": " << e.what() << '\n';
        return 1;
    }
}
