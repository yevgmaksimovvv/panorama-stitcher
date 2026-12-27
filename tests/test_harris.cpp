#include "panorama/harris.hpp"
#include "panorama/detail/oriented_harris.hpp"
#include "local_maxima.hpp"
#include "reference_harris.hpp"
#include "step03_cli.hpp"
#include "step_cli_numbers.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

namespace {
using namespace panorama;
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
    bool caught = false;
    try {
        f();
    } catch (const std::exception &) {
        caught = true;
    }
    require(caught, "Invalid Harris/NMS input accepted");
}
FloatImage square(std::size_t dx = 0, std::size_t dy = 0) {
    FloatImage image(96, 96, 0.1F);
    for (std::size_t y = 24 + dy; y < 64 + dy; ++y)
        for (std::size_t x = 24 + dx; x < 64 + dx; ++x)
            image.at(x, y) = 0.9F;
    return image;
}
reference::Plane plane(const FloatImage &f) {
    return {f.width(), f.height(), std::vector<float>(f.pixels().begin(), f.pixels().end())};
}
void check_response(const FloatImage &input, const HarrisConfig &c = {}) {
    const auto actual = harris_response(input, c);
    const auto fields = harris_fields(actual);
    const auto expected = reference::harris(plane(input), c.pre_sigma, c.tensor_sigma, c.k);
    for (std::size_t i = 0; i < fields.size(); ++i) {
        double scale = 0;
        for (auto v : expected[i].pixels)
            scale = std::max(scale, std::abs(static_cast<double>(v)));
        const auto tolerance = i == 4 ? 1e-12 + scale * 3e-6 : (i == 0 ? 3e-7 : 2e-8);
        require(reference::maximum_error(plane(*fields[i]), expected[i]) <= tolerance,
                "Harris response disagrees with independent oracle");
    }
}
void constant_test() {
    for (auto [w, h] : {std::pair{1U, 1U}, {1U, 17U}, {17U, 1U}, {65U, 49U}}) {
        const auto maps = harris_response(FloatImage(w, h, 0.37F));
        for (const auto *field : {&maps.tensor_xx, &maps.tensor_xy, &maps.tensor_yy, &maps.response})
            for (auto value : field->pixels())
                require(value == 0, "Constant image acquired a corner response");
        const auto n = suppress_nonmaxima(maps.response);
        require(n.points.empty() && n.candidate_count == 0, "Constant image acquired keypoints");
    }
}
void edge_test() {
    for (bool vertical : {true, false}) {
        FloatImage input(80, 80, 0.1F);
        for (std::size_t y = 0; y < 80; ++y)
            for (std::size_t x = 0; x < 80; ++x)
                if ((vertical ? x : y) >= 40)
                    input.at(x, y) = 0.9F;
        const auto maps = harris_response(input);
        for (auto v : maps.response.pixels())
            require(v <= 0, "Straight edge acquired a positive Harris response");
        require(suppress_nonmaxima(maps.response).points.empty(), "Straight edge classified as corners");
    }
}
void corners_test() {
    const auto maps = harris_response(square());
    const auto points = suppress_nonmaxima(maps.response).points;
    require(points.size() == 4, "Square must have four isolated corner detections");
    for (auto [x, y] : {std::pair{24U, 24U}, {63U, 24U}, {24U, 63U}, {63U, 63U}}) {
        require(std::count_if(points.begin(), points.end(),
                              [&](const auto &p) {
                                  return std::abs(static_cast<long long>(p.x) - x) <= 2 &&
                                         std::abs(static_cast<long long>(p.y) - y) <= 2;
                              }) == 1,
                "Square corner localization is incorrect");
    }
    FloatImage checker(160, 160);
    for (std::size_t y = 0; y < 160; ++y)
        for (std::size_t x = 0; x < 160; ++x)
            checker.at(x, y) = ((x / 32 + y / 32) % 2) ? 0.9F : 0.1F;
    const auto grid = suppress_nonmaxima(harris_response(checker).response);
    require(grid.points.size() == 16, "Checkerboard must have 16 interior intersections");
    for (const auto &p : grid.points) {
        const auto near_grid = [](std::size_t v) { return std::min(v % 32, 32 - v % 32) <= 2; };
        require(near_grid(p.x) && near_grid(p.y), "Checkerboard point is not on a grid intersection");
    }
}
void translation_test() {
    const auto a = suppress_nonmaxima(harris_response(square()).response),
               b = suppress_nonmaxima(harris_response(square(5, 7)).response);
    require(a.points.size() == b.points.size() && a.points.size() == 4, "Synthetic translation lost corners");
    for (const auto &p : a.points)
        require(
            std::any_of(b.points.begin(), b.points.end(),
                        [&](const auto &q) { return q.x == p.x + 5 && q.y == p.y + 7 && q.response == p.response; }),
            "Integer translation changed a corner response/position");
}
void nms_test() {
    FloatImage response(35, 27);
    response.at(0, 0) = 100;
    response.at(10, 10) = 5;
    response.at(11, 10) = 5;
    response.at(12, 12) = 9;
    response.at(25, 15) = 3;
    NmsConfig c;
    c.radius = 3;
    c.border = 2;
    c.maximum_points = 1;
    const auto selected = suppress_nonmaxima(response, c);
    require(selected.positive_peak == 9 && selected.candidate_count == 4 && selected.local_maximum_count == 2,
            "NMS threshold/border accounting is incorrect");
    require(selected.points == std::vector<Keypoint>{{12, 12, 9}}, "NMS top-N did not keep the strongest maximum");
    c.maximum_points = 400;
    const auto all = suppress_nonmaxima(response, c);
    require(all.points == std::vector<Keypoint>{{12, 12, 9}, {25, 15, 3}}, "NMS kept neighbours or lost isolated peak");
    c.relative_threshold = 1;
    require(suppress_nonmaxima(response, c).points.size() == 1,
            "Relative threshold 1 did not retain only the global peak");
    c.absolute_threshold = 10;
    require(suppress_nonmaxima(response, c).points.empty(), "Absolute threshold not applied");
}
void ties_test() {
    NmsConfig c;
    c.border = 0;
    c.radius = 2;
    for (auto [w, h] : {std::pair{1U, 1U}, {1U, 9U}, {9U, 1U}, {9U, 9U}}) {
        const auto n = suppress_nonmaxima(FloatImage(w, h, 1), c);
        require(n.points == std::vector<Keypoint>{{0, 0, 1}}, "Plateau tie rule is not deterministic");
    }
    FloatImage sparse(15, 15);
    sparse.at(3, 3) = 1;
    sparse.at(5, 3) = 1;
    sparse.at(10, 10) = 1;
    require(suppress_nonmaxima(sparse, c).points == std::vector<Keypoint>{{3, 3, 1}, {10, 10, 1}},
            "Equal neighbouring maxima did not use row-major tie rule");
}
void check_oriented_level() {
    const auto input = square();
    const auto smooth = gaussian_blur(input, 1);
    const auto gradients = sobel(smooth);
    for (double sigma : {1.0, std::nextafter(1.0, 2.0), 0.0, 1.75}) {
        HarrisConfig config;
        config.pre_sigma = sigma;
        const auto level = detail::oriented_harris_level(input, config);
        const auto maps = harris_response(input, config);
        require(std::ranges::equal(level.response.pixels(), maps.response.pixels()), "Harris response changed");
        require(std::ranges::equal(level.smoothed.pixels(), smooth.pixels()), "Descriptor smoothing changed");
        for (auto field : {&SobelResult::x, &SobelResult::y, &SobelResult::magnitude, &SobelResult::direction})
            require(std::ranges::equal((level.gradients.*field).pixels(), (gradients.*field).pixels()),
                    "Descriptor gradient changed");
    }
}
void oracle_test() {
    check_oriented_level();
    for (auto [w, h] : {std::pair{1U, 1U}, {1U, 11U}, {11U, 1U}, {19U, 17U}}) {
        FloatImage input(w, h), response(w, h);
        for (std::size_t i = 0; i < input.pixels().size(); ++i) {
            input.pixels()[i] = static_cast<float>((i * 73 + 19) % 256) / 255;
            response.pixels()[i] = static_cast<float>(static_cast<int>((i * 19 + 37 * i * i) % 17) - 8);
        }
        check_response(input);
        HarrisConfig hc;
        hc.pre_sigma = 0;
        hc.tensor_sigma = 0.7;
        hc.k = 0.06;
        check_response(input, hc);
        for (std::size_t radius : {1U, 5U, 64U})
            for (std::size_t border : {0U, 2U, 100U})
                for (double threshold : {0.0, 0.5, 1.0}) {
                    NmsConfig c;
                    c.radius = radius;
                    c.border = border;
                    c.relative_threshold = threshold;
                    c.maximum_points = 3;
                    const auto actual = suppress_nonmaxima(response, c);
                    const auto expected =
                        reference::brute_nms(plane(response), {c.radius, c.border, c.maximum_points,
                                                               c.relative_threshold, c.absolute_threshold});
                    const auto uncapped = detail::collect_local_maxima(response, c);
                    std::vector<Keypoint> maxima;
                    for (std::size_t x = 0; x < w; ++x)
                        for (std::size_t y = 0; y < h; ++y)
                            if (expected.maxima.pixels[y * w + x])
                                maxima.push_back({x, y, response.at(x, y)});
                    require(uncapped.points == maxima && uncapped.local_maximum_count == expected.maximum_count &&
                                uncapped.candidate_count == expected.candidate_count &&
                                uncapped.threshold == expected.threshold && uncapped.positive_peak == expected.peak &&
                                std::ranges::equal(uncapped.candidates.pixels(), expected.candidates.pixels) &&
                                std::ranges::equal(uncapped.local_maxima.pixels(), expected.maxima.pixels),
                            "Uncapped NMS differs from the brute-force masks or lost maxima");
                    require(actual.candidate_count == expected.candidate_count &&
                                actual.local_maximum_count == expected.maximum_count &&
                                actual.points.size() == expected.points.size(),
                            "Fast NMS count differs from brute oracle");
                    require(reference::maximum_error(plane(actual.candidates), expected.candidates) == 0 &&
                                reference::maximum_error(plane(actual.local_maxima), expected.maxima) == 0,
                            "Fast NMS masks differ from brute oracle");
                    for (std::size_t i = 0; i < actual.points.size(); ++i)
                        require(actual.points[i] ==
                                    Keypoint{expected.points[i].x, expected.points[i].y, expected.points[i].response},
                                "Fast NMS points differ from brute oracle");
                }
    }
}
void invalid_test() {
    const FloatImage input(5, 5, 0.5F);
    HarrisConfig h;
    h.k = 0.25;
    rejects([&] { (void)harris_response(input, h); });
    h = {};
    h.pre_sigma = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { (void)harris_response(input, h); });
    h = {};
    h.tensor_sigma = 0;
    rejects([&] { (void)harris_response(input, h); });
    rejects([] { (void)harris_response(FloatImage(2, 2, -1)); });
    for (auto c : {NmsConfig{0, 0, 0.01, 1e-12, 400}, NmsConfig{65, 0, 0.01, 1e-12, 400}, NmsConfig{5, 0, 1.1, 0, 400},
                   NmsConfig{5, 0, 0, -1, 400}, NmsConfig{5, 0, 0, 0, 0}})
        rejects([&] { (void)suppress_nonmaxima(input, c); });
    FloatImage bad(2, 2);
    bad.at(0, 0) = std::numeric_limits<float>::infinity();
    rejects([&] { (void)harris_response(bad); });
    rejects([&] { (void)suppress_nonmaxima(bad); });
}
void cli_test() {
    constexpr auto nms_error = "Invalid NMS radius, border, threshold or point limit";
    constexpr auto harris_error = "Harris requires pre_sigma=0 or [0.25,8], tensor_sigma in [0.25,8], k in (0,0.25)";
    step_cli_test::check_numbers(panorama::run_step03,
                                 {"panorama_step03", "input/photo.png", "input"},
                                 "Invalid numeric argument",
                                 "Output must not be the source image directory",
                                 {{"--relative-threshold", "0", "1", nms_error},
                                  {"--absolute-threshold", "-0", "1e+20", nms_error},
                                  {"--nms-radius", "1", "64"},
                                  {"--max-points", "1", "100000"},
                                  {"--pre-sigma", "0", "8", harris_error},
                                  {"--tensor-sigma", ".25", "8", harris_error},
                                  {"--k", "1e-8", ".24999999999999997", harris_error}});
    auto call = [](std::vector<std::string_view> args) {
        std::ostringstream out, err;
        return run_step03(args, out, err);
    };
    require(call({"step03", "--help"}) == 0 && call({"step03"}) == 2, "Harris CLI usage contract failed");
    for (auto [option, value] : {std::pair{"--k", "0.25"},
                                 {"--pre-sigma", "nan"},
                                 {"--tensor-sigma", "0"},
                                 {"--nms-radius", "0"},
                                 {"--max-points", "0"},
                                 {"--relative-threshold", "-1"},
                                 {"--absolute-threshold", "inf"},
                                 {"--unknown", "1"}})
        require(call({"step03", "missing.png", "output", option, value}) == 2, "Invalid Harris CLI option accepted");
    require(call({"step03", "missing.png", "output", "--k"}) == 2, "Harris CLI missing option value accepted");
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    try {
        const std::string_view name = argv[1];
        if (name == "constant")
            constant_test();
        else if (name == "edge")
            edge_test();
        else if (name == "corners")
            corners_test();
        else if (name == "translation")
            translation_test();
        else if (name == "nms")
            nms_test();
        else if (name == "ties")
            ties_test();
        else if (name == "oracle")
            oracle_test();
        else if (name == "invalid")
            invalid_test();
        else if (name == "cli")
            cli_test();
        else
            throw std::invalid_argument("Unknown Harris test");
        std::cout << "harris." << name << ": passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "harris." << argv[1] << ": " << e.what() << '\n';
        return 1;
    }
}
