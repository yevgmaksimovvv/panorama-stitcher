#include "panorama/series_canvas.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace panorama;
namespace {
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
template <class F> void rejects(F function) {
    bool bad = false;
    try {
        function();
    } catch (const std::exception &) {
        bad = true;
    }
    require(bad, "Invalid series colour preview accepted");
}
double decode(std::uint8_t code) {
    const double value = code / 255.;
    return value <= .04045 ? value / 12.92 : std::pow((value + .055) / 1.055, 2.4);
}
int encode(double value) {
    value = std::clamp(value, 0., 1.);
    return int(std::lround(255 * (value <= .0031308 ? 12.92 * value : 1.055 * std::pow(value, 1 / 2.4) - .055)));
}
std::vector<RgbImage> inputs() {
    std::vector<RgbImage> images;
    for (std::size_t i = 0; i < 2; ++i) {
        RgbImage image{80, 60, std::vector<std::uint8_t>(80 * 60 * 3)};
        for (std::size_t k = 0; k < image.pixels.size(); ++k)
            image.pixels[k] = std::uint8_t(30 + (k * 73 + i * 27) % 190);
        images.push_back(std::move(image));
    }
    return images;
}
std::array<Homography, 2> poses() { return {identity_homography, Homography{1, 0, 20.375, 0, 1, -3.25, 0, 0, 1}}; }
void identity() {
    const auto images = inputs();
    const auto transforms = poses();
    const auto before = preview_series_canvas(images, transforms);
    const std::array<radiometry::ColourMap, 2> maps{};
    const auto after = preview_series_canvas(images, transforms, 8000000, 32, maps);
    require(before.written && after.written && before.checkerboard.pixels == after.checkerboard.pixels &&
                before.coverage.pixels == after.coverage.pixels && before.source_index == after.source_index,
            "Identity colour maps changed legacy series preview");
}
void one_pass() {
    const auto images = inputs();
    const auto transforms = poses();
    const auto baseline = preview_series_canvas(images, transforms);
    std::array<radiometry::ColourMap, 2> maps;
    maps[0].gain = {.61, .72, .83};
    maps[0].bias = {.04, .02, .01};
    maps[1].gain = {.73, .64, .81};
    maps[1].bias = {.025, .04, .015};
    const auto after = preview_series_canvas(images, transforms, 8000000, 32, maps);
    require(after.written && baseline.coverage.pixels == after.coverage.pixels &&
                baseline.source_index == after.source_index,
            "Photometry altered series source selection/coverage");
    std::size_t distinct = 0, exact = 0;
    for (std::size_t y = 0; y < after.checkerboard.height; ++y)
        for (std::size_t x = 0; x < after.checkerboard.width; ++x) {
            const auto i = y * after.checkerboard.width + x;
            const auto source = after.source_index[i];
            if (source == 255)
                continue;
            const double sx = double(after.origin_x) + x - (source ? 20.375 : 0);
            const double sy = double(after.origin_y) + y + (source ? 3.25 : 0);
            const auto xx = std::size_t(sx), yy = std::size_t(sy);
            const double u = sx - xx, v = sy - yy;
            for (std::size_t c = 0; c < 3; ++c) {
                double linear = 0;
                for (std::size_t dy = 0; dy < 2; ++dy)
                    for (std::size_t dx = 0; dx < 2; ++dx)
                        linear += (dx ? u : 1 - u) * (dy ? v : 1 - v) *
                                  decode(images[source].pixels[3 * (std::min(yy + dy, std::size_t(59)) * 80 +
                                                                    std::min(xx + dx, std::size_t(79))) +
                                                               c]);
                const auto expected = encode(maps[source].gain[c] * linear + maps[source].bias[c]);
                const auto wrong =
                    encode(maps[source].gain[c] * decode(std::uint8_t(encode(linear))) + maps[source].bias[c]);
                const auto actual = after.checkerboard.pixels[3 * i + c];
                require(std::abs(expected - int(actual)) <= 1, "Series RGB differs from independent one-pass formula");
                if (expected != wrong) {
                    ++distinct;
                    exact += expected == actual;
                }
            }
        }
    std::cout << "one-pass distinguishing channels=" << distinct << " exact=" << exact << '\n';
    require(distinct >= 32 && exact >= .98 * distinct, "Series colour took an intermediate RGB8 warp");
}
void invalid() {
    const auto images = inputs();
    const auto transforms = poses();
    std::array<radiometry::ColourMap, 2> maps{};
    maps[0].gain[0] = NAN;
    rejects([&] { (void)preview_series_canvas(images, transforms, 8000000, 32, maps); });
    maps = {};
    maps[0].gain[1] = -1;
    rejects([&] { (void)preview_series_canvas(images, transforms, 8000000, 32, maps); });
    rejects([&] {
        (void)preview_series_canvas(images, transforms, 8000000, 32,
                                    std::span<const radiometry::ColourMap>(maps).first(1));
    });
}
void side_budget() {
    const std::vector<RgbImage> images(2, RgbImage{32000, 2, std::vector<std::uint8_t>(3 * 32000 * 2, 64)});
    const std::array<Homography, 2> transforms{identity_homography, Homography{1, 0, 40000, 0, 1, 0, 0, 0, 1}};
    const auto result = preview_series_canvas(images, transforms);
    require(!result.written && result.status == "rejected_preview_encoded_side_budget" &&
                result.checkerboard.pixels.empty(),
            "Wide under-pixel-budget canvas reached an unencodable RGB allocation");
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Expected series colour preview test");
        const std::string_view name = argv[1];
        if (name == "identity")
            identity();
        else if (name == "one_pass")
            one_pass();
        else if (name == "invalid")
            invalid();
        else if (name == "side_budget")
            side_budget();
        else
            throw std::invalid_argument("Unknown series colour preview test");
        std::cout << "series_colour_canvas." << name << " passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
