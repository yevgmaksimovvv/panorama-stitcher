#include "panorama/series_canvas.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
namespace {
using namespace panorama;
void require(bool v, const char *m) {
    if (!v)
        throw std::runtime_error(m);
}
std::vector<RgbImage> images() {
    return {{2, 2, {255, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0}}, {2, 2, {0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0, 255}}};
}
void translation() {
    const auto r = preview_series_canvas(
        images(), std::vector<Homography>{identity_homography, {1, 0, 1, 0, 1, 0, 0, 0, 1}}, 100, 1);
    require(r.written && r.checkerboard.width == 3 && r.checkerboard.height == 2 && r.covered_pixels == 6 &&
                r.overlap_pixels == 2,
            "Series union cropped a source or lost overlap");
    require(r.source_index == std::vector<std::uint8_t>{0, 1, 1, 0, 0, 1},
            "Checkerboard selected an unavailable source or changed deterministic cycling");
    require(r.checkerboard.pixels[0] == 255 && r.checkerboard.pixels[8] == 255,
            "Unique original RGB was not retained on integer transforms");
}
void holes() {
    auto a = images();
    std::fill(a[0].pixels.begin(), a[0].pixels.end(), 0);
    const auto r =
        preview_series_canvas(a, std::vector<Homography>{identity_homography, {1, 0, 3, 0, 1, 0, 0, 0, 1}}, 100, 1);
    require(r.written && r.checkerboard.width == 5 && r.covered_pixels == 8 && r.source_index[2] == 255 &&
                r.coverage.pixels[6] == 0,
            "Preview invented data in the inter-frame gap");
    require(r.source_index[0] == 0 && r.coverage.pixels[0] == 255 && r.checkerboard.pixels[0] == 0,
            "Observed black was confused with unobserved coverage");
}
void gauge() {
    const auto base = preview_series_canvas(
        images(), std::vector<Homography>{identity_homography, {1, 0, 1, 0, 1, 0, 0, 0, 1}}, 100, 1);
    const auto shifted = preview_series_canvas(
        images(), std::vector<Homography>{{1, 0, 20, 0, 1, -7, 0, 0, 1}, {1, 0, 21, 0, 1, -7, 0, 0, 1}}, 100, 1);
    require(shifted.origin_x == 20 && shifted.origin_y == -7 &&
                shifted.checkerboard.pixels == base.checkerboard.pixels && shifted.source_index == base.source_index,
            "Canvas origin changed pixel selection or shifted/cropped data");
}
void invalid() {
    const auto budget =
        preview_series_canvas(images(), std::vector<Homography>{identity_homography, {1, 0, 3, 0, 1, 0, 0, 0, 1}}, 4);
    require(!budget.written && budget.checkerboard.pixels.empty() && budget.status == "rejected_preview_canvas_budget",
            "Canvas budget was met by cropping/resizing the union");
    const auto pole =
        preview_series_canvas(images(), std::vector<Homography>{identity_homography, {1, 0, 0, 0, 1, 0, -1, 0, 1}});
    require(!pole.written && pole.status == "rejected_preview_footprint",
            "Unbounded image footprint became a finite preview");
}
void interpolation() {
    auto rgb = images();
    rgb[0].pixels = {0, 0, 0, 255, 255, 255, 0, 0, 0, 255, 255, 255};
    const auto r = preview_series_canvas(
        rgb, std::vector<Homography>{{1, 0, -.5, 0, 1, 0, 0, 0, 1}, {1, 0, 3, 0, 1, 0, 0, 0, 1}}, 100, 1);
    require(r.written && r.origin_x == -1 && r.source_index[1] == 0 && r.checkerboard.pixels[3] == 188,
            "Preview interpolated encoded sRGB or shifted the half-pixel sample");
}
void perspective() {
    auto rgb = images();
    rgb[0] = {3, 3, std::vector<std::uint8_t>(27)};
    for (std::size_t k = 0; k < 27; ++k)
        rgb[0].pixels[k] = std::uint8_t((k * 31 + 7) % 256);
    const auto r = preview_series_canvas(
        rgb, std::vector<Homography>{{1, 0, 0, 0, 1, 0, .1, 0, 1}, {1, 0, 10, 0, 1, 0, 0, 0, 1}}, 100, 1);
    require(r.written && r.checkerboard.width == 12 && r.checkerboard.height == 3,
            "Perspective full-union bounds differ from analytic corners");
    // Independent analytic inverse for x'=x/(1+.1x), y'=y/(1+.1x).
    // No production projection, inverse, colour conversion or sampler is used by this oracle.
    const auto decode = [](long double v) {
        v /= 255;
        return v <= .04045L ? v / 12.92L : std::pow((v + .055L) / 1.055L, 2.4L);
    };
    std::size_t observed_count = 0;
    for (std::size_t y = 0; y < 3; ++y)
        for (std::size_t x = 0; x < 12; ++x) {
            const long double denominator = 1 - .1L * x;
            const long double sx = denominator != 0 ? x / denominator : -1;
            const long double sy = denominator != 0 ? y / denominator : -1;
            const bool first = sx >= 0 && sy >= 0 && sx <= 2 && sy <= 2;
            const bool second = x >= 10 && x <= 11 && y <= 1;
            const auto index = y * 12 + x;
            const std::uint8_t expected_source = first ? 0 : second ? 1 : 255;
            require(r.source_index[index] == expected_source &&
                        r.coverage.pixels[3 * index] == (first || second ? 255 : 0),
                    "Perspective coverage differs from the independent inverse");
            observed_count += first || second;
            if (!first)
                continue;
            const auto x0 = std::size_t(std::floor(sx)), y0 = std::size_t(std::floor(sy));
            const long double u = sx - x0, v = sy - y0;
            for (std::size_t c = 0; c < 3; ++c) {
                long double value = 0;
                for (std::size_t j = 0; j < 2; ++j)
                    for (std::size_t i = 0; i < 2; ++i)
                        value += (i ? u : 1 - u) * (j ? v : 1 - v) *
                                 decode(rgb[0].pixels[3 * (std::min(y0 + j, std::size_t(2)) * 3 +
                                                           std::min(x0 + i, std::size_t(2))) +
                                                      c]);
                const long double encoded =
                    value <= .0031308L ? 12.92L * value : 1.055L * std::pow(value, 1 / 2.4L) - .055L;
                require(std::abs(int(r.checkerboard.pixels[3 * index + c]) - int(std::llround(255 * encoded))) <= 1,
                        "Perspective RGB differs from the independent linear-light oracle");
            }
        }
    require(r.covered_pixels == observed_count && r.overlap_pixels == 0,
            "Preview coverage counters are not derived from actual available samples");
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Expected canvas test");
        const std::string_view n = argv[1];
        if (n == "translation")
            translation();
        else if (n == "holes")
            holes();
        else if (n == "gauge")
            gauge();
        else if (n == "interpolation")
            interpolation();
        else if (n == "perspective")
            perspective();
        else if (n == "invalid")
            invalid();
        else
            throw std::invalid_argument("Unknown canvas test");
        std::cout << "series_canvas." << n << " passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
