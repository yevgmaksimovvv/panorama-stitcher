#include "panorama/resampling.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>

namespace {
using namespace panorama;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
    bool refused = false;
    try {
        f();
    } catch (const std::exception &) {
        refused = true;
    }
    require(refused, "Invalid area resampling request accepted");
}
long double decode(unsigned code) {
    const auto x = code / 255.L;
    return x <= .04045L ? x / 12.92L : std::pow((x + .055L) / 1.055L, 2.4L);
}
unsigned encode(long double x) {
    return unsigned(std::llround(255 * (x <= .0031308L ? 12.92L * x : 1.055L * std::pow(x, 1 / 2.4L) - .055L)));
}
void oracle() {
    std::mt19937_64 random(471829);
    for (std::size_t trial = 0; trial < 160; ++trial) {
        const auto width = std::size_t(1 + random() % 41), height = std::size_t(1 + random() % 37);
        RgbImage image{width, height, std::vector<std::uint8_t>(3 * width * height)};
        for (auto &v : image.pixels)
            v = std::uint8_t(random() % 256);
        const auto maximum = std::size_t(1 + random() % (width * height));
        const auto original = image.pixels;
        const auto working = prepare_working_rgb(image, maximum);
        const auto &w = working.image;
        require(w.width * w.height <= maximum && w.width <= width && w.height <= height && image.pixels == original,
                "Working image exceeded budget, upsampled or modified the original");
        for (std::size_t y = 0; y < w.height; ++y)
            for (std::size_t x = 0; x < w.width; ++x)
                for (std::size_t c = 0; c < 3; ++c) {
                    // Independent exhaustive cell intersection, intentionally neither
                    // the production scan bounds nor its precomputed sRGB lookup.
                    const long double left = (long double)x * width / w.width,
                                      right = (long double)(x + 1) * width / w.width;
                    const long double top = (long double)y * height / w.height,
                                      bottom = (long double)(y + 1) * height / w.height;
                    long double sum = 0;
                    for (std::size_t yy = 0; yy < height; ++yy)
                        for (std::size_t xx = 0; xx < width; ++xx) {
                            const auto wx =
                                std::max(0.L, std::min(right, (long double)xx + 1) - std::max(left, (long double)xx));
                            const auto wy =
                                std::max(0.L, std::min(bottom, (long double)yy + 1) - std::max(top, (long double)yy));
                            if (wx > 0 && wy > 0)
                                sum += wx * wy * decode(image.pixels[3 * (yy * width + xx) + c]);
                        }
                    const auto expected = encode(sum / ((right - left) * (bottom - top)));
                    require(std::abs(int(expected) - int(w.pixels[3 * (y * w.width + x) + c])) <= 1,
                            "Area resampling differs from exhaustive original-cell linear-radiance oracle");
                }
    }
}
void gamma() {
    RgbImage image{2, 2, {0, 0, 0, 255, 255, 255, 0, 0, 0, 255, 255, 255}};
    const auto w = prepare_working_rgb(image, 1);
    require(w.image.width == 1 && w.image.height == 1 && w.image.pixels == std::vector<std::uint8_t>{188, 188, 188},
            "Area resampling averaged gamma RGB8 instead of linear radiance");
    RgbImage line{1000, 1, std::vector<std::uint8_t>(3000)};
    for (std::size_t x = 0; x < 1000; ++x)
        for (std::size_t c = 0; c < 3; ++c)
            line.pixels[3 * x + c] = x % 2 ? 255 : 0;
    require(prepare_working_rgb(line, 1).image.pixels == std::vector<std::uint8_t>{188, 188, 188},
            "Thin original support was cropped to satisfy a pixel budget");
}
void coordinates() {
    RgbImage image{117, 83, std::vector<std::uint8_t>(3 * 117 * 83, 137)};
    const auto w = prepare_working_rgb(image, 1000);
    const auto inverse = invert_homography(w.original_to_working);
    require(bool(inverse), "Working-image scale is not invertible");
    for (std::size_t y = 0; y < w.image.height; ++y)
        for (std::size_t x = 0; x < w.image.width; ++x) {
            const auto p = project(*inverse, {double(x), double(y)});
            require(p && std::abs(p->x - ((x + .5) * image.width / w.image.width - .5)) < 1e-12 &&
                        std::abs(p->y - ((y + .5) * image.height / w.image.height - .5)) < 1e-12,
                    "Original/working coordinate conversion lost half-pixel centres");
        }
    require(std::all_of(w.image.pixels.begin(), w.image.pixels.end(), [](auto v) { return v == 137; }),
            "Constant original radiance changed");
    const auto identical = prepare_working_rgb(image, image.width * image.height);
    require(identical.image.pixels == image.pixels && identical.original_to_working == identity_homography,
            "Unnecessary resampling changed an in-budget original");
}
void invalid() {
    RgbImage image{2, 2, std::vector<std::uint8_t>(12)};
    rejects([&] { prepare_working_rgb(image, 0); });
    rejects([&] { prepare_working_rgb(image, 8000001); });
    image.pixels.clear();
    rejects([&] { prepare_working_rgb(image, 1); });
    rejects([] { prepare_working_rgb({100000, 100000, {}}, 1); });
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Supply an area-resampling test group");
        const std::string_view name(argv[1]);
        if (name == "oracle")
            oracle();
        else if (name == "gamma")
            gamma();
        else if (name == "coordinates")
            coordinates();
        else if (name == "invalid")
            invalid();
        else
            throw std::invalid_argument("Unknown area-resampling test");
        std::cout << "PASS " << name << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
