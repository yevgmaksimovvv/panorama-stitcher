#include "panorama/framing.hpp"
#include <algorithm>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string_view>
#include <tuple>

namespace {
using namespace panorama;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
    bool caught = false;
    try {
        f();
    } catch (const std::invalid_argument &) {
        caught = true;
    }
    require(caught, "Invalid framing input accepted");
}
std::optional<PixelRectangle> oracle(std::size_t w, std::size_t h, std::span<const std::uint8_t> mask) {
    std::optional<PixelRectangle> best;
    const auto key = [](const PixelRectangle &r) {
        return std::tuple{r.width * r.height, r.width, -std::ptrdiff_t(r.y), -std::ptrdiff_t(r.x)};
    };
    for (std::size_t y = 0; y < h; ++y)
        for (std::size_t x = 0; x < w; ++x)
            for (std::size_t bottom = y + 1; bottom <= h; ++bottom)
                for (std::size_t right = x + 1; right <= w; ++right) {
                    bool valid = true;
                    for (auto yy = y; yy < bottom && valid; ++yy)
                        for (auto xx = x; xx < right; ++xx)
                            if (!mask[yy * w + xx]) {
                                valid = false;
                                break;
                            }
                    const PixelRectangle candidate{x, y, right - x, bottom - y};
                    if (valid && (!best || key(candidate) > key(*best)))
                        best = candidate;
                }
    return best;
}
void exhaustive() {
    constexpr std::size_t w = 4, h = 3;
    std::vector<std::uint8_t> mask(w * h);
    for (unsigned bits = 0; bits < (1U << (w * h)); ++bits) {
        for (std::size_t p = 0; p < mask.size(); ++p)
            mask[p] = std::uint8_t((bits >> p) & 1U);
        require(maximum_observed_rectangle(w, h, mask) == oracle(w, h, mask),
                "Framing differs from exhaustive all-rectangles oracle");
    }
}
void randomized() {
    std::mt19937 rng(270194);
    for (std::size_t trial = 0; trial < 300; ++trial) {
        const auto w = std::size_t(1 + rng() % 19), h = std::size_t(1 + rng() % 17);
        std::vector<std::uint8_t> mask(w * h);
        const auto density = unsigned(15 + rng() % 80);
        for (auto &value : mask)
            value = std::uint8_t(rng() % 100 < density);
        require(maximum_observed_rectangle(w, h, mask) == oracle(w, h, mask),
                "Framing omitted a better observed rectangle or selected a hole");
    }
}
void ties() {
    const std::vector<std::uint8_t> mask{1, 1, 0, 1, 1, 1, 1, 0, 1, 1};
    require(maximum_observed_rectangle(5, 2, mask) == PixelRectangle{0, 0, 2, 2},
            "Equal rectangles have unstable position ordering");
    const std::vector<std::uint8_t> wide{1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0};
    require(maximum_observed_rectangle(5, 4, wide) == PixelRectangle{0, 0, 4, 1},
            "Equal area did not prefer panorama width");
}
void crop() {
    RgbImage image{11, 9, std::vector<std::uint8_t>(11 * 9 * 3)};
    for (std::size_t p = 0; p < image.pixels.size(); ++p)
        image.pixels[p] = std::uint8_t((31 * p + 7) % 256);
    const auto before = image.pixels;
    const PixelRectangle rectangle{2, 3, 7, 5};
    const auto result = crop_rgb(image, rectangle);
    require(result.width == 7 && result.height == 5 && image.pixels == before,
            "Cropping resized or modified original RGB");
    for (std::size_t y = 0; y < 5; ++y)
        for (std::size_t x = 0; x < 7; ++x)
            for (std::size_t c = 0; c < 3; ++c)
                require(result.pixels[3 * (y * 7 + x) + c] == image.pixels[3 * ((y + 3) * 11 + x + 2) + c],
                        "Framed pixel was stretched, synthesized or shifted");
    std::fill(image.pixels.begin(), image.pixels.end(), 0);
    require(maximum_observed_rectangle(11, 9, std::vector<std::uint8_t>(99, 1)) == PixelRectangle{0, 0, 11, 9},
            "True black content was mistaken for missing coverage");
}
void invalid() {
    rejects([] { maximum_observed_rectangle(0, 1, {}); });
    rejects([] { maximum_observed_rectangle(3, 2, std::vector<std::uint8_t>(5)); });
    rejects([] { maximum_observed_rectangle(1, 1, std::vector<std::uint8_t>{255}); });
    rejects([] { maximum_observed_rectangle(32000001, 1, {}); });
    const RgbImage image{2, 2, std::vector<std::uint8_t>(12)};
    rejects([&] { crop_rgb(image, {1, 0, 2, 1}); });
    rejects([&] { crop_rgb(image, {0, 0, 0, 1}); });
    rejects([&] { crop_rgb(image, {std::numeric_limits<std::size_t>::max(), 0, 1, 1}); });
    require(!maximum_observed_rectangle(3, 2, std::vector<std::uint8_t>(6)),
            "Empty observations produced a fake frame");
}
void budget() {
    constexpr std::size_t w = 4000, h = 2000;
    require(maximum_observed_rectangle(w, h, std::vector<std::uint8_t>(w * h, 1)) == PixelRectangle{0, 0, w, h},
            "Full canvas was downsampled to frame it");
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Supply a framing test group");
        const std::string_view name(argv[1]);
        if (name == "exhaustive")
            exhaustive();
        else if (name == "random")
            randomized();
        else if (name == "ties")
            ties();
        else if (name == "crop")
            crop();
        else if (name == "invalid")
            invalid();
        else if (name == "budget")
            budget();
        else
            throw std::invalid_argument("Unknown framing group");
        std::cout << "PASS " << name << '\n';
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
