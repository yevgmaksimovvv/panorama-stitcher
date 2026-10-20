#include "panorama/object_visualization.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
namespace panorama {
namespace {
using Colour = std::array<std::uint8_t, 3>;
std::array<std::uint8_t, 7> glyph(char c) {
    constexpr std::array<std::array<std::uint8_t, 7>, 26> letters{
        {{14, 17, 17, 31, 17, 17, 17}, {30, 17, 17, 30, 17, 17, 30}, {14, 17, 16, 16, 16, 17, 14},
         {30, 17, 17, 17, 17, 17, 30}, {31, 16, 16, 30, 16, 16, 31}, {31, 16, 16, 30, 16, 16, 16},
         {14, 17, 16, 23, 17, 17, 15}, {17, 17, 17, 31, 17, 17, 17}, {14, 4, 4, 4, 4, 4, 14},
         {7, 2, 2, 2, 18, 18, 12},     {17, 18, 20, 24, 20, 18, 17}, {16, 16, 16, 16, 16, 16, 31},
         {17, 27, 21, 21, 17, 17, 17}, {17, 25, 21, 19, 17, 17, 17}, {14, 17, 17, 17, 17, 17, 14},
         {30, 17, 17, 30, 16, 16, 16}, {14, 17, 17, 17, 21, 18, 13}, {30, 17, 17, 30, 20, 18, 17},
         {15, 16, 16, 14, 1, 1, 30},   {31, 4, 4, 4, 4, 4, 4},       {17, 17, 17, 17, 17, 17, 14},
         {17, 17, 17, 17, 17, 10, 4},  {17, 17, 17, 21, 21, 27, 17}, {17, 17, 10, 4, 10, 17, 17},
         {17, 17, 10, 4, 4, 4, 4},     {31, 1, 2, 4, 8, 16, 31}}};
    constexpr std::array<std::array<std::uint8_t, 7>, 10> digits{{{14, 17, 19, 21, 25, 17, 14},
                                                                  {4, 12, 4, 4, 4, 4, 14},
                                                                  {14, 17, 1, 2, 4, 8, 31},
                                                                  {30, 1, 1, 14, 1, 1, 30},
                                                                  {2, 6, 10, 18, 31, 2, 2},
                                                                  {31, 16, 16, 30, 1, 1, 30},
                                                                  {14, 16, 16, 30, 17, 17, 14},
                                                                  {31, 1, 2, 4, 8, 8, 8},
                                                                  {14, 17, 17, 14, 17, 17, 14},
                                                                  {14, 17, 17, 15, 1, 1, 14}}};
    if (c >= 'A' && c <= 'Z')
        return letters[c - 'A'];
    if (c >= '0' && c <= '9')
        return digits[c - '0'];
    if (c == '.')
        return {0, 0, 0, 0, 0, 6, 6};
    if (c == '-')
        return {0, 0, 0, 31, 0, 0, 0};
    return {};
}
void pixel(RgbImage &image, long long x, long long y, Colour c) {
    if (x < 0 || y < 0 || x >= static_cast<long long>(image.width) || y >= static_cast<long long>(image.height))
        return;
    const auto i = static_cast<std::size_t>(y) * image.width + static_cast<std::size_t>(x);
    for (std::size_t k = 0; k < 3; ++k)
        image.pixels[3 * i + k] = c[k];
}
void text(RgbImage &image, long long x, long long y, std::string_view value, Colour c) {
    for (std::size_t i = 0; i < value.size(); ++i) {
        const auto rows = glyph(static_cast<char>(std::toupper(static_cast<unsigned char>(value[i]))));
        for (int yy = 0; yy < 7; ++yy)
            for (int xx = 0; xx < 5; ++xx)
                if (rows[yy] & (1u << (4 - xx)))
                    pixel(image, x + 6 * i + xx, y + yy, c);
    }
}
Colour colour(std::size_t id) {
    const double h = std::fmod(id * .618033988749895, 1.) * 6, x = 1 - std::abs(std::fmod(h, 2.) - 1);
    std::array<double, 3> rgb{};
    switch (static_cast<int>(h)) {
    case 0:
        rgb = {1, x, 0};
        break;
    case 1:
        rgb = {x, 1, 0};
        break;
    case 2:
        rgb = {0, 1, x};
        break;
    case 3:
        rgb = {0, x, 1};
        break;
    case 4:
        rgb = {x, 0, 1};
        break;
    default:
        rgb = {1, 0, x};
    }
    return {static_cast<std::uint8_t>(60 + 195 * rgb[0]), static_cast<std::uint8_t>(60 + 195 * rgb[1]),
            static_cast<std::uint8_t>(60 + 195 * rgb[2])};
}
void validate(const RgbImage &image) {
    if (checked_area(image.width, image.height) > 8'000'000 || image.pixels.size() != 3 * image.width * image.height)
        throw std::invalid_argument("Invalid object rendering image");
}
template <class F> void mask_pixels(const RgbImage &image, const ObjectMask &m, F visitor) {
    if (!m.width || !m.height || !m.step || m.width > 240000 / m.height || m.foreground.size() != m.width * m.height ||
        m.step > 1000)
        throw std::invalid_argument("Invalid object mask rendering dimensions");
    for (std::size_t y = 0; y < m.height; ++y)
        for (std::size_t x = 0; x < m.width; ++x)
            if (m.foreground[y * m.width + x]) {
                const auto i = y * m.width + x;
                bool boundary = !x || !y || x + 1 == m.width || y + 1 == m.height;
                if (!boundary)
                    for (auto j : {i - 1, i + 1, i - m.width, i + m.width})
                        boundary = boundary || !m.foreground[j];
                for (std::size_t yy = 0; yy < m.step; ++yy)
                    for (std::size_t xx = 0; xx < m.step; ++xx) {
                        const auto px = m.origin_x + x * m.step + xx, py = m.origin_y + y * m.step + yy;
                        if (px < image.width && py < image.height)
                            visitor(px, py, boundary);
                    }
            }
}
} // namespace
RgbImage object_mask_coverage(const RgbImage &image, const ObjectMask &mask) {
    validate(image);
    RgbImage out{image.width, image.height, std::vector<std::uint8_t>(image.pixels.size())};
    if (mask.supported)
        mask_pixels(image, mask, [&](auto x, auto y, bool) {
            for (int k = 0; k < 3; ++k)
                out.pixels[3 * (y * image.width + x) + k] = 255;
        });
    return out;
}
RgbImage object_overlay(const RgbImage &image, std::span<const ObjectDetection> detections,
                        std::span<const ObjectMask> masks) {
    validate(image);
    if (detections.size() > 1000 || (!masks.empty() && masks.size() != detections.size()))
        throw std::invalid_argument("Object rendering count mismatch");
    auto out = image;
    for (std::size_t id = 0; id < detections.size(); ++id) {
        const auto &d = detections[id];
        if (!d.category || d.category >= object_classes.size() || !std::isfinite(d.score) || d.box.left < 0 ||
            d.box.top < 0 || d.box.right > image.width || d.box.bottom > image.height || d.box.right <= d.box.left ||
            d.box.bottom <= d.box.top)
            throw std::invalid_argument("Invalid object rendering detection");
        const auto c = colour(id + 1);
        if (!masks.empty() && masks[id].supported)
            mask_pixels(out, masks[id], [&](auto x, auto y, bool boundary) {
                const auto i = y * image.width + x;
                for (std::size_t k = 0; k < 3; ++k)
                    out.pixels[3 * i + k] =
                        boundary ? c[k] : static_cast<std::uint8_t>(.78 * out.pixels[3 * i + k] + .22 * c[k]);
            });
        const auto x0 = std::llround(d.box.left), y0 = std::llround(d.box.top), x1 = std::llround(d.box.right) - 1,
                   y1 = std::llround(d.box.bottom) - 1;
        for (auto x = x0; x <= x1; ++x) {
            pixel(out, x, y0, c);
            pixel(out, x, y1, c);
        }
        for (auto y = y0; y <= y1; ++y) {
            pixel(out, x0, y, c);
            pixel(out, x1, y, c);
        }
        std::ostringstream label;
        label << id + 1 << ' ' << object_classes[d.category] << ' ' << std::fixed << std::setprecision(2) << d.score;
        const auto value = label.str();
        const auto lx = std::max(0LL, std::min(x0, static_cast<long long>(image.width) -
                                                       static_cast<long long>(value.size() * 6 + 4))),
                   ly = std::max(0LL, y0 - 11);
        for (long long y = ly; y < ly + 10; ++y)
            for (long long x = lx; x < lx + static_cast<long long>(value.size() * 6 + 4); ++x)
                pixel(out, x, y, {15, 20, 25});
        text(out, lx + 2, ly + 1, value, c);
    }
    return out;
}
} // namespace panorama
