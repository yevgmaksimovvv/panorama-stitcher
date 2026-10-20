#pragma once
#include "panorama/codecs.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <stdexcept>
#include <string>
namespace panorama::detail::raster {
using Colour = std::array<std::uint8_t, 3>;
inline constexpr Colour ink{25, 36, 48}, muted{75, 88, 102}, paper{238, 242, 246}, white{255, 255, 255},
    blue{24, 93, 159};

// Small built-in 5x7 bitmap alphabet. No platform fonts, GUI toolkit or external renderer.
inline std::array<unsigned char, 7> glyph(char c) {
    switch (static_cast<char>(std::toupper(static_cast<unsigned char>(c)))) {
    case 'A':
        return {14, 17, 17, 31, 17, 17, 17};
    case 'B':
        return {30, 17, 17, 30, 17, 17, 30};
    case 'C':
        return {14, 17, 16, 16, 16, 17, 14};
    case 'D':
        return {30, 17, 17, 17, 17, 17, 30};
    case 'E':
        return {31, 16, 16, 30, 16, 16, 31};
    case 'F':
        return {31, 16, 16, 30, 16, 16, 16};
    case 'G':
        return {14, 17, 16, 23, 17, 17, 15};
    case 'H':
        return {17, 17, 17, 31, 17, 17, 17};
    case 'I':
        return {14, 4, 4, 4, 4, 4, 14};
    case 'J':
        return {7, 2, 2, 2, 18, 18, 12};
    case 'K':
        return {17, 18, 20, 24, 20, 18, 17};
    case 'L':
        return {16, 16, 16, 16, 16, 16, 31};
    case 'M':
        return {17, 27, 21, 21, 17, 17, 17};
    case 'N':
        return {17, 25, 21, 19, 17, 17, 17};
    case 'O':
        return {14, 17, 17, 17, 17, 17, 14};
    case 'P':
        return {30, 17, 17, 30, 16, 16, 16};
    case 'Q':
        return {14, 17, 17, 17, 21, 18, 13};
    case 'R':
        return {30, 17, 17, 30, 20, 18, 17};
    case 'S':
        return {15, 16, 16, 14, 1, 1, 30};
    case 'T':
        return {31, 4, 4, 4, 4, 4, 4};
    case 'U':
        return {17, 17, 17, 17, 17, 17, 14};
    case 'V':
        return {17, 17, 17, 17, 17, 10, 4};
    case 'W':
        return {17, 17, 17, 21, 21, 21, 10};
    case 'X':
        return {17, 17, 10, 4, 10, 17, 17};
    case 'Y':
        return {17, 17, 10, 4, 4, 4, 4};
    case 'Z':
        return {31, 1, 2, 4, 8, 16, 31};
    case '0':
        return {14, 17, 19, 21, 25, 17, 14};
    case '1':
        return {4, 12, 4, 4, 4, 4, 14};
    case '2':
        return {14, 17, 1, 2, 4, 8, 31};
    case '3':
        return {30, 1, 1, 14, 1, 1, 30};
    case '4':
        return {2, 6, 10, 18, 31, 2, 2};
    case '5':
        return {31, 16, 16, 30, 1, 1, 30};
    case '6':
        return {14, 16, 16, 30, 17, 17, 14};
    case '7':
        return {31, 1, 2, 4, 8, 8, 8};
    case '8':
        return {14, 17, 17, 14, 17, 17, 14};
    case '9':
        return {14, 17, 17, 15, 1, 1, 14};
    case '/':
        return {1, 1, 2, 4, 8, 16, 16};
    case '-':
        return {0, 0, 0, 31, 0, 0, 0};
    case '+':
        return {0, 4, 4, 31, 4, 4, 0};
    case '.':
        return {0, 0, 0, 0, 0, 12, 12};
    case ',':
        return {0, 0, 0, 0, 0, 4, 8};
    case ':':
        return {0, 12, 12, 0, 12, 12, 0};
    case '=':
        return {0, 0, 31, 0, 31, 0, 0};
    case '<':
        return {2, 4, 8, 16, 8, 4, 2};
    case '>':
        return {8, 4, 2, 1, 2, 4, 8};
    case '(':
        return {2, 4, 8, 8, 8, 4, 2};
    case ')':
        return {8, 4, 2, 2, 2, 4, 8};
    case ' ':
        return {};
    default:
        throw std::invalid_argument("Unsupported evidence label character");
    }
}

struct Canvas {
    panorama::RgbImage image;
    Canvas(std::size_t w, std::size_t h) : image{w, h, std::vector<std::uint8_t>(w * h * 3)} {
        rectangle(0, 0, w, h, paper);
    }
    void rectangle(std::size_t x, std::size_t y, std::size_t w, std::size_t h, Colour c) {
        if (x > image.width || w > image.width - x || y > image.height || h > image.height - y)
            throw std::out_of_range("Evidence rectangle clipped");
        for (std::size_t yy = y; yy < y + h; ++yy)
            for (std::size_t xx = x; xx < x + w; ++xx)
                std::copy(c.begin(), c.end(),
                          image.pixels.begin() + static_cast<std::ptrdiff_t>(3 * (yy * image.width + xx)));
    }
    void text(std::size_t x, std::size_t y, std::string_view label, std::size_t scale = 2, Colour c = ink) {
        if (x > image.width || label.size() * 6 * scale > image.width - x || y > image.height ||
            7 * scale > image.height - y)
            throw std::out_of_range("Evidence label clipped: " + std::string(label));
        for (char ch : label) {
            const auto rows = glyph(ch);
            for (std::size_t row = 0; row < 7; ++row)
                for (std::size_t col = 0; col < 5; ++col)
                    if (rows[row] & (1U << (4 - col)))
                        rectangle(x + col * scale, y + row * scale, scale, scale, c);
            x += 6 * scale;
        }
    }
    void fit(const panorama::RgbImage &source, std::size_t x, std::size_t y, std::size_t w, std::size_t h,
             bool nearest = false) {
        if (source.width == 0 || source.height == 0 || source.pixels.size() != 3 * source.width * source.height)
            throw std::invalid_argument("Invalid evidence source");
        const double ratio = std::min(static_cast<double>(w) / source.width, static_cast<double>(h) / source.height);
        const auto dw = std::max<std::size_t>(1, static_cast<std::size_t>(source.width * ratio));
        const auto dh = std::max<std::size_t>(1, static_cast<std::size_t>(source.height * ratio));
        if (x + w > image.width || y + h > image.height)
            throw std::out_of_range("Evidence image clipped");
        x += (w - dw) / 2;
        y += (h - dh) / 2;
        for (std::size_t yy = 0; yy < dh; ++yy)
            for (std::size_t xx = 0; xx < dw; ++xx) {
                const double sx =
                    std::clamp((xx + 0.5) * source.width / dw - 0.5, 0.0, static_cast<double>(source.width - 1));
                const double sy =
                    std::clamp((yy + 0.5) * source.height / dh - 0.5, 0.0, static_cast<double>(source.height - 1));
                const auto ix = static_cast<std::size_t>(sx), iy = static_cast<std::size_t>(sy);
                const auto jx = std::min(ix + 1, source.width - 1), jy = std::min(iy + 1, source.height - 1);
                for (std::size_t channel = 0; channel < 3; ++channel) {
                    const auto sample = [&](std::size_t px, std::size_t py) {
                        return source.pixels[3 * (py * source.width + px) + channel];
                    };
                    double v;
                    if (nearest)
                        v = sample(std::min(static_cast<std::size_t>(sx + 0.5), source.width - 1),
                                   std::min(static_cast<std::size_t>(sy + 0.5), source.height - 1));
                    else
                        v = (1 - (sy - iy)) * ((1 - (sx - ix)) * sample(ix, iy) + (sx - ix) * sample(jx, iy)) +
                            (sy - iy) * ((1 - (sx - ix)) * sample(ix, jy) + (sx - ix) * sample(jx, jy));
                    image.pixels[3 * ((y + yy) * image.width + x + xx) + channel] =
                        static_cast<std::uint8_t>(std::lround(v));
                }
            }
    }
    void save(const std::filesystem::path &path) const { panorama::write_rgb_png(path, image); }
};

} // namespace panorama::detail::raster
