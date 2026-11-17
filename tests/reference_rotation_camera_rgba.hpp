#pragma once
#include "native_probe_io.hpp"
#include "panorama/rotation_camera_validation.hpp"
#include <algorithm>
#include <cmath>
#include <memory>
#include <numbers>
#include <stb_image.h>
namespace verification::camera_ray_oracle {
using namespace panorama;
using namespace native_io;
struct PixelCheck {
    std::size_t directions = 0, rgba_pixels = 0, different_rgb_channels = 0;
    unsigned maximum_code_error = 0;
};
inline PixelCheck independent_coverage(const SphericalRayCoverage &map, std::span<const RgbImage> images,
                                       const fs::path &review) {
    std::size_t checked = 0;
    int w = 0, h = 0, channels = 0;
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> rgba(
        stbi_load((review / "ray-preview-covered.png").string().c_str(), &w, &h, &channels, 4),
        stbi_image_free);
    require(rgba && w == int(map.width) && h == int(map.height) && channels == 4,
            "Camera ray RGBA dimensions changed");
    const auto slots = read_rgb8(review / "ray-source-slots.png");
    require(slots.width == map.width && slots.height == map.height, "Camera source slots shape differs");
    std::vector<std::uint64_t> keys;
    for (const auto &im : images)
        keys.push_back(rgb8_fingerprint(im));
    std::array<long double, 256> lut{};
    for (unsigned i = 0; i < 256; ++i) {
        const auto s = i / 255.L;
        lut[i] = s <= .04045L ? s / 12.92L : std::pow((s + .055L) / 1.055L, 2.4L);
    }
    PixelCheck result;
    const long double pi = std::numbers::pi_v<long double>;
    for (std::size_t y = 0; y < map.height; ++y)
        for (std::size_t x = 0; x < map.width; ++x) {
            const auto lon = ((x + .5L) / map.width - .5L) * 2 * pi,
                       lat = (.5L - (y + .5L) / map.height) * pi;
            const std::array<long double, 3> d{std::cos(lat) * std::sin(lon), -std::sin(lat),
                                               std::cos(lat) * std::cos(lon)};
            std::uint16_t mask = 0;
            std::size_t owner = images.size();
            long double best = INFINITY, ox = 0, oy = 0;
            for (std::size_t f = 0; f < map.cameras.size(); ++f) {
                const auto &camera = map.cameras[f];
                const auto &r = camera.camera_to_world();
                const auto &k = camera.intrinsics();
                std::array<long double, 3> p{};
                for (unsigned a = 0; a < 3; ++a)
                    for (unsigned b = 0; b < 3; ++b)
                        p[a] += r[3 * b + a] * d[b];
                if (p[2] > 0) {
                    auto u = k.fx * p[0] / p[2], v = k.fy * p[1] / p[2];
                    if (camera.division_coefficient() != 0) {
                        // Independent long-double monotone radius bisection;
                        // neither production projection nor its quadratic inverse.
                        const long double beta = camera.division_coefficient();
                        const auto xx = std::max(std::abs(-.5L - k.cx), std::abs(k.width - .5L - k.cx));
                        const auto yy = std::max(std::abs(-.5L - k.cy), std::abs(k.height - .5L - k.cy));
                        const auto radius_squared = xx * xx + yy * yy;
                        const auto radius = std::sqrt(radius_squared), norm = std::hypot(u, v);
                        if (norm > radius / (1 + beta))
                            continue;
                        long double lo = 0, hi = radius;
                        for (unsigned iteration = 0; norm > 0 && iteration < 100; ++iteration) {
                            const auto middle = (lo + hi) / 2;
                            if (middle / (1 + beta * middle * middle / radius_squared) < norm) lo = middle;
                            else hi = middle;
                        }
                        const auto gain = norm > 0 ? (lo + hi) / (2 * norm) : 1;
                        u *= gain; v *= gain;
                    }
                    u += k.cx; v += k.cy;
                    if (u >= -.5L && v >= -.5L && u <= k.width - .5L && v <= k.height - .5L) {
                        mask |= std::uint16_t(1U << f);
                        const auto distance = std::pow((u - k.cx) / k.fx, 2) + std::pow((v - k.cy) / k.fy, 2);
                        if (distance < best || (distance == best && keys[f] < keys[owner])) {
                            best = distance;
                            owner = f;
                            ox = u;
                            oy = v;
                        }
                    }
                }
                ++checked;
            }
            require(mask == map.source_mask[y * map.width + x],
                    "Independent direct-trigonometry source ray mask differs");
            const auto p = y * map.width + x;
            require(rgba.get()[4 * p + 3] == (mask ? 255 : 0),
                    "Ray preview alpha filled a missing world direction");
            std::array<unsigned, 3> expected{};
            if (owner < images.size()) {
                const auto &im = images[owner];
                ox = std::clamp(ox, 0.L, static_cast<long double>(im.width - 1));
                oy = std::clamp(oy, 0.L, static_cast<long double>(im.height - 1));
                const auto ax = std::size_t(ox), ay = std::size_t(oy);
                const auto dx = ox - ax, dy = oy - ay;
                for (unsigned c = 0; c < 3; ++c) {
                    long double value = 0;
                    for (unsigned yy = 0; yy < 2; ++yy)
                        for (unsigned xx = 0; xx < 2; ++xx)
                            value += (xx ? dx : 1 - dx) * (yy ? dy : 1 - dy) *
                                     lut[im.pixels[3 * (std::min(ay + yy, im.height - 1) * im.width +
                                                        std::min(ax + xx, im.width - 1)) +
                                                   c]];
                    const auto s =
                        value <= .0031308L ? 12.92L * value : 1.055L * std::pow(value, 1 / 2.4L) - .055L;
                    expected[c] = unsigned(std::lround(255 * std::clamp(s, 0.L, 1.L)));
                }
            }
            for (unsigned c = 0; c < 3; ++c) {
                require(slots.pixels[3 * p + c] == (owner < images.size() ? owner + 1 : 0),
                        "Independent camera preview source owner differs");
                const auto code = rgba.get()[4 * p + c];
                const auto error = unsigned(std::abs(int(code) - int(expected[c])));
                result.maximum_code_error = std::max(result.maximum_code_error, error);
                result.different_rgb_channels += error != 0;
            }
            ++result.rgba_pixels;
        }
    result.directions = checked;
    require(result.maximum_code_error <= 1,
            "Independent direct ray, source ownership and linear RGB reference refutes rendered RGBA");
    return result;
}

} // namespace verification::camera_ray_oracle
