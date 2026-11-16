#pragma once
#include "panorama/geometry.hpp"
#include "reference_native_area.hpp"

namespace verification::area_oracle {
// Pixel-first projective oracle: direct long-double rational evaluation of
// the OWNED H, then supporting-line intersections/hull against output boxes.
// No production model, footprint carrier, inverse, clipping or sweep calls.
inline panorama::NativeAreaRaster projective_raster(const panorama::RgbImage &im,
                                                    const panorama::Homography &input,
                                                    panorama::NativeAreaRegion region,
                                                    std::span<const std::uint8_t> selected,
                                                    const FragmentObserver &observer = {}) {
    const auto w = region.width, h = region.height;
    if (selected.size() != w * h)
        throw std::invalid_argument("Projective oracle mask differs");
    std::array<long double, 9> matrix{};
    long double scale = 0;
    for (auto v : input)
        scale = std::max(scale, std::abs(static_cast<long double>(v)));
    if (!scale)
        throw std::invalid_argument("Zero reference homography");
    for (unsigned i = 0; i < 9; ++i)
        matrix[i] = input[i] / scale;
    const auto project = [&](long double x, long double y) {
        const auto z = matrix[6] * x + matrix[7] * y + matrix[8];
        if (!z)
            throw std::runtime_error("Projective reference crosses horizon");
        return P{(matrix[0] * x + matrix[1] * y + matrix[2]) / z,
                 (matrix[3] * x + matrix[4] * y + matrix[5]) / z};
    };
    panorama::NativeAreaRaster out;
    out.region = region;
    out.coverage.resize(w * h);
    out.linear_integral.resize(w * h);
    std::vector<std::uint32_t> prefix((w + 1) * (h + 1));
    for (std::size_t y = 0; y < h; ++y)
        for (std::size_t x = 0; x < w; ++x)
            prefix[(y + 1) * (w + 1) + x + 1] = selected[y * w + x] + prefix[(y + 1) * (w + 1) + x] +
                                                prefix[y * (w + 1) + x + 1] - prefix[y * (w + 1) + x];
    std::array<long double, 256> lut{};
    for (unsigned i = 0; i < 256; ++i) {
        const auto v = i / 255.L;
        lut[i] = v <= .04045L ? v / 12.92L : std::pow((v + .055L) / 1.055L, 2.4L);
    }
    for (std::size_t y = 0; y < im.height; ++y)
        for (std::size_t x = 0; x < im.width; ++x) {
            std::array<P, 4> quad{{project(x - .5L, y - .5L), project(x + .5L, y - .5L),
                                   project(x + .5L, y + .5L), project(x - .5L, y + .5L)}};
            if (cross(sub(quad[1], quad[0]), sub(quad[2], quad[1])) < 0)
                std::reverse(quad.begin(), quad.end());
            long double lx = quad[0].x, rx = lx, ty = quad[0].y, by = ty;
            for (auto p : quad) {
                lx = std::min(lx, p.x);
                rx = std::max(rx, p.x);
                ty = std::min(ty, p.y);
                by = std::max(by, p.y);
            }
            const auto ax = std::size_t(
                           std::clamp(std::floor(lx - region.x + .5L) - 1, 0.L, static_cast<long double>(w))),
                       bx = std::size_t(
                           std::clamp(std::ceil(rx - region.x + .5L) + 1, 0.L, static_cast<long double>(w))),
                       ay = std::size_t(
                           std::clamp(std::floor(ty - region.y + .5L) - 1, 0.L, static_cast<long double>(h))),
                       yy = std::size_t(
                           std::clamp(std::ceil(by - region.y + .5L) + 1, 0.L, static_cast<long double>(h)));
            if (ax == bx || ay == yy ||
                prefix[yy * (w + 1) + bx] + prefix[ay * (w + 1) + ax] - prefix[yy * (w + 1) + ax] -
                        prefix[ay * (w + 1) + bx] ==
                    0)
                continue;
            std::array<long double, 3> rgb{};
            for (unsigned c = 0; c < 3; ++c)
                rgb[c] = lut[im.pixels[3 * (y * im.width + x) + c]];
            for (std::size_t py = ay; py < yy; ++py)
                for (std::size_t px = ax; px < bx; ++px) {
                    const auto p = py * w + px;
                    if (!selected[p])
                        continue;
                    const auto mass = intersection_area(quad, region.x + px, region.y + py);
                    if (mass < 0)
                        throw std::runtime_error("Projective oracle intersection lost orientation");
                    out.coverage[p] += double(mass);
                    for (unsigned c = 0; c < 3; ++c)
                        out.linear_integral[p][c] += double(mass * rgb[c]);
                    if (observer && mass > 0) {
                        auto local = quad;
                        for (auto &q : local) {
                            q.x -= static_cast<long double>(region.x) + px;
                            q.y -= static_cast<long double>(region.y) + py;
                        }
                        observer(p, y * im.width + x, local, rgb);
                    }
                }
        }
    return out;
}
} // namespace verification::area_oracle
