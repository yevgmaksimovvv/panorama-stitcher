#include "panorama/registration.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace panorama {
RegistrationViews registration_views_mapping(const RgbImage &a, const RgbImage &b,
                                             const std::function<std::optional<Point2d>(Point2d)> &mapping) {
    const auto aa = checked_area(a.width, a.height), ba = checked_area(b.width, b.height);
    if (aa > 8'000'000 || ba > 8'000'000 || a.pixels.size() != 3 * aa || b.pixels.size() != 3 * ba)
        throw std::invalid_argument("Invalid registration image buffer/budget");
    if (!mapping)
        throw std::invalid_argument("Registration mapping is unavailable");
    const auto blank = [&] { return RgbImage{b.width, b.height, std::vector<std::uint8_t>(3 * ba)}; };
    RegistrationViews out{blank(), blank(), blank(), blank(), FloatImage(b.width, b.height)};
    std::vector<float> linear(3 * aa);
    for (std::size_t i = 0; i < linear.size(); ++i)
        linear[i] = static_cast<float>(srgb_to_linear(a.pixels[i] / 255.0));
    const auto byte = [](double v) { return static_cast<std::uint8_t>(std::lround(255 * std::clamp(v, 0.0, 1.0))); };
    for (std::size_t y = 0; y < b.height; ++y)
        for (std::size_t x = 0; x < b.width; ++x) {
            const auto index = y * b.width + x;
            const auto p = mapping({double(x), double(y)});
            const bool covered = p && p->x >= 0 && p->y >= 0 && p->x <= a.width - 1 && p->y <= a.height - 1;
            if (!covered) {
                for (std::size_t c = 0; c < 3; ++c)
                    out.checkerboard.pixels[3 * index + c] = out.overlay.pixels[3 * index + c] =
                        b.pixels[3 * index + c];
                continue;
            }
            ++out.overlap_pixels;
            const auto ix = static_cast<std::size_t>(p->x), iy = static_cast<std::size_t>(p->y),
                       jx = std::min(ix + 1, a.width - 1), jy = std::min(iy + 1, a.height - 1);
            const double u = p->x - ix, v = p->y - iy;
            std::array<double, 3> from{}, to{};
            for (std::size_t c = 0; c < 3; ++c) {
                // Nested lerp preserves constants and convex bounds exactly;
                // four independently rounded products can exceed white by an
                // ulp. Do not hide this with a relaxed colour-range validator.
                from[c] = std::lerp(std::lerp(double(linear[3 * (iy * a.width + ix) + c]),
                                               double(linear[3 * (iy * a.width + jx) + c]), u),
                                    std::lerp(double(linear[3 * (jy * a.width + ix) + c]),
                                               double(linear[3 * (jy * a.width + jx) + c]), u), v);
                to[c] = srgb_to_linear(b.pixels[3 * index + c] / 255.0);
                out.checkerboard.pixels[3 * index + c] =
                    (x / 32 + y / 32) % 2 ? byte(linear_to_srgb(from[c])) : b.pixels[3 * index + c];
                out.overlay.pixels[3 * index + c] = byte(linear_to_srgb(.5 * (from[c] + to[c])));
                out.coverage.pixels[3 * index + c] = 255;
            }
            const double delta =
                std::abs(.2126 * (from[0] - to[0]) + .7152 * (from[1] - to[1]) + .0722 * (from[2] - to[2]));
            out.linear_luminance_difference.pixels()[index] = static_cast<float>(delta);
            for (std::size_t c = 0; c < 3; ++c)
                out.difference.pixels[3 * index + c] = byte(4 * delta);
        }
    return out;
}
RegistrationViews registration_views(const RgbImage &a, const RgbImage &b, const Homography &h) {
    const auto inverse = invert_homography(h);
    if (!inverse)
        throw std::invalid_argument("Registration matrix is singular");
    return registration_views_mapping(a, b, [inverse](Point2d p) { return project(*inverse, p); });
}
} // namespace panorama
