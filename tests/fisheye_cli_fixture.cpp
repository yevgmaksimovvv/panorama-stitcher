#include "panorama/codecs.hpp"
#include "panorama/fisheye_rotation.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {
// Two overlapping circular views of the same textured sphere, as in the rigid ring test.
panorama::RgbImage view(double yaw) {
    constexpr std::size_t n = 193;
    constexpr double centre = (n - 1) * .5;
    const panorama::FisheyeSensor lens({n, n}, .43 * n, panorama::FisheyeProjection::equisolid);
    panorama::RgbImage image{n, n, std::vector<std::uint8_t>(3 * n * n)};
    for (std::size_t y = 0; y < n; ++y)
        for (std::size_t x = 0; x < n; ++x) {
            if (std::hypot(x - centre, y - centre) > .45 * n)
                continue;
            const auto ray = lens.direction({double(x), double(y)}).value();
            const auto a = std::cos(yaw) * ray.x + std::sin(yaw) * ray.z;
            const auto b = ray.y;
            const auto c = std::cos(yaw) * ray.z - std::sin(yaw) * ray.x;
            const auto intensity = 130 + 35 * std::sin(71*a + 30*c) * std::sin(47*b + 53*a)
                + 30 * std::cos(115*b - 19*c) + 45 * std::cos(94*a + 27*b + 21*c) * std::sin(79*b - 18*a);
            std::fill_n(image.pixels.begin() + 3 * (y * n + x), 3, std::uint8_t(intensity));
        }
    return image;
}
} // namespace

int main(int argc, char **argv) try {
    if (argc != 2 || !std::filesystem::create_directory(argv[1]))
        throw std::runtime_error("Expected a new fixture directory");
    const std::filesystem::path dir(argv[1]);
    panorama::write_rgb_png(dir / "a.png", view(0));
    panorama::write_rgb_png(dir / "b.png", view(.18));
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
