#include "panorama/codecs.hpp"
#include "panorama/spherical_view_manifest.hpp"

#include <filesystem>
#include <iostream>
#include <stdexcept>

int main(int argc, char **argv) try {
    if (argc != 2 || !std::filesystem::create_directories(argv[1]))
        throw std::runtime_error("Expected a new result directory");
    const std::filesystem::path dir(argv[1]);
    constexpr std::size_t w = 1024, h = w/2;
    panorama::RgbImage image{w, h, std::vector<std::uint8_t>(3*w*h)};
    // A reader that guesses panorama.png instead of following the manifest gets black.
    panorama::write_rgb_png(dir / "panorama.png", image);
    panorama::write_rgb_png(dir / "floor-preview-inferred.png", image);
    for (std::size_t y = 0; y < h; ++y)
        for (std::size_t x = 0; x < w; ++x) {
            const auto offset = 3*(y*w+x);
            image.pixels[offset] = x/4;
            image.pixels[offset+1] = y/2;
            image.pixels[offset+2] = (x/32 + y/32) % 2 ? 200 : 80;
        }
    panorama::write_rgb_png(dir / "floor-preview.png", image);
    panorama::write_spherical_view_manifest(dir, "floor-preview");
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
