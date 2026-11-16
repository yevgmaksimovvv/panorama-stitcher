#include "pair_support.hpp"
#include "panorama/codecs.hpp"
#include <filesystem>
#include <iostream>
#include <stdexcept>
int main(int argc, char **argv) {
    try {
        if (argc != 3) throw std::invalid_argument("Usage: panorama_convert_ppm INPUT.ppm NEW_OUTPUT.png");
        const std::filesystem::path output(argv[2]);
        if (std::filesystem::exists(output)) throw std::invalid_argument("Conversion output must be new");
        const auto original = verification::read_ppm(argv[1]);
        panorama::write_rgb_png(output, original);
        const auto decoded = panorama::read_rgb8(output);
        if (decoded.width != original.width || decoded.height != original.height || decoded.pixels != original.pixels)
            throw std::runtime_error("PPM to PNG conversion changed original RGB samples");
        std::cout << output << ' ' << decoded.width << 'x' << decoded.height
                  << " every RGB sample preserved\n";
    } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
