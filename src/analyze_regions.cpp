#include "panorama/codecs.hpp"
#include "panorama/region_visualization.hpp"
#include <iostream>
int main(int argc, char **argv) {
    try {
        if (argc != 3) {
            std::cerr << "Usage: panorama_analyze_regions INPUT.png NEW_OUTPUT_DIR\n";
            return 2;
        }
        const std::filesystem::path out = argv[2];
        if (std::filesystem::exists(out) && !std::filesystem::is_empty(out))
            throw std::invalid_argument("Output must be new or empty");
        const auto image = panorama::read_rgb8(argv[1], 8'000'000);
        const auto result = panorama::analyze_regions(image);
        panorama::write_region_analysis(out, image, result);
        std::cout << result.map.regions.size() << " regions, " << result.contours.chains.size()
                  << " contour chains; no semantic classes\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "panorama_analyze_regions: " << e.what() << '\n';
        return 2;
    }
}
