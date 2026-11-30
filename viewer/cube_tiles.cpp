#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

int main(int argc, char** argv) try {
    if (argc != 3) {
        throw std::invalid_argument("Usage: panorama_cube_tiles NONA_DIRECTORY TILE_DIRECTORY");
    }
    constexpr char faces[] = {'f', 'b', 'u', 'd', 'l', 'r'};
    constexpr int tileSide = 512;
    constexpr int levels = 3;
    for (int i = 0; i < 6; ++i) {
        const auto input = fs::path(argv[1]) / ("face000" + std::to_string(i) + ".tif");
        const auto fullFace = cv::imread(input.string(), cv::IMREAD_COLOR);
        const int fullSide = tileSide << (levels - 1);
        if (fullFace.size() != cv::Size(fullSide, fullSide)) {
            throw std::runtime_error("Invalid cube face " + input.string());
        }
        for (int level = 1; level <= levels; ++level) {
            const auto directory = fs::path(argv[2]) / std::to_string(level);
            fs::create_directories(directory);
            const int tilesPerSide = 1 << (level - 1);
            const int side = tilesPerSide * tileSide;
            cv::Mat face;
            cv::resize(fullFace, face, cv::Size(side, side), 0, 0, cv::INTER_AREA);
            for (int y = 0; y < tilesPerSide; ++y) {
                for (int x = 0; x < tilesPerSide; ++x) {
                    const std::string name = faces[i] + std::to_string(y) + "_" +
                                             std::to_string(x) + ".jpg";
                    const auto tile = face(cv::Rect(x * tileSide, y * tileSide, tileSide, tileSide));
                    if (!cv::imwrite((directory / name).string(), tile, {cv::IMWRITE_JPEG_QUALITY, 92})) {
                        throw std::runtime_error("Failed to save " + name);
                    }
                }
            }
        }
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
