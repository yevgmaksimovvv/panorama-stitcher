#include <opencv2/cvconfig.h>
#if !defined(HAVE_TIFF) || !defined(HAVE_JPEG)
#error "panorama_cube_tiles requires OpenCV built with TIFF and JPEG support"
#endif

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <array>
#include <filesystem>
#include <iostream>
#include <iterator>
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
    constexpr int fullSide = tileSide << (levels - 1);
    std::array<cv::Mat, std::size(faces)> images;
    for (std::size_t i = 0; i < images.size(); ++i) {
        const auto input = fs::path(argv[1]) / ("face000" + std::to_string(i) + ".tif");
        images[i] = cv::imread(input.string(), cv::IMREAD_COLOR);
        if (images[i].size() != cv::Size(fullSide, fullSide)) {
            throw std::runtime_error("Invalid cube face " + input.string());
        }
    }

    // tiles.mjs has already created the output directory and written cubic.pto.
    const fs::path output(argv[2]);
    fs::create_directories(output);
    for (const auto& entry : fs::directory_iterator(output)) {
        if (entry.path().filename() != "cubic.pto") {
            throw std::runtime_error("Tile directory is not empty: " + output.string());
        }
    }
    for (int level = 1; level <= levels; ++level) {
        const auto directory = output / std::to_string(level);
        if (!fs::create_directory(directory)) {
            throw std::runtime_error("Tile level already exists: " + directory.string());
        }
        const int tilesPerSide = 1 << (level - 1);
        const int side = tilesPerSide * tileSide;
        for (std::size_t i = 0; i < images.size(); ++i) {
            cv::Mat face;
            cv::resize(images[i], face, cv::Size(side, side), 0, 0, cv::INTER_AREA);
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
