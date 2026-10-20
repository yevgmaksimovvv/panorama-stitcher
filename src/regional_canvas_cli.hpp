#pragma once
#include "panorama/regional_canvas.hpp"
#include <filesystem>
namespace panorama {
void write_regional_canvas(const std::filesystem::path &root, const RgbImage &source, const RegionalCanvas &canvas);
}
