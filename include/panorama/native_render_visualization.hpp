#pragma once
#include "panorama/native_render.hpp"
#include <filesystem>
namespace panorama {
// Native PRIMARY-ONLY diagnostic artifacts. Never exports a final-panorama
// permission; full float/coverage/source provenance remains beside exact crop.
void write_native_primary(const std::filesystem::path &root, const NativePrimaryComposition &result);
} // namespace panorama
