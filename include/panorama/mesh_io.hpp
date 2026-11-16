#pragma once
#include "panorama/inverse_mesh.hpp"
#include <filesystem>
namespace panorama {
// Exact finite double parameters and original image dimensions, not a cached
// success bit. Importers must recompute the whole-map certificates.
void write_source_meshes(const std::filesystem::path &output, std::span<const ForwardSourceMesh> meshes);
} // namespace panorama
