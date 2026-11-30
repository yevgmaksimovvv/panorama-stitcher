#pragma once

#include "panorama/native_image_geometry.hpp"
#include <filesystem>

namespace panorama::detail {
// Proposes display exposure on a fixed local-mesh diagnostic. Neither the
// colour proposal nor its holdouts change coverage, geometry or publication.
void write_planar_exposure_review(const std::filesystem::path &output, std::span<const RgbImage> images,
                                  const NativeImageGeometryAudit &audit, std::size_t reference,
                                  const RgbImage &preview, const RgbImage &ownership);
} // namespace panorama::detail
