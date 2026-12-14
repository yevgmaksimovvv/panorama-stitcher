#pragma once

#include "../fisheye_factory_geometry.hpp"
#include "panorama/image.hpp"
#include <filesystem>
#include <span>

namespace panorama::fisheye_cli {

// Restrict an alternative seam solution to changed owner islands connected
// to previously missing observations. Everything else remains locked.
void write_rim_review(const std::filesystem::path &strict,const std::filesystem::path &alternative,
                      const std::filesystem::path &out,
                      std::span<const RgbImage *const> sources,const SeamSourceProjection &extended);
}
