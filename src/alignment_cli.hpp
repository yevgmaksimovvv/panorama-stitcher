#pragma once
#include "panorama/alignment.hpp"
#include <filesystem>
#include <iosfwd>

namespace panorama {
void write_alignment(const std::filesystem::path &root, const RgbImage &left, const RgbImage &right,
                     const PairAlignment &result, const AlignmentConfig &config = {});
int run_align_pair(std::span<const std::string_view> argv, std::ostream &out, std::ostream &err);
} // namespace panorama
