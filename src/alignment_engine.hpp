#pragma once
#include "panorama/alignment.hpp"
namespace panorama::detail {
PairAlignment align_features(const RgbImage &a, const RgbImage &b, const FloatImage &gray_a, const FloatImage &gray_b,
                             const AlignmentFeatures &left, const AlignmentFeatures &right,
                             OrientedMatches matches, const AlignmentConfig &config,
                             std::span<const AnchorQuality> quality_a = {},
                             std::span<const AnchorQuality> quality_b = {});
}
