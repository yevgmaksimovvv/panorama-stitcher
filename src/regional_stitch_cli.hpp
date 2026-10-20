#pragma once
#include "panorama/regional_alignment.hpp"
#include "panorama/regional_composition.hpp"
#include "stitch_cli.hpp"
#include <filesystem>
#include <iosfwd>
namespace panorama {
int run_regional_stitch(const std::filesystem::path &root, const RgbImage &a, const RgbImage &b,
                        PairAlignment baseline, const AlignmentConfig &config,
                        const AdaptivePairAlignment *adaptive, const AdaptiveAlignmentConfig &adaptive_config,
                        const CompositionConfig &composition_config, std::ostream &out,
                        const RegionalStitchObserver &observer,
                        std::string_view model_policy = "regional_requested", bool review_with_risk = false);
}
