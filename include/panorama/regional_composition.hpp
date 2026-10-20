#pragma once
#include "panorama/composition.hpp"
#include "panorama/regional_canvas.hpp"
namespace panorama {
struct RegionalCompositionConfig {
    CompositionConfig colour;
    RegionalCanvasConfig canvas;
    std::size_t visibility_guard_radius = 4;
    std::size_t photometric_patch_radius = 3;
    // Explicit review contract. Does not change accepted or radiometry.allow_render.
    bool permit_uncalibrated_review = false;
};
struct RegionalComposition {
    bool accepted = false;
    bool reviewable = false;
    std::string_view status = "not_processed";
    RegionalCanvas canvas;
    std::optional<PairComposition> composition;
    std::vector<std::uint8_t> source_component; // 0/1 unique, 254 ambiguous, 255 absent
    std::vector<std::uint8_t> source_allowed, reference_only;
    // Bit 0 single-view, 1 unsupported colour, 2 raw RGB disagreement,
    // 3 local geometry not certified, 4 mixed observation. Zero outside coverage.
    std::vector<std::uint8_t> review_risk;
    std::size_t ambiguous_reference_pixels = 0, boundary_seed_pixels = 0, reference_guard_pixels = 0,
                missing_reference_pixels = 0;
    std::vector<std::string_view> reasons, warnings;
};
// Original RGB is sampled once into linear light. Canvas RGB8 is diagnostic
// only. Ambiguous/model-boundary source observations remain in canvas layers,
// but are ineligible for selection where direct target observations exist.
// Missing reference at an actual ambiguous/interface seed refuses rendering.
RegionalComposition compose_regional_pair(const RgbImage &a, const RgbImage &b,
                                          const RegionalMotionMap &motion,
                                          const RegionalCompositionConfig &config = {});
const RgbImage &renderable_regional_panorama(const RegionalComposition &result);
// Qualified output only: original colours, complete union and unchanged hard seam gates.
// A risk mask MUST accompany publication. No local/native/semantic certification implied.
const RgbImage &reviewable_regional_panorama(const RegionalComposition &result);
} // namespace panorama
