#pragma once
#include "panorama/quality.hpp"
#include <functional>
#include <span>
#include <vector>

namespace panorama {
struct RegisteredQualitySource {
    std::size_t x = 0, y = 0, width = 0, height = 0;
    std::span<const float> luminance, noise, focus;
    std::span<const std::uint8_t> observed;
    double quantization_floor = 0;
};
struct RelativeSourceQuality {
    // -1 = no directly comparable evidence. It is NOT a zero-cost good source.
    std::vector<std::vector<float>> loss;
    std::vector<std::vector<std::uint8_t>> comparisons;
    std::vector<std::vector<std::uint16_t>> better_than;
    std::size_t examined_pairs = 0, examined_pixels = 0, compared_points = 0;
};
// Registered original samples and their already measured noise fields only.
// Same .97 shape gate and noise-debiased blur comparison as pair composition.
// A source-change vote additionally needs an explanatory degradation model:
// positive blur improves on identity, or measured noise explains disagreement.
// Proxy losses alone do not prove a better source (notably for ringing/JPEG).
// Three or more comparable views also rank shared high-frequency covariance:
// uncorroborated detail is not rewarded merely for being sharp.
// No target panorama, validation image, reference pose or training labels.
RelativeSourceQuality compare_registered_sources(std::span<const RegisteredQualitySource> sources,
                                                 const SourceQualityWindow &window = {},
                                                 const SourceQualityConfig &config = {});
struct QualityPatchSupport {
    std::size_t restored_pixels = 0, retained_components = 0, rejected_components = 0;
    std::size_t native_restored_pixels = 0, passes = 0;
    bool converged = false;
};
using QualityTransition = std::function<bool(std::size_t, std::size_t, std::uint8_t, std::uint8_t)>;
// Each SAME-SOURCE update component needs a full comparison-support patch.
// Optional immutable native evidence guards partial rollbacks. Restorations
// only remove updates; queue propagation reaches a safe field, then support is
// checked again. At most eight passes, otherwise fall back to the safe baseline.
QualityPatchSupport enforce_quality_patch_support(std::size_t width, std::size_t height,
                                                  std::span<const std::uint8_t> baseline,
                                                  std::span<std::uint8_t> candidate, std::size_t patch_side,
                                                  const QualityTransition &safe = {});
} // namespace panorama
