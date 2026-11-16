#pragma once
#include "panorama/coupled_deformation.hpp"
#include "panorama/harris.hpp"
#include "panorama/native_geometry.hpp"
#include "panorama/native_image_geometry.hpp"
#include <functional>

namespace panorama {
struct NativeFeatureConfig {
    HarrisConfig harris;
    NmsConfig nms;
    NativeImageGeometryConfig matching;
    std::size_t maximum_observations = 4096, maximum_pair_observations = 1000;
    std::size_t wider_search_radius = 16;
};
struct NativeFeatureAttempt {
    std::size_t source = 0, target = 0, cell = 0, search_radius = 0;
    NativeGeometryObservation measurement;
};
struct NativeFeatureProgress {
    std::size_t source = 0, target = 0, completed = 0, total = 0, accepted = 0;
};
struct NativeFeatureCollection {
    std::size_t reference = 0, planned_queries = 0;
    std::vector<Homography> native_poses;
    std::vector<std::array<std::size_t, 2>> source_grids;
    std::vector<CoupledDeformationObservation> observations;
    std::vector<NativeFeatureAttempt> attempts;
};
void validate_native_feature_config(const NativeFeatureConfig &config);
// Image-registration observations use the COMPLETE supplied images. No
// evaluation points, reference geometry, training labels or test masks enter
// this API. Source corners are spatially budgeted before matching. Search,
// photometric ambiguity and roundtrip gates are the ordinary native gates.
// Failures remain in attempts; observations are image-derived proposals and
// still require robust geometry, visibility and final image validation.
// Common-footprint descriptors freeze bandwidth at the IMAGE-DERIVED initial
// relative pose. Their source queries remain separate from the audit grid.
// This mode currently needs wider_search_radius == matching.search_radius;
// the point-only partial-border rescue is never substituted silently.
NativeFeatureCollection
collect_native_features(std::span<const RgbImage> originals, std::span<const RgbImage> working,
                        std::span<const Homography> working_poses, std::size_t reference,
                        const NativeFeatureConfig &config = {},
                        const std::function<void(const NativeFeatureProgress &)> &progress = {});
} // namespace panorama
