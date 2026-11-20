#pragma once

#include "panorama/rotation_camera_validation.hpp"
#include "panorama/native_geometry.hpp"

namespace panorama {
struct RotationLoopPatchAttempt {
    NativeGeometryObservation observation;
    bool used = false;
};

struct RotationAnchorUpdate {
    std::size_t row = 0;
    Point2d old_target, measured_target;
    double patch_distance = -1, roundtrip = -1;
    std::string_view status;
    bool used = false;
};

struct RotationLoopTraining {
    std::vector<NativeGeometryPair> pairs;
    std::vector<std::size_t> adjacent_inliers;
    std::vector<bool> adjacent_pair_geometry_accepted;
    std::vector<std::optional<Homography>> adjacent_first_to_second;
    std::vector<Homography> open_chain;
    std::vector<SeriesFitMatch> matches;
    std::vector<RotationLoopPatchAttempt> patch_attempts;
    std::vector<RotationAnchorUpdate> anchor_updates;
};

// Frames are in capture order. Only successive links enter the open-chain
// seed and the fitting pool. The first/last pair is reserved for native RGB.
RotationLoopTraining prepare_rotation_loop(const SeriesAlignment &initial);
RotationLoopTraining match_rotation_loop(
    std::span<const RgbImage> working, const AdaptiveAlignmentConfig &config,
    const std::function<void(std::size_t, std::size_t)> &progress = {});
// Additional measurements use a planned source grid and the existing
// bidirectional native patch gates. The closing pair is never queried here.
void add_rotation_loop_patches(RotationLoopTraining &training, std::span<const RgbImage> originals,
                               const std::function<void(std::size_t, std::size_t)> &progress = {},
                               std::span<const Homography> seed = {});
// Remeasure only the descriptor anchors lifted from the working images.
// Preserve row identities, weights, source centres, other fitting rows,
// frozen chart and mandatory audit queries.
void refine_rotation_loop_anchors(RotationLoopTraining &training, std::span<const RgbImage> originals,
                                  std::span<const Homography> seed);

struct RotationAnchorWeight {
    std::size_t row = 0;
    double multiplier = 1;
};
// Relative inverse variance under a uniform working-pixel quantization prior.
// Only unremeasured descriptor observations are scaled. Native RGB matches
// still have the original weight, and all measured coordinates are retained.
std::vector<RotationAnchorWeight> weight_working_rotation_anchors(RotationLoopTraining &training,
    std::span<const NativePixelGrid> grids, std::size_t closure_rows, std::size_t closure_descriptor_rows);

struct RotationClosureTraining {
    std::size_t descriptor_matches = 0, reserved_matches = 0, seed_inliers = 0;
    std::size_t reserved_first_centres = 0, reserved_last_centres = 0;
    double reserved_radius = 0;
    std::optional<Homography> first_to_last_working;
    std::vector<SeriesFitMatch> matches;
    std::vector<RotationLoopPatchAttempt> patch_attempts;
};

std::vector<PointPair> match_rotation_closure(const RgbImage &first, const RgbImage &last,
                                              const AlignmentConfig &config);
// Reserve the fixed native audit's source centres in BOTH endpoint images
// before estimating the closing transform. No target predictions, match
// decisions or residuals from the audit enter the fitting set.
RotationClosureTraining prepare_rotation_closure(
    std::span<const RgbImage> originals, const std::array<NativePixelGrid, 2> &endpoint_grids,
    std::span<const PointPair> working_matches, const GeometryConfig &geometry = {});
// With one unsupported adjacent link, the separately fitted closing edge
// can connect the two components. It never changes the native obligations.
std::vector<Homography> seed_rotation_loop_with_closure(const RotationLoopTraining &training,
                                                        const Homography &first_to_last);

struct RotationLoopEvidence {
    bool supported = false;
    bool closing_pair_supported = false;
    int winding = 0;
    std::size_t supported_neighbours = 0;
    std::size_t horizon_samples = 0, horizon_covered = 0;
    bool horizon_continuously_covered = false;
    std::size_t horizon_empty_segments = 0, horizon_unproved_segments = 0;
};

// Check an ordered turn in the reference sensor's horizontal plane, with
// sampled and continuous horizon evidence separate from whole-sphere coverage.
RotationLoopEvidence assess_rotation_loop(const RotationCameraImageReview &review);
} // namespace panorama
