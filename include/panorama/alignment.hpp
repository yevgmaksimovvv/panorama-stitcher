#pragma once
#include "panorama/alignment_features.hpp"
#include "panorama/guided_matching.hpp"
#include "panorama/quality.hpp"
#include "panorama/robust_homography.hpp"

namespace panorama {
struct AlignmentConfig {
    OrientedConfig features;
    MatchConfig descriptors;
    GeometryConfig geometry;
    GuidedConfig guided;
    std::size_t maximum_guided_rounds = 2;
    double maximum_corner_drift = 8;
    bool robust_geometric_refinement = true;
};
struct AlignmentMatch {
    std::size_t left_group = 0, right_group = 0;
    PointPair points;
    double distance = 0;
    double sampling_priority = 1;
};
struct AnchorQuality {
    double sampling_priority = .5, structure = 0, noise_sigma = -1, clipped_fraction = 0, response = 0;
    bool measured = false;
};
SourceQualityMaps analyze_anchor_frame(const RgbImage &image, const SourceQualityConfig &config = {});
std::vector<AnchorQuality> sample_anchor_quality(const SourceQualityMaps &maps,
                                                 std::span<const PhysicalFeature> points);
struct AlignmentStage {
    std::string_view name;
    std::vector<AlignmentMatch> matches;
    GeometryResult geometry;
    bool adopted = false;
    std::string_view decision;
    std::optional<RobustHomographyFit> robust_fit;
    std::vector<std::size_t> frozen_fitting_indices;
    std::optional<std::size_t> parent_stage;
};
struct PairAlignment {
    AlignmentFeatures left, right;
    OrientedMatches descriptor_matches;
    std::vector<AlignmentStage> stages;
    std::size_t final_stage = 0;
    bool accepted = false;
    std::vector<std::string_view> rejection_reasons;
    std::vector<AnchorQuality> left_anchor_quality, right_anchor_quality;
};
void validate_alignment_config(const AlignmentConfig &config);
PairAlignment align_pair(const RgbImage &left, const RgbImage &right, const AlignmentConfig &config = {});
// Checked accessor: no diagnostic/rejected model can accidentally become a panorama.
const Homography &accepted_alignment(const PairAlignment &result);
} // namespace panorama
