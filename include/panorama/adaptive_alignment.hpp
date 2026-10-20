#pragma once
#include "panorama/reliability.hpp"
#include <functional>

namespace panorama {
struct AdaptiveAlignmentConfig {
    // Dominant-plane-only robust fitting is opt-in in the multi-profile
    // controller; otherwise it can hide a competing supported motion.
    AlignmentConfig base = [] {
        AlignmentConfig c;
        c.robust_geometric_refinement = false;
        return c;
    }();
    SourceQualityConfig anchor_quality;
    ReliabilityConfig reliability;
    std::size_t maximum_attempts = 3, richer_detections = 900;
    std::size_t validation_columns = 12, validation_rows = 9;
};
void validate_adaptive_alignment_config(const AdaptiveAlignmentConfig &config);
struct AlignmentAuditPoint {
    PointPair points;
    std::uint8_t seen_attempts = 0;
};
struct AlignmentAudit {
    bool model_available = false;
    std::vector<double> errors;
    std::size_t inliers = 0;
    double inlier_ratio = 0, hull_left = 0, hull_right = 0, median_error = -1, p95_error = -1;
    std::vector<Point2d> conflict_centres;
};
struct AlignmentValidationLocation {
    Point2d centre;
    bool reverse = false;
};
struct AlignmentPatchEvidence {
    std::vector<double> errors; // -1 means unavailable, not zero error
    std::size_t measured = 0;
    double median_error = -1, p95_error = -1;
};
struct AdaptiveAlignmentAttempt {
    std::string_view strategy = "legacy", decision = "not_evaluated";
    AlignmentConfig config;
    PairAlignment alignment;
    PairReliability reliability;
    AlignmentAudit audit;
    AlignmentPatchEvidence patches;
};
struct AdaptivePairAlignment {
    std::vector<AdaptiveAlignmentAttempt> attempts;
    std::vector<AlignmentAuditPoint> audit_points;
    std::vector<AlignmentValidationLocation> validation_locations;
    std::size_t selected_attempt = 0, total_model_samples = 0, worst_case_model_samples = 0;
    bool accepted = false;
    std::string_view status = "not_processed", stop_reason = "not_processed";
    std::vector<std::string_view> rejection_reasons, warnings;
};
// All audit claims are unweighted, including low-priority/rejected claims.
using AlignmentPointMapping = std::function<std::optional<Point2d>(Point2d)>;
// Pure deterministic native-pixel mappings; unavailable/ambiguous projections
// remain infinite residuals and cannot turn into positive support.
AlignmentAudit audit_alignment_mapping(std::span<const AlignmentAuditPoint> points,
                                       const AlignmentPointMapping &forward, const AlignmentPointMapping &backward,
                                       std::size_t aw, std::size_t ah, std::size_t bw, std::size_t bh,
                                       double threshold = 2.5);
AlignmentAudit audit_alignment_model(std::span<const AlignmentAuditPoint> points,
                                     const std::optional<Homography> &model, std::size_t aw, std::size_t ah,
                                     std::size_t bw, std::size_t bh, double threshold = 2.5);
// Rebuilds a fixed common audit pool and decides between already evaluated attempts.
// Useful for evaluating alternative strategies without changing their raw evidence.
void decide_adaptive_alignment(AdaptivePairAlignment &result, std::size_t aw, std::size_t ah, std::size_t bw,
                               std::size_t bh, const AdaptiveAlignmentConfig &config = {});
AdaptivePairAlignment align_pair_adaptive(const RgbImage &a, const RgbImage &b,
                                          const AdaptiveAlignmentConfig &config = {});
PairAlignment selected_alignment_view(const AdaptivePairAlignment &result);
const Homography &accepted_adaptive_alignment(const AdaptivePairAlignment &result);
} // namespace panorama
