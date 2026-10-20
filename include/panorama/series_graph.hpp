#pragma once
#include "panorama/adaptive_alignment.hpp"
#include <functional>

namespace panorama {
struct SeriesFrame {
    std::size_t width = 0, height = 0;
};
struct SeriesEdge {
    std::size_t source = 0, target = 0;
    bool mandatory_pair_gates_passed = false;
    double proposal_priority = 0;
    std::optional<Homography> model;
    // The fixed pre-RANSAC pool, including rejected/low-priority claims.
    // Guided correspondences must not enlarge this independent common pool.
    std::vector<AlignmentAuditPoint> claims;
};
struct SeriesGraphConfig {
    std::size_t maximum_hypotheses = 32, minimum_support = 8;
    double inlier_threshold = 2.5, maximum_cycle_drift = 4;
    // Zero retains raw tree initializations for an explicit ablation. Relax
    // every tree, not just the winner, before comparing pose alternatives.
    std::size_t relaxation_iterations = 30;
};
struct SeriesEdgeAudit {
    // Reports refer to the unchanged common claim pool.
    AlignmentAudit evidence;
    double cycle_drift_p95 = -1;
    bool compatible = false;
    std::string_view decision = "not_evaluated";
};
struct SeriesPoseHypothesis {
    std::vector<std::size_t> tree_edges;
    std::vector<Homography> to_reference;
    std::vector<SeriesEdgeAudit> edge_audits;
    std::size_t compatible_edges = 0;
    double proposal_score = 0;
    std::vector<Homography> tree_initial_poses;
    bool relaxation_attempted = false, relaxation_adopted = false;
    double relaxation_initial_cost = -1, relaxation_final_cost = -1;
    std::size_t relaxation_matches = 0;
};
struct SeriesGraph {
    bool accepted = false, hypothesis_budget_reached = false;
    std::string_view status = "not_processed";
    std::size_t reference = 0, selected_hypothesis = 0, cycle_rank = 0;
    std::vector<std::size_t> components, bridge_edges;
    std::vector<AlignmentAudit> direct_audits;
    std::vector<std::uint8_t> eligible_edges;
    std::vector<SeriesPoseHypothesis> hypotheses;
    std::vector<std::string_view> rejection_reasons, warnings;
};
// Composition order: left * right. Normalizes projective scale without fixing h33.
std::optional<Homography> multiply_homographies(const Homography &left, const Homography &right);
void validate_series_graph_config(const SeriesGraphConfig &config);
SeriesGraph build_series_graph(std::span<const SeriesFrame> frames, std::span<const SeriesEdge> edges,
                               const SeriesGraphConfig &config = {});
// Rejected hypotheses remain diagnostic; they cannot be published through this accessor.
std::span<const Homography> accepted_series_poses(const SeriesGraph &result);
struct SeriesAlignment {
    std::vector<SeriesFrame> frames;
    std::vector<SeriesEdge> edges;
    std::vector<AdaptivePairAlignment> pairs;
    SeriesGraph graph;
    std::size_t total_model_samples = 0;
};
// Pairwise robust dominant-plane fitting is validated for a pair, not yet as
// the initializer of a multi-view graph. Keep its proposal opt-in here.
AdaptiveAlignmentConfig default_series_pair_config();
// Images only. All unordered pairs use our adaptive estimator; no evaluation
// matrix, file ordering convention or precomputed pose can enter this API.
SeriesAlignment
align_series_geometry(std::span<const RgbImage> images, const SeriesGraphConfig &graph_config = {},
                      const AdaptiveAlignmentConfig &pair_config = default_series_pair_config(),
                      const std::function<void(std::size_t, std::size_t, const SeriesEdge &)> &progress = {});
} // namespace panorama
