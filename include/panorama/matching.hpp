#pragma once
#include "panorama/harris.hpp"
#include <array>
#include <span>

namespace panorama {
inline constexpr std::size_t patch_side = 9;
inline constexpr std::size_t patch_dimensions = patch_side * patch_side;
inline constexpr std::size_t matching_pair_budget = 4'000'000;
struct PatchConfig {
    std::size_t radius = 12;
    double pre_sigma = 1;
    double minimum_stddev = 0.01;
};
struct PatchDescriptor {
    std::size_t keypoint_index = 0;
    Keypoint point{};
    std::array<float, patch_dimensions> values{};
    double mean = 0, stddev = 0;
};
enum class PatchRejection { Boundary, LowContrast };
struct RejectedPatch {
    std::size_t keypoint_index;
    PatchRejection reason;
};
struct PatchSet {
    std::vector<PatchDescriptor> descriptors;
    std::vector<RejectedPatch> rejected;
};
void validate_patch_config(const PatchConfig &config);
PatchSet describe_patches(const FloatImage &linear_luminance, std::span<const Keypoint> points,
                          const PatchConfig &config = {});

struct MatchConfig {
    double ratio = 0.8;
    double maximum_distance = 0.8;
};
enum class MatchDecision { Accepted, NoTarget, NoSecondNeighbour, ForwardRatio, Distance, NotMutual, ReverseRatio };
std::string_view match_decision_name(MatchDecision decision);
struct MatchProposal {
    std::size_t query = 0;
    std::size_t train = 0;
    double distance = 0, second_distance = 0, ratio = 0;
    MatchDecision decision = MatchDecision::NoTarget;
};
struct MatchResult {
    std::vector<MatchProposal> proposals;
    std::vector<MatchProposal> matches;
};
void validate_match_config(const MatchConfig &config);
// Exact SSD, strict ratio in BOTH directions and mutual nearest neighbours.
// No geometry, ground truth, RANSAC, or spatial constraints enter the decision.
MatchResult match_patches(std::span<const PatchDescriptor> query, std::span<const PatchDescriptor> train,
                          const MatchConfig &config = {});
} // namespace panorama
