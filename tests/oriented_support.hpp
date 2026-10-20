#pragma once
#include "pair_support.hpp"
#include "panorama/oriented_matching.hpp"
namespace verification {
panorama::OrientedFeatures read_oriented_features(const std::filesystem::path &root, std::string_view side);
std::vector<panorama::OrientedProposal> read_oriented_proposals(const std::filesystem::path &path);
struct Repeatability {
    std::size_t visible_left = 0, visible_right = 0, unique_pairs = 0;
    double fraction = 0;
    bool defined = false;
};
// Diagnostic ONLY: fixed 20px common-view margin, 3px symmetric centre error,
// one-to-one greedy assignment in increasing reference error. Not a matcher.
Repeatability centre_repeatability(std::span<const panorama::PhysicalFeature> left,
                                   std::span<const panorama::PhysicalFeature> right, const ReferenceHomography &h,
                                   std::size_t aw, std::size_t ah, std::size_t bw, std::size_t bh);
} // namespace verification
