#pragma once

#include <cstddef>
#include <filesystem>
#include <optional>
#include <iosfwd>
#include <span>
#include <functional>

#include "fisheye_duplicate_audit.hpp"

namespace panorama::fisheye_cli {

struct FloorSeamChain {
    std::size_t fixed, moving, continuation;
    std::filesystem::path seed_plane, continuation_plane;
    double improvement;
};

struct FloorRecoveryResult {
    std::filesystem::path image;
    std::size_t source_edges = 0, duplicate_charts = 0;
};

using FloorDuplicateReview = decltype(&audit_visible_duplicates);

// Reprojects the measured original sources with one ranked chain at a time.
// Returns a verified PNG and its provenance files in the same directory.
std::optional<FloorRecoveryResult> recover_floor_seams(
    std::ostream &diagnostics, std::span<const std::filesystem::path> originals,
    const std::filesystem::path &proposal,
    const std::filesystem::path &prior,
    std::span<const FloorSeamChain> chains,
    const std::filesystem::path &output, FloorDuplicateReview review_duplicates);

} // namespace panorama::fisheye_cli
