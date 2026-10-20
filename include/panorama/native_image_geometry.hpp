#pragma once
#include "panorama/series_graph.hpp"
#include <functional>

namespace panorama {
struct NativeGeometryPair {
    std::size_t first = 0, second = 0;
    bool required = true;
};
struct NativeImageGeometryConfig {
    bool operator==(const NativeImageGeometryConfig &) const = default;
    std::size_t columns = 24, rows = 18, patch_radius = 5, search_radius = 4;
    std::size_t minimum_matches = 32, maximum_failure_cluster = 4;
    double minimum_stddev = .005, minimum_corner_fraction = .02;
    double maximum_patch_distance = .35, uniqueness_ratio = .8;
    double maximum_roundtrip = .5, maximum_median_drift = 1, maximum_p95_drift = 2;
    double minimum_match_fraction = .8, minimum_hull_fraction = .01;
};
struct NativeGeometryObservation {
    std::size_t pair = 0, cell = 0, source = 0, target = 0;
    bool reverse = false, eligible = false, match_valid = false;
    Point2d source_point{}, predicted{}, matched{}, returned{};
    double source_stddev = -1, corner_fraction = -1, predicted_distance = -1, best_distance = -1,
           second_distance = -1;
    double backward_distance = -1, roundtrip = -1, forward_drift = -1, backward_drift = -1,
           symmetric_drift = -1;
    std::string_view status = "not_processed";
};
struct NativeGeometryPairAudit {
    bool assessable = false, supported = false, required = false;
    std::size_t first = 0, second = 0, planned = 0, eligible = 0, matched = 0, drift_exceeded = 0;
    std::array<std::size_t, 2> eligible_direction{}, matched_direction{};
    std::size_t largest_failure_cluster = 0;
    double match_fraction = 0, median_drift = -1, p95_drift = -1;
    std::array<double, 2> hull_fraction{};
    std::vector<std::string_view> reasons;
};
struct NativeImageGeometryAudit {
    bool processing_completed = false, image_alignment_supported = false;
    bool required_graph_connected = false;
    std::size_t columns = 0, rows = 0, original_pixels = 0;
    std::vector<std::uint64_t> original_fingerprints;
    NativeImageGeometryConfig configuration;
    std::vector<Homography> original_poses;
    std::vector<NativeGeometryPairAudit> pairs;
    std::vector<NativeGeometryObservation>
        observations; // EVERY fixed native grid attempt, never inliers only.
    std::vector<std::string_view> reasons;
};
// Local fitting queries use the SAME original-RGB patch, corner, ambiguity and
// round-trip gates as the fixed audit. Returns EVERY requested point, including
// unavailable observations. Does not classify/certify a pair or modify its H.
std::vector<NativeGeometryObservation>
measure_native_pair_points(const RgbImage &source, const RgbImage &target, const Homography &source_to_target,
                           std::span<const Point2d> source_points,
                           const NativeImageGeometryConfig &config = {});
struct NativeBorderObservation {
    NativeGeometryObservation point;
    std::size_t window_radius = 12;
    std::size_t fitting_search_radius = 4;
    bool complete_search_support = true;
    // Geometry-only masks, frozen for ALL translations in each search.
    // No missing value is padded, mirrored, or interpreted as black.
    std::vector<std::array<int, 2>> forward_offsets, reverse_offsets;
};
struct NativeBorderSearch {
    std::size_t radius = 0; // Zero retains the original evidence search budget.
    bool complete_window_support = true;
};
// Explicit fitting operator, NOT a replacement for the fixed native auditor.
// A larger window must retain at least the ORIGINAL full patch's sample count;
// all existing texture, corner, distance, uniqueness and round-trip gates stay.
// Both correspondence centres must actually lie in the acquired images.
std::vector<NativeBorderObservation>
measure_native_border_points(const RgbImage &source, const RgbImage &target,
                             const Homography &source_to_target, std::span<const Point2d> source_points,
                             const NativeImageGeometryConfig &config = {}, std::size_t window_radius = 12,
                             const NativeBorderSearch &search = {});
// Fixed grid in EACH ORIGINAL image; original RGB only, no panorama/working
// RGB or exposure maps. Own dense normalized patches, native subpixel local
// search, separated-basin uniqueness, 2-D source structure and reverse search.
// A measured translation is evidence AGAINST the supplied pose, never a silent
// pose correction. Failed/ambiguous attempts remain in coverage/cluster gates.
// This is conditional image evidence, NOT independent-scene accuracy, physical
// camera calibration, visibility/objects or a calibrated success probability.
NativeImageGeometryAudit audit_native_image_geometry(
    std::span<const RgbImage> originals, std::span<const Homography> original_to_reference,
    std::span<const NativeGeometryPair> pairs, const NativeImageGeometryConfig &config = {},
    const std::function<void(std::size_t completed, std::size_t total)> &progress = {});
} // namespace panorama
