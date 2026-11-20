#pragma once
#include "panorama/inverse_mesh.hpp"
#include "panorama/local_deformation.hpp"
#include "panorama/rotation_camera.hpp"
#include "panorama/projective_lens.hpp"
#include "panorama/series_graph.hpp"
#include <functional>

namespace panorama {
struct NativeGeometryPair {
    std::size_t first = 0, second = 0;
    bool required = true;
    bool operator==(const NativeGeometryPair &) const = default;
};
enum class NativePatchSampling { point, common_footprint };
enum class NativePatchDescriptor { pixel_values, gaussian_grid, colour_window_means };
enum class NativeQueryPlacement { grid_centres, source_harris, source_harris_positive };
enum class NativeSearchSupport { full_window, acquired_translations };
struct NativeTranslationDomain {
    double left=0,right=0,top=0,bottom=0;
    // Physical limits at/inside the nominal radius: left=1,right=2,top=4,bottom=8.
    std::uint8_t acquisition_sides=0;
};
constexpr bool uses_source_harris_queries(NativeQueryPlacement p) {
    return p == NativeQueryPlacement::source_harris || p == NativeQueryPlacement::source_harris_positive;
}
struct NativeImageGeometryConfig {
    bool operator==(const NativeImageGeometryConfig &) const = default;
    std::size_t columns = 24, rows = 18, patch_radius = 5, search_radius = 4;
    std::size_t minimum_matches = 32, maximum_failure_cluster = 4;
    double minimum_stddev = .005, minimum_corner_fraction = .02;
    double maximum_patch_distance = .35, uniqueness_ratio = .8;
    double maximum_roundtrip = .5, maximum_median_drift = 1, maximum_p95_drift = 2;
    double minimum_match_fraction = .8, minimum_hull_fraction = .01;
    // A fixed original RGB channel is affine-gain/offset invariant after patch
    // normalization. Empty retains the original linear-luminance operator.
    std::optional<std::size_t> channel;
    // Numerical work budget only; default preserves the original 64 steps.
    // Exhaustion is explicit unknown, never an outside-image classification.
    std::size_t maximum_inverse_iterations = 64;
    NativePatchSampling sampling = NativePatchSampling::point;
    // gaussian_grid applies the fixed sigma=1 filter AFTER both patches are
    // expressed on the SAME source-coordinate lattice, BEFORE normalization.
    // This changes only comparison; original output RGB is never blurred.
    NativePatchDescriptor descriptor = NativePatchDescriptor::pixel_values;
    std::size_t colour_window_radius = 3; // Used only by colour_window_means.
    // Source-only, deterministic strongest Harris maximum per spatial cell.
    // source_harris preserves the historical global 1% peak prefilter;
    // source_harris_positive keeps the same absolute floor and fills empty
    // cells from the complete local-maxima pool. Existing queries never move.
    // No pose, target RGB, fitting residual or match outcome selects a query.
    NativeQueryPlacement query_placement = NativeQueryPlacement::grid_centres;
    // Common-footprint mode belongs to the fixed audit with an owned frozen
    // sampling reference; arbitrary point/border fitting remains point-only.
    std::size_t maximum_sampling_work = 2'000'000;
    // The descriptor remains COMPLETE. Only geometrically unavailable search
    // translations are excluded; an optimum on an acquisition limit is refused.
    NativeSearchSupport search_support=NativeSearchSupport::full_window;
};
void validate_native_image_geometry_config(const NativeImageGeometryConfig &config);
using NativeCoordinateMap = std::function<std::optional<Point2d>(Point2d)>;
struct NativeGeometryObservation {
    std::size_t pair = 0, cell = 0, source = 0, target = 0;
    bool reverse = false, eligible = false, match_valid = false;
    Point2d source_point{}, predicted{}, matched{}, returned{};
    double source_stddev = -1, corner_fraction = -1, predicted_distance = -1, best_distance = -1,
           second_distance = -1;
    double backward_distance = -1, roundtrip = -1, forward_drift = -1, backward_drift = -1,
           symmetric_drift = -1;
    std::string_view status = "not_processed";
    std::optional<NativeTranslationDomain> forward_search_domain,backward_search_domain;
};
struct NativeGeometryPairAudit {
    bool assessable = false, supported = false, required = false;
    std::size_t first = 0, second = 0, planned = 0, eligible = 0, matched = 0, drift_exceeded = 0;
    std::array<std::size_t, 2> eligible_direction{}, matched_direction{};
    std::size_t largest_failure_cluster = 0;
    std::size_t unproved_mappings = 0;
    std::size_t unproved_sampling = 0;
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
    std::vector<Homography> sampling_reference_poses;
    std::vector<std::array<std::size_t, 2>> original_sizes;
    // An owned snapshot of the maps actually audited. Empty means H only.
    std::vector<std::optional<LocalDeformation>> source_deformations;
    std::vector<ForwardSourceMesh> source_meshes;
    std::vector<NativeGeometryPairAudit> pairs;
    std::vector<NativeGeometryObservation>
        observations; // EVERY fixed native grid attempt, never inliers only.
    std::vector<std::string_view> reasons;
    // Exact owned sensor/rotation maps. Nonempty makes physical positive-depth
    // and acquired-aperture membership mandatory at EVERY patch sample.
    std::vector<RotationCamera> source_cameras;
    std::vector<std::uint64_t> source_camera_fingerprints;
    std::vector<ProjectiveLensSource> source_projective_lenses;
    std::vector<std::uint64_t> source_projective_lens_fingerprints;
};
bool native_camera_snapshot_matches(const NativeImageGeometryAudit &audit);
bool native_projective_lens_snapshot_matches(const NativeImageGeometryAudit &audit);
// Local fitting queries use the SAME original-RGB patch, corner, ambiguity and
// round-trip gates as the fixed audit. Returns EVERY requested point, including
// unavailable observations. Does not classify/certify a pair or modify its H.
std::vector<NativeGeometryObservation>
measure_native_pair_points(const RgbImage &source, const RgbImage &target, const Homography &source_to_target,
                           std::span<const Point2d> source_points,
                           const NativeImageGeometryConfig &config = {});
// Identical native patch/search gates, but both original-image coordinate maps
// include their certified nonlinear fields. Measurements do not alter the H,
// fields or original RGB. Null fields preserve the homography-only arithmetic.
std::vector<NativeGeometryObservation>
measure_native_pair_points(const RgbImage &source, const RgbImage &target, const Homography &source_to_target,
                           std::span<const Point2d> source_points, const NativeImageGeometryConfig &config,
                           const LocalDeformation *source_field, const LocalDeformation *target_field,
                           std::optional<std::size_t> channel = {});
// Same original-RGB operator and fixed gates for an arbitrary explicit pair of
// coordinate maps. Null mappings are retained as unobservable attempts. This
// function measures evidence; it never certifies the supplied whole-image map.
// Common-footprint mode requires an explicit owned-value sampling reference;
// explicit queries are never replaced by automatic source-Harris positions.
std::vector<NativeGeometryObservation> measure_native_mapped_points(
    const RgbImage &source, const RgbImage &target, std::span<const Point2d> source_points,
    const NativeCoordinateMap &forward, const NativeCoordinateMap &backward,
    const NativeImageGeometryConfig &config = {}, std::optional<std::size_t> channel = {},
    std::optional<Homography> frozen_sampling_reference = {});
struct NativeMappedPointQuery {
    Point2d source;
    NativeCoordinateMap forward, backward;
};
// Per-query maps for finite 3D patch planes. Convert the two source images
// to the shared intensity representation once for the entire batch.
std::vector<NativeGeometryObservation> measure_native_mapped_queries(
    const RgbImage &source, const RgbImage &target, std::span<const NativeMappedPointQuery> queries,
    const NativeImageGeometryConfig &config = {}, std::optional<std::size_t> channel = {},
    std::optional<Homography> frozen_sampling_reference = {});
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
// Masks include both nonlinear original-image maps at EVERY offset, in both
// directions. Missing inverse evidence is unknown, never a padding/mask choice.
std::vector<NativeBorderObservation>
measure_native_border_points(const RgbImage &source, const RgbImage &target,
                             const Homography &source_to_target, std::span<const Point2d> source_points,
                             const NativeImageGeometryConfig &config, std::size_t window_radius,
                             const NativeBorderSearch &search, const LocalDeformation *source_field,
                             const LocalDeformation *target_field);
// Fixed spatial cells in EACH ORIGINAL image; original RGB only, no panorama/working
// RGB or exposure maps. Own dense normalized patches, native subpixel local
// search, separated-basin uniqueness, 2-D source structure and reverse search.
// A measured translation is evidence AGAINST the supplied pose, never a silent
// pose correction. Failed/ambiguous attempts remain in coverage/cluster gates.
// This is conditional image evidence, NOT independent-scene accuracy, physical
// independently recovered camera calibration, scene occlusion/objects or a calibrated success probability.
// Optional owned cameras restrict geometric coobservability BEFORE image matching.
// Optional fields are applied at EVERY original patch offset in both directions.
// Their certificate proves invertibility only. Unproved numerical mappings force
// refusal rather than disappearing from the denominator as outside-image data.
// Common-footprint kernels/lattice depend only on sampling_reference_poses
// (default: the supplied poses). Reuse exactly that frozen reference when
// comparing updates. No RGB residual chooses a bandwidth.
// Optional source-Harris locations are frozen using each source alone before
// measuring any pair. Empty cells remain explicit unobservable attempts. This
// is landmark support, not proof that every pixel in a cell is registered.
NativeImageGeometryAudit audit_native_image_geometry(
    std::span<const RgbImage> originals, std::span<const Homography> original_to_reference,
    std::span<const NativeGeometryPair> pairs, const NativeImageGeometryConfig &config = {},
    const std::function<void(std::size_t completed, std::size_t total)> &progress = {},
    std::span<const std::optional<LocalDeformation>> deformations = {},
    std::span<const ForwardSourceMesh> meshes = {}, std::span<const Homography> sampling_reference_poses = {},
    std::span<const RotationCamera> cameras = {},
    std::span<const ProjectiveLensSource> projective_lenses = {});
} // namespace panorama
