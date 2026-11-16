#pragma once
#include "panorama/inverse_mesh.hpp"
#include "panorama/local_deformation.hpp"
#include "panorama/native_image_geometry.hpp"
#include "panorama/radiometry.hpp"
#include "panorama/series_pipeline.hpp"
namespace panorama {
enum class SeriesPhotometryGeometry { series_poses, direct_pairs };
enum class SeriesColourPolicy { validated_only, original_colours_for_review };
struct SeriesPhotometryConfig {
    radiometry::FitConfig fit;
    std::size_t grid_step = 8, patch_radius = 3, maximum_samples_per_edge = 12000;
    std::size_t maximum_total_attempts = 640000, graph_iterations = 8;
    double maximum_map_gain = 64, maximum_introduced_clipping_fraction = .25;
    double maximum_reference_clipped_fraction = .25, minimum_reference_snr = 1;
    SeriesPhotometryGeometry sampling_geometry = SeriesPhotometryGeometry::series_poses;
    bool joint_rgb_clipping = false; // Legacy ablation; default uses each channel's own valid windows.
    // A measured TRAINING contradiction switches that channel to verified native supports. In the
    // absence of contradictions, unobservable geometry retains the original
    // pose-conditional colour samples; it is never promoted to measured geometry.
    // The cohort decision is frozen before the final colour regression and
    // cannot inspect final-validation residuals.
    bool require_native_correspondences = true; // False is an explicit fixed-overlap ablation.
    // Geometry is checked at the support of the RGB means being calibrated.
    // False replays the older single-pixel texture operator as an ablation.
    bool match_colour_window_means = true;
    // Compare a complete colour model with a geometry-qualified background
    // model using a nested split of TRAINING observations only. Final spatial
    // validation cannot select the fitted cohort.
    bool training_colour_consistency = true;
    // Fill a finer nested grid only when original TRAINING channel counts
    // cannot support the inner split. Final-validation values/counts never
    // select the density; all attempted locations and work budgets are kept.
    bool refine_sparse_training = true;
};
using SeriesColourMap = radiometry::ColourMap;
struct SeriesColourObservation {
    Point2d source, target;
    std::array<float, 3> source_mean{}, target_mean{}, source_raw{}, target_raw{};
    std::array<float, 3> source_native_quantization{}, target_native_quantization{};
    bool validation = false;
    std::uint8_t valid_channels = 7; // Regression eligibility, not whether an observed mean is known.
    std::uint8_t geometry_channels = 7; // Calibration admission, NOT proof of geometric correspondence.
};
struct SeriesColourAttempt {
    Point2d target;
    bool validation = false;
    std::string_view status = "not_processed";
};
struct SeriesColourEdge {
    std::size_t geometric_edge = 0, source = 0, target = 0, grid_step = 0;
    bool eligible = false, critical_conflict = false, joint_validated = false;
    std::string_view status = "not_processed";
    std::optional<Homography> sampling_model;
    std::optional<double> matched_information_log_ratio;
    std::vector<SeriesColourAttempt> attempts;
    std::vector<SeriesColourObservation> observations;
    std::array<std::vector<NativeGeometryObservation>, 3> correspondence_geometry;
    std::array<bool, 3> mixed_geometry{};
    std::array<radiometry::AffineRelation, 3> training_colour_proposals;
    std::array<radiometry::AffineRelation, 3> channels, raw_channels;
    std::array<double, 3> joint_validation_median{-1, -1, -1}, joint_validation_p95{-1, -1, -1};
};
struct SeriesColourFrame {
    bool native_measured = false;
    std::uint64_t stable_key = 0;
    std::size_t measurements = 0, native_clipped = 0, introduced_clipping = 0;
    double canonical_quantization_sigma = -1, minimum_evidence_snr = -1;
    double matched_information_penalty = -1;
    SeriesColourMap map;
};
struct SeriesColourReference {
    std::size_t frame = 0;
    bool admissible = false;
    std::string_view status = "not_processed";
    double maximum_introduced_fraction = -1, information_proxy = -1;
    double matched_information_penalty = -1;
    std::vector<std::size_t> introduced_clipping;
};
struct SeriesPhotometry {
    bool supported = false;
    std::string_view status = "not_processed";
    std::string_view sampling_geometry = "series_poses";
    std::string_view clipping_policy = "per_channel";
    std::string_view correspondence_policy = "fixed_warp_overlap";
    std::string_view correspondence_descriptor = "pixel_values";
    std::size_t correspondence_window_radius = 0;
    std::string_view cohort_selection = "geometry_only_v1";
    std::size_t reference = 0, canonical_anchor = 0, attempts = 0;
    std::vector<SeriesColourEdge> edges;
    std::vector<SeriesColourFrame> frames;
    std::vector<SeriesColourReference> reference_candidates;
    std::vector<std::string_view> reasons, warnings;
    // Geometry that actually generated the native RGB observations. Empty
    // poses are reserved for legacy/external analytical colour-map fixtures.
    std::vector<Homography> sampling_poses;
    std::vector<std::optional<LocalDeformation>> source_deformations;
    std::vector<ForwardSourceMesh> source_meshes;
};
void validate_series_photometry_config(const SeriesPhotometryConfig &config);
// Own graph fit of log gains and offsets, then an explicit original-image
// reference gauge. Geometry comes from our in-memory RGB-only series pipeline.
// Supported photometry does NOT permit a final panorama or certify object seams.
SeriesPhotometry
estimate_series_photometry(std::span<const RgbImage> images, const SeriesPipelineResult &geometry,
                           const SeriesPhotometryConfig &config = {},
                           std::span<const std::optional<LocalDeformation>> deformations = {},
                           std::span<const ForwardSourceMesh> meshes = {});
// A measured calibration must not be silently reused after changing its warp.
// Colour review with identity maps does not require such a calibration.
bool series_photometry_geometry_matches(const SeriesPhotometry &result, std::span<const Homography> poses,
                                        std::span<const std::optional<LocalDeformation>> deformations = {},
                                        std::span<const ForwardSourceMesh> meshes = {});
std::vector<SeriesColourMap> supported_series_colour_maps(const SeriesPhotometry &result);
// Review maps are identities; the failed measured result is never overwritten or certified.
std::vector<SeriesColourMap> series_render_colour_maps(const SeriesPhotometry &result,
                                                       SeriesColourPolicy policy);
} // namespace panorama
