#pragma once
#include "panorama/native_area_fragments.hpp"
#include "panorama/native_area_guard.hpp"
#include "panorama/native_area_raster.hpp"
#include "panorama/native_coverage_union.hpp"
#include "panorama/series_composition.hpp"
#include <filesystem>

namespace panorama {
enum class SeriesAreaSourceKind { unavailable, native_mesh, homography };
struct SeriesAreaSourceSample {
    std::size_t pixel = 0, source = 0;
    double coverage = 0;
    std::array<double, 3> native_linear_integral{};
};
struct SeriesAreaEdge {
    std::size_t first = 0, second = 0;
    bool known = false;
    bool absolute_jump_bound = false;
    std::array<double, 3> native_contrast{};
    double excess = 0;
};
struct SeriesAreaBridge {
    std::size_t first=0,second=0;
    Point2d shared_point;
    std::uint16_t sources=0;
    double colour_gap=0,maximum_replay_error=0;
    double overlap_piece_area=0; // Zero for a directly observed grid sample.
    double rendered_colour_gap=0;
    bool selected_mixture_checked=false;
};
struct SeriesAreaPriorityRepair {
    std::size_t pixel=0,previous_source=0,selected_source=0,repaired_edges=0;
    double worst_new_excess=0;
};
struct SeriesAreaDetail {
    std::size_t first=0,second=0,source=0,scale=0,paired_cells=0;
    double common_face_length=0,alpha_replay_error=0,rgb_replay_error=0;
    std::array<std::vector<NativeAreaSubcell>,2> cells;
};
struct SeriesAreaOverlap {
    std::size_t pixel = 0;
    double area = 0, disagreement_integral = 0, maximum_disagreement = 0;
};
struct SeriesAreaOwnership {
    std::size_t pixel = 0, source = 0;
    double preferred_mass = 0, uniform_mass = 0;
    std::array<double, 3> preferred_raw_integral{}, uniform_raw_integral{};
};
struct SeriesAreaBorderReview {
    bool completed = false, transitions_supported = false, review_available = false;
    std::string_view status = "not_processed";
    std::size_t width = 0, height = 0, frames = 0;
    long long origin_x = 0, origin_y = 0;
    NativeAreaBorders reconstruction; // RGB/contributors AFTER primary preference.
    NativeAreaGuardResult preference; // Strict solver diagnostics; never partially adopted.
    std::vector<SeriesAreaSourceSample> area_samples;
    std::vector<SeriesAreaOwnership> ownership;
    std::vector<SeriesAreaOverlap> overlap;
    std::vector<std::uint8_t>
        risk; // 1 measured excess, 2 unproved aperture, 4 view disagreement, 8 absolute-only bound.
    std::vector<float> selected_primary_weights; // Actual review field; no partial strict-guard adoption.
    std::size_t unproved_transitions = 0, absolute_jump_bound_edges = 0;
    double maximum_overlap_disagreement = 0;
    NativeCoverageUnion acquired_coverage;
    std::vector<std::uint8_t> area_only;
    std::size_t area_only_pixels_added = 0, operator_closure_pixels_added = 0, native_fragments = 0,
                fusion_segment_pairs = 0, fusion_vertical_segments = 0;
    double maximum_area_partition_error = 0;
    bool complete_area_export = false;
    std::vector<SeriesAreaEdge> edges;
    std::vector<SeriesAreaBridge> area_bridges;
    std::vector<SeriesAreaPriorityRepair> priority_repairs;
    std::vector<SeriesAreaDetail> detail_tiles;
    std::size_t area_bridge_probes=0;
    std::vector<std::uint64_t> original_fingerprints;
    std::vector<std::uint8_t> primary;
    std::vector<radiometry::ColourMap> colour_maps;
    std::vector<ForwardSourceMesh> source_meshes;
    SeriesAreaSourceKind source_kind = SeriesAreaSourceKind::unavailable;
    std::vector<Homography> source_homographies;
    std::size_t original_covered = 0, baseline_rgb_channels_checked = 0, conflicts = 0, unknown = 0;
    double maximum_baseline_rgb_error = 0, maximum_excess = 0, threshold = .06;
};
// Runtime review stage, callable by the production CLI. It verifies EVERY
// observed baseline RGB value against bound originals, actual source meshes,
// affine colour maps and recorded convex weights before any reconstruction.
// Then checks EVERY actual transition, including changed-operator boundaries.
// Coverage completeness is conditional on the bound source meshes. It cannot
// upgrade registration, camera/spherical coverage or publication permission.
// Planar exact homographies or certified source meshes; a no-feather baseline.
using SeriesAreaProgress = std::function<void(std::string_view, std::size_t, std::size_t)>;
SeriesAreaBorderReview review_series_area_borders(std::span<const RgbImage> originals,
                                                  const SeriesComposition &baseline,
                                                  const SeriesPhotometry &photometry, double threshold = .06,
                                                  std::size_t maximum_source_canvas_pixels = 32'000'000,
                                                  const SeriesAreaProgress &progress = {});
void write_series_area_border_review(const std::filesystem::path &output,
                                     const SeriesAreaBorderReview &review);
} // namespace panorama
