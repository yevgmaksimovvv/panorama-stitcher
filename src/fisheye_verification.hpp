#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <optional>
#include <utility>
#include <vector>

namespace panorama::fisheye_cli {

struct RimCell {
    std::size_t pixel;
    std::size_t reference_frame;
    std::size_t alpha;
};

struct SeamWitness {
    std::size_t from, to, first_frame, second_frame;
    double split, colour_gap, seam_excess;
};

struct SubpixelSeamWitness {
    SeamWitness edge;
    std::array<double,2> first_original,second_original;
    std::array<std::uint8_t,3> first_rgb,second_rgb;
    double gradient_error;
    bool encoded_conflict=false;
    std::optional<std::array<std::array<double,3>,2>> split_samples{};
};

struct EncodedSeamConflict {
    std::size_t from,to,first_frame,second_frame,third_views;
    double before,after;
    std::uint8_t cross_view_mask,clipped_owner_mask,protected_mask;
    bool subpixel_witness;
    bool operator==(const EncodedSeamConflict &) const = default;
};

struct FloorSeamConflict {
    std::size_t from,to,first_frame,second_frame;
    double excess;
};

struct WideSeamConflict {
    std::size_t from,to;
    int radius;
    double excess;
};

struct WideSeamAudit {
    struct Scale {
        int radius=0;
        std::size_t measured=0,conflicts=0;
    };
    std::array<Scale,2> scales{};
    std::vector<WideSeamConflict> conflicts{};
};

struct ColourAudit {
    std::size_t conflicts_before, conflicts_after, changed_pixels;
    bool safe;
    double seam_energy_before=0,seam_energy_after=0;
    double internal_energy_increase=0;
    std::vector<EncodedSeamConflict> residuals{};
    std::size_t measured_cross_edges=0;
    std::vector<std::array<std::size_t,2>> unmeasured_cross_edges{},worsened_internal_edges{};
    std::size_t restored_detail_pixels=0;
    std::size_t followup_seam_pixels=0;
    std::optional<std::vector<SeamWitness>> encoded_split_witnesses{};
    std::optional<WideSeamAudit> wide_seams{};
};

struct DisplayTransitionRequest {
    std::filesystem::path output;
    std::optional<std::filesystem::path> inferred_mask;
    bool refine_flat_edges=false;
};

struct DisplayTransitionAudit {
    std::size_t conflicts_before, conflicts_after, unresolved_after, changed_pixels;
    std::vector<EncodedSeamConflict> residuals;
    std::size_t flat_edges_refined=0;
    std::size_t flat_witnesses_rechecked=0;
};

struct OriginalPairAudit {
    std::size_t source, target;
    std::size_t passed=0, unmatched=0, outside_position_limit=0, outside_colour_limit=0;
};

struct Verification {
    int isolated_frame = -1;
    std::size_t checked_pixels = 0;
    std::size_t nominal_centres = 0;
    int maximum_rgb_code_error = 0;
    std::size_t native_rows_checked = 0;
    std::size_t native_rgb_pass = 0;
    std::size_t verified_centres = 0;
    std::size_t baseline_full_cells = 0;
    std::size_t conflicting_edges = 0;
    std::size_t unmeasured_edges = 0;
    std::size_t located_frames = 0;
    std::vector<std::size_t> located_without_aperture;
    std::size_t floor_replaced_pixels = 0;
    std::optional<std::size_t> floor_donor_centres;
    bool floor_gain_replayed = false;
    std::vector<RimCell> rim_cells;
    std::vector<SeamWitness> seam_witnesses;
    std::vector<SubpixelSeamWitness> subpixel_seam_witnesses;
    std::optional<ColourAudit> colour;
    std::vector<FloorSeamConflict> floor_seam_conflicts;
    std::vector<std::uint8_t> dim_optical_rim,alternate_optical_rim;
    std::vector<std::size_t> local_geometry_centres;
    std::optional<DisplayTransitionAudit> display_transition;
    std::vector<OriginalPairAudit> original_pairs;
};

// Aligned projections of the two acquired cameras involved in a contour seam.
// Own values are relative to this pair, zero labels observations by other sources.
struct FloorContourSources {
    std::array<std::vector<std::uint8_t>,2> rgba;
    std::vector<std::uint8_t> original_owner,selected_owner;
    bool verified_multiband_base=false;
};

// Strict replay rejects unsafe rendered colours. The pipeline can inspect
// a private proposal and must check ColourAudit::safe before adopting it.
// Neither mode authorizes publication.
enum class VerificationMode { strict, inspect_candidate };

struct VerificationRequest {
    using Path = std::filesystem::path;
    Path root;
    std::vector<Path> originals;
    VerificationMode mode = VerificationMode::strict;
    bool measure_dim_rim = false;
    std::optional<DisplayTransitionRequest> display;
    FloorContourSources *contour_sources = nullptr;

    std::optional<Path> example,plane_path,aperture_path,rim_preview,seam_path,previous_seam_path,view_consistency;
    std::optional<Path> measured_rim,rim_area_output,rim_area_proof,rim_area_merge;
    std::optional<Path> native_baseline_audit;
    std::optional<Path> native_track_audit;
    std::optional<Path> local_overlap_output;
    std::optional<Path> local_overlap_proof;
    std::optional<Path> frozen_seam_output;
    std::optional<Path> frozen_colour_output,frozen_colour_proof;
    std::optional<std::pair<Path,Path>> selected_seam_proof; // candidate PNG, published base PNG
    bool restore_selected_candidate=false;
    bool repair_selected_boundaries=false;
    bool verify_encoded_split_seams=false,verify_wide_seams=false;
    std::optional<Path> source_repair_output,saturated_tone_output,aligned_tone_output;
    std::optional<std::pair<Path,Path>> multiband_view; // output directory, previous PNG
    bool block_exposure=false,partial_multiband=false,floor_contours=false,coupled_seams=false;
    bool private_multiband_proposal=false;
    bool verify_boundary_seams=false;
    std::optional<std::pair<Path,Path>> floor_colour_view; // output directory, previous PNG
    bool harmonize_frozen_seams=false,merge_verified_geometry=false;
    std::optional<Path> merge_local_floor_output;
    bool merge_verified_floor_geometry=false;
    bool close_native_track_edges = false;
    bool joint_native_track_bundle = false;
    bool local_native_track_mesh = false;
    bool measure_native_mesh_anchors = false;
    std::optional<std::pair<Path,Path>> floor_patch; // evidence directory, additional photo
    bool describe_regression = false;
    bool native_radial = false;
    std::size_t plane_frame = 0;
};

// Replay the on-disk evidence against the acquired images. Throws on an
// invalid input or a failed guard. No CLI arguments or process streams.
[[nodiscard]] Verification verify_render(const VerificationRequest &request,
                                         std::ostream &report, std::ostream &diagnostics);

} // namespace panorama::fisheye_cli
