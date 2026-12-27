#pragma once

#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <string>
#include <vector>

namespace panorama {
struct RgbImage;
struct SeriesFitMatch;
struct BracketAperturePair;
}

namespace panorama::fisheye_cli {

inline constexpr std::size_t default_sphere_width=1024;

inline bool supported_sphere_width(std::size_t width) {
    return width==default_sphere_width || width==2*default_sphere_width || width==3840;
}

inline std::size_t parse_sphere_width(std::string_view value) {
    std::size_t width=0;
    const auto last=value.data()+value.size();
    const auto parsed=std::from_chars(value.data(),last,width);
    if (parsed.ec!=std::errc{} || parsed.ptr!=last || !supported_sphere_width(width))
        throw std::invalid_argument("Sphere width must be 1024, 2048 or 3840");
    return width;
}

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

struct FloorSelection;

// Aligned projections of the two acquired cameras involved in a contour seam.
// Own values are relative to this pair, zero labels observations by other sources.
struct FloorContourSources {
    std::array<std::vector<std::uint8_t>,2> rgba;
    std::vector<std::uint8_t> original_owner,selected_owner;
    bool verified_multiband_base=false;
};

using FisheyeMatchProvider = std::vector<SeriesFitMatch> (*)(std::span<const RgbImage>);
std::vector<SeriesFitMatch> match_opencv_sift(std::span<const RgbImage> images);
std::vector<SeriesFitMatch> match_opencv_sift_with_cycles(std::span<const RgbImage> images);
std::vector<SeriesFitMatch> match_opencv_sift_dual_overlap(std::span<const RgbImage> images);
std::vector<SeriesFitMatch> match_opencv_sift_dual_neighbourhood(std::span<const RgbImage> images);
std::vector<SeriesFitMatch> match_opencv_sift_dual_recovery(std::span<const RgbImage> images);
int review(int argc, char **argv, bool require_distinct_originals = false,
           FisheyeMatchProvider match_provider = nullptr,
           std::span<const BracketAperturePair> aperture_pairs = {}, std::filesystem::path *chosen_rig = nullptr);
int verify(int argc, char **argv, Verification *result = nullptr, bool measure_dim_rim = false,
           const DisplayTransitionRequest *display = nullptr,FloorContourSources *contour_sources=nullptr);
int ground(int argc, char **argv, FloorSelection *result = nullptr, bool request_preview_guide = false,
           const std::filesystem::path *chosen_rig = nullptr);

struct RigSelection {
    bool selected;
    // Keep numeric tokens intact for the verifier's own index and range checks.
    std::string independent_windows, independent_gained, overlapping_rgb_windows;
};

RigSelection read_rig_selection(const std::filesystem::path &path);
std::filesystem::path selected_rig(const std::filesystem::path &run, const std::filesystem::path *chosen_rig = nullptr);

} // namespace panorama::fisheye_cli
