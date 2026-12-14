#pragma once
#include "panorama/fisheye_floor_preview.hpp"
#include "fisheye_floor_recovery.hpp"
#include <array>
#include <filesystem>
#include <string_view>

namespace panorama::fisheye_cli {
struct RegisteredNadirView {
    RgbImage rgb;
    std::vector<std::uint8_t> floor;
    std::size_t training=0,validation=0,fully_replaced=0;
    double median_before=0.,median_after=0.;
    std::vector<std::uint8_t> coverage;
    std::size_t holes_filled=0;
};
struct FloorContourSources;
struct FloorContourProjection {
    std::size_t moving=0;
    std::vector<std::uint8_t> warped_rgba;
};
struct AlignedFloorBase {
    std::vector<std::uint8_t> rgba;
    std::size_t pixels,held_out,heldout_supported;
    double median_before,median_after,taper;
};
std::optional<AlignedFloorBase> align_floor_source_pair(std::span<const std::uint8_t> frozen,
        std::span<const std::uint8_t> display,const FloorContourSources &sources,Direction3d down,
        std::size_t w,std::size_t h,bool align_to_verified_down=false,FloorContourProjection *projection=nullptr);

struct VerifiedPolarAxis {
    std::array<std::size_t,2> directions{},before{},after{};
};
struct VerifiedHorizon {
    double pitch,roll,tilt;
    std::size_t lines,improved_directions,supported_before,supported_after;
    std::size_t refinement_heldout_before=0,refinement_heldout_after=0;
    std::optional<VerifiedPolarAxis> retained_polar_axis{};
};
std::optional<VerifiedHorizon> verify_horizon(std::span<const std::uint8_t> rgba,
        std::size_t width,std::size_t height,Direction3d down,bool align_sampling_charts=false);
std::optional<VerifiedHorizon> verify_horizon_in_covered_headings(std::span<const std::uint8_t> rgba,
        std::size_t width,std::size_t height,Direction3d down);
std::optional<VerifiedHorizon> verify_nominal_line_horizon(std::span<const std::uint8_t> rgba,
        std::size_t width,std::size_t height);
std::optional<VerifiedHorizon> verify_partial_ring_line_horizon(std::span<const std::uint8_t> rgba,
        std::size_t width,std::size_t height,Direction3d ring_down);
Direction3d horizon_down(const VerifiedHorizon &orientation);
inline constexpr double nadir_review_radius_degrees=12.;
RgbImage make_nadir_review_mask(std::size_t width,std::size_t height,Direction3d down);

struct FloorGridCutAudit {
    std::size_t conflicts_before=0,conflicts_after=0,changed_owners=0;
    double boundary_error_before=0.,boundary_error_after=0.;
    std::vector<std::array<std::size_t,2>> residuals{};
};

struct RegisteredFloorBoundaryEdge {
    std::size_t from,to;
    std::optional<std::array<double,3>> donor_gradient;
};

struct RegisteredFloorGradientRange {
    std::size_t from,to;
    std::array<double,3> minimum,maximum;
};

struct NadirRegistrationEvidence {
    std::string_view decision="not_verified";
    std::size_t training=0,validation=0,training_inliers=0,validated=0;
    bool cut_attempted=false,cut_applied=false;
    std::size_t cut_initial_conflicts=0,cut_repaired_labels=0;
    std::size_t luminance_samples=0,luminance_bad_before=0,luminance_bad_after=0;
    double luminance_before=0.,luminance_after=0.;
    std::size_t luminance_export_edges=0,luminance_export_new_outliers=0;
    double luminance_export_before=0.,luminance_export_after=0.;
    bool luminance_applied=false;
    std::optional<std::size_t> luminance_guarded_pixels{};
    std::optional<std::size_t> native_sample_pixels{};
    std::optional<FloorGridCutAudit> grid_cut{};
    std::optional<std::vector<RegisteredFloorBoundaryEdge>> final_boundary;

};

// Fit candidate local plane warps using original RGB windows around real
// ownership transitions. The emitted mappings are proposals for export replay.
std::vector<FloorSeamChain> write_floor_seam_proposals(const RgbImage &seam_ownership,std::span<const std::uint8_t> candidate_rgba,
        std::span<const std::filesystem::path> originals,const std::filesystem::path &rig,
        const VerifiedHorizon &horizon,const std::filesystem::path &output,
        const std::filesystem::path &original_windows = {});

std::optional<RegisteredNadirView> register_nadir_view(std::span<const std::uint8_t> recorded,
        std::span<const std::uint8_t> display,const FloorPreviewGuide &guide,Direction3d down,
        bool fill_observed_gap=false,NadirRegistrationEvidence *evidence=nullptr,
        bool align_to_verified_down=false,bool guard_floor_tone=false,bool native_floor_samples=false,
        bool cut_floor_grid=false);
}
