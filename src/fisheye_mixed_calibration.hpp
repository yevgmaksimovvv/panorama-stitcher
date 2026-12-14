#pragma once

#include "panorama/fisheye_refinement.hpp"
#include "panorama/image.hpp"

#include <filesystem>

namespace panorama::fisheye_cli {

struct MixedOpticsCamera {
    SeriesFrame working;
    double focal, cubic;
    Point2d centre;
    std::optional<Homography> optical_to_reference;
    FisheyeProjection projection = FisheyeProjection::equidistant;
    double quintic = 0.; // Additional measured angular term, absent in legacy fits.
    FisheyeSensor sensor() const;
};

struct MixedCalibration {
    std::vector<MixedOpticsCamera> cameras;
    bool individual_centres = false;
    bool rectilinear = false;
    std::vector<MixedOpticsCamera> rectilinear_candidate{};
};

// Inputs are in the same content order used to match the observations.
// Reports preserve the model-check split and the final holdout separately.
// The automatic route may request a ledger of unresolved radial camera pairs.
MixedCalibration calibrate_mixed_fisheye(const std::filesystem::path &evidence,
    std::span<const SeriesFrame> frames,std::span<const SeriesFitMatch> observations,
    bool consider_rectilinear,bool record_unlocated_pairs=false,bool recover_disconnected_reference=false);
MixedCalibration calibrate_mixed_fisheye(const std::filesystem::path &evidence,
    std::span<const SeriesFrame> frames,std::span<const SeriesFitMatch> observations,
    bool consider_rectilinear,bool record_unlocated_pairs,bool recover_disconnected_reference,
    bool try_angular_optics,bool bounded_calibration=false);


std::vector<SeriesFitMatch> match_opencv_sift_spatial(std::span<const RgbImage> images);

// Only for complete radial camera sets; the selected gauge, not a pre-fit model.
void write_render_poses(const std::filesystem::path&,std::span<const MixedOpticsCamera>);

// Separate controls, automatic lens-family selection and a fresh held-out
// graph. A failed trial must not alter any previously selected model.
std::vector<MixedOpticsCamera> recover_equal_area(const std::filesystem::path& out,
    std::span<const SeriesFrame> frames,std::span<const MixedOpticsCamera> base,
    std::span<const SeriesFitMatch> primary,std::span<const SeriesFitMatch> spatial);

// Preserve every original located camera and join new poses only across held-out evidence.
std::vector<MixedOpticsCamera> extend_mixed_calibration(const std::filesystem::path &evidence,
    std::span<const MixedOpticsCamera> baseline,std::span<const MixedOpticsCamera> alternative,
    std::span<const SeriesFitMatch> spatial_observations);

// Compare camera models on the original withheld observations after excluding them from the spatial fit.
std::vector<MixedOpticsCamera> rebase_mixed_calibration(const std::filesystem::path &evidence,
    std::span<const SeriesFrame> frames,std::span<const MixedOpticsCamera> baseline,
    std::span<const SeriesFitMatch> primary_matches,std::span<const SeriesFitMatch> spatial_matches,
    bool consider_rectilinear,bool bounded_calibration=false,
    std::span<const MixedOpticsCamera> shared_seed={});

} // namespace panorama::fisheye_cli
