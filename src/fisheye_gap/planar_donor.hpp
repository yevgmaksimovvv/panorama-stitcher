#pragma once

#include "../fisheye_mixed_calibration.hpp"
#include "panorama/fisheye_aperture.hpp"

#include <opencv2/core.hpp>
#include <string>
#include <functional>

namespace panorama::fisheye_cli {

struct PlanarDonorView {
    std::filesystem::path original;
    std::string sha256;
    MixedOpticsCamera model;
    FisheyeAcquiredAperture aperture;
    bool aperture_measured;
};

void write_outer_signal_evidence(const std::filesystem::path& result,std::span<const PlanarDonorView> views);

// Bilinear RGB from a verified four-tap footprint in the original sensor.
cv::Vec4b sample_donor_bgra(const RgbImage &source,Point2d p);

// Independent partial candidate for uncertain rays on already located cameras.
// No candidate pixels are added to the measured visibility ledger.
void write_aperture_donor_preview(const std::filesystem::path &result,std::span<const PlanarDonorView> views);

// The optional review consumes a same-plane projection in the overlap, once per
// accepted component. Its output never participates in camera or seam estimation.
using PlanarOverlapReview=std::function<void(const cv::Mat& strict,const cv::Mat& donor,
    const cv::Mat& component,cv::Vec3d direction)>;

void write_shifted_donor_review(const std::filesystem::path& native,
    const std::vector<RgbImage>& working,std::span<const PlanarDonorView> views,
    const std::filesystem::path& matcher,const std::filesystem::path& lama);

// Diagnostic only. Neither the native composition nor its visibility decisions
// are changed, even when a moved original passes the planar geometry checks.
void write_planar_donor_preview(const std::filesystem::path &result,
    std::span<const PlanarDonorView> views, std::span<const SeriesFitMatch> matches,
    const std::filesystem::path& source_directory={},const PlanarOverlapReview& review={});

}  // namespace panorama::fisheye_cli
