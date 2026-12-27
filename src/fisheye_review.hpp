#pragma once

#include "fisheye_commands.hpp"

#include <iosfwd>

namespace panorama::fisheye_cli {

using FisheyeMatchProvider = std::vector<SeriesFitMatch> (*)(std::span<const RgbImage>, std::ostream &);
std::vector<SeriesFitMatch> match_opencv_sift_with_cycles(std::span<const RgbImage> images, std::ostream &progress);
std::vector<SeriesFitMatch> match_opencv_sift_dual_overlap(std::span<const RgbImage> images, std::ostream &progress);
std::vector<SeriesFitMatch> match_opencv_sift_dual_neighbourhood(std::span<const RgbImage> images, std::ostream &progress);
std::vector<SeriesFitMatch> match_opencv_sift_dual_recovery(std::span<const RgbImage> images, std::ostream &progress);

enum class DualCentreReview { none, full_step, half_step };

struct ReviewOptions {
    bool remeasure = false, attach_planes = false, measure_apertures = false, compose_seams = false;
    bool refine_centre = false, floor_gap = false, radial_colour = false, isolate_view = false;
    bool refine_shape = false, rim_cells = false, refine_profile = false;
    std::size_t sphere_width=panorama::fisheye_cli::default_sphere_width;
    bool relative_aperture=false;
    bool rectilinear=false;
    bool search_relative_rim=false;
    bool rectangular_insets=false;
    std::span<const BracketAperturePair> aperture_pairs;
    bool rotation_bundle=false;
    bool rectangular_regions=false;
    bool bearing_profile=false;
    bool full_bearing_review=false;
    DualCentreReview dual_optical_centres=DualCentreReview::none;
};

struct ReviewRequest {
    std::filesystem::path output;
    std::vector<std::filesystem::path> originals;
    ReviewOptions options;
    bool require_distinct_originals=false, report_input_quality=false;
    std::optional<std::filesystem::path> extra_file, device_reference;
    FisheyeMatchProvider match_provider=nullptr;
};

// Returns the chosen rig, including a retained subset if isolation was confirmed.
[[nodiscard]] std::filesystem::path review_originals(const ReviewRequest &request, std::ostream &progress);

} // namespace panorama::fisheye_cli
