#pragma once
#include <opencv2/core.hpp>
#include "../fisheye_mixed_calibration.hpp"
#include "panorama/fisheye_aperture.hpp"
#include <filesystem>
namespace panorama::fisheye_cli {
struct PairProfileRequest {
    std::filesystem::path profile, matcher;
};
struct ProfileExposure {
    std::filesystem::path original;
    std::string sha256;
    SeriesFrame native, working;
    CircularFisheyeAperture aperture;
};
struct ProfilePairSolution {
    MixedCalibration geometry;
    cv::Mat stable_sources; // Two source bits at the requested spherical resolution.
    std::vector<SeriesFitMatch> matches;
};
bool profile_full_raster_supported(const std::filesystem::path &result);
ProfilePairSolution recover_calibrated_pair(const PairProfileRequest &request,
                                            const std::array<ProfileExposure, 2> &exposures,
                                            const std::filesystem::path &logs, std::size_t sphere_width);
} // namespace panorama::fisheye_cli
