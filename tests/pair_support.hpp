#pragma once
#include "panorama/codecs.hpp"
#include "panorama/match_visualization.hpp"
#include "panorama/matching.hpp"
#include <filesystem>
#include <string>
namespace verification {
panorama::RgbImage read_ppm(const std::filesystem::path &path);
std::vector<panorama::Keypoint> read_pair_keypoints(const std::filesystem::path &path);
std::vector<panorama::PatchDescriptor> read_pair_descriptors(const std::filesystem::path &path);
struct ParsedProposal {
    std::size_t query, train;
    double distance, second, ratio;
    std::string decision;
};
std::vector<ParsedProposal> read_pair_proposals(const std::filesystem::path &path);
using ReferenceHomography = std::array<double, 9>;
ReferenceHomography read_reference_homography(const std::filesystem::path &path);
ReferenceHomography inverse_reference_homography(const ReferenceHomography &h);
double reference_transfer_error(const ReferenceHomography &h, const ReferenceHomography &inverse, double ax, double ay,
                                double bx, double by);
panorama::LineAssessment error_assessment(double error);
} // namespace verification
