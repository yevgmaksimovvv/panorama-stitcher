// Extracted from tests/probe_fisheye_feature_charts.cpp and its includes.
// Original implementation by MyWurger (687efbb), chosen rig handling by
// YevgMaksimov (2655b71).
#pragma once

#include "fisheye_ground.hpp"
#include "support/native_probe_io.hpp"
#include "panorama/detail/fisheye_native_matching.hpp"
#include "panorama/fisheye_aperture.hpp"
#include "panorama/fisheye_plane.hpp"

#include <opencv2/core.hpp>
#include <set>
#include <utility>

namespace panorama::fisheye_cli::ground_detail {
namespace fs = std::filesystem;

struct FrozenGroundRig {
    verification::native_io::Table records;
    FisheyeOriginalRig geometry;
};

void prepare_output(const fs::path &out);
FrozenGroundRig read_ground_rig(const fs::path &rig, bool prepared_charts = false);

constexpr int optical_black_code = 8;
struct SampledFrame {
    cv::Mat gray,valid;
    FisheyeSensor lens;
};
struct Features {
    std::vector<Point2d> positions;
    cv::Mat descriptors;
};
struct RingPlane {
    Direction3d centre,normal;
};

Direction3d transform(const Homography &m,Direction3d d,bool transpose=false);
bool acquired_ground_taps(const RgbImage &image,const std::optional<FisheyeAcquiredAperture> &aperture,
                          Point2d p,Direction3d ray);
cv::Mat support(const cv::Mat &gray);
std::vector<std::pair<int,int>> match(const Features &a,const Features &b);
std::vector<std::pair<int,int>> match_in_circular_neighbourhood(const Features &a,const Features &b,
                                                               double period,double radius);
std::optional<RingPlane> estimate_ring_plane(std::span<const Direction3d> axes);
Features detect(const SampledFrame &source,bool stereo);

struct LineProfile {
    std::array<double,9> values{};
};
struct GroundLineObservation {
    std::size_t frame;
    Point2d at,normal;
    double normal_displacement,original_pixels_per_chart_unit;
    std::size_t tile;
    bool heldout;
};

struct GroundLineWarp {
    Homography warp=identity_homography;
    std::size_t count=0,rank=0;
    bool available=false;
};
constexpr double ground_line_half=384;

std::optional<LineProfile> ground_line_profile(std::span<const float> chart,std::size_t width,Point2d p,
                                             Point2d normal,double minimum_stddev);
std::optional<double> ground_line_offset(const LineProfile &source,std::span<const float> target,
                                        std::size_t width,Point2d centre,Point2d normal,
                                        const NativeImageGeometryConfig &config);
Point2d ground_line_coordinates(Point2d p);
double ground_line_native_error(const GroundLineObservation &o,const Homography &warp);
GroundLineWarp fit_ground_line_warp(std::span<const GroundLineObservation> input,std::size_t parameters,
                                   double radius,const std::set<std::size_t> &contradicted,
                                   const NativeImageGeometryConfig &config);

constexpr std::size_t gap_chart_width=769;
constexpr double gap_chart_span=(gap_chart_width-1)*.5;
constexpr int gap_patch_radius=8,gap_search_radius=8;
constexpr int gap_search_side=2*gap_search_radius+1;
using GapDescriptor=std::array<double,81>;
using GapScores=std::array<double,gap_search_side*gap_search_side>;
constexpr int floor_correlation_radius=2*gap_patch_radius;
struct MaskedFloorOffset {
    Point2d shift;
    double coefficient;
    int common_samples;
};

std::vector<float> smooth_ground_chart(std::span<const float> chart);
std::optional<GapDescriptor> gap_descriptor(std::span<const float> chart,Point2d p,double minimum_stddev,
                                             std::string_view *reason=nullptr);
std::optional<Point2d> search_gap_chart(const GapDescriptor &source,std::span<const float> target,
                                       Point2d p,const NativeImageGeometryConfig &config);
Point2d refine_gap_minimum(const GapScores &scores,Point2d integer);
Point2d gap_displacement(std::size_t candidate);
std::optional<Point2d> best_gap_displacement(const GapScores &scores,const NativeImageGeometryConfig &config,
                                             std::string_view *reason=nullptr);
std::optional<Point2d> agree_gap_windows(std::span<const GapScores *const> evidence,
                                        const NativeImageGeometryConfig &config,std::string_view *reason);
std::optional<MaskedFloorOffset> correlate_masked_floor(
    std::span<const float> source,std::span<const float> target,Point2d centre,
    const NativeImageGeometryConfig &config);

struct GroundCandidate {
    bool patch_written = false;
    std::optional<FloorPreviewGuide> preview_guide;
};

GroundCandidate review_ground_charts(const fs::path &run,const fs::path &out,std::size_t attached,
                          const verification::native_io::Table &records,const FisheyeOriginalRig &rig,
                          std::span<const fs::path> paths,bool native,const std::optional<fs::path> &base_seams,
                          bool compare_references,bool line_audit,bool gap_audit,bool external_attachment=false,
                          bool request_preview_guide=false);

} // namespace panorama::fisheye_cli::ground_detail
