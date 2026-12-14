#pragma once

#include "fisheye_factory_geometry.hpp"

#include <array>
#include <filesystem>
#include <span>
#include <vector>

namespace panorama::fisheye_cli {

enum class NativeWindowKind { primary, oblique, reciprocal };
struct NativeWindowMatch {
    double angle;
    cv::Point2d first_shift, second_shift;
};

// Shifts are expressed in the tangent axes of the selected chart at 2048 px.
std::vector<NativeWindowMatch> recover_factory_windows(const std::array<cv::Mat,2>& gray,
    capture_calibration::Ray centre,const SeamSourceProjection& project,
    NativeWindowKind kind,FactoryEdgeStatus expected);

// Summarize the selected automatic factory export without changing its decision.
void write_factory_acceptance_review(const std::filesystem::path& output);

struct FactoryRingAlignment;
#ifdef PANORAMA_HAVE_FACTORY_WALL
void refine_factory_ring_structure(const std::filesystem::path&,const FactoryCapture&,
    std::span<const std::array<double,3>>,const FactoryRingAlignment&);
void refine_factory_observed_wall(const std::filesystem::path&,const FactoryCapture&,
    std::span<const std::array<double,3>>);
#endif

void refine_factory_local_reprojection(const std::filesystem::path& output,const FactoryCapture& capture,
    const FactoryRingAlignment& alignment,std::span<const std::array<double,3>> gains);
} // namespace panorama::fisheye_cli
