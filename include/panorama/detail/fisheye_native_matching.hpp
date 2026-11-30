#pragma once

#include "panorama/fisheye_refinement.hpp"
#include "panorama/native_image_geometry.hpp"

namespace panorama::detail::native_fisheye {
inline constexpr int original_crop_radius = fisheye_original_crop_radius;
inline constexpr double disjoint_crop_centres = 2*original_crop_radius+1;

struct NativeTrial {
    std::string_view status = "original_projection_unavailable";
    double drift = -1, colour_gap = -1, descriptor_distance = -1;
    bool pass = false;
    std::optional<Point2d> matched;
};

bool sample_centre(const RgbImage &image,Point2d p);
std::array<double,256> linear_table();
std::array<double,3> native_rgb(const RgbImage &image,Point2d p,const std::array<double,256> &table);
NativeImageGeometryConfig patch_config();
NativeTrial audit_patch(const RgbImage &a,const RgbImage &b,Point2d p,
                        const NativeCoordinateMap &forward,const NativeCoordinateMap &backward,
                        const std::array<double,256> &table,const NativeImageGeometryConfig &config,
                        const NativeCoordinateMap *sampling_reference=nullptr);
NativeTrial remeasure_anchor(const RgbImage &a,const RgbImage &b,PointPair p,
                             const NativeCoordinateMap &forward,const NativeCoordinateMap &backward,
                             const std::array<double,256> &table);
} // namespace panorama::detail::native_fisheye
