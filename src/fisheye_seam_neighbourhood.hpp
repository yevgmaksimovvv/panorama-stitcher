#pragma once

#include "fisheye_factory_geometry.hpp"
#include <cstdint>
#include <vector>

namespace panorama::fisheye_cli {
inline constexpr int seam_chart_side=512;
inline constexpr int seam_template_radius=5;
inline constexpr int seam_search_radius=6;

struct SeamChart {
    cv::Vec3d forward,right,down;
    cv::Vec3d ray(cv::Point2d pixel) const;
    cv::Point2d coordinate(cv::Vec3d ray) const;
};
SeamChart seam_chart(int yaw,int pitch,double yaw_offset=0.,double pitch_offset=0.);

enum class SeamLandmarkStatus {
    confirmed, crossing_displaced, single_source_displaced, export_displaced, export_unconfirmed
};

struct SeamLandmark {
    int yaw,pitch;
    cv::Point first,second;
    int source;
    SeamLandmarkStatus status;
};

struct SeamNeighbourhoodGrid {
    double yaw_offset=0.,pitch_offset=0.;
    // Optional source-independent sampling domain on the exported sphere. The
    // same mask before and after a cut keeps its witnesses comparable.
    std::span<const std::uint8_t> region{};
};

struct SeamNeighbourhoodReview {
    std::size_t confirmed=0;
    std::size_t native_displaced=0;
    std::size_t crossing_displaced=0;
    std::size_t export_displaced=0;
    std::size_t export_unconfirmed=0;
    std::size_t native_unmeasured=0;
    std::size_t seam_faces=0;
    std::size_t unmeasured_faces=0;

    // This is a sampled additional check; the exact edge review is still required.
    bool supports_verification() const {
        return confirmed && !crossing_displaced && !export_displaced && !export_unconfirmed && !unmeasured_faces;
    }
};

SeamNeighbourhoodReview review_seam_neighbourhood(const std::filesystem::path& directory,
    std::span<const std::uint8_t> selected_png,const RgbImage& owners,
    std::span<const RgbImage* const> sources,const SeamSourceProjection& project,
    SeamNeighbourhoodGrid grid={},std::vector<SeamLandmark>* landmarks=nullptr);
}
