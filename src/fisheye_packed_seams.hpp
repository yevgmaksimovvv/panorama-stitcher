#pragma once

#include "fisheye_seam_neighbourhood.hpp"
#include "panorama/image.hpp"
#include <opencv2/core.hpp>
#include <functional>

namespace panorama::fisheye_cli {

using PackedSeamSample=std::function<std::optional<cv::Vec3d>(std::size_t,cv::Vec3d)>;

struct PackedSeamCandidate {
    cv::Mat rgba;
    RgbImage owners; // source slot plus one in the green channel
    std::vector<std::uint8_t> changes;
    std::size_t moved=0,proposals=0,rejected=0;
};

// Only ownership may change. Every changed RGB value comes from the
// corresponding acquired lens and the selected calibration and gain.
PackedSeamCandidate propose_packed_seams(const cv::Mat& rgba,const RgbImage& owners,
    std::span<const SeamLandmark> landmarks,const PackedSeamSample& sample);

std::size_t audit_packed_seam_colours(const cv::Mat& before,const PackedSeamCandidate& candidate,
    const RgbImage& old_owners,const PackedSeamSample& sample);

}
