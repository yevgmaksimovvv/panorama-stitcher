#pragma once

#include "panorama/fisheye_aperture.hpp"

namespace panorama::fisheye_cli {

// The disk clipped to the short side remains the primary measurement.
// An illuminated path inside the guarded outer radius can supply a
// secondary observation; nearer the rim it can only corroborate a peer.
struct RimVisibility {
    std::size_t width{},height{};
    double footprint{};
    CircularFisheyeAperture bound{};
    std::vector<std::uint8_t> support{};
    enum class Use { sample, witness };
    bool contains(Point2d p,Use use=Use::sample) const;
};

RimVisibility optical_path_field(const RgbImage& image,const FisheyeApertureReview& review);

} // namespace panorama::fisheye_cli
