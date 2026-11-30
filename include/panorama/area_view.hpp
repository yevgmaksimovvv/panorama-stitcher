#pragma once
#include "panorama/image.hpp"

namespace panorama {
struct AreaViewTile {
    std::size_t first=0,second=0,scale=0;
    std::span<const std::uint8_t> rgba;
};
struct AreaViewConfig {
    std::size_t width=960,height=540;
    double centre_x=0,centre_y=0,zoom=1;
};
struct AreaView {
    RgbImage rgb;
    std::vector<double> coverage;
};

// Centre coordinates use the coarse image's pixel-centre convention.
// Detail tiles replace only the subpixel support of their two parent cells.
AreaView render_area_view(std::size_t width,std::size_t height,std::span<const std::uint8_t> rgba,
                         std::span<const AreaViewTile> details,const AreaViewConfig &config);
} // namespace panorama
