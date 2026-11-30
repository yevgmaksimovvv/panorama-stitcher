#pragma once

#include "panorama/image.hpp"
#include <numbers>

namespace panorama {
struct SphericalViewConfig {
    std::size_t width=960,height=540;
    double yaw=0,pitch=0,horizontal_fov=std::numbers::pi/2;
    double roll=0;
};

struct SphericalView {
    RgbImage rgb;
    std::vector<double> coverage;
    std::vector<double> inferred_coverage; // Absolute coverage; empty without a source mask.
    std::vector<double> transition_coverage; // Coverage inside the separately verified display transition.
};

// Render a pinhole view from straight-alpha RGBA8 sRGB. Angles are radians;
// positive pitch looks up. Unknown samples contribute no colour.
// A supplied mask stores inferred coverage in 0..255, at most source alpha.
// The same footprint transports colour, total coverage and the disjoint provenance masks.
SphericalView render_spherical_view(std::size_t sphere_width,std::size_t sphere_height,
                                    std::span<const std::uint8_t> rgba,const SphericalViewConfig &config={},
                                    std::span<const std::uint8_t> inferred={},
                                    std::span<const std::uint8_t> transition={});
} // namespace panorama
