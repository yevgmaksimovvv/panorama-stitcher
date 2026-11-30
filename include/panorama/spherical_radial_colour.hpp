#pragma once

#include "panorama/spherical_composition.hpp"

namespace panorama {
struct SphericalRadialColourCheck {
    std::size_t first = 0,second = 0,channel = 0,training = 0,validation = 0;
    double raw_p95 = -1,corrected_p95 = -1;
};
struct SphericalRadialColour {
    std::vector<std::array<double,3>> centre_gains;
    double quadratic = 0,quartic = 0,largest_radius_squared = 0;
    std::vector<SphericalRadialColourCheck> checks;
    bool candidate_available = false,monotonic = false,heldout_supported = false;
    std::array<double,3> gain(std::size_t source,double radius_squared) const;
};
enum class RadialProfilePolicy { monotonic,free_diagnostic };
struct RadialNativeColour {
    std::size_t first,second;
    std::array<double,3> a,b;
    double first_radius_squared,second_radius_squared;
};

// Shared optical attenuation with per-source colour exposure. Training and
// validation use fixed disjoint spherical blocks and unaltered original RGB.
SphericalRadialColour fit_spherical_radial_colour(std::size_t sources,const SphericalSourceSampler &sample,
                                                 RadialProfilePolicy policy = RadialProfilePolicy::monotonic,
                                                 double output_radius_squared = 0,
                                                 std::span<const RadialNativeColour> original_training = {});
} // namespace panorama
