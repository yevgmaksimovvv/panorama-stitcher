#include "rim_visibility.hpp"
#include "panorama/resampling.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace panorama::fisheye_cli {
bool RimVisibility::contains(Point2d p,Use use) const {
    if (support.empty() || !std::isfinite(p.x) || !std::isfinite(p.y) ||
        p.x<footprint || p.y<footprint || p.x+footprint>width-1. || p.y+footprint>height-1.)
        return false;
    if (use==Use::sample && !bound.contains_interpolation_taps(p)) return false;
    const auto left=std::size_t(std::floor(p.x-footprint)),right=std::size_t(std::ceil(p.x+footprint));
    const auto top=std::size_t(std::floor(p.y-footprint)),bottom=std::size_t(std::ceil(p.y+footprint));
    for (auto y=top;y<=bottom;++y)
        for (auto x=left;x<=right;++x)
            if (!support[y*width+x]) return false;
    return true;
}

RimVisibility optical_path_field(const RgbImage& image,const FisheyeApertureReview& review) {
    if (!review.used_sensor_border_profile || !review.aperture) return {};
    const auto &disk=*review.aperture;
    const auto area=checked_area(image.width,image.height);
    if (!area || area>maximum_resampling_source_pixels || image.pixels.size()!=3*area ||
        !std::isfinite(review.step) || review.step<1. ||
        !std::isfinite(disk.measured_radius) || !(disk.usable_radius>=1.) ||
        !(disk.centre.x>=0. && disk.centre.x<=image.width-1. &&
          disk.centre.y>=0. && disk.centre.y<=image.height-1.))
        throw std::invalid_argument("Invalid native rim evidence");
    // Match the sensor-border detector's inward guard, but do not assume
    // that the shortest sensor dimension constrains all other directions.
    double edge=disk.measured_radius;
    for (const auto& hit:review.observations) {
        if (hit.state==FisheyeRimState::rim && hit.fit_error>=0. && hit.fit_error<=3*review.step)
            edge=std::min(edge,std::hypot(hit.pixel.x-disk.centre.x,hit.pixel.y-disk.centre.y));
    }
    const double limit=edge-(border_fisheye_margin_steps+std::numbers::sqrt2)*review.step;
    if (limit<=disk.usable_radius) return {};
    const auto cx=int(std::lround(disk.centre.x)),cy=int(std::lround(disk.centre.y));
    const int w=int(image.width),h=int(image.height);
    RimVisibility field{image.width,image.height,review.step,{disk.centre,disk.measured_radius,limit},
                        std::vector<std::uint8_t>(area)};
    const auto dark=int(review.border_black_level)+fisheye_rim_black_level_limit;
    // Dynamic programming version of observed_rim_contains_taps: each
    // native tap consults only its predecessor towards the disk. Use the
    // same vertical step on ties, regardless of the order of the quadrants.
    for (int sy:{-1,1}) for (int y=cy+(sy>0);y>=0 && y<h;y+=sy)
        for (int sx:{-1,1}) for (int x=cx+(sx>0);x>=0 && x<w;x+=sx) {
            const auto idx=std::size_t(y)*image.width+std::size_t(x);
            const double dx=x-disk.centre.x,dy=y-disk.centre.y,r2=dx*dx+dy*dy;
            if (r2<=disk.usable_radius*disk.usable_radius) {
                field.support[idx]=1;
                continue;
            }
            if (r2>disk.measured_radius*disk.measured_radius) continue;
            const auto *rgb=image.pixels.data()+3*idx;
            if (std::min({rgb[0],rgb[1],rgb[2]})<=dark) continue;
            const auto next=std::abs(dx)>std::abs(dy) ? (dx>0 ? idx-1 : idx+1)
                                                       : (dy>0 ? idx-image.width : idx+image.width);
            field.support[idx]=field.support[next];
        }
    return field;
}
} // namespace panorama::fisheye_cli
