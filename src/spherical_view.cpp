#include "panorama/spherical_view.hpp"
#include "panorama/rotation_camera.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace panorama {
namespace {
constexpr auto pi=std::numbers::pi;
using Premultiplied=std::array<double,6>;

Premultiplied interpolate(const Premultiplied &a,const Premultiplied &b,double fraction) {
    Premultiplied result;
    for (std::size_t c=0;c<result.size();++c)
        result[c]=std::lerp(a[c],b[c],fraction);
    return result;
}
} // namespace

SphericalView render_spherical_view(std::size_t sphere_width,std::size_t sphere_height,
                                    std::span<const std::uint8_t> rgba,const SphericalViewConfig &config,
                                    std::span<const std::uint8_t> inferred,std::span<const std::uint8_t> transition) {
    const auto input_area=checked_area(sphere_width,sphere_height);
    const auto area=checked_area(config.width,config.height);
    if (sphere_height<2 || sphere_width%2 || sphere_width/2!=sphere_height ||
        input_area>maximum_original_image_pixels || rgba.size()!=4*input_area)
        throw std::invalid_argument("Expected a 2:1 RGBA8 spherical panorama");
    if (area>maximum_original_image_pixels || !std::isfinite(config.yaw) || !std::isfinite(config.pitch) ||
        std::abs(config.pitch)>pi/2 || !std::isfinite(config.roll) || !(config.horizontal_fov>0 && config.horizontal_fov<pi))
        throw std::invalid_argument("Invalid perspective view size or angle");

    if ((!inferred.empty() && inferred.size()!=input_area) ||
        (!transition.empty() && transition.size()!=input_area))
        throw std::invalid_argument("Provenance masks must match the spherical image");
    if (!inferred.empty() || !transition.empty())
        for (std::size_t p=0;p<input_area;++p) {
            const auto restored=inferred.empty() ? 0 : inferred[p];
            const auto combined=transition.empty() ? 0 : transition[p];
            if ((combined && restored) || restored+combined>rgba[4*p+3])
                throw std::invalid_argument("Inferred and mixed colour coverage must be disjoint and observed");
        }

    std::array<double,256> linear;
    for (std::size_t i=0;i<linear.size();++i)
        linear[i]=srgb_to_linear(i/255.);
    const auto pixel=[&](std::size_t col,std::size_t row) {
        const auto index=row*sphere_width+col;
        const auto p=4*index;
        const double alpha=rgba[p+3]/255.;
        return Premultiplied{alpha*linear[rgba[p]],alpha*linear[rgba[p+1]],alpha*linear[rgba[p+2]],alpha,
                             inferred.empty() ? 0. : inferred[index]/255.,
                             transition.empty() ? 0. : transition[index]/255.};
    };
    const auto pole=[&](std::size_t row) {
        Premultiplied result{};
        for (std::size_t x=0;x<sphere_width;++x) {
            const auto rgba=pixel(x,row);
            for (std::size_t c=0;c<result.size();++c)
                result[c]+=rgba[c];
        }
        for (auto &v:result)
            v/=sphere_width;
        return result;
    };
    const auto north=pole(0),south=pole(sphere_height-1);
    const auto sample=[&](Point2d p) {
        const auto last=double(sphere_height-1);
        const auto floor=std::floor(p.x);
        const auto col=floor<0 ? sphere_width-1 : std::size_t(floor);
        const auto next=(col+1)%sphere_width;
        const auto row=[&](std::size_t y) {
            return interpolate(pixel(col,y),pixel(next,y),p.x-floor);
        };
        // All meridians meet at the pole, halfway beyond the last sample row.
        if (p.y<0)
            return interpolate(north,row(0),std::clamp(2*(p.y+.5),0.,1.));
        if (p.y>=last)
            return interpolate(row(sphere_height-1),south,std::clamp(2*(p.y-last),0.,1.));
        const auto y=std::size_t(p.y);
        return interpolate(row(y),row(y+1),p.y-y);
    };

    auto yaw=std::remainder(config.yaw,2*pi);
    if (yaw==pi)
        yaw=-pi;
    const auto pitch=config.pitch;
    const auto forward=angles_direction({yaw,pitch});
    Direction3d right{std::cos(yaw),0,-std::sin(yaw)};
    Direction3d down{std::sin(pitch)*std::sin(yaw),std::cos(pitch),std::sin(pitch)*std::cos(yaw)};
    if (config.roll!=0) {
        const auto c=std::cos(config.roll),s=std::sin(config.roll);
        const auto original=right;
        right={c*right.x-s*down.x,c*right.y-s*down.y,c*right.z-s*down.z};
        down={c*down.x+s*original.x,c*down.y+s*original.y,c*down.z+s*original.z};
    }
    const auto scale=2*std::tan(config.horizontal_fov/2)/config.width;
    SphericalView result{{config.width,config.height,std::vector<std::uint8_t>(3*area)},std::vector<double>(area),{}, {}};
    if (!inferred.empty())
        result.inferred_coverage.resize(area);
    if (!transition.empty())
        result.transition_coverage.resize(area);
    for (std::size_t y=0;y<config.height;++y)
        for (std::size_t x=0;x<config.width;++x) {
            const auto u=(x+.5-config.width*.5)*scale,v=(y+.5-config.height*.5)*scale;
            const Direction3d ray{forward.x+u*right.x+v*down.x,
                                  forward.y+v*down.y+u*right.y,
                                  forward.z+u*right.z+v*down.z};
            const auto value=sample(equirectangular_coordinate(ray,sphere_width,sphere_height));
            const auto index=y*config.width+x;
            result.coverage[index]=std::clamp(value[3],0.,1.);
            if (!inferred.empty())
                result.inferred_coverage[index]=std::clamp(value[4],0.,result.coverage[index]);
            if (!transition.empty())
                result.transition_coverage[index]=std::clamp(value[5],0.,result.coverage[index]);
            if (result.coverage[index]>0)
                for (std::size_t c=0;c<3;++c) {
                    const auto raw=std::clamp(value[c]/value[3],0.,1.);
                    result.rgb.pixels[3*index+c]=std::uint8_t(std::lround(255*linear_to_srgb(raw)));
                }
        }
    return result;
}
} // namespace panorama
