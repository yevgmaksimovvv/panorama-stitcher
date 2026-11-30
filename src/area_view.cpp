#include "panorama/area_view.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

namespace panorama {
namespace {
struct Support {
    std::span<const std::uint8_t> rgba;
    std::size_t scale,stride,x,y;

    const std::uint8_t *pixel(std::size_t col,std::size_t row) const {
        return rgba.data()+4*((y+row)*stride+x+col);
    }
};
struct Box {
    double x0,y0,x1,y1;
};
struct Moment {
    double coverage=0;
    std::array<double,3> rgb{};

    void add(const std::uint8_t *pixel,double area,const std::array<double,256> &linear) {
        const auto weight=area*pixel[3]/255.;
        coverage+=weight;
        for (std::size_t c=0;c<rgb.size();++c)
            rgb[c]+=weight*linear[pixel[c]];
    }
};

bool same_support(const Support &a,const Support &b) {
    for (std::size_t y=0;y<a.scale;++y)
        for (std::size_t x=0;x<a.scale;++x)
            if (!std::equal(a.pixel(x,y),a.pixel(x,y)+4,b.pixel(x,y)))
                return false;
    return true;
}

std::unordered_map<std::size_t,Support> bind_tiles(std::size_t width,std::size_t area,
                                                 std::span<const AreaViewTile> details) {
    std::unordered_map<std::size_t,Support> support;
    for (const auto &tile:details) {
        const auto scale=tile.scale;
        if (tile.first>=area || tile.second>=area || !scale || scale>128 || !std::has_single_bit(scale) ||
            tile.rgba.size()!=8*scale*scale)
            throw std::invalid_argument("Invalid native area detail");
        const bool horizontal=tile.second==tile.first+1 && tile.first/width==tile.second/width;
        if (!horizontal && tile.second!=tile.first+width)
            throw std::invalid_argument("Native area detail parents are not adjacent");
        const auto stride=horizontal ? 2*scale : scale;
        const auto take=[&](std::size_t parent,Support candidate) {
            const auto [it,inserted]=support.try_emplace(parent,candidate);
            if (inserted)
                return;
            if (it->second.scale<candidate.scale)
                it->second=candidate;
            else if (it->second.scale==candidate.scale && !same_support(it->second,candidate))
                throw std::invalid_argument("Native area details disagree on a shared parent pixel");
        };
        take(tile.first,{tile.rgba,scale,stride,0,0});
        take(tile.second,{tile.rgba,scale,stride,horizontal ? scale : 0,horizontal ? 0 : scale});
    }
    return support;
}

void integrate_detail(Moment &out,const Support &tile,Box in,const std::array<double,256> &linear) {
    const auto n=double(tile.scale);
    in={in.x0*n,in.y0*n,in.x1*n,in.y1*n};
    const auto row_end=std::size_t(std::ceil(in.y1)),col_end=std::size_t(std::ceil(in.x1));
    for (std::size_t y=std::size_t(in.y0);y<row_end;++y) {
        const auto height=std::min(in.y1,double(y+1))-std::max(in.y0,double(y));
        for (std::size_t x=std::size_t(in.x0);x<col_end;++x) {
            const auto width=std::min(in.x1,double(x+1))-std::max(in.x0,double(x));
            out.add(tile.pixel(x,y),width*height/(n*n),linear);
        }
    }
}
} // namespace

AreaView render_area_view(std::size_t width,std::size_t height,std::span<const std::uint8_t> rgba,
                         std::span<const AreaViewTile> details,const AreaViewConfig &config) {
    const auto area=checked_area(width,height),view_area=checked_area(config.width,config.height);
    if (area>maximum_original_image_pixels || rgba.size()!=4*area || view_area>maximum_original_image_pixels)
        throw std::invalid_argument("Invalid planar image or view size");
    const auto step=1/config.zoom;
    if (!std::isfinite(config.centre_x) || !std::isfinite(config.centre_y) || !(step>0) || !std::isfinite(step) ||
        !std::isfinite(step*step) || !(step*step>0))
        throw std::invalid_argument("Invalid planar viewport coordinates or zoom");
    const auto tiles=bind_tiles(width,area,details);
    std::array<double,256> linear;
    for (std::size_t i=0;i<linear.size();++i)
        linear[i]=srgb_to_linear(i/255.);
    AreaView view{{config.width,config.height,std::vector<std::uint8_t>(3*view_area)},
                  std::vector<double>(view_area)};
    const auto x_edge=[&](std::size_t x){return config.centre_x+.5+(x-.5*config.width)*step;};
    const auto y_edge=[&](std::size_t y){return config.centre_y+.5+(y-.5*config.height)*step;};
    for (std::size_t y=0;y<config.height;++y)
        for (std::size_t x=0;x<config.width;++x) {
            const Box box{x_edge(x),y_edge(y),x_edge(x+1),y_edge(y+1)};
            const auto support_area=(box.x1-box.x0)*(box.y1-box.y0);
            if (!(box.x1>box.x0 && box.y1>box.y0 && std::isfinite(support_area) && support_area>0))
                throw std::invalid_argument("Planar view pixel footprint is not representable");
            const Box clipped{std::clamp(box.x0,0.,double(width)),std::clamp(box.y0,0.,double(height)),
                              std::clamp(box.x1,0.,double(width)),std::clamp(box.y1,0.,double(height))};
            if (clipped.x0>=clipped.x1 || clipped.y0>=clipped.y1)
                continue;
            const auto row_end=std::size_t(std::ceil(clipped.y1)),col_end=std::size_t(std::ceil(clipped.x1));
            Moment sum;
            for (std::size_t py=std::size_t(clipped.y0);py<row_end;++py)
                for (std::size_t px=std::size_t(clipped.x0);px<col_end;++px) {
                    const Box part{std::max(0.,clipped.x0-px),std::max(0.,clipped.y0-py),
                                   std::min(1.,clipped.x1-px),std::min(1.,clipped.y1-py)};
                    const auto cell=py*width+px;
                    const auto weight=(part.x1-part.x0)*(part.y1-part.y0);
                    const auto detail=tiles.find(cell);
                    if (weight==1. || detail==tiles.end())
                        sum.add(rgba.data()+4*cell,weight,linear);
                    else
                        integrate_detail(sum,detail->second,part,linear);
                }
            const auto p=y*config.width+x;
            view.coverage[p]=std::clamp(sum.coverage/support_area,0.,1.);
            if (sum.coverage>0)
                for (std::size_t c=0;c<sum.rgb.size();++c)
                    view.rgb.pixels[3*p+c]=std::uint8_t(std::lround(255*linear_to_srgb(
                        std::clamp(sum.rgb[c]/sum.coverage,0.,1.))));
        }
    return view;
}
} // namespace panorama
