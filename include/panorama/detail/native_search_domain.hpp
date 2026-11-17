#pragma once
#include "panorama/native_image_geometry.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace panorama::detail {
inline NativeTranslationDomain native_acquired_translation_domain(std::span<const Point2d> points,
    std::size_t width,std::size_t height,std::size_t radius) {
    if(points.empty()||!width||!height||radius<2||radius>24)
        throw std::invalid_argument("Invalid native acquired translation domain");
    const auto r=double(radius);NativeTranslationDomain d{-r,r,-r,r,0};
    for(auto p:points) {
        if(!std::isfinite(p.x)||!std::isfinite(p.y)||p.x<0||p.y<0||p.x>width-1||p.y>height-1)
            throw std::invalid_argument("Unobserved zero-shift native descriptor sample");
        d.left=std::max(d.left,-p.x);d.right=std::min(d.right,double(width-1)-p.x);
        d.top=std::max(d.top,-p.y);d.bottom=std::min(d.bottom,double(height-1)-p.y);
        if(-p.x>= -r)d.acquisition_sides|=1;
        if(double(width-1)-p.x<=r)d.acquisition_sides|=2;
        if(-p.y>= -r)d.acquisition_sides|=4;
        if(double(height-1)-p.y<=r)d.acquisition_sides|=8;
    }
    return d;
}
inline std::vector<double> native_translation_axis(double low,double high,std::size_t radius,
                                                    bool limit_low,bool limit_high) {
    const auto r=double(radius);
    if(radius<2||radius>24||!std::isfinite(low)||!std::isfinite(high)||low>0||high<0||low< -r||high>r)
        throw std::invalid_argument("Invalid observed native translation interval");
    std::vector<double> axis{low,high};
    for(int k=-int(4*radius);k<=int(4*radius);++k)if(k/4.>=low&&k/4.<=high)axis.push_back(k/4.);
    std::sort(axis.begin(),axis.end());axis.erase(std::unique(axis.begin(),axis.end()),axis.end());
    // Keep a differentiable interior seed even for a physically available
    // interval narrower than the quarter-pixel lattice. Limits are included
    // themselves so a lower constrained boundary optimum cannot be hidden.
    if(axis.size()>1) {
        const auto first=(axis[0]+axis[1])/2,last=(axis[axis.size()-2]+axis.back())/2;
        if(limit_low)axis.push_back(first);if(limit_high)axis.push_back(last);
        std::sort(axis.begin(),axis.end());axis.erase(std::unique(axis.begin(),axis.end()),axis.end());
    }
    return axis;
}
inline std::vector<std::size_t> native_rectangular_minimum_indices(std::span<const double> costs,
    std::size_t columns,std::size_t rows) {
    if(!columns||!rows||columns>197||rows>197||costs.size()!=columns*rows)
        throw std::invalid_argument("Invalid acquired native correlation lattice");
    for(auto v:costs)if(std::isnan(v)||v<0)throw std::invalid_argument("Invalid acquired native correlation cost");
    std::vector<std::size_t> out;
    for(std::size_t y=0;y<rows;++y)for(std::size_t x=0;x<columns;++x) {
        const auto value=costs[y*columns+x];if(!std::isfinite(value))continue;bool minimum=true;
        for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx) {
            const auto xx=static_cast<long long>(x)+dx,yy=static_cast<long long>(y)+dy;
            if((dx||dy)&&xx>=0&&yy>=0&&xx<static_cast<long long>(columns)&&yy<static_cast<long long>(rows)&&
                costs[std::size_t(yy)*columns+std::size_t(xx)]<value-1e-12)minimum=false;
        }
        if(minimum)out.push_back(y*columns+x);
    }
    return out;
}
} // namespace panorama::detail
