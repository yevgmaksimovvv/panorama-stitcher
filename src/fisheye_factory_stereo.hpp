#pragma once

#include "fisheye_factory_orientation.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <map>
#include <numbers>
#include <optional>
#include <ostream>
#include <random>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace panorama::fisheye_cli::factory_stereo {
using capture_calibration::Calibration;
using capture_calibration::Ray;
using capture_calibration::Rotation;
using capture_calibration::project;

inline constexpr int cols=1536,rows=3072,wrap=16;
inline constexpr double step_x=1./768.,step_y=2.*std::numbers::pi/rows;

struct EpipolarGrid {
    Ray baseline,axis0,axis1;
    double separation;
    explicit EpipolarGrid(const Calibration &c) {
        const auto& t0=c.lenses[0].translation;
        const auto& t1=c.lenses[1].translation;
        const Ray d{t1[0]-t0[0],t1[1]-t0[1],t1[2]-t0[2]};
        separation=cv::norm(d);
        if (!(separation>0.)) throw std::runtime_error("Calibration lacks a finite stereo baseline");
        baseline=d/separation;
        const Ray a=std::abs(baseline[0])<.9 ? Ray{1,0,0} : Ray{0,1,0};
        axis0=cv::normalize(a-baseline*baseline.dot(a));
        axis1=baseline.cross(axis0);
    }
    Ray ray(cv::Point2d pt) const {
        const auto phi=(pt.y+.5)*step_y;
        return std::cos(phi)*axis0+std::sin(phi)*axis1+
               ((pt.x+.5-cols*.5)*step_x)*baseline;
    }
    std::optional<cv::Point2d> pixel(Ray ray) const {
        const double h=ray.dot(baseline),x=ray.dot(axis0),y=ray.dot(axis1);
        const auto transverse=std::hypot(x,y);
        if (transverse<=1e-9) return {};
        const auto phi=std::atan2(y,x);
        return cv::Point2d{h/(transverse*step_x)+cols*.5-.5,
                           (phi<0. ? phi+2.*std::numbers::pi : phi)/step_y-.5};
    }
};

struct Layer {
    cv::Mat gray,windows;
};

inline cv::Mat rectify_rgb(const FactoryCapture &c,const EpipolarGrid &g,int sensor,
                           const Rotation &camera,cv::Mat &windows) {
    cv::Mat mask(rows,cols,CV_8UC1,cv::Scalar(0));
    cv::Mat map(rows,cols,CV_32FC2);
    for (int y=0;y<rows;++y) for (int x=0;x<cols;++x) {
        const auto source=project(c.calibration.lenses[sensor],camera*g.ray({double(x),double(y)}));
        const auto ok=source && c.aperture[sensor].contains_interpolation_taps({source->x,source->y});
        map.at<cv::Vec2f>(y,x)=ok ? cv::Vec2f{float(source->x),float(source->y)} : cv::Vec2f{-1,-1};
        if (ok) mask.at<std::uint8_t>(y,x)=255;
    }
    const auto &im=c.image[sensor];
    const cv::Mat raw(int(im.height),int(im.width),CV_8UC3,const_cast<std::uint8_t*>(im.pixels.data()));
    cv::Mat rgb,padded;
    cv::remap(raw,rgb,map,{},cv::INTER_LINEAR,cv::BORDER_CONSTANT);
    cv::copyMakeBorder(mask,padded,4,4,0,0,cv::BORDER_WRAP);
    cv::erode(padded,padded,cv::getStructuringElement(cv::MORPH_RECT,{9,9}),{},1,cv::BORDER_CONSTANT,{0});
    windows=padded.rowRange(4,4+rows).clone();
    return rgb;
}

struct SearchRange {
    int bound,hypotheses;
};

inline SearchRange search_range(const Layer &a,const Layer &b) {
    int bound=0;
    for (int y=0;y<rows;++y) {
        const auto one=a.windows.ptr<std::uint8_t>(y),two=b.windows.ptr<std::uint8_t>(y);
        int left=0,right=cols-1;
        while (left<cols && two[left]==0) ++left;
        while (right>left && one[right]==0) --right;
        bound=std::max(bound,right-left);
    }
    return {bound,((bound+16)/16)*16};
}

inline cv::Mat disparities(const Layer &a,const Layer &b,int count,bool reverse) {
    cv::Mat left,right,l,r,raw,output;
    cv::copyMakeBorder(a.gray,l,wrap,wrap,0,0,cv::BORDER_WRAP);
    cv::copyMakeBorder(b.gray,r,wrap,wrap,0,0,cv::BORDER_WRAP);
    if (reverse) {
        cv::flip(l,l,1);
        cv::flip(r,r,1);
    }
    // Keep the full physical overlap. SGBM skips its first count columns
    // even where its solution would use an in-bounds, smaller disparity.
    const auto pad=std::max(0,count-cols/4);
    cv::copyMakeBorder(l,left,0,0,pad,0,cv::BORDER_CONSTANT,cv::Scalar(0));
    cv::copyMakeBorder(r,right,0,0,pad,0,cv::BORDER_CONSTANT,cv::Scalar(0));
    constexpr int block=5;
    const auto sgbm=cv::StereoSGBM::create(0,count,block,8*block*block,32*block*block,1,31,10,50,2,
                                          cv::StereoSGBM::MODE_SGBM_3WAY);
    sgbm->compute(left,right,raw);
    raw=raw(cv::Rect(pad,wrap,cols,rows));
    if (reverse) cv::flip(raw,raw,1);
    raw.convertTo(output,CV_32F,1./16.);
    return output;
}

inline bool supported(const cv::Mat &mask,int x,int y) {
    return x>=0 && x<cols && mask.at<std::uint8_t>((y+rows)%rows,x);
}

inline double check_patch(const Layer &left,const Layer &right,int x,int y,float d) {
    constexpr int radius=4;
    const auto u=x-d;
    const auto lo=int(std::floor(u)),hi=int(std::ceil(u));
    if (!supported(left.windows,x,y) || !supported(right.windows,lo,y) || !supported(right.windows,hi,y))
        return -1.;
    double aa=0.,bb=0.,ab=0.,a=0.,b=0.;
    for (int q=-radius;q<=radius;++q) {
        const auto row=(y+q+rows)%rows;
        for (int p=-radius;p<=radius;++p) {
            const double first=left.gray.at<std::uint8_t>(row,x+p);
            const double second=std::lerp(double(right.gray.at<std::uint8_t>(row,lo+p)),
                                          double(right.gray.at<std::uint8_t>(row,hi+p)),u-lo);
            aa+=first*first;
            bb+=second*second;
            ab+=first*second;
            a+=first;
            b+=second;
        }
    }
    constexpr double population=(2*radius+1)*(2*radius+1);
    const auto variance_a=aa-a*a/population,variance_b=bb-b*b/population;
    if (std::min(variance_a,variance_b)<population*4.) return -1.;
    return (ab-a*b/population)/std::sqrt(variance_a*variance_b);
}

struct Sample {
    Ray q;
    cv::Point2d view;
    double disparity;
};
struct Surface {
    Ray equation;
    std::size_t training=0,inliers=0,heldout=0,heldout_inliers=0,heldout_cells=0;
    double p95=-1.;
};
using Tiles=std::map<std::pair<int,int>,std::vector<Sample>>;

inline Surface fit_plane(const Tiles &tiles,int cell,std::ostream *log=nullptr) {
    std::vector<Sample> training,validation;
    for (const auto &[tile,points]:tiles) {
        auto &target=(tile.first+tile.second)%2 ? validation : training;
        // Cap contribution from any single heavily textured patch.
        const auto stride=std::max<std::size_t>(1,(points.size()+127)/128);
        for (std::size_t i=0;i<points.size();i+=stride) target.push_back(points[i]);
    }
    Surface result;
    result.training=training.size();
    result.heldout=validation.size();
    if (training.size()<3 || validation.size()<3) return result;
    constexpr double max_dist=1.;
    std::mt19937 random(190872);
    std::uniform_int_distribution<std::size_t> index(0,training.size()-1);
    for (int step=0;step<400;++step) {
        const auto &a=training[index(random)],&b=training[index(random)],&c=training[index(random)];
        const Rotation matrix(a.q[0],a.q[1],a.q[2],b.q[0],b.q[1],b.q[2],c.q[0],c.q[1],c.q[2]);
        Ray equation;
        if (!cv::solve(matrix,Ray(a.disparity,b.disparity,c.disparity),equation,cv::DECOMP_LU)) continue;
        const auto count=std::ranges::count_if(training,[&](const auto &s) {
            return std::abs(equation.dot(s.q)-s.disparity)<=max_dist;
        });
        if (std::size_t(count)>result.inliers) {
            result.equation=equation;
            result.inliers=count;
        }
    }
    if (result.inliers<3) return result;
    // Refit using only the retained training plane.
    auto normal=Rotation::zeros();
    Ray right{};
    for (const auto &p:training) {
        if (std::abs(result.equation.dot(p.q)-p.disparity)>max_dist) continue;
        normal+=p.q*p.q.t();
        right+=p.disparity*p.q;
    }
    if (!cv::solve(normal,right,result.equation,cv::DECOMP_CHOLESKY)) return {};
    std::vector<double> errors;
    std::set<std::pair<int,int>> cells;
    if (log) *log<<"view_x,view_y,d_world,plane_d,abs_error,heldout\n"<<std::setprecision(10);
    for (bool held:{false,true}) {
        if (!held && !log) continue;
        for (const auto &p:held ? validation : training) {
            const auto prediction=result.equation.dot(p.q);
            const auto error=std::abs(prediction-p.disparity);
            if (log) *log<<p.view.x<<','<<p.view.y<<','<<p.disparity<<','<<prediction<<','<<error<<','<<held<<'\n';
            if (held) {
                errors.push_back(error);
                if (error<=max_dist) {
                    ++result.heldout_inliers;
                    cells.emplace(int(p.view.x)/cell,int(p.view.y)/cell);
                }
            }
        }
    }
    result.heldout_cells=cells.size();
    std::ranges::sort(errors);
    result.p95=errors[(errors.size()-1)*95/100];
    return result;
}

} // namespace panorama::fisheye_cli::factory_stereo
