#pragma once
#include "blenders.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <vector>

namespace panorama::fisheye_cli::overlap {

// Manhattan-distance weights from the existing local OpenCV blender.
// Continue longitude across the seam and move it by pi across either pole.
inline cv::Mat weights(const cv::Mat& field,int radius) {
    CV_Assert(field.type()==CV_8U && field.cols==2*field.rows && radius>0 && radius<=field.rows);
    const int w=field.cols,h=field.rows;
    cv::Mat extended(h+2*radius,w,CV_8U);
    field.copyTo(extended.rowRange(radius,radius+h));
    for(int y=0;y<radius;++y) {
        const auto half_turn=[&](int from,int to){
            const auto* row=field.ptr<uchar>(from);
            auto* target=extended.ptr<uchar>(to);
            std::copy_n(row+w/2,w/2,target);
            std::copy_n(row,w/2,target+w/2);
        };
        half_turn(y,radius-1-y);
        half_turn(h-1-y,radius+h+y);
    }
    cv::Mat padded,result;
    cv::copyMakeBorder(extended,padded,0,0,radius,radius,cv::BORDER_WRAP);
    ported_cv_blend::createWeightMap(padded,1.f/radius,result);
    return result(cv::Rect(radius,radius,w,h)).clone();
}

// No spatial texture transport. All contributions come from the same
// world ray in at least two recorded photographs. Work one source at a
// time; never allocate a stack of full-resolution distance maps.
template<class Read,class Write>
void propose(const cv::Mat& away_from_conflict,int radius,std::size_t camera_count,
             const Read& read,const Write& write) {
    const auto mix=weights(away_from_conflict,radius);
    struct Accumulator {
        std::size_t p;
        int readings=0;
        double total=0.;
        cv::Vec3d sum{};
    };
    std::vector<Accumulator> sites;
    for(std::size_t i=0;i<mix.total();++i)
        if(mix.ptr<float>()[i]<1.f)sites.push_back({i});
    if(sites.empty())return;
    cv::Mat support(mix.size(),CV_8U);
    for(std::size_t f=0;f<camera_count;++f) {
        for(std::size_t p=0;p<mix.total();++p)
            support.ptr<uchar>()[p]=read(f,p)?255:0;
        const auto distance=weights(support,radius);
        for(auto& site:sites){
            const auto importance=distance.ptr<float>()[site.p];
            if(!(importance>0))continue;
            const auto rgb=read(f,site.p);
            if(!rgb)continue;
            ++site.readings;
            site.total+=importance;
            for(int j=0;j<3;++j)site.sum[j]+=(*rgb)[j]*importance;
        }
    }
    for(const auto& site:sites)if(site.readings>=2 && site.total>0.)
        write(site.p,site.sum/site.total,double(mix.ptr<float>()[site.p]));
}

} // namespace panorama::fisheye_cli::overlap
