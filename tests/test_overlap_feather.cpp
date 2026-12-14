#include "../src/fisheye_gap/overlap_feather.hpp"
#include <iostream>
#include <optional>
#include <stdexcept>
#include <vector>

using namespace panorama::fisheye_cli;
static void check(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}

int main() try {
    constexpr int width=32,height=16,radius=4;
    cv::Mat away(height,width,CV_8U,cv::Scalar(255));
    away.at<uchar>(0,0)=0;
    away.at<uchar>(height-1,5)=0;
    const auto w=overlap::weights(away,radius);
    check(w.at<float>(0,0)==0.f && w.at<float>(0,width-1)==.25f,"Seam does not wrap");
    check(w.at<float>(0,width/2)==.25f,"North pole not reflected");
    check(w.at<float>(height-1,width/2+5)==.25f,"South pole not reflected");
    check(w.at<float>(5,0)==1.f,"Local support not bounded");
    std::vector<std::size_t> changed;
    const auto visitor=[&](std::size_t i,cv::Vec3d rgb,double keep){
        check(i!=1 && i!=width,"Feather escaped the common footprint");
        check(keep>=0. && keep<1.,"Invalid contribution");
        check(cv::norm(rgb-cv::Vec3d{.1,.4,.7})<1.e-6,"Identical cameras altered the correction");
        changed.push_back(i);
    };
    overlap::propose(away,radius,2,[](std::size_t f,std::size_t i)->std::optional<cv::Vec3d>{
        if(i==width || (i==1 && f==0))return {};
        return cv::Vec3d{.1,.4,.7};
    },visitor);
    check(!changed.empty() && changed.size()<away.total(),"No localized contribution");
    changed.clear();
    overlap::propose(away,radius,1,[](std::size_t,std::size_t){return std::optional<cv::Vec3d>{{.1,.4,.7}};},visitor);
    check(changed.empty(),"Single visible source treated as overlap");
    return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
