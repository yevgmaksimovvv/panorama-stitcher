#include "fisheye_gap/rim_shape.hpp"
#include "median9.hpp"
#include <opencv2/imgproc.hpp>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <numeric>
#include <stdexcept>

namespace {
void require(bool ok,const char* detail) {
    if (!ok) throw std::runtime_error(detail);
}
cv::Mat roll(const cv::Mat& img,int dx) {
    cv::Mat shifted;
    cv::hconcat(img.colRange(img.cols-dx,img.cols),img.colRange(0,img.cols-dx),shifted);
    return shifted;
}
void checkMedian() {
    std::array<std::uint8_t,9> v{};
    std::iota(v.begin(),v.end(),0);
    do {
        require(panorama::vendor::opencv_median::median9(v)==4,"Unexpected scalar median");
    } while (std::next_permutation(v.begin(),v.end()));
    // Ties and both ends of the unsigned code range.
    cv::Mat src(48,64,CV_8U),dst;
    cv::RNG rng(8);
    rng.fill(src,cv::RNG::UNIFORM,0,256);
    src.rowRange(8,10).setTo(255);src.rowRange(11,14).setTo(0);
    cv::medianBlur(src,dst,3);
    for (int y=1;y<src.rows-1;++y) for (int x=1;x<src.cols-1;++x) {
        int i=0;
        for (int dy=-1;dy<=1;++dy) for (int dx=-1;dx<=1;++dx) v[i++]=src.at<uchar>(y+dy,x+dx);
        require(panorama::vendor::opencv_median::median9(v)==dst.at<uchar>(y,x),"OpenCV replay mismatch");
    }
}
void checkComponent(int dy) {
    using namespace missing;
    const cv::Size size(128,64);
    cv::Mat measured(size,CV_8UC4,cv::Scalar(180,180,180,255)),prior=measured.clone(),wide=measured.clone();
    cv::Mat mask=cv::Mat::zeros(size,CV_8U);
    for(int y=0;y<size.height;++y)for(int x=0;x<size.width;++x) {
        const auto row=dy<0?y:dy>0?size.height-1-y:std::abs(y-32);
        if(row>=14 || (dy==0 && std::min(x,size.width-x)>=23))continue;
        mask.at<uchar>(y,x)=255;
        const auto value=uchar((x%64)<32?150:230);
        measured.at<cv::Vec4b>(y,x)={value,value,value,255};
        if(row<4) measured.at<cv::Vec4b>(y,x)={0,0,0,0};
        prior.at<cv::Vec4b>(y,x)={70,70,70,255};
        wide.at<cv::Vec4b>(y,x)={140,140,140,255};
    }
    nlohmann::json audit=nlohmann::json::object();
    if(dy==0) {
        // A bad seam occupies too much of this thin strip. Locking that
        // seam leaves the upper error tail worse than the second proposal.
        require(proposeRimShape(measured,prior,wide,mask,12.,audit).preview.empty() &&
                audit.at("status")=="unconfirmed_recorded_contour","Accepted a damaged collar");
        // Repeat across the same longitude cut with a matching edge.
        for(int y=0;y<size.height;++y)for(int x=0;x<size.width;++x) {
            if(mask.at<uchar>(y,x)==0)continue;
            if(std::abs(y-32)==13 || std::min(x,size.width-x)==22)
                prior.at<cv::Vec4b>(y,x)=wide.at<cv::Vec4b>(y,x);
        }
    }
    const auto out=proposeRimShape(measured,prior,wide,mask,12.,audit);
    require(!out.preview.empty() && cv::countNonZero(out.changed)>0,"Lost supported contour");
    require(cv::norm(prior,out.preview,cv::NORM_INF,~mask)==0.,"Edited outside target");
    for(int y=0;y<size.height;++y)for(int x=0;x<size.width;++x) {
        if(!out.changed.at<uchar>(y,x))continue;
        require(mask.at<uchar>(y,x)==255 && mask.at<uchar>(y,(x+1)%size.width)==255 &&
                mask.at<uchar>(y,(x+size.width-1)%size.width)==255,"Changed an outer boundary");
        require(out.preview.at<cv::Vec4b>(y,x)[3]==255,"Lost opacity");
    }
    auto moved=proposeRimShape(roll(measured,37),roll(prior,37),roll(wide,37),roll(mask,37),12.,audit);
    require(!moved.preview.empty() && cv::norm(moved.preview,roll(out.preview,37),cv::NORM_INF)==0.,
            "Longitude shift changed a prediction");
    require(proposeRimShape(measured,prior,prior,mask,12.,audit).preview.empty(),"Identical proposals accepted");
    require(proposeRimShape(measured,prior,wide,mask,255.,audit).preview.empty(),"Below-noise correction accepted");
    auto hidden=measured.clone();hidden.setTo(cv::Scalar::all(0),mask);
    require(proposeRimShape(hidden,prior,wide,mask,0.,audit).preview.empty(),"Used nonexistent rim data");
    auto invalid=wide.clone();invalid.setTo(cv::Scalar::all(0),mask);
    bool refused=false;
    try{(void)proposeRimShape(measured,prior,invalid,mask,0.,audit);}
    catch(const std::invalid_argument&){refused=true;}
    require(refused,"Accepted transparent hypothesis");
}
}
int main() {
    checkMedian();
    for(int location:{-1,0,1})checkComponent(location);
    cv::Mat a(2,8,CV_8UC3,cv::Scalar(6,1,2)),b=a.clone(),mask(2,8,CV_8U,cv::Scalar(255));
    b.setTo(cv::Scalar(1,7,32));b.at<cv::Vec3b>(0,0)={255,255,255};
    require(missing::measuredPeakNoise(a,b,mask)==26.,"Calibration tail ignored");
}
