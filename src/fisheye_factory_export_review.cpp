#include "fisheye_factory_export_review.hpp"
#include "fisheye_factory_ring.hpp"
#include "panorama/codecs.hpp"

#include <opencv2/imgproc.hpp>
#include <stb_image.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <memory>
#include <stdexcept>

namespace panorama::fisheye_cli {
namespace {
using capture_calibration::Ray;
using capture_calibration::pi;
constexpr int period=4096, height=288, sectors=16;
constexpr int radius=8, search=32;
// At the wrap a native match can move once, its export match again, and
// the reciprocal search still needs its complete window around that point.
constexpr int pad=3*search+radius;
constexpr int patch_side=2*radius+1;

std::optional<cv::Point> peak(const cv::Mat& from,const cv::Mat& to,const cv::Mat& safe,cv::Point p,
                              export_review::CorrelationWindow window) {
    const int radius=window.radius,search=window.search,margin=radius+search;
    const int patch_side=2*radius+1;
    if(p.x<margin || p.y<margin || p.x>=from.cols-margin || p.y>=from.rows-margin ||
       !safe.at<std::uint8_t>(p)) return {};
    const auto target=from(cv::Rect(p-cv::Point(radius,radius),cv::Size(patch_side,patch_side)));
    cv::Scalar mean,sigma;
    cv::meanStdDev(target,mean,sigma);
    if(sigma[0]<3. || mean[0]<5. || mean[0]>250.) return {};
    cv::Mat scores;
    cv::matchTemplate(to(cv::Rect(p-cv::Point(margin,margin),cv::Size(2*margin+1,2*margin+1))),
                      target,scores,cv::TM_CCOEFF_NORMED);
    scores.setTo(-2,safe(cv::Rect(p-cv::Point(search,search),scores.size()))==0);
    cv::Point at;
    double best,second;
    cv::minMaxLoc(scores,nullptr,&best,nullptr,&at);
    if(best<window.minimum_score || at.x==0 || at.y==0 || at.x+1==scores.cols || at.y+1==scores.rows)
        return {};
    cv::rectangle(scores,cv::Rect(at.x-2,at.y-2,5,5),cv::Scalar(-2),cv::FILLED);
    cv::minMaxLoc(scores,nullptr,&second);
    if(best-second<window.minimum_separation) return {};
    return p+at-cv::Point(search,search);
}

Ray chart_ray(int x,int y) {
    const auto a=(x-pad+.5)*2*pi/period,b=(y+.5-height*.5)*2*pi/period;
    return {std::cos(a)*std::cos(b),std::sin(a)*std::cos(b),std::sin(b)};
}
} // namespace

std::optional<cv::Point> export_review::reciprocal_match(const cv::Mat& first,const cv::Mat& second,
        const cv::Mat& safe,cv::Point p,CorrelationWindow window) {
    const auto q=peak(first,second,safe,p,window);
    if(!q) return {};
    const auto back=peak(second,first,safe,*q,window);
    return back && cv::norm(*back-p)<=1. ? q : std::nullopt;
}

std::optional<export_review::Landmark> export_review::measure(const cv::Mat& first,const cv::Mat& second,
        const cv::Mat& encoded,const cv::Mat& safe,cv::Point p) {
    constexpr CorrelationWindow window{radius,search,.85,.03};
    const auto other=reciprocal_match(first,second,safe,p,window);
    if(!other) return {};
    const auto a=reciprocal_match(first,encoded,safe,p,window);
    if(!a) return {};
    const auto b=reciprocal_match(second,encoded,safe,*other,window);
    if(!b) return {};
    return Landmark{*other,*a,*b};
}

void write_factory_export_landmarks(const std::filesystem::path& dir,const FactoryCapture& capture,
                                    const FactoryRingAlignment* selected) {
    const auto owners=read_rgb8(dir/"source-map.png");
    int w,h,n;
    const auto file=(dir/"panorama.png").string();
    if(!stbi_info(file.c_str(),&w,&h,&n) || n!=4 || w!=2*h || std::size_t(w)!=owners.width ||
       std::size_t(h)!=owners.height) throw std::runtime_error("Landmark audit requires the selected RGBA and owner map");
    std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> rgba(stbi_load(file.c_str(),&w,&h,&n,4),stbi_image_free);
    if(!rgba) throw std::runtime_error("Cannot decode the selected PNG for landmark audit");
    cv::Mat pixels(h,w,CV_8UC4,rgba.get()),gray,alpha,owner;
    cv::cvtColor(pixels,gray,cv::COLOR_RGBA2GRAY);
    cv::extractChannel(pixels,alpha,3);
    cv::extractChannel(cv::Mat(h,w,CV_8UC3,const_cast<std::uint8_t*>(owners.pixels.data())),owner,1);
    const cv::Size size(period+2*pad,height);
    std::array<cv::Mat,2> sensor_map{cv::Mat(size,CV_32FC2,cv::Scalar(-2,-2)),cv::Mat(size,CV_32FC2,cv::Scalar(-2,-2))};
    cv::Mat output_map(size,CV_32FC2),valid(size,CV_8U,cv::Scalar(255));
    for(int y=0;y<height;++y)for(int x=0;x<size.width;++x){
        const auto d=chart_ray(x,y);
        output_map.at<cv::Vec2f>(y,x)={float((.5+std::atan2(d[0],d[2])/(2*pi))*w-.5),
            float(std::clamp((.5+std::asin(d[1])/pi)*h-.5,0.,h-1.))};
        for(std::size_t i=0;i<2;++i){
            const auto v=selected?selected->camera_ray(capture,i,d):capture.camera[i]*d;
            const auto q=capture_calibration::project(capture.calibration.lenses[i],v);
            if(q && capture.aperture[i].contains_interpolation_taps({q->x,q->y}))
                sensor_map[i].at<cv::Vec2f>(y,x)={float(q->x),float(q->y)};
            else valid.at<std::uint8_t>(y,x)=0;
        }
    }
    std::array<cv::Mat,2> native;
    for(std::size_t i=0;i<2;++i){
        const auto& im=capture.image[i];
        cv::Mat mono;
        cv::cvtColor(cv::Mat(int(im.height),int(im.width),CV_8UC3,const_cast<std::uint8_t*>(im.pixels.data())),
                     mono,cv::COLOR_RGB2GRAY);
        cv::remap(mono,native[i],sensor_map[i],{},cv::INTER_LINEAR);
    }
    cv::Mat encoded,opaque,source,near,safe;
    cv::remap(gray,encoded,output_map,{},cv::INTER_LINEAR,cv::BORDER_WRAP);
    // Erode alpha in export coordinates first so every bilinear tap is opaque.
    cv::Mat padded,interior;
    cv::copyMakeBorder(alpha,padded,0,0,1,1,cv::BORDER_WRAP);
    cv::erode(padded,interior,cv::Mat::ones(3,3,CV_8U),{-1,-1},1,cv::BORDER_REPLICATE);
    cv::remap(interior(cv::Rect(1,0,w,h)),opaque,output_map,{},cv::INTER_NEAREST,cv::BORDER_WRAP);
    valid.setTo(0,opaque!=255);
    cv::erode(valid,safe,cv::Mat::ones(patch_side,patch_side,CV_8U),{-1,-1},1,cv::BORDER_CONSTANT,cv::Scalar(0));
    cv::remap(owner,source,output_map,{},cv::INTER_NEAREST,cv::BORDER_WRAP);
    cv::morphologyEx(source,near,cv::MORPH_GRADIENT,cv::Mat::ones(3,3,CV_8U));
    cv::dilate(near,near,cv::getStructuringElement(cv::MORPH_ELLIPSE,{2*search+1,2*search+1}));

    std::ofstream out(dir/"export-landmarks.csv"),summary(dir/"export-landmarks.json");
    out<<"sector,png_x,png_y,near_owner_edge,status,second_dx,second_dy,png_from_first_dx,png_from_first_dy,png_from_second_dx,png_from_second_dy\n";
    summary<<"{\"image\":\"panorama.png\",\"coordinates\":\"export-landmarks.csv\",\"method\":\"three_way_reciprocal_patch_correlation\","
             "\"chart_circumference_px\":"<<period<<",\"chart_height_px\":"<<height<<",\"sector_counts\":[";
    std::size_t resolved=0,ambiguous=0,displaced=0,unmeasured=0;
    for(int sector=0;sector<sectors;++sector){
        const cv::Rect region(pad+sector*period/sectors,radius+search,period/sectors,height-2*(radius+search));
        std::vector<cv::Point2f> corners;
        cv::goodFeaturesToTrack(native[0](region),corners,150,.005,7,safe(region),5);
        std::size_t sector_matches=0;
        for(auto corner:corners){
            const auto centre=cv::Point(corner)+region.tl();
            const auto q=output_map.at<cv::Vec2f>(centre);
            out<<sector<<','<<(cvRound(q[0])+w)%w<<','<<std::clamp(cvRound(q[1]),0,h-1)<<','
               <<(near.at<std::uint8_t>(centre)?1:0)<<',';
            const auto match=export_review::measure(native[0],native[1],encoded,safe,centre);
            if(!match){++unmeasured;out<<"unmeasured,,,,,,\n";continue;}
            const auto a=match->export_from_first-centre,b=match->export_from_second-match->other_sensor;
            const auto delta=match->other_sensor-centre;
            const bool disagreement=cv::norm(match->export_from_first-match->export_from_second)>2.;
            const bool offset=std::max(cv::norm(a),cv::norm(b))>2.*period/2048.;
            if(disagreement)++ambiguous;
            else {++resolved;++sector_matches;displaced+=offset;}
            out<<(disagreement?"inconsistent_export_location":offset?"displaced":"within_tolerance")<<','
               <<delta.x<<','<<delta.y<<','<<a.x<<','<<a.y<<','<<b.x<<','<<b.y<<'\n';
        }
        summary<<(sector?",":"")<<"{\"sector\":"<<sector<<",\"attempted\":"<<corners.size()<<",\"resolved\":"<<sector_matches<<'}';
    }
    summary<<"],\"resolved\":"<<resolved<<",\"displaced_among_resolved\":"<<displaced
           <<",\"unmeasured\":"<<unmeasured<<",\"inconsistent_export_location\":"<<ambiguous<<"}\n";
    out.close();summary.close();
    if(!out || !summary)throw std::runtime_error("Cannot finish encoded landmark evidence");
}
} // namespace panorama::fisheye_cli
