#include "fisheye_seam_neighbourhood.hpp"
#include "fisheye_seam_replay.hpp"
#include "fisheye_factory_export_review.hpp"
#include "panorama/codecs.hpp"

#include <opencv2/imgproc.hpp>
#include <stb_image.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <stdexcept>

namespace panorama::fisheye_cli {
using capture_calibration::Ray;
using capture_calibration::pi;
Ray SeamChart::ray(cv::Point2d p) const {
    const double x=(p.x+.5-seam_chart_side*.5)/(seam_chart_side*.5);
    const double y=(p.y+.5-seam_chart_side*.5)/(seam_chart_side*.5);
    return cv::normalize(forward+x*right+y*down);
}
cv::Point2d SeamChart::coordinate(Ray d) const {
    const double z=d.dot(forward);
    return {(d.dot(right)/z+1)*seam_chart_side*.5-.5,(d.dot(down)/z+1)*seam_chart_side*.5-.5};
}
SeamChart seam_chart(int yaw,int pitch,double yaw_offset,double pitch_offset) {
    const double lon=yaw*pi/180.,lat=pitch*pi/180.;
    const Ray forward{std::sin(lon)*std::cos(lat),-std::sin(lat),std::cos(lon)*std::cos(lat)};
    const Ray right{std::cos(lon),0.,-std::sin(lon)};
    const auto down=forward.cross(right);
    if(yaw_offset==0.&&pitch_offset==0.)return {forward,right,down};
    const auto rotation=capture_calibration::turn_y(yaw_offset*pi/180.)*capture_calibration::turn_x(pitch_offset*pi/180.);
    return {rotation*forward,rotation*right,rotation*down};
}

namespace {
constexpr int side=seam_chart_side;
// Reuse the factory optical-belt search limit in a cube-face chart. At a
// face corner the gnomonic scale is at most three times the central scale.
constexpr double factory_angular_search=32.*2.*pi/4096.;
constexpr int factory_search_radius=int(3.*(side/2.)*factory_angular_search/
                                         (1.-factory_angular_search*factory_angular_search)+1.);
constexpr double angular_pixels=2048./(2*pi);
constexpr double tolerance=2.;

Ray padded_ray(const SeamChart& basis,cv::Point p,int pad) {
    return basis.ray(p-cv::Point(pad,pad));
}
cv::Vec2f coordinate(Ray ray,int w,int h) {
    return {float((.5+std::atan2(ray[0],ray[2])/(2*pi))*w-.5),
            float(std::clamp((.5+std::asin(std::clamp(ray[1],-1.,1.))/pi)*h-.5,0.,h-1.))};
}
double separation(Ray first,Ray second) {
    return angular_pixels*std::atan2(cv::norm(first.cross(second)),first.dot(second));
}
cv::Mat decoded(std::span<const std::uint8_t> bytes,int w,int h) {
    int width=0,height=0,channels=0;
    if(bytes.size()>std::size_t(std::numeric_limits<int>::max()))throw std::runtime_error("Seam review PNG is too large");
    std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> image(
        stbi_load_from_memory(bytes.data(),int(bytes.size()),&width,&height,&channels,4),stbi_image_free);
    if(!image||width!=w||height!=h||channels!=4)throw std::runtime_error("Seam review requires the selected RGBA grid");
    return cv::Mat(h,w,CV_8UC4,image.get()).clone();
}
struct Charts {
    cv::Mat coordinates,encoded,owners,near,safe;
    std::array<cv::Mat,2> sensor;
};
Charts project_face(const SeamChart& basis,const cv::Mat& gray,const cv::Mat& alpha,const cv::Mat& owner,
                    const std::array<cv::Mat,2>& sources,const SeamSourceProjection& project,const cv::Mat& region,
                    export_review::CorrelationWindow window) {
    Charts view;
    const int reach=window.radius+window.search;
    const int pad=window.radius+3*window.search+2;
    const int dimension=side+2*pad;
    const auto size=cv::Size(dimension,dimension);
    view.coordinates.create(size,CV_32FC2);
    cv::Mat coverage(size,CV_8U,cv::Scalar(255));
    for(int y=0;y<dimension;++y)for(int x=0;x<dimension;++x){
        const auto xy=coordinate(padded_ray(basis,{x,y},pad),gray.cols,gray.rows);
        view.coordinates.at<cv::Vec2f>(y,x)=xy;
        const int col=int(std::floor(xy[0])),row=int(std::floor(xy[1]));
        for(int v:{row,std::min(row+1,gray.rows-1)})for(int u:{col,col+1})
            if(alpha.at<std::uint8_t>(v,(u+gray.cols)%gray.cols)!=255)coverage.at<std::uint8_t>(y,x)=0;
    }
    cv::remap(owner,view.owners,view.coordinates,{},cv::INTER_NEAREST,cv::BORDER_WRAP);
    coverage.setTo(0,view.owners==0);
    cv::Mat adjacent,edge;
    cv::dilate(view.owners==1,adjacent,cv::Mat::ones(3,3,CV_8U));
    cv::bitwise_and(adjacent,view.owners==2,edge);
    cv::dilate(view.owners==2,adjacent,cv::Mat::ones(3,3,CV_8U));
    edge|=adjacent&(view.owners==1);
    cv::dilate(edge,view.near,cv::Mat::ones(2*reach+1,2*reach+1,CV_8U));
    if(!region.empty())cv::remap(region,view.near,view.coordinates,{},cv::INTER_NEAREST,cv::BORDER_WRAP);
    // Each viewing direction belongs to the interior of just one cube face.
    cv::Mat core=cv::Mat::zeros(size,CV_8U);
    core(cv::Rect(pad,pad,side,side)).setTo(255);view.near&=core;
    if(!cv::countNonZero(view.near))return view;
    cv::remap(gray,view.encoded,view.coordinates,{},cv::INTER_LINEAR,cv::BORDER_WRAP);

    cv::Mat needed;
    cv::dilate(view.near,needed,cv::Mat::ones(2*pad+1,2*pad+1,CV_8U));
    coverage&=needed;
    for(int f:{0,1}){
        cv::Mat map(size,CV_32FC2,cv::Scalar(-2,-2));
        for(int y=0;y<dimension;++y)for(int x=0;x<dimension;++x)if(coverage.at<std::uint8_t>(y,x)){
            const auto q=project(f,padded_ray(basis,{x,y},pad));
            if(q)map.at<cv::Vec2f>(y,x)={float(q->x),float(q->y)};
            else coverage.at<std::uint8_t>(y,x)=0;
        }
        cv::remap(sources[f],view.sensor[f],map,{},cv::INTER_LINEAR);
    }
    cv::erode(coverage,view.safe,cv::Mat::ones(2*window.radius+1,2*window.radius+1,CV_8U),
              {-1,-1},1,cv::BORDER_CONSTANT,cv::Scalar(0));
    return view;
}
void write_point(std::ostream& out,const std::optional<cv::Point>& p,cv::Point origin) {
    if(p)out<<p->x-origin.x<<','<<p->y-origin.y;
    else out<<',';
}
} // namespace

static SeamNeighbourhoodReview review_neighbourhood(const std::filesystem::path& directory,
        std::span<const std::uint8_t> png,const RgbImage& owners,
        std::span<const RgbImage* const> sources,const SeamSourceProjection& project,
        SeamNeighbourhoodGrid grid,std::vector<SeamLandmark>* landmarks,bool factory,std::span<const SeamLandmark> fixed={}) {
    const export_review::CorrelationWindow window{seam_template_radius,
        factory?factory_search_radius:seam_search_radius,.8,.05};
    const int pad=window.radius+3*window.search+2;
    if(sources.size()!=2 || !owners.height || owners.width!=2*owners.height ||
       owners.pixels.size()!=3*checked_area(owners.width,owners.height) ||
       (!grid.region.empty()&&grid.region.size()!=owners.width*owners.height))
        throw std::invalid_argument("Invalid two-source seam review");
    const int w=int(owners.width),h=int(owners.height);
    const auto region=grid.region.empty()?cv::Mat{}:cv::Mat(h,w,CV_8U,const_cast<std::uint8_t*>(grid.region.data()));
    auto rgba=decoded(png,w,h);cv::Mat gray,alpha,owner(h,w,CV_8U);
    cv::cvtColor(rgba,gray,cv::COLOR_RGBA2GRAY);cv::extractChannel(rgba,alpha,3);
    for(std::size_t p=0;p<owner.total();p++)owner.data[p]=owners.pixels[3*p+1];
    std::array<cv::Mat,2> native;
    for(int f:{0,1}){
        if(!sources[f])throw std::invalid_argument("Missing native seam view");
        const auto& im=*sources[f];
        cv::cvtColor(cv::Mat(int(im.height),int(im.width),CV_8UC3,const_cast<std::uint8_t*>(im.pixels.data())),
                     native[f],cv::COLOR_RGB2GRAY);
    }
    std::ofstream out(directory/"seam-neighbourhood.csv");
    out<<"yaw,pitch,chart_x,chart_y,png_x,png_y,first,second,status,mixed_ownership,native_dx,native_dy,"
        "png_first_dx,png_first_dy,png_second_dx,png_second_dy,native_error_at_2048,png_error_at_2048\n"<<std::setprecision(10);
    cv::Mat markers=cv::Mat::zeros(h,w,CV_8U);
    SeamNeighbourhoodReview result;
    for(auto [yaw,pitch]:std::array<std::pair<int,int>,6>{{{0,0},{90,0},{180,0},{-90,0},{0,90},{0,-90}}}){
        const auto basis=seam_chart(yaw,pitch,grid.yaw_offset,grid.pitch_offset);
        auto view=project_face(basis,gray,alpha,owner,native,project,region,window);
        if(view.encoded.empty())continue;
        ++result.seam_faces;
        cv::Mat query,used=cv::Mat::zeros(view.near.size(),CV_8U);
        // In the factory belt any destination still has to support its full
        // sampled patch. The remainder of a wide search may leave the aperture.
        if(factory) query=view.safe.clone();
        else cv::erode(view.safe,query,cv::Mat::ones(2*window.search+1,2*window.search+1,CV_8U),
                       {-1,-1},1,cv::BORDER_CONSTANT,cv::Scalar(0));
        query&=view.near;
        std::size_t measured=0;
        for(int f:{0,1}){
            std::vector<cv::Point2f> corners;
            if (fixed.empty()) cv::goodFeaturesToTrack(view.sensor[f],corners,1500,.01,7.,query);
            else for (const auto& feature:fixed) {
                if (feature.yaw==yaw&&feature.pitch==pitch&&feature.source==f)
                    corners.emplace_back(float(feature.first.x+pad),float(feature.first.y+pad));
            }
            for(const auto point:corners){
                const cv::Point p(point);
                if(fixed.empty()&&used.at<std::uint8_t>(p))continue;
                const auto xy=view.coordinates.at<cv::Vec2f>(p);
                const int x=(cvRound(xy[0])+w)%w,y=std::clamp(cvRound(xy[1]),0,h-1);
                const auto peer=export_review::reciprocal_match(view.sensor[f],view.sensor[1-f],view.safe,p,window);
                out<<yaw<<','<<pitch<<','<<p.x-pad<<','<<p.y-pad<<','<<x<<','<<y<<','<<f<<','<<1-f<<',';
                if(!peer){
                    ++result.native_unmeasured;
                    auto& mark=markers.at<std::uint8_t>(y,x);mark=std::max(mark,std::uint8_t{48});
                    out<<"native_unmeasured,,,,,,,,,\n";
                    continue;
                }
                ++measured;cv::circle(used,p,5,255,-1);cv::circle(used,*peer,5,255,-1);
                const auto a=export_review::reciprocal_match(view.sensor[f],view.encoded,view.safe,p,window);
                const auto b=export_review::reciprocal_match(view.sensor[1-f],view.encoded,view.safe,*peer,window);
                const auto ref=padded_ray(basis,p,pad),other=padded_ray(basis,*peer,pad);
                const auto delta=separation(ref,other);
                std::optional<double> error;
                if(a&&b)error=std::max({separation(ref,padded_ray(basis,*a,pad)),separation(other,padded_ray(basis,*b,pad)),
                                        separation(padded_ray(basis,*a,pad),padded_ray(basis,*b,pad))});
                const int len=2*window.radius+1;
                const auto footprint=cv::Rect(p.x-window.radius,p.y-window.radius,len,len)|
                    cv::Rect(peer->x-window.radius,peer->y-window.radius,len,len);
                const auto labels=view.owners(footprint);
                const bool mixed=cv::countNonZero(labels==1) && cv::countNonZero(labels==2);
                std::string_view status;
                SeamLandmarkStatus claim;
                std::uint8_t code;
                if(delta>tolerance){
                    ++result.native_displaced;result.crossing_displaced+=mixed;
                    status=mixed?"native_displacement_crosses_owners":"native_displacement_near_seam";
                    claim=mixed?SeamLandmarkStatus::crossing_displaced:SeamLandmarkStatus::single_source_displaced;
                    code=mixed?255:160;
                    if(!mixed){
                        const bool first_owns=view.owners.at<std::uint8_t>(p)==f+1;
                        const auto& location=first_owns?a:b;
                        if(!location){
                            ++result.export_unconfirmed;status="unconfirmed_single_owner_near_displacement";
                        }else if(separation(first_owns?ref:other,padded_ray(basis,*location,pad))>tolerance){
                            ++result.export_displaced;status="displaced_single_owner_export";code=255;
                            claim=SeamLandmarkStatus::export_displaced;
                        }
                    }
                }else if(!error){
                    ++result.export_unconfirmed;status="unconfirmed_export";code=96;
                    claim=SeamLandmarkStatus::export_unconfirmed;
                }else if(*error>tolerance){
                    ++result.export_displaced;status="displaced_export";code=255;
                    claim=SeamLandmarkStatus::export_displaced;
                }else{
                    ++result.confirmed;status="confirmed";code=32;
                    claim=SeamLandmarkStatus::confirmed;
                }
                if(landmarks)
                    landmarks->push_back({yaw,pitch,p-cv::Point(pad,pad),*peer-cv::Point(pad,pad),f,claim});
                auto& mark=markers.at<std::uint8_t>(y,x);mark=std::max(mark,code);
                out<<status<<','<<mixed<<',';write_point(out,peer,p);out<<',';write_point(out,a,p);out<<',';
                write_point(out,b,*peer);out<<','<<delta<<',';if(error)out<<*error;out<<'\n';
            }
        }
        if(!measured)++result.unmeasured_faces;
    }
    out.close();if(!out)throw std::runtime_error("Cannot record seam neighbourhood measurements");
    RgbImage mask{owners.width,owners.height,std::vector<std::uint8_t>(3*markers.total())};
    for(std::size_t p=0;p<markers.total();p++)std::fill_n(mask.pixels.data()+3*p,3,markers.data[p]);
    write_rgb_png(directory/"seam-neighbourhood.png",mask);
    return result;
}
SeamNeighbourhoodReview review_seam_neighbourhood(const std::filesystem::path& directory,
    std::span<const std::uint8_t> png,const RgbImage& owners,std::span<const RgbImage* const> sources,
    const SeamSourceProjection& project,SeamNeighbourhoodGrid grid,std::vector<SeamLandmark>* landmarks) {
    return review_neighbourhood(directory,png,owners,sources,project,grid,landmarks,false);
}
SeamNeighbourhoodReview review_wide_factory_seams(const std::filesystem::path& directory,
    std::span<const std::uint8_t> png,const RgbImage& owners,std::span<const RgbImage* const> sources,
    const SeamSourceProjection& project,SeamNeighbourhoodGrid grid,std::vector<SeamLandmark>* landmarks) {
    return review_neighbourhood(directory,png,owners,sources,project,grid,landmarks,true);
}
SeamNeighbourhoodReview replay_wide_factory_seams(const std::filesystem::path& directory,
    std::span<const std::uint8_t> selected_png,const RgbImage& owners,
    std::span<const RgbImage* const> sources,const SeamSourceProjection& project,
    SeamNeighbourhoodGrid grid,std::span<const SeamLandmark> fixed) {
    if (fixed.empty()) throw std::invalid_argument("Need a set of confirmed native queries to replay");
    return review_neighbourhood(directory,selected_png,owners,sources,project,grid,nullptr,true,fixed);
}
} // namespace panorama::fisheye_cli
