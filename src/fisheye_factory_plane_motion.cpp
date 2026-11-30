#include "fisheye_factory_plane.hpp"
#include "fisheye_factory_orientation.hpp"
#include "panorama/detail/fisheye_native_matching.hpp"
#include "panorama/rotation_camera.hpp"

#include <opencv2/imgproc.hpp>
#include <stb_image.h>

#include <algorithm>
#include <fstream>
#include <memory>
#include <numbers>
#include <set>
#include <stdexcept>

namespace panorama::fisheye_cli {
namespace {
namespace fs = std::filesystem;
using capture_calibration::Ray;

void require(bool condition,const char *message) {
    if (!condition) throw std::runtime_error(message);
}
constexpr int patch_radius=4, search_radius=8, half=patch_radius+search_radius, side=2*half+1;
constexpr double angular_step=2.*std::numbers::pi/2048.;
constexpr std::array<double,3> luma{.2126,.7152,.0722};

struct Chart {
    cv::Mat gray=cv::Mat::zeros(side,side,CV_32F);
    cv::Mat acquired=cv::Mat::zeros(side,side,CV_8U);
};

struct View {
    Ray centre,right,down;
    explicit View(Ray direction):centre(cv::normalize(direction)) {
        const auto azimuth=std::atan2(centre[0],centre[2]);
        right={std::cos(azimuth),0.,-std::sin(azimuth)};
        down=centre.cross(right);
    }
    Ray ray(double x,double y) const {
        return cv::normalize(centre+angular_step*((x-half)*right+(y-half)*down));
    }
};

double intensity(const std::array<double,3> &rgb) {
    return 255.*linear_to_srgb(std::clamp(rgb[0]*luma[0]+rgb[1]*luma[1]+rgb[2]*luma[2],0.,1.));
}

Chart png_chart(const cv::Mat &rgba,const RgbImage &owners,const View &view,
                const std::array<double,256> &linear,int control_offset=0) {
    Chart raster;
    for(int y=0;y<side;++y) for(int x=0;x<side;++x) {
        const auto ray=view.ray(x+control_offset,y);
        const auto q=equirectangular_coordinate({ray[0],ray[1],ray[2]},rgba.cols,rgba.rows);
        const int col=int(std::floor(q.x)),row=int(std::floor(q.y));
        if(row<0 || row>=rgba.rows-1)continue;
        bool known=true;
        std::array<double,3> rgb{};
        for(int v=0;v<=1;++v) for(int u=0;u<=1;++u) {
            const auto xx=(col+u+rgba.cols)%rgba.cols;
            const auto pixel=rgba.at<cv::Vec4b>(row+v,xx);
            known&=pixel[3]==255 && owners.pixels[3*(std::size_t(row+v)*owners.width+xx)+1]==2;
            const auto weight=(u?q.x-col:1.-(q.x-col))*(v?q.y-row:1.-(q.y-row));
            for(int c=0;c<3;++c)rgb[c]+=weight*linear[pixel[c]];
        }
        if(!known)continue;
        raster.gray.at<float>(y,x)=float(intensity(rgb));
        raster.acquired.at<std::uint8_t>(y,x)=255;
    }
    return raster;
}

cv::Rect window(cv::Point centre) {
    return {centre.x-patch_radius,centre.y-patch_radius,2*patch_radius+1,2*patch_radius+1};
}
bool acquired(const Chart &chart,cv::Point centre) {
    const auto box=window(centre);
    return (box & cv::Rect(0,0,side,side))==box && cv::countNonZero(chart.acquired(box))==box.area();
}

struct Peak {cv::Point position;double score,margin;};
std::optional<Peak> peak(const Chart &reference,cv::Point query,const Chart &search) {
    if(!acquired(reference,query))return {};
    const auto patch=reference.gray(window(query));
    cv::Scalar mean,stddev;
    cv::meanStdDev(patch,mean,stddev);
    if(stddev[0]<3. || mean[0]<5. || mean[0]>250.)return {};
    cv::Mat scores;
    cv::matchTemplate(search.gray,patch,scores,cv::TM_CCOEFF_NORMED);
    std::vector<Peak> maxima;
    for(int y=0;y<scores.rows;++y)for(int x=0;x<scores.cols;++x) {
        const cv::Point candidate(x+patch_radius,y+patch_radius);
        if(acquired(search,candidate))
            maxima.push_back({candidate,scores.at<float>(y,x),0.});
    }
    const auto best=std::ranges::max_element(maxima,{},&Peak::score);
    if(best==maxima.end())return {};
    const auto residual=best->position-cv::Point(half,half);
    if(best->score<.85 || std::max(std::abs(residual.x),std::abs(residual.y))>=search_radius)return {};
    double competing=-1.;
    std::size_t distinct=0;
    for(const auto &other:maxima) {
        const auto offset=other.position-best->position;
        if(std::max(std::abs(offset.x),std::abs(offset.y))<=2)continue;
        competing=std::max(competing,other.score);
        ++distinct;
    }
    if(!distinct || best->score-competing<.03)return {};
    return Peak{best->position,best->score,best->score-competing};
}

std::optional<Peak> paired(const Chart &raw,const Chart &encoded) {
    const cv::Point centre(half,half);
    const auto forward=peak(encoded,centre,raw);
    if(!forward)return {};
    const auto reverse=peak(raw,forward->position,encoded);
    if(!reverse || cv::norm(reverse->position-centre)>1.)return {};
    return Peak{forward->position-centre,std::min(forward->score,reverse->score),
                                 std::min(forward->margin,reverse->margin)};
}


Chart sensor_chart(const FactoryCapture &capture,const View &view,const std::array<double,256> &linear,
                   const FactoryPlane *plane) {
    Chart raster;
    for (int y=0;y<side;++y) for (int x=0;x<side;++x) {
        const auto direction=view.ray(x,y);
        const auto projected=plane ? plane->apply(capture,1,direction) : capture.camera[1]*direction;
        const auto point=capture_calibration::project(capture.calibration.lenses[1],projected);
        if (!point || !capture.aperture[1].contains_interpolation_taps({point->x,point->y}))continue;
        const auto rgb=detail::native_fisheye::native_rgb(capture.image[1],{point->x,point->y},linear);
        raster.gray.at<float>(y,x)=float(intensity(rgb));
        raster.acquired.at<std::uint8_t>(y,x)=255;
    }
    return raster;
}

cv::Mat read_rgba(const fs::path &path,const RgbImage &owners) {
    int width=0,height=0,channels=0;
    const std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> decoded(
        stbi_load(path.string().c_str(),&width,&height,&channels,4),stbi_image_free);
    require(decoded && channels==4 && std::size_t(width)==owners.width &&
            std::size_t(height)==owners.height,"Factory plane motion needs the exact selected RGBA");
    return cv::Mat(height,width,CV_8UC4,decoded.get()).clone();
}

} // namespace

FactoryMotionAudit verify_factory_plane_motion(const FactoryCapture &capture,const FactoryPlane &plane,
    const fs::path &before,const fs::path &after,const RgbImage &owners,
    std::span<const FactorySeamEdge> old_edges,std::span<const FactorySeamEdge> new_edges,
    const fs::path &ledger) {
    require(old_edges.size()==new_edges.size(),"Factory plane motion changed source transitions");
    const auto old_png=read_rgba(before,owners);
    const auto new_png=read_rgba(after,owners);
    const auto linear=detail::native_fisheye::linear_table();
    const auto w=old_png.cols,h=old_png.rows;
    const auto label=[&](cv::Point where) {
        return owners.pixels[3*(std::size_t(where.y)*owners.width+where.x)+1];
    };
    std::ofstream proof(ledger);
    proof<<"from,to,x,y,raw_dx,raw_dy,png_dx,png_dy,control_dx,control_dy,match\n";
    FactoryMotionAudit audit;
    std::set<std::pair<int,int>> windows;
    for (std::size_t i=0;i<old_edges.size();++i) {
        const auto &old=old_edges[i],&updated=new_edges[i];
        require(old.from==updated.from && old.to==updated.to,"Factory plane changed edge order");
        if (old.primary!=FactoryEdgeStatus::displaced || updated.primary!=FactoryEdgeStatus::aligned)
            continue;
        ++audit.probed;
        const cv::Point a(int(old.from%w),int(old.from/w)),b(int(old.to%w),int(old.to/w));
        const bool a_is_right=label(a)==2;
        const auto start=a_is_right?a:b;
        auto normal=a_is_right?a-b:b-a;
        if (normal.x>1) normal.x=-1;
        if (normal.x<-1) normal.x=1;
        const cv::Point tangent(-normal.y,normal.x);
        bool recorded=false;
        for (int depth=0;depth<=search_radius+patch_radius && !recorded;++depth) {
            for (int along=-search_radius;along<=search_radius && !recorded;++along) {
                const auto q=start+normal*depth+tangent*along;
                if (q.y<0 || q.y>=h)continue;
                const auto x=(q.x+w)%w;
                const auto ray=equirectangular_direction({double(x),double(q.y)},owners.width,owners.height);
                const View view(Ray(ray.x,ray.y,ray.z));
                const auto reference=png_chart(old_png,owners,view,linear);
                const auto updated_png=png_chart(new_png,owners,view,linear);
                if (!acquired(reference,{half,half}) || !acquired(updated_png,{half,half})) continue;
                const auto original=sensor_chart(capture,view,linear,nullptr);
                const auto sampled=sensor_chart(capture,view,linear,&plane);
                const auto predicted=paired(sampled,original);
                if (!predicted || cv::norm(predicted->position)<1.)continue;
                const auto measured=paired(updated_png,reference);
                if (!measured)continue;
                constexpr int control_offset=5;
                const auto control=paired(png_chart(new_png,owners,view,linear,control_offset),reference);
                if (!control || cv::norm(control->position+cv::Point(control_offset,0)-measured->position)>1.)
                    continue;
                const bool same=cv::norm(predicted->position-measured->position)<=1.;
                ++audit.controlled;
                audit.confirms+=same;
                if (same) windows.emplace(x,q.y);
                recorded=true;
                proof<<old.from<<','<<old.to<<','<<x<<','<<q.y<<','<<predicted->position.x<<','<<predicted->position.y<<','
                     <<measured->position.x<<','<<measured->position.y<<','<<control->position.x<<','<<control->position.y<<','<<same<<'\n';
            }
        }
    }
    audit.distinct_windows=windows.size();
    proof.close();
    require(bool(proof),"Could not write factory decoded motion evidence");
    return audit;
}

} // namespace panorama::fisheye_cli
