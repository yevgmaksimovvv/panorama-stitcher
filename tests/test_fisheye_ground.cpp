#include "fisheye_ground.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/fisheye_native_matching.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <sstream>
#include <stdexcept>

namespace {
using namespace panorama;
using namespace panorama::fisheye_cli;
using namespace panorama::detail::native_fisheye;
namespace fs = std::filesystem;
constexpr int side=1920, w=256, h=128;
constexpr double centre=(side-1)*.5;

void check(bool valid,const char *message) {
    if (!valid)
        throw std::runtime_error(message);
}

// Broad features for chart registration, fine texture for independent native windows.
double texture(double x,double y) {
    const auto sample=[](int a,int b) {
        unsigned n=unsigned(a)*3767u+unsigned(b)*21727u;
        n=(n^(n>>15))*3212373231u;
        return double((n^(n>>14))%201+28);
    };
    x*=3;
    y*=3;
    const int a=int(std::floor(x)),b=int(std::floor(y));
    return 7*std::sin(157*x+53*y)*std::sin(123*y-61*x)+13*std::sin(92*x+43*y)*std::sin(69*y-39*x)
          +std::lerp(std::lerp(sample(a,b),sample(a+1,b),x-a),std::lerp(sample(a,b+1),sample(a+1,b+1),x-a),y-b);
}

// Project the first camera onto a sphere. The central two-pixel hole crosses
// the longitude wrap. Opening the hole to the exterior removes its support.
void write_base(const fs::path &seams,const FisheyeSensor &sensor,const RgbImage &image,
                double u,double v,bool open) {
    fs::create_directories(seams);
    RgbImage owner{w,h,std::vector<std::uint8_t>(3*w*h)},rgb=owner,alpha=owner;
    const auto table=linear_table();
    for (int p=0;p<w*h;++p) {
        const auto x=p%w,y=p/w;
        if ((x==0 || x==w-1) && (y==h/2 || (open && y>h/2)))
            continue;
        const auto d=equirectangular_direction({double(x),double(y)},w,h);
        if (d.z>=0 || std::max(std::abs(d.x),std::abs(d.y))> -1.03*d.z)
            continue;
        const auto q=sensor.coordinate({-d.x,u*d.y-v*d.z,-v*d.y-u*d.z});
        if (!q || std::hypot(q->x-centre,q->y-centre)>side/2-10)
            continue;
        const auto col=native_rgb(image,*q,table);
        owner.pixels[3*p+1]=1;
        for (int j=0;j<3;++j) {
            rgb.pixels[3*p+j]=std::uint8_t(std::lround(255*linear_to_srgb(col[j])));
            alpha.pixels[3*p+j]=255;
        }
    }
    std::ofstream(seams/"gains.csv")<<"id,r,g,b\n0,1,1,1\n";
    write_rgb_png(seams/"seam-source-map.png",owner);
    write_coverage_png(seams/"spherical-seam.png",rgb,alpha);
}

FloorRequest scene(const fs::path &run) {
    FloorRequest request;
    request.run=run;
    request.chosen_rig=run;
    request.request_preview_guide=true;
    fs::create_directory(run/"aperture");
    std::ofstream poses(run/"poses.csv"),sources(run/"sources.csv"),circles(run/"aperture/circles.csv");
    poses<<std::setprecision(17)<<"id,xx,xy,xz,yx,yy,yz,zx,zy,zz\n";
    sources<<"id,w,h,ww,wh,rgb\n";
    circles<<"id,a,b,c,d,e,f,g,h,i,j,k,l\n";
    std::ofstream(run/"metrics.json")<<"{\"projection\":\"rectilinear\",\"focal_per_short_side\":0.22}\n";
    const FisheyeSensor sensor({side,side},.22*side,FisheyeProjection::rectilinear);
    for (int k=0;k<4;++k) {
        // Three tilted cameras around -Z and a fourth, unlocated, view of the same plane.
        const auto angle=k==3 ? -std::numbers::pi/2 : k*2*std::numbers::pi/3;
        const double tilt=k==3 ? 0 : .18;
        const auto c=std::cos(angle),s=std::sin(angle),u=std::cos(tilt),v=std::sin(tilt);
        if (k!=3) {
            poses<<k;
            for (double x:Homography{-c,s*u,-s*v,s,c*u,-c*v,0,-v,-u})
                poses<<','<<x;
            poses<<'\n';
        }
        RgbImage image{side,side,std::vector<std::uint8_t>(3*side*side)};
        for (int p=0;p<side*side;++p) {
            const auto d=sensor.direction({double(p%side),double(p/side)}).value();
            const auto z=-v*d.y-u*d.z;
            const auto tone=texture((-c*d.x+s*u*d.y-s*v*d.z)/z,(s*d.x+c*u*d.y-c*v*d.z)/z);
            std::fill_n(image.pixels.begin()+3*p,3,std::uint8_t(std::lround(tone)));
        }
        request.originals.push_back(run/("F"+std::to_string(k)+".png"));
        write_rgb_png(request.originals.back(),image);
        sources<<k<<','<<side<<','<<side<<','<<side<<','<<side<<','<<rgb8_fingerprint(image)<<'\n';
        circles<<k<<",0,1,"<<centre<<','<<centre<<','<<side/2-5<<','<<side/2-6<<",0,0,0,0,0,0\n";
        if (!k) {
            write_base(run/"aperture/seams",sensor,image,u,v,false);
            write_base(run/"open",sensor,image,u,v,true);
        }
    }
    std::ranges::reverse(request.originals);
    return request;
}

void check_selection(const fs::path &run) {
    auto request=scene(run);
    request.output=run/"selected";
    std::ostringstream report;
    const auto chosen=select_floor(request,report);
    check(chosen.attempts==1 && chosen.proven_candidates==1 && chosen.selected_frame==3 && !chosen.preview_guide &&
          report.str()=="{\"status\":\"floor_selected\",\"attempts\":1,\"proven_candidates\":1,\"selected_frame\":3,"
                        "\"selected_output\":\"frame-3\",\"panorama_permitted\":false}\n","Wrong verified floor selection");
    const auto mask=read_rgb8(request.output/"frame-3/spherical-floor-mask.png");
    const auto donors=read_rgb8(request.output/"frame-3/spherical-floor-donors.png");
    check(mask.width==w && mask.height==h && donors.width==w && donors.height==h &&
          std::ranges::count(donors.pixels,255)>0,"Missing floor support");
    for (int p=0;p<w*h;++p) {
        const bool hole=p/w==h/2 && (p%w==0 || p%w==w-1);
        check(mask.pixels[3*p]==(hole ? 255 : 0) && (!hole || !donors.pixels[3*p]),
              "The verified mask lost a wrapped pixel or reused a filled pixel as an observation");
    }

    request.output=run/"unsupported";
    request.base_seams=run/"open";
    std::ostringstream preview;
    const auto withheld=select_floor(request,preview);
    check(withheld.attempts==1 && !withheld.proven_candidates && !withheld.selected_frame &&
          withheld.preview_guide && withheld.preview_guide->original_frame==3 && withheld.preview_guide->original &&
          withheld.preview_guide->original->path==request.originals.front() &&
          !fs::exists(request.output/"frame-3/spherical-floor-patch.png") &&
          preview.str()=="{\"status\":\"floor_not_supported\",\"attempts\":1,\"proven_candidates\":0,"
                         "\"selected_frame\":null,\"selected_output\":null,\"panorama_permitted\":false}\n",
          "A preview guide changed the admission of an unobserved region");

    std::ofstream(run/"poses.csv",std::ios::app)<<"3,0,-1,0,-1,0,0,0,0,-1\n";
    request.output=run/"located";
    std::ostringstream no_frame;
    const auto none=select_floor(request,no_frame);
    check(!none.attempts && !none.proven_candidates && !none.selected_frame && !none.preview_guide &&
          no_frame.str()=="{\"status\":\"no_unlocated_frame\",\"attempts\":0,\"proven_candidates\":0,"
                          "\"selected_frame\":null,\"selected_output\":null,\"panorama_permitted\":false}\n",
          "A fully located rig supplied an extra floor candidate");
}
} // namespace

int main() try {
    const auto stamp=std::chrono::steady_clock::now().time_since_epoch().count();
    const auto run=fs::temp_directory_path()/("panorama-floor-"+std::to_string(stamp));
    check(fs::create_directory(run),"Could not isolate floor selection test");
    struct Cleanup {
        fs::path run;
        ~Cleanup() {
            std::error_code error;
            fs::remove_all(run,error);
        }
    } cleanup{run};
    check_selection(run);
    return 0;
} catch (const std::exception &error) {
    std::cerr<<error.what()<<'\n';
    return 1;
}
