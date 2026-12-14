#include "fisheye_factory_orientation.hpp"
#include "panorama/codecs.hpp"
#include "panorama/spherical_view.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <stb_image.h>

#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <numeric>
#include <random>
#include <set>
#include <tuple>

namespace panorama::fisheye_cli {
namespace {
namespace fs = std::filesystem;
using capture_calibration::Calibration;
using capture_calibration::Ray;
using capture_calibration::Rotation;
using capture_calibration::project;
constexpr double rad = std::numbers::pi/180.;
const std::array<Ray,6> axes{Ray{1,0,0}, Ray{-1,0,0}, Ray{0,1,0},
                             Ray{0,-1,0}, Ray{0,0,1}, Ray{0,0,-1}};

Ray as_vector(Direction3d v) { return {v.x,v.y,v.z}; }

void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}

void finish(std::ofstream &file) {
    file.close();
    require(bool(file), "Could not finish factory orientation evidence");
}

constexpr int cols=1536,rows=3072,wrap=16;
constexpr double step_x=1./768.,step_y=2.*std::numbers::pi/rows;

struct EpipolarGrid {
    Ray baseline,axis0,axis1;
    double separation;
    explicit EpipolarGrid(const Calibration &c) {
        const auto& t0=c.lenses[0].translation;
        const auto& t1=c.lenses[1].translation;
        const Ray d{t1[0]-t0[0],t1[1]-t0[1],t1[2]-t0[2]};
        separation=cv::norm(d);
        require(separation>0.,"Calibration lacks a finite stereo baseline");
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
};
struct Layer {
    cv::Mat gray,windows;
};

Layer rectify(const FactoryCapture &c,const EpipolarGrid &g,int sensor) {
    Layer out;
    cv::Mat mask(rows,cols,CV_8UC1,cv::Scalar(0));
    cv::Mat map(rows,cols,CV_32FC2);
    for (int y=0;y<rows;++y) for (int x=0;x<cols;++x) {
        const auto source=project(c.calibration.lenses[sensor],c.camera[sensor]*g.ray({double(x),double(y)}));
        const auto ok=source && c.aperture[sensor].contains_interpolation_taps({source->x,source->y});
        map.at<cv::Vec2f>(y,x)=ok ? cv::Vec2f{float(source->x),float(source->y)} : cv::Vec2f{-1,-1};
        if (ok) mask.at<std::uint8_t>(y,x)=255;
    }
    const auto &im=c.image[sensor];
    const cv::Mat raw(int(im.height),int(im.width),CV_8UC3,const_cast<std::uint8_t*>(im.pixels.data()));
    cv::Mat rgb,padded;
    cv::remap(raw,rgb,map,{},cv::INTER_LINEAR,cv::BORDER_CONSTANT);
    cv::cvtColor(rgb,out.gray,cv::COLOR_RGB2GRAY);
    cv::copyMakeBorder(mask,padded,4,4,0,0,cv::BORDER_WRAP);
    cv::erode(padded,padded,cv::getStructuringElement(cv::MORPH_RECT,{9,9}),{},1,cv::BORDER_CONSTANT,{0});
    out.windows=padded.rowRange(4,4+rows).clone();
    return out;
}

int search_extent(const Layer &a,const Layer &b) {
    int bound=0;
    for (int y=0;y<rows;++y) {
        const auto one=a.windows.ptr<std::uint8_t>(y),two=b.windows.ptr<std::uint8_t>(y);
        int left=0,right=cols-1;
        while (left<cols && two[left]==0) ++left;
        while (right>left && one[right]==0) --right;
        bound=std::max(bound,right-left);
    }
    const auto hypotheses=((bound+16)/16)*16;
    return bound>0 && hypotheses<cols-16 ? hypotheses : 0;
}

cv::Mat disparities(const Layer &a,const Layer &b,int count,bool reverse) {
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

bool supported(const cv::Mat &mask,int x,int y) {
    return x>=0 && x<cols && mask.at<std::uint8_t>((y+rows)%rows,x);
}
double check_patch(const Layer &left,const Layer &right,int x,int y,float d) {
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

cv::Mat agreed_depth(const std::array<Layer,2> &layer,const cv::Mat &forward,const cv::Mat &reverse) {
    cv::Mat depth(rows,cols,CV_32FC1,cv::Scalar(-1));
    for (int y=0;y<rows;++y) for (int x=0;x<cols;++x) {
        const auto f=forward.at<float>(y,x);
        if (f<0 || !supported(layer[0].windows,x,y)) continue;
        const auto relative=int(std::lround(x-f));
        if (relative<0 || relative>=cols) continue;
        const auto r=reverse.at<float>(y,relative);
        if (r<0 || std::abs(r-f)>1.) continue;
        if (check_patch(layer[0],layer[1],x,y,f)<.80) continue;
        // This keeps only actual support. Zero remains a measured far match.
        depth.at<float>(y,x)=f;
    }
    return depth;
}
struct View {
    static constexpr int width=1100,height=616;
    Ray forward,right,down;
    const double scale=2*std::tan(39.*std::numbers::pi/180.)/width;
    explicit View(Ray axis):forward(cv::normalize(axis)) {
        const auto vertical=std::abs(forward[1])>.97 ? Ray{0.,0.,forward[1]<0 ? -1. : 1.} : Ray{0.,1.,0.};
        right=cv::normalize(vertical.cross(forward));
        down=forward.cross(right);
    }
    std::optional<cv::Point2d> position(Ray q) const {
        const double depth=forward.dot(q);
        if (depth<=0.) return {};
        const cv::Point2d result{width*.5-.5+q.dot(right)/(depth*scale),
                                 height*.5-.5+q.dot(down)/(depth*scale)};
        return result.x>=0 && result.x<width && result.y>=0 && result.y<height ? std::optional(result) : std::nullopt;
    }
};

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
constexpr int cell=96,border=10;
using Tiles=std::map<std::pair<int,int>,std::vector<Sample>>;
Tiles collect(const View &v,const EpipolarGrid &grid,const cv::Mat &disparity) {
    Tiles tiles;
    for (int y=0;y<rows;y+=2) for (int x=0;x<cols;x+=2) {
        const double d=disparity.at<float>(y,x);
        if (d<=1.) continue;
        const auto p=grid.ray({x-.5*d,double(y)});
        const auto location=v.position(p);
        if (!location) continue;
        const cv::Point cell_pos(*location);
        const int wx=cell_pos.x%cell,wy=cell_pos.y%cell;
        if (wx<border || wy<border || wx>=cell-border || wy>=cell-border) continue;
        auto &points=tiles[{cell_pos.x/cell,cell_pos.y/cell}];
        points.push_back({p,*location,d});
    }
    return tiles;
}
Surface fit_plane(const Tiles &tiles) {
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
    if (!cv::solve(normal,right,result.equation,cv::DECOMP_CHOLESKY))
        return {};
    std::vector<double> errors;
    std::set<std::pair<int,int>> cells;
    for (const auto &p:validation) {
        const auto prediction=result.equation.dot(p.q);
        const auto error=std::abs(prediction-p.disparity);
        errors.push_back(error);
        if (error<=max_dist) {
            ++result.heldout_inliers;
            cells.emplace(int(p.view.x)/cell,int(p.view.y)/cell);
        }
    }
    result.heldout_cells=cells.size();
    std::ranges::sort(errors);
    result.p95=errors[(errors.size()-1)*95/100];
    return result;
}
struct ColourSector {
    Ray total{};
    double area=0.;
};
bool daylight_candidate(unsigned r,unsigned g,unsigned b) {
    return b>=215 && r>=135 && g>=165 && int(b)>=int(r)-3 && int(g)>=int(r)-5;
}
bool blue_anchor(unsigned r,unsigned g,unsigned b) {
    return int(b)>=int(r)+15 && int(b)>=int(g)+5 && int(g)>=int(r)+6;
}
struct SkyComponent {
    double area=0.,anchor=0.;
    std::array<ColourSector,2> owner{};
};
std::vector<SkyComponent> find_bright_caps(const cv::Mat &rgba,const cv::Mat &ownership,cv::Mat &visible,bool allow_dark_blue=false) {
    cv::Mat mask(rgba.size(),CV_8UC1);
    for (int y=0;y<rgba.rows;++y)
        for (int x=0;x<rgba.cols;++x) {
            const auto [r,g,b,a]=rgba.at<cv::Vec4b>(y,x).val;
            mask.at<std::uint8_t>(y,x)=255*(a==255 && (daylight_candidate(r,g,b) || (allow_dark_blue && blue_anchor(r,g,b))));
        }
    cv::Mat padded;
    cv::copyMakeBorder(mask,padded,0,0,2,2,cv::BORDER_WRAP);
    cv::erode(padded,padded,cv::getStructuringElement(cv::MORPH_RECT,{5,5}));
    mask=padded.colRange(2,rgba.cols+2);
    cv::Mat labels;
    const auto count=cv::connectedComponents(mask,labels,8,CV_32S);
    std::vector<int> group(count);
    std::iota(group.begin(),group.end(),0);
    const auto root=[&](int k) {
        while (group[k]!=k) {group[k]=group[group[k]];k=group[k];}
        return k;
    };
    for (int y=0;y<rgba.rows;++y) for (int delta:{-1,0,1}) {
        if (y+delta<0 || y+delta>=rgba.rows) continue;
        const auto l=labels.at<int>(y,0),r=labels.at<int>(y+delta,rgba.cols-1);
        if (l && r) group[root(l)]=root(r);
    }
    std::vector<SkyComponent> components(count);
    const auto step=2.*std::numbers::pi/rgba.cols;
    for (int y=0;y<rgba.rows;++y) {
        const auto weight=std::cos((.5-(y+.5)/rgba.rows)*std::numbers::pi)*step*step;
        for (int x=0;x<rgba.cols;++x) {
            const auto label=labels.at<int>(y,x);
            if (!label) continue;
            const auto who=ownership.at<cv::Vec3b>(y,x)[1];
            if (who==0 || who>2) continue;
            const auto [r,g,b,a]=rgba.at<cv::Vec4b>(y,x).val;
            const auto q=panorama::equirectangular_direction({double(x),double(y)},rgba.cols,rgba.rows);
            auto &c=components[root(label)];
            c.area+=weight;
            c.anchor+=blue_anchor(r,g,b) ? weight : 0.;
            c.owner[who-1].total+=weight*as_vector(q);
            c.owner[who-1].area+=weight;
        }
    }
    visible=cv::Mat(rgba.size(),CV_8UC1,cv::Scalar(0));
    const auto qualifies=[](const SkyComponent &c){return c.area>=.04 && c.anchor>=.05*c.area;};
    for (int y=0;y<rgba.rows;++y)
        for (int x=0;x<rgba.cols;++x) {
            const auto label=labels.at<int>(y,x);
            if (label && qualifies(components[root(label)])) visible.at<std::uint8_t>(y,x)=255;
        }
    std::erase_if(components,[&](const auto &c){return !qualifies(c);});
    return components;
}
struct SourceDaylight {
    std::array<ColourSector,2> votes{};
    std::array<double,2> exclusive_area{};
};

SourceDaylight source_daylight_votes(std::span<const RgbImage* const> images,
                                    const SeamSourceProjection& projection,int w,int h,bool allow_dark_blue=false) {
    SourceDaylight result;
    std::array<cv::Mat,2> valid_masks,bright_masks;
    for (std::size_t f=0;f<2;++f) {
        cv::Mat map(h,w,CV_32FC2),valid(h,w,CV_8U,cv::Scalar::all(0));
        for (int y=0;y<h;++y) for (int x=0;x<w;++x) {
            const auto ray=as_vector(equirectangular_direction({double(x),double(y)},w,h));
            const auto p=projection(f,ray);
            map.at<cv::Vec2f>(y,x)=p ? cv::Vec2f{float(p->x),float(p->y)} : cv::Vec2f{-1,-1};
            if (p) valid.at<std::uint8_t>(y,x)=255;
        }
        const auto &image=*images[f];
        const cv::Mat jpeg(int(image.height),int(image.width),CV_8UC3,const_cast<std::uint8_t*>(image.pixels.data()));
        cv::Mat rgb,rgba;
        cv::remap(jpeg,rgb,map,{},cv::INTER_LINEAR,cv::BORDER_CONSTANT);
        cv::cvtColor(rgb,rgba,cv::COLOR_RGB2RGBA);
        cv::insertChannel(valid,rgba,3);
        const cv::Mat owner(h,w,CV_8UC3,cv::Scalar(0,f+1,0));
        valid_masks[f]=valid;
        for (const auto &component:find_bright_caps(rgba,owner,bright_masks[f],allow_dark_blue)) {
            result.votes[f].area+=component.owner[f].area;
            result.votes[f].total+=component.owner[f].total;
        }
    }
    const auto step=2.*std::numbers::pi/w;
    for (int y=0;y<h;++y) {
        const auto weight=std::cos((.5-(y+.5)/h)*std::numbers::pi)*step*step;
        for (std::size_t f=0;f<2;++f) {
            const auto daylight=bright_masks[f].ptr<std::uint8_t>(y);
            const auto other=valid_masks[1-f].ptr<std::uint8_t>(y);
            for (int x=0;x<w;++x)
                if (daylight[x] && !other[x]) result.exclusive_area[f]+=weight;
        }
    }
    return result;
}

SourceDaylight source_daylight_votes(const FactoryCapture &capture,int w,int h,bool allow_dark_blue=false) {
    const std::array<const RgbImage*,2> images{&capture.image[0],&capture.image[1]};
    return source_daylight_votes(images,[&](std::size_t frame,Ray ray)->std::optional<cv::Point2d>{
        const auto p=project(capture.calibration.lenses[frame],capture.camera[frame]*ray);
        if(!p||!capture.aperture[frame].contains_interpolation_taps({p->x,p->y}))return {};
        return cv::Point2d{p->x,p->y};
    },w,h,allow_dark_blue);
}

struct LineCheck {
    std::size_t candidates=0,supported=0,nominal_on_same_segments=0;
    std::array<std::size_t,2> headings{};
};
constexpr double vertical_tolerance_degrees=1.5;
constexpr int vertical_headings=12;

struct VerticalLine {
    int heading;
    Ray normal;
};

bool supports_visual_vertical(const LineCheck &check) {
    return check.headings[0]>=3 && check.headings[1]>=3 &&
           check.supported>=12 && check.supported>=check.nominal_on_same_segments;
}

LineCheck line_check(std::span<const std::uint8_t> rgba,int w,int h,Ray down,std::ostream &log,
                     std::vector<VerticalLine> *observed=nullptr) {
    constexpr int width=840,height=620;
    constexpr double fov=68.*rad;
    const auto anchor=std::abs(down[2])<.9 ? Ray{0,0,1} : Ray{1,0,0};
    const auto front=cv::normalize(anchor-down*down.dot(anchor));
    const auto side=down.cross(front);
    const auto detector=cv::createLineSegmentDetector(cv::LSD_REFINE_STD);
    LineCheck proof;
    log<<"heading,checked,nominal_on_same_world_segments,corrected_on_same_world_segments\n";
    for (int i=0;i<vertical_headings;++i) {
        const auto a=30.*i*rad;
        const auto forward=front*std::cos(a)+side*std::sin(a),right=down.cross(forward);
        panorama::SphericalViewConfig view{width,height,std::atan2(forward[0],forward[2]),
                std::atan2(-forward[1],std::hypot(forward[0],forward[2])),fov};
        const Ray straight_right{std::cos(view.yaw),0.,-std::sin(view.yaw)};
        const Ray straight_down{std::sin(view.pitch)*std::sin(view.yaw),std::cos(view.pitch),
                                   std::sin(view.pitch)*std::cos(view.yaw)};
        view.roll=std::atan2(down.dot(straight_right),down.dot(straight_down));
        const auto data=panorama::render_spherical_view(w,h,rgba,view);
        const cv::Mat image(height,width,CV_8UC3,const_cast<std::uint8_t*>(data.rgb.pixels.data()));
        cv::Mat grey;
        cv::cvtColor(image,grey,cv::COLOR_RGB2GRAY);
        std::vector<cv::Vec4f> segments;
        detector->detect(grey,segments);
        std::ranges::sort(segments,[](auto a,auto b) {
            return std::abs(a[3]-a[1])>std::abs(b[3]-b[1]);
        });
        const double scale=2.*std::tan(fov*.5)/width;
        const auto ray=[&](cv::Point2f v) {
            return forward+scale*((v.x+.5-width*.5)*right+(v.y+.5-height*.5)*down);
        };
        const auto supported=[&](cv::Point2f v) {
            const auto x=cvRound(v.x),y=cvRound(v.y);
            return x>=0 && y>=0 && x<width && y<height && data.coverage[y*width+x]>.99;
        };
        std::vector<cv::Point2f> kept;
        std::size_t nominal_inliers=0,inliers=0;
        for (const auto &line:segments) {
            const cv::Point2f a(line[0],line[1]),b(line[2],line[3]),c=(a+b)*.5f;
            const auto delta=a-b;
            if (std::abs(delta.y)<34 || std::abs(delta.x)>std::abs(delta.y)*std::tan(16*rad) ||
                std::abs(std::atan((c.x+.5-width*.5)*scale))>13*rad || !supported(a) || !supported(b) ||
                !supported(c) || std::ranges::any_of(kept,[&](auto p){return cv::norm(p-c)<28;}))
                continue;
            kept.push_back(c);
            const auto normal=cv::normalize(ray(a).cross(ray(b)));
            if (observed)
                observed->push_back({i,normal});
            nominal_inliers+=std::abs(normal[1])<=std::sin(vertical_tolerance_degrees*rad);
            inliers+=std::abs(normal.dot(down))<=std::sin(vertical_tolerance_degrees*rad);
        }
        proof.candidates+=kept.size();
        proof.supported+=inliers;
        proof.nominal_on_same_segments+=nominal_inliers;
        proof.headings[i%2]+=inliers>0;
        log<<i*30<<','<<kept.size()<<','<<nominal_inliers<<','<<inliers<<'\n';
    }
    return proof;
}

struct VerticalScore {
    std::size_t inliers=0,headings=0;
    double loss=0.;
};

double separation_degrees(Ray first,Ray second) {
    return std::atan2(cv::norm(first.cross(second)),first.dot(second))/rad;
}

VerticalScore score_vertical(std::span<const VerticalLine> observed,Ray axis,int fold) {
    VerticalScore score;
    std::array<bool,vertical_headings> supported{};
    for (const auto &line:observed) {
        if (line.heading%2!=fold)
            continue;
        const auto error=std::asin(std::clamp(std::abs(line.normal.dot(axis)),0.,1.))/rad;
        score.loss+=std::min(4.,error);
        if (error<=vertical_tolerance_degrees) {
            ++score.inliers;
            supported[line.heading]=true;
        }
    }
    score.headings=std::ranges::count(supported,true);
    return score;
}

enum class GravityConstraint { direction, inclination };

double inclination_degrees(Ray axis) {return std::atan2(std::hypot(axis[0],axis[2]),axis[1])/rad;}

Ray fit_vertical_fold(std::span<const VerticalLine> observed,Ray imu,double spread,int fold,GravityConstraint constraint) {
    auto axis=imu;
    auto best=score_vertical(observed,imu,fold);
    for (std::size_t i=0;i<observed.size();++i) {
        const auto &first=observed[i];
        if (first.heading%2!=fold)
            continue;
        for (std::size_t j=i+1;j<observed.size();++j) {
            const auto &second=observed[j];
            if (second.heading%2!=fold || second.heading==first.heading)
                continue;
            const auto intersection=first.normal.cross(second.normal);
            if (cv::norm(intersection)<=.25)
                continue;
            auto candidate=cv::normalize(intersection);
            if (candidate.dot(imu)<0.)
                candidate=-candidate;
            const auto separation=separation_degrees(imu,candidate);
            // In the secondary hypothesis the image lines estimate the bearing
            // of the tilt. The stationary IMU still certifies its magnitude and sign.
            const auto error=constraint==GravityConstraint::direction ? separation
                : std::abs(inclination_degrees(imu)-inclination_degrees(candidate));
            if (error+spread>vertical_tolerance_degrees || separation>16.) continue;
            const auto score=score_vertical(observed,candidate,fold);
            if (std::tuple(score.headings,score.inliers,-score.loss)>
                std::tuple(best.headings,best.inliers,-best.loss)) {
                axis=candidate;
                best=score;
            }
        }
    }
    return axis;
}

struct VisualRefinement {
    Ray axis;
    double fold_disagreement;
    std::size_t heldout_before,heldout_after;
    LineCheck rendered;
};

std::optional<VisualRefinement> refine_gravity_from_lines(const capture_calibration::FactoryGravity &gravity,
        std::span<const VerticalLine> observed,std::span<const std::uint8_t> rgba,int w,int h,const fs::path &logs,
        GravityConstraint constraint=GravityConstraint::direction) {
    const auto imu=*gravity.down;
    const auto even=fit_vertical_fold(observed,imu,gravity.direction_p95_degrees,0,constraint);
    const auto odd=fit_vertical_fold(observed,imu,gravity.direction_p95_degrees,1,constraint);
    const auto disagreement=separation_degrees(even,odd);
    if (disagreement>vertical_tolerance_degrees)
        return {};

    const auto nominal=Ray{0.,imu[1]<0. ? -1. : 1.,0.};
    for (int fold:{0,1}) {
        const auto forward=score_vertical(observed,even,fold);
        const auto baseline=score_vertical(observed,nominal,fold);
        const auto heldout=score_vertical(observed,fold==0 ? odd : even,fold);
        const auto original=score_vertical(observed,imu,fold);
        if (constraint==GravityConstraint::inclination &&
            (heldout.loss>=original.loss || heldout.loss>baseline.loss || heldout.inliers<=baseline.inliers))
            return {};
        if (heldout.headings<3 || heldout.inliers<=original.inliers || heldout.inliers<baseline.inliers ||
            forward.inliers<baseline.inliers || forward.loss>baseline.loss)
            return {};
    }
    const auto before=score_vertical(observed,imu,1);
    const auto after=score_vertical(observed,even,1);
    std::ofstream evidence(logs/(constraint==GravityConstraint::direction?"factory-imu-refined-lines.csv":"factory-tilt-visual-lines.csv"));
    const auto rendered=line_check(rgba,w,h,even,evidence);
    finish(evidence);
    if (!supports_visual_vertical(rendered))
        return {};
    return VisualRefinement{even,disagreement,before.inliers,after.inliers,rendered};
}

std::vector<Ray> measured_plane_normals(const FactoryCapture &capture, std::ostream &log) {
    log << "axis,training,training_inliers,heldout,heldout_inliers,heldout_cells,p95_disparity_px,"
           "signed_nx,signed_ny,signed_nz,distance,offset_from_test_ray_degrees,passed\n"
        << std::setprecision(17);
    if (capture.calibration.lenses[0].translation == capture.calibration.lenses[1].translation)
        return {};
    const EpipolarGrid grid(capture.calibration);
    const std::array layers{rectify(capture,grid,0),rectify(capture,grid,1)};
    const auto hypotheses=search_extent(layers[0],layers[1]);
    if (!hypotheses)
        return {};
    const auto left=disparities(layers[0],layers[1],hypotheses,false);
    const auto right=disparities(layers[1],layers[0],hypotheses,true);
    const auto depth=agreed_depth(layers,left,right);
    std::vector<Ray> candidates;
    for (std::size_t i=0;i<axes.size();++i) {
        const auto fit=fit_plane(collect(View(axes[i]),grid,depth));
        const auto magnitude=cv::norm(fit.equation);
        const auto normal=magnitude>1e-9 ? fit.equation/magnitude : Ray{};
        const auto deviation=std::acos(std::clamp(normal.dot(axes[i]),-1.,1.));
        const bool passed=fit.heldout_cells>=3 && fit.heldout_inliers*4>=fit.heldout*3 &&
                          magnitude>1e-9 && deviation<=45.*rad;
        log << i << ',' << fit.training << ',' << fit.inliers << ',' << fit.heldout << ',' << fit.heldout_inliers
            << ',' << fit.heldout_cells << ',' << fit.p95 << ',' << normal[0] << ',' << normal[1] << ',' << normal[2]
            << ',' << (magnitude>1e-9 ? grid.separation/(step_x*magnitude) : -1.) << ',' << deviation/rad
            << ',' << passed << '\n';
        if (passed)
            candidates.push_back(normal);
    }
    return candidates;
}

struct SignedCue {
    std::optional<Ray> down;
    std::string_view source="no_independent_signed_cue";
};

SignedCue choose_signed_cue(const std::array<ColourSector,2> &votes, const std::vector<Ray> &planes) {
    // A stereo plane gives a signed surface direction. Daylight in the
    // opposite hemisphere is a separate cue for its interpretation as down.
    if (planes.size()==1) {
        const auto n=cv::normalize(planes.front());
        const auto light=votes[0].total+votes[1].total;
        const auto length=cv::norm(light);
        if (votes[0].area+votes[1].area>=.15 && length>0. && n.dot(light)/length<-.25)
            return {n,"stereo_plane_and_opposite_daylight"};
    }

    std::array<std::optional<int>,2> axes_for{};
    for (std::size_t i=0;i<votes.size();++i) {
        const auto candidate=std::ranges::min_element(axes,[&](auto a, auto b) {
            return a.dot(votes[i].total)<b.dot(votes[i].total);
        });
        const auto length=cv::norm(votes[i].total);
        if (votes[i].area>=.15 && length>.25*votes[i].area && -candidate->dot(votes[i].total)/length>=.6)
            axes_for[i]=int(candidate-axes.begin());
    }
    if (axes_for[0] && axes_for[0]==axes_for[1])
        return {axes[*axes_for[0]],"daylight_on_both_lenses"};
    return {};
}

} // namespace

FactoryOrientationAudit verify_factory_gravity(const capture_calibration::FactoryGravity &gravity,
        const fs::path &selected, const fs::path &logs,bool allow_visual_inclination) {
    LineCheck check;
    bool tilt_and_lines=false;
    std::optional<LineCheck> inverted_axis_check;
    std::optional<VisualRefinement> refinement;
    const Ray inverted_axis{0.,-1.,0.};
    std::optional<Ray> measured=gravity.down;
    const bool adjacent=allow_visual_inclination && !measured && gravity.reference_index.has_value();
    if(adjacent)measured=gravity.adjacent.at(*gravity.reference_index).down;
    bool folds_supported=true;
    std::array<VerticalScore,2> sensor_folds{},nominal_folds{};
    if (measured) {
        int w=0,h=0,channels=0;
        const std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> rgba(
            stbi_load(selected.string().c_str(),&w,&h,&channels,4),stbi_image_free);
        require(rgba && channels==4 && w==2*h && h>0,
                "Gravity verification must refer to the exact selected RGBA sphere");
        const auto bytes=std::span<const std::uint8_t>(rgba.get(),std::size_t(w)*h*4);
        std::vector<VerticalLine> observed;
        std::ofstream lines(logs/"factory-imu-lines.csv");
        check=line_check(bytes,w,h,*measured,lines,&observed);
        finish(lines);
        if(adjacent) {
            for(int fold:{0,1}) {
                sensor_folds[fold]=score_vertical(observed,*measured,fold);
                nominal_folds[fold]=score_vertical(observed,Ray{0,1,0},fold);
                const auto& score=sensor_folds[fold];
                folds_supported &= score.headings>=3 && score.inliers>=6 && score.inliers>=nominal_folds[fold].inliers;
            }
        }
        if (!adjacent && !supports_visual_vertical(check) &&
            capture_calibration::supports_inverted_nominal_vertical(gravity,vertical_tolerance_degrees)) {
            std::ofstream inverted_lines(logs/"factory-imu-inverted-axis-lines.csv");
            inverted_axis_check=line_check(bytes,w,h,inverted_axis,inverted_lines);
            finish(inverted_lines);
        }
        if (!adjacent && !supports_visual_vertical(check) &&
            (!inverted_axis_check || !supports_visual_vertical(*inverted_axis_check))) {
            refinement=refine_gravity_from_lines(gravity,observed,bytes,w,h,logs);
            if (!refinement && allow_visual_inclination && gravity.status=="capture_imu_stationary") {
                refinement=refine_gravity_from_lines(gravity,observed,bytes,w,h,logs,GravityConstraint::inclination);
                tilt_and_lines=refinement.has_value();
            }
        }
    }
    const bool measured_accepted=measured && folds_supported && supports_visual_vertical(check);
    const bool inverted_axis_accepted=inverted_axis_check && supports_visual_vertical(*inverted_axis_check);
    const bool accepted=measured_accepted || inverted_axis_accepted || refinement.has_value();
    const auto down=measured.value_or(Ray{0,1,0});
    const auto pitch=std::atan2(-down[2],down[1])/rad,roll=std::asin(std::clamp(down[0],-1.,1.))/rad;
    std::ofstream evidence(logs/"factory-imu-horizon.json");
    evidence<<std::setprecision(17)<<"{\"status\":\""<<gravity.status<<"\",\"accepted\":"<<std::boolalpha<<accepted
            <<",\"samples\":"<<gravity.samples<<",\"acceleration_g\":"<<gravity.acceleration_g
            <<",\"direction_p95_degrees\":"<<gravity.direction_p95_degrees
            <<",\"rate_p95_degrees_per_second\":"<<gravity.rate_p95_degrees_per_second
            <<",\"candidate_line_support\":"<<check.supported
            <<",\"same_segment_nominal_support\":"<<check.nominal_on_same_segments
            <<",\"candidate_heading_folds\":["<<check.headings[0]<<','<<check.headings[1]<<']';
    if (measured)
        evidence<<",\"pitch\":"<<pitch<<",\"roll\":"<<roll
                <<",\"down\":["<<down[0]<<','<<down[1]<<','<<down[2]<<']';
    if(!gravity.adjacent.empty()) {
        evidence<<",\"adjacent_stationary_windows\":[";
        for(std::size_t i=0;i<gravity.adjacent.size();++i) {
            const auto& ref=gravity.adjacent[i];
            evidence<<(i?",":"")<<"{\"centre_ms\":"<<ref.offset_ms<<",\"samples\":"<<ref.samples
                    <<",\"direction_p95_deg\":"<<ref.spread_degrees<<",\"gyro_travel_deg\":"<<ref.travel_degrees
                    <<",\"down\":["<<ref.down[0]<<','<<ref.down[1]<<','<<ref.down[2]<<"]}";
        }
        evidence<<']';
    }
    if(adjacent) {
        evidence<<",\"reference_window_index\":"<<*gravity.reference_index<<",\"signed_axis_fold_inliers\":["
                <<sensor_folds[0].inliers<<','<<sensor_folds[1].inliers<<"],\"nominal_fold_inliers\":["
                <<nominal_folds[0].inliers<<','<<nominal_folds[1].inliers<<']';
    }
    if (inverted_axis_check)
        evidence<<",\"inverted_nominal_vertical\":{\"accepted\":"<<inverted_axis_accepted
                <<",\"pitch\":180,\"roll\":0,\"line_support\":"<<inverted_axis_check->supported
                <<",\"same_segment_nominal_support\":"<<inverted_axis_check->nominal_on_same_segments
                <<",\"heading_folds\":["<<inverted_axis_check->headings[0]<<','
                <<inverted_axis_check->headings[1]<<"]}";
    if (tilt_and_lines) {
        evidence<<",\"visual_bearing_from_lines\":true,\"imu_to_visual_direction_degrees\":"
                <<separation_degrees(*gravity.down,refinement->axis)<<",\"inclination_difference_degrees\":"
                <<std::abs(inclination_degrees(*gravity.down)-inclination_degrees(refinement->axis));
    }
    std::optional<VerifiedHorizon> refined;
    if (refinement) {
        const auto &axis=refinement->axis;
        const auto &rendered=refinement->rendered;
        refined=VerifiedHorizon{std::atan2(-axis[2],axis[1])/rad,
                std::asin(std::clamp(axis[0],-1.,1.))/rad,std::acos(std::clamp(axis[1],-1.,1.))/rad,
                rendered.candidates,rendered.headings[0]+rendered.headings[1],rendered.nominal_on_same_segments,
                rendered.supported,refinement->heldout_before,refinement->heldout_after};
        evidence<<",\"refined_visual_vertical\":{\"pitch\":"<<refined->pitch
                <<",\"roll\":"<<refined->roll<<",\"fold_disagreement_degrees\":"<<refinement->fold_disagreement
                <<",\"holdout_imu\":"<<refinement->heldout_before
                <<",\"holdout_refined\":"<<refinement->heldout_after
                <<",\"line_support\":"<<rendered.supported
                <<",\"same_segment_nominal_support\":"<<rendered.nominal_on_same_segments<<"}";
    }
    evidence<<"}\n";
    finish(evidence);
    if (!accepted)
        return {{},gravity.status};
    if (refined)
        return {refined,tilt_and_lines?"stationary_imu_inclination_and_heldout_visual_bearing":
                                      "stationary_capture_imu_and_split_visual_verticals"};
    if (inverted_axis_accepted) {
        const auto &axis=*inverted_axis_check;
        return {VerifiedHorizon{180.,0.,180.,axis.candidates,axis.headings[0]+axis.headings[1],
                    axis.nominal_on_same_segments,axis.supported,0,0},"stationary_capture_imu_with_inverted_visual_axis"};
    }
    return {VerifiedHorizon{pitch,roll,std::acos(std::clamp(down[1],-1.,1.))/rad,
                check.candidates,check.headings[0]+check.headings[1],check.nominal_on_same_segments,
                check.supported,0,0},adjacent?"adjacent_stationary_imu_and_export_verticals":"stationary_capture_imu_and_visual_verticals"};
}

FactoryOrientationAudit verify_factory_orientation(const FactoryCapture &capture,
        const fs::path &selected, const RgbImage &owners, const fs::path &logs) {
    int w=0,h=0,channels=0;
    const std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> rgba(
        stbi_load(selected.string().c_str(),&w,&h,&channels,4),stbi_image_free);
    require(rgba && channels==4 && w==2*h && owners.width==std::size_t(w) && owners.height==std::size_t(h),
            "Orientation must refer to the exact selected RGBA sphere");
    const cv::Mat image(h,w,CV_8UC4,rgba.get());
    const cv::Mat owner(image.size(),CV_8UC3,const_cast<std::uint8_t*>(owners.pixels.data()));
    cv::Mat daylight;
    const auto components=find_bright_caps(image,owner,daylight);
    RgbImage light_mask{std::size_t(w),std::size_t(h),std::vector<std::uint8_t>(3*std::size_t(w)*h)};
    for (int y=0;y<h;++y) for (int x=0;x<w;++x)
        std::fill_n(light_mask.pixels.begin()+3*(std::size_t(y)*w+x),3,daylight.at<std::uint8_t>(y,x));
    write_rgb_png(logs/"factory-daylight.png",light_mask);
    std::array<ColourSector,2> votes{};
    for (const auto &component : components)
        for (std::size_t i=0;i<votes.size();++i) {
            votes[i].area+=component.owner[i].area;
            votes[i].total+=component.owner[i].total;
        }

    std::vector<Ray> planes;
    std::ofstream plane_log(logs/"factory-orientation-planes.csv");
    const bool enough_daylight=votes[0].area+votes[1].area>=.15;
    std::string_view stereo_status=enough_daylight ? "checked" : "no_daylight_corroboration";
    if (enough_daylight) {
        try {
            planes=measured_plane_normals(capture,plane_log);
        } catch (const cv::Exception &) {
            stereo_status="stereo_unavailable";
        }
    }
    finish(plane_log);
    auto cue=choose_signed_cue(votes,planes);
    std::optional<SourceDaylight> native;
    if (!cue.down && planes.empty()) {
        // The seam can conceal daylight in a valid input. Recheck both
        // original apertures on the full spherical analysis grid.
        const auto analysis_width=std::min(w,2048);
        native=source_daylight_votes(capture,analysis_width,analysis_width/2);
        const auto source_cue=choose_signed_cue(native->votes,{});
        if (source_cue.down && native->exclusive_area[0]>0. && native->exclusive_area[1]>0.)
            cue={source_cue.down,"source_daylight_on_both_lenses"};
    }
    auto down=cue.down.value_or(Ray{0,1,0});
    LineCheck check;
    std::size_t refinement_before=0,refinement_after=0;
    std::ofstream lines(logs/"factory-orientation-lines.csv");
    if (cue.down) {
        const auto bytes=std::span<const std::uint8_t>(rgba.get(),std::size_t(w)*h*4);
        const auto refined=verify_horizon(bytes,w,h,{down[0],down[1],down[2]},true);
        if (refined && refined->refinement_heldout_after>refined->refinement_heldout_before) {
            const auto direction=as_vector(horizon_down(*refined));
            if (direction.dot(down)>std::cos(16.*rad)) {
                down=direction;
                refinement_before=refined->refinement_heldout_before;
                refinement_after=refined->refinement_heldout_after;
            }
        }
        check=line_check(bytes,w,h,down,lines);
    }
    finish(lines);
    // Check the same world segments under both axes. A complete sweep
    // around a different pole would observe different parts of the scene.
    const bool accepted=cue.down && check.headings[0]>=3 && check.headings[1]>=3 &&
                        check.supported>=12 && check.supported>=check.nominal_on_same_segments;
    const auto pitch=std::atan2(-down[2],down[1])/rad, roll=std::asin(std::clamp(down[0],-1.,1.))/rad;
    std::ofstream evidence(logs/"factory-orientation.json");
    evidence << std::setprecision(17) << "{\"accepted\":" << std::boolalpha << accepted
             << ",\"direction_cue\":\"" << cue.source << "\",\"stereo_status\":\"" << stereo_status
             << "\",\"plane_candidates\":" << planes.size() << ",\"daylight_areas_sr\":[" << votes[0].area
             << ',' << votes[1].area << "],\"same_segment_nominal_support\":" << check.nominal_on_same_segments
             << ",\"candidate_line_support\":" << check.supported
             << ",\"candidate_heading_folds\":[" << check.headings[0] << ',' << check.headings[1]
             << "],\"refinement_holdout_before\":" << refinement_before
             << ",\"refinement_holdout_after\":" << refinement_after
             << ",\"pitch\":" << pitch << ",\"roll\":" << roll
             << ",\"down\":[" << down[0] << ',' << down[1] << ',' << down[2] << ']';
    if (native)
        evidence<<",\"source_daylight_areas_sr\":["<<native->votes[0].area<<','<<native->votes[1].area
                <<"],\"source_exclusive_daylight_areas_sr\":["<<native->exclusive_area[0]<<','<<native->exclusive_area[1]<<']';
    evidence<<"}\n";
    finish(evidence);
    if (!accepted)
        return {{},cue.source};
    return {VerifiedHorizon{pitch,roll,std::acos(std::clamp(down[1],-1.,1.))/rad,
                check.candidates,check.headings[0]+check.headings[1],check.nominal_on_same_segments,
                check.supported,refinement_before,refinement_after},cue.source};
}

FactoryOrientationAudit verify_factory_photo_posture(const fs::path &original,const FactoryCapture &capture,
        const fs::path &image,const RgbImage &owners,const fs::path &logs) {
    const auto &calibration=capture.calibration;
    const auto &lenses=calibration.lenses;
    if (calibration.width!=6528 || calibration.height!=3264 ||
        lenses[0].type!=62 || lenses[1].type!=62 || lenses[0].v6_distortion || lenses[1].v6_distortion)
        return {{}, "photo_posture_profile_unsupported"};

    // ExtraMetadata.cam_posture. Only the signed mapping verified for this
    // two-lens photo profile is supported here.
    std::optional<std::uint64_t> posture;
    try {
        const auto metadata=capture_calibration::detail::find_metadata(original);
        if (capture_calibration::detail::active_calibration(metadata,2)!="Insta360 OneRS")
            return {{}, "photo_posture_profile_unsupported"};
        auto fields=std::span<const std::uint8_t>(metadata);
        while (!fields.empty()) {
            const auto field=capture_calibration::detail::next_imu_field(fields);
            if (field.number!=46) continue;
            if (field.wire!=0 || posture)
                return {{}, "photo_posture_invalid"};
            posture=field.integer;
        }
    } catch (const std::runtime_error &) {
        return {{}, "photo_posture_invalid"};
    }
    if (posture!=3)
        return {{}, "photo_posture_value_unsupported"};

    int w=0,h=0,channels=0;
    const std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> rgba(
        stbi_load(image.string().c_str(),&w,&h,&channels,4),stbi_image_free);
    require(rgba && channels==4 && h>0 && w==2*h,
            "Photo posture verification requires the selected RGBA sphere");
    const auto bytes=std::span<const std::uint8_t>(rgba.get(),std::size_t(w)*h*4);
    const Ray nominal{0.,-1.,0.};
    auto down=nominal;
    const auto refinement=verify_horizon(bytes,w,h,{0.,-1.,0.},true);
    if (refinement && refinement->refinement_heldout_after>refinement->refinement_heldout_before) {
        const auto refined=horizon_down(*refinement);
        down={refined.x,refined.y,refined.z};
    }

    std::ofstream lines(logs/"factory-photo-posture-lines.csv");
    const auto check=line_check(bytes,w,h,down,lines);
    finish(lines);
    const auto pitch=std::atan2(-down[2],down[1])/rad;
    const auto roll=std::asin(std::clamp(down[0],-1.,1.))/rad;
    const auto confirmed_lines=supports_visual_vertical(check);
    bool confirmed_daylight=false;
    if (!confirmed_lines && check.headings[0] && check.headings[1]) {
        const auto width=std::min(w,2048);
        const auto native=source_daylight_votes(capture,width,width/2,true);
        const auto cue=choose_signed_cue(native.votes,{});
        if (cue.down && cue.down->dot(nominal)>0. &&
            native.exclusive_area[0]>0. && native.exclusive_area[1]>0.) {
            require(owners.width==std::size_t(w) && owners.height==std::size_t(h),
                    "Photo posture daylight mask must match the selected sphere");
            const cv::Mat image_rgba(h,w,CV_8UC4,rgba.get());
            const cv::Mat ownership(h,w,CV_8UC3,const_cast<std::uint8_t*>(owners.pixels.data()));
            cv::Mat mask;
            std::array<ColourSector,2> visible{};
            for (const auto &component:find_bright_caps(image_rgba,ownership,mask,true))
                for (std::size_t lens=0;lens<visible.size();++lens) {
                    visible[lens].area+=component.owner[lens].area;
                    visible[lens].total+=component.owner[lens].total;
                }
            const auto final_cue=choose_signed_cue(visible,{});
            confirmed_daylight=final_cue.down && final_cue.down->dot(nominal)>0.;
        }
    }
    const auto accepted=confirmed_lines || confirmed_daylight;
    std::ofstream report(logs/"factory-photo-posture.json");
    report<<std::setprecision(17)<<"{\"posture\":3,\"accepted\":"<<std::boolalpha<<accepted
          <<",\"pitch\":"<<pitch<<",\"roll\":"<<roll
          <<",\"line_support\":"<<check.supported<<",\"confirmed_daylight\":"<<confirmed_daylight
          <<",\"heading_folds\":["
          <<check.headings[0]<<','<<check.headings[1]<<"]}\n";
    finish(report);
    if (!accepted)
        return {{}, "photo_posture_visual_support_insufficient"};
    return {VerifiedHorizon{pitch,roll,inclination_degrees(down),check.candidates,
                check.headings[0]+check.headings[1],check.nominal_on_same_segments,check.supported},
            confirmed_daylight?"factory_photo_posture_and_daylight":"factory_photo_posture_and_visual_verticals"};
}

PackedOrientationAudit review_packed_orientation(const fs::path& directory,
        std::span<const std::uint8_t> png,const RgbImage& owners,
        std::span<const RgbImage* const> sources,const SeamSourceProjection& projection) {
    require(png.size()<=std::size_t(std::numeric_limits<int>::max()),"Orientation PNG exceeds decoder range");
    int w=0,h=0,channels=0;
    const std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> rgba(
        stbi_load_from_memory(png.data(),int(png.size()),&w,&h,&channels,4),stbi_image_free);
    require(rgba && channels==4 && w==2*h && owners.width==std::size_t(w) && owners.height==std::size_t(h) &&
            sources.size()==2 && sources[0] && sources[1],"Orientation must refer to the selected two-source PNG");
    const auto bytes=std::span<const std::uint8_t>(rgba.get(),std::size_t(w)*h*4);
    // Compare the three unsigned axes on the same extracted world segments.
    // Nearby vertical refinements are selected on opposed heading groups.
    const std::array<Ray,3> nominal{axes[0],axes[2],axes[4]};
    std::array<std::vector<VerticalLine>,3> observations;
    std::array<LineCheck,3> principal;
    for(std::size_t i=0;i<nominal.size();++i){
        std::ofstream lines(directory/("packed-orientation-headings-"+std::to_string(i)+".csv"));
        principal[i]=line_check(bytes,w,h,nominal[i],lines,&observations[i]);
        finish(lines);
    }
    std::array<std::array<std::size_t,2>,3> same_lines{};
    std::array<std::size_t,2> counts{};
    for(const auto& group:observations)for(int fold:{0,1}){
        counts[fold]+=std::ranges::count_if(group,[&](const auto& line){return line.heading%2==fold;});
        for(std::size_t axis=0;axis<nominal.size();++axis)
            same_lines[axis][fold]+=score_vertical(group,nominal[axis],fold).inliers;
    }
    const auto winner=[&](int fold)->std::optional<std::size_t> {
        std::array<std::size_t,3> indices{0,1,2};
        std::ranges::stable_sort(indices,[&](auto a,auto b){return same_lines[a][fold]>same_lines[b][fold];});
        const auto first=same_lines[indices[0]][fold],second=same_lines[indices[1]][fold];
        // At least three more headings' worth of segments than the runner-up.
        if(first<second+3 || first<6)return {};
        return indices[0];
    };
    const auto a=winner(0),b=winner(1);
    std::optional<Ray> unsigned_axis;
    if(a && a==b && supports_visual_vertical(principal[*a])) {
        unsigned_axis=nominal[*a];
        const auto near=(*a==1)?verify_nominal_line_horizon(bytes,w,h):
            verify_horizon(bytes,w,h,{(*unsigned_axis)[0],(*unsigned_axis)[1],(*unsigned_axis)[2]},true);
        if(near && near->refinement_heldout_after>near->refinement_heldout_before)
            unsigned_axis=as_vector(horizon_down(*near));
    }
    PackedOrientationAudit result{{},unsigned_axis?"ambiguous_pole_sign":"ambiguous_vertical_axis"};
    std::optional<SourceDaylight> daylight;
    std::string_view direction_cue="no_independent_signed_cue";
    if(unsigned_axis){
        const auto native_width=std::min(w,2048);
        daylight=source_daylight_votes(sources,projection,native_width,native_width/2);
        // Match a signed cue from two separately observed sky regions with a
        // pole whose line direction was established independently on the PNG.
        const auto candidate=choose_signed_cue(daylight->votes,{});
        if(candidate.down && daylight->exclusive_area[0]>0 && daylight->exclusive_area[1]>0 &&
           std::abs(candidate.down->dot(*unsigned_axis))>=std::cos(16.*rad)){
            const auto d=unsigned_axis->dot(*candidate.down)>=0?*unsigned_axis:-*unsigned_axis;
            const cv::Mat image(h,w,CV_8UC4,rgba.get());
            const cv::Mat owner(h,w,CV_8UC3,const_cast<std::uint8_t*>(owners.pixels.data()));
            cv::Mat mask;
            const auto components=find_bright_caps(image,owner,mask);
            ColourSector visible;
            for(const auto& component:components)for(const auto& observed:component.owner){
                visible.total+=observed.total;visible.area+=observed.area;
            }
            const double length=cv::norm(visible.total);
            if(visible.area>=.15 && length>.25*visible.area && -d.dot(visible.total)/length>=.6) {
                const auto& supports=principal[*a];
                const auto even=score_vertical(observations[*a],d,0);
                const auto odd=score_vertical(observations[*a],d,1);
                result.horizon=VerifiedHorizon{std::atan2(-d[2],d[1])/rad,std::asin(std::clamp(d[0],-1.,1.))/rad,
                    inclination_degrees(d),supports.candidates,even.headings+odd.headings,
                    supports.nominal_on_same_segments,even.inliers+odd.inliers};
                result.status="signed_vertical_verified";
                direction_cue="daylight_in_both_originals_and_export";
            } else result.status="signed_cue_not_confirmed_on_export";
        }
    }
    std::ofstream out(directory/"packed-orientation.json");
    out<<std::setprecision(17)<<"{\"status\":\""<<result.status<<"\",\"method\":\"split_heading_lines_and_source_daylight\","
        "\"same_lines_fold_counts\":["<<counts[0]<<','<<counts[1]<<"],\"hypotheses\":[";
    for(std::size_t i=0;i<nominal.size();++i){
        if(i)out<<',';
        out<<"{\"axis\":["<<nominal[i][0]<<','<<nominal[i][1]<<','<<nominal[i][2]<<"],\"same_lines\":["
           <<same_lines[i][0]<<','<<same_lines[i][1]<<"],\"aligned_headings\":["
           <<principal[i].headings[0]<<','<<principal[i].headings[1]<<"],\"directions\":\"packed-orientation-headings-"<<i<<".csv\"}";
    }
    out<<"],\"direction_cue\":\""<<direction_cue<<'"';
    if(unsigned_axis)out<<",\"unsigned_axis\":["<<(*unsigned_axis)[0]<<','<<(*unsigned_axis)[1]<<','<<(*unsigned_axis)[2]<<']';
    if(daylight)out<<",\"source_bright_area_sr\":["<<daylight->votes[0].area<<','<<daylight->votes[1].area
                   <<"],\"source_exclusive_bright_area_sr\":["<<daylight->exclusive_area[0]<<','<<daylight->exclusive_area[1]<<']';
    if(result.horizon)out<<",\"pitch\":"<<result.horizon->pitch<<",\"roll\":"<<result.horizon->roll;
    out<<"}\n";
    finish(out);
    return result;
}

} // namespace panorama::fisheye_cli
