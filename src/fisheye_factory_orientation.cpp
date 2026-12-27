#include "fisheye_factory_orientation.hpp"
#include "fisheye_factory_stereo.hpp"
#include "panorama/codecs.hpp"
#include "panorama/spherical_view.hpp"

#include <opencv2/imgproc.hpp>
#include <stb_image.h>

#include <iomanip>
#include <memory>
#include <numbers>
#include <numeric>
#include <tuple>

namespace panorama::fisheye_cli {
namespace {
namespace fs = std::filesystem;
using factory_stereo::EpipolarGrid;
using factory_stereo::Layer;
using factory_stereo::Tiles;
using factory_stereo::check_patch;
using factory_stereo::cols;
using factory_stereo::disparities;
using factory_stereo::rows;
using factory_stereo::step_x;
using factory_stereo::supported;
using capture_calibration::Ray;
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

Layer rectify(const FactoryCapture &c,const EpipolarGrid &g,int sensor) {
    Layer out;
    const auto rgb=factory_stereo::rectify_rgb(c,g,sensor,c.camera[sensor],out.windows);
    cv::cvtColor(rgb,out.gray,cv::COLOR_RGB2GRAY);
    return out;
}

int search_extent(const Layer &a,const Layer &b) {
    const auto [bound,hypotheses]=factory_stereo::search_range(a,b);
    return bound>0 && hypotheses<cols-16 ? hypotheses : 0;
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

constexpr int cell=96,border=10;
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
std::vector<SkyComponent> find_bright_caps(const cv::Mat &rgba,const cv::Mat &ownership,cv::Mat &visible) {
    cv::Mat mask(rgba.size(),CV_8UC1);
    for (int y=0;y<rgba.rows;++y)
        for (int x=0;x<rgba.cols;++x) {
            const auto [r,g,b,a]=rgba.at<cv::Vec4b>(y,x).val;
            mask.at<std::uint8_t>(y,x)=255*(a==255 && daylight_candidate(r,g,b));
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

Ray fit_vertical_fold(std::span<const VerticalLine> observed,Ray imu,double spread,int fold) {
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
            if (separation_degrees(imu,candidate)+spread>vertical_tolerance_degrees)
                continue;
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
        std::span<const VerticalLine> observed,std::span<const std::uint8_t> rgba,int w,int h,const fs::path &logs) {
    const auto imu=*gravity.down;
    const auto even=fit_vertical_fold(observed,imu,gravity.direction_p95_degrees,0);
    const auto odd=fit_vertical_fold(observed,imu,gravity.direction_p95_degrees,1);
    const auto disagreement=separation_degrees(even,odd);
    if (disagreement>vertical_tolerance_degrees)
        return {};

    const auto nominal=Ray{0.,imu[1]<0. ? -1. : 1.,0.};
    for (int fold:{0,1}) {
        const auto forward=score_vertical(observed,even,fold);
        const auto baseline=score_vertical(observed,nominal,fold);
        const auto heldout=score_vertical(observed,fold==0 ? odd : even,fold);
        const auto original=score_vertical(observed,imu,fold);
        if (heldout.headings<3 || heldout.inliers<=original.inliers || heldout.inliers<baseline.inliers ||
            forward.inliers<baseline.inliers || forward.loss>baseline.loss)
            return {};
    }
    const auto before=score_vertical(observed,imu,1);
    const auto after=score_vertical(observed,even,1);
    std::ofstream evidence(logs/"factory-imu-refined-lines.csv");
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
        const auto fit=factory_stereo::fit_plane(collect(View(axes[i]),grid,depth),cell);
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
        const fs::path &selected, const fs::path &logs) {
    LineCheck check;
    std::optional<LineCheck> inverted_axis_check;
    std::optional<VisualRefinement> refinement;
    const Ray inverted_axis{0.,-1.,0.};
    if (gravity.down) {
        int w=0,h=0,channels=0;
        const std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> rgba(
            stbi_load(selected.string().c_str(),&w,&h,&channels,4),stbi_image_free);
        require(rgba && channels==4 && w==2*h && h>0,
                "Gravity verification must refer to the exact selected RGBA sphere");
        const auto bytes=std::span<const std::uint8_t>(rgba.get(),std::size_t(w)*h*4);
        std::vector<VerticalLine> observed;
        std::ofstream lines(logs/"factory-imu-lines.csv");
        check=line_check(bytes,w,h,*gravity.down,lines,&observed);
        finish(lines);
        if (!supports_visual_vertical(check) &&
            capture_calibration::supports_inverted_nominal_vertical(gravity,vertical_tolerance_degrees)) {
            std::ofstream inverted_lines(logs/"factory-imu-inverted-axis-lines.csv");
            inverted_axis_check=line_check(bytes,w,h,inverted_axis,inverted_lines);
            finish(inverted_lines);
        }
        if (!supports_visual_vertical(check) &&
            (!inverted_axis_check || !supports_visual_vertical(*inverted_axis_check)))
            refinement=refine_gravity_from_lines(gravity,observed,bytes,w,h,logs);
    }
    const bool measured_accepted=gravity.down && supports_visual_vertical(check);
    const bool inverted_axis_accepted=inverted_axis_check && supports_visual_vertical(*inverted_axis_check);
    const bool accepted=measured_accepted || inverted_axis_accepted || refinement.has_value();
    const auto down=gravity.down.value_or(Ray{0,1,0});
    const auto pitch=std::atan2(-down[2],down[1])/rad,roll=std::asin(std::clamp(down[0],-1.,1.))/rad;
    std::ofstream evidence(logs/"factory-imu-horizon.json");
    evidence<<std::setprecision(17)<<"{\"status\":\""<<gravity.status<<"\",\"accepted\":"<<std::boolalpha<<accepted
            <<",\"samples\":"<<gravity.samples<<",\"acceleration_g\":"<<gravity.acceleration_g
            <<",\"direction_p95_degrees\":"<<gravity.direction_p95_degrees
            <<",\"rate_p95_degrees_per_second\":"<<gravity.rate_p95_degrees_per_second
            <<",\"candidate_line_support\":"<<check.supported
            <<",\"same_segment_nominal_support\":"<<check.nominal_on_same_segments
            <<",\"candidate_heading_folds\":["<<check.headings[0]<<','<<check.headings[1]<<']';
    if (gravity.down)
        evidence<<",\"pitch\":"<<pitch<<",\"roll\":"<<roll
                <<",\"down\":["<<down[0]<<','<<down[1]<<','<<down[2]<<']';
    if (inverted_axis_check)
        evidence<<",\"inverted_nominal_vertical\":{\"accepted\":"<<inverted_axis_accepted
                <<",\"pitch\":180,\"roll\":0,\"line_support\":"<<inverted_axis_check->supported
                <<",\"same_segment_nominal_support\":"<<inverted_axis_check->nominal_on_same_segments
                <<",\"heading_folds\":["<<inverted_axis_check->headings[0]<<','
                <<inverted_axis_check->headings[1]<<"]}";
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
        return {refined,"stationary_capture_imu_and_split_visual_verticals"};
    if (inverted_axis_accepted) {
        const auto &axis=*inverted_axis_check;
        return {VerifiedHorizon{180.,0.,180.,axis.candidates,axis.headings[0]+axis.headings[1],
                    axis.nominal_on_same_segments,axis.supported,0,0},"stationary_capture_imu_with_inverted_visual_axis"};
    }
    return {VerifiedHorizon{pitch,roll,std::acos(std::clamp(down[1],-1.,1.))/rad,
                check.candidates,check.headings[0]+check.headings[1],check.nominal_on_same_segments,
                check.supported,0,0},"stationary_capture_imu_and_visual_verticals"};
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
    const auto cue=choose_signed_cue(votes,planes);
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
             << ",\"down\":[" << down[0] << ',' << down[1] << ',' << down[2] << "]}\n";
    finish(evidence);
    if (!accepted)
        return {{},cue.source};
    return {VerifiedHorizon{pitch,roll,std::acos(std::clamp(down[1],-1.,1.))/rad,
                check.candidates,check.headings[0]+check.headings[1],check.nominal_on_same_segments,
                check.supported,refinement_before,refinement_after},cue.source};
}

} // namespace panorama::fisheye_cli
