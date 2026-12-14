#include "fisheye_factory_ring.hpp"
#include "features.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <set>
#include <vector>

namespace panorama::fisheye_cli {
namespace {
using capture_calibration::Ray;
using capture_calibration::Rotation;
constexpr double pi=std::numbers::pi;
constexpr int width=4096, height=width/4, sectors=16;
constexpr double pixel_scale=2048./(2.*pi);
constexpr double tolerance=2.; // Same angular error as the native seam review at 2048 px.
using Rays=FactoryRingMatch;

Ray chart_ray(cv::Point2f p) {
    const auto angle=(p.x+.5)*2.*pi/width;
    const auto latitude=(p.y+.5-height*.5)*2.*pi/width;
    return {std::cos(angle)*std::cos(latitude),std::sin(angle)*std::cos(latitude),std::sin(latitude)};
}

} // namespace

FactoryRingCharts project_factory_overlap(const FactoryCapture &capture,const FactorySharedOptics *model) {
    FactoryRingCharts charts;
    auto &[gray,mask,overlap]=charts;
    for (int f=0;f<2;++f) {
        const auto &sensor=capture.image[f];
        cv::Mat source;
        cv::cvtColor(cv::Mat(int(sensor.height),int(sensor.width),CV_8UC3,
                     const_cast<std::uint8_t*>(sensor.pixels.data())),source,cv::COLOR_RGB2GRAY);
        cv::Mat map(height,width,CV_32FC2,cv::Scalar(-2,-2));
        mask[f]=cv::Mat::zeros(height,width,CV_8U);
        for (int y=0;y<height;++y) for (int x=0;x<width;++x) {
            const auto ray=chart_ray({float(x),float(y)});
            const auto mapping=model?model->camera_ray(capture,std::size_t(f),ray):capture.camera[f]*ray;
            const auto p=capture_calibration::project(capture.calibration.lenses[f],mapping);
            if (!p || !capture.aperture[f].contains_interpolation_taps({p->x,p->y})) continue;
            map.at<cv::Vec2f>(y,x)={float(p->x),float(p->y)};
            mask[f].at<std::uint8_t>(y,x)=255;
        }
        cv::remap(source,gray[f],map,{},cv::INTER_LINEAR);
    }
    cv::bitwise_and(mask[0],mask[1],overlap);
    cv::dilate(overlap,overlap,cv::getStructuringElement(cv::MORPH_ELLIPSE,{81,81}));
    return charts;
}

namespace {
std::vector<Rays> match_overlap(const FactoryRingCharts &charts) {
    const auto &[gray,mask,overlap]=charts;
    std::array<cv::Mat,2> descriptors;
    std::array<std::vector<cv::KeyPoint>,2> keys;
    for (int f=0;f<2;++f) {
        cv::Mat interior;
        cv::erode(mask[f],interior,cv::Mat::ones(15,15,CV_8U));
        cv::bitwise_and(interior,overlap,interior);
        // SIFT applies its feature limit before masking. Budget the retained
        // overlap features per azimuth so a textured hemisphere cannot starve the other.
        std::vector<cv::KeyPoint> detected;
        cv::Mat all;
        vendor::opencv_features::detect_sift(gray[f],interior,0,detected,all);
        std::array<std::vector<std::size_t>,sectors> by_sector;
        for (std::size_t i=0;i<detected.size();++i)
            by_sector.at(int(detected[i].pt.x*sectors/width)).push_back(i);
        for (auto &indices:by_sector) {
            std::stable_sort(indices.begin(),indices.end(),[&](auto a,auto b){
                return detected[a].response>detected[b].response;
            });
            for (const auto i:std::span(indices).first(std::min<std::size_t>(indices.size(),4096/sectors))) {
                keys[f].push_back(detected[i]);
                descriptors[f].push_back(all.row(int(i)));
            }
        }
        if (descriptors[f].rows<2) return {};
    }
    const auto forward=vendor::opencv_features::two_neighbours(descriptors[0],descriptors[1]);
    const auto backward=vendor::opencv_features::two_neighbours(descriptors[1],descriptors[0]);
    const auto unique=[](const auto &pair){return pair[1].index>=0 && pair[0].distance<.8*pair[1].distance;};
    std::array<std::set<std::pair<int,int>>,2> cells;
    std::vector<Rays> pairs;
    for (std::size_t i=0;i<forward.size();++i) {
        if (!unique(forward[i])) continue;
        const auto j=forward[i][0].index;
        if (!unique(backward[j]) || backward[j][0].index!=int(i)) continue;
        const auto a=keys[0][i].pt,b=keys[1][j].pt;
        const int sector=int(a.x*sectors/width);
        if (sector!=int(b.x*sectors/width)) continue;
        const auto a_cell=std::pair{int(a.x/4),int(a.y/4)},b_cell=std::pair{int(b.x/4),int(b.y/4)};
        if (cells[0].contains(a_cell) || cells[1].contains(b_cell)) continue;
        cells[0].insert(a_cell);
        cells[1].insert(b_cell);
        pairs.push_back({chart_ray(a),chart_ray(b),sector});
    }
    return pairs;
}

constexpr int patch_radius=10, search_radius=40;
struct RingPatchView {
    cv::Mat gray,valid_centres;
};
RingPatchView patch_view(const cv::Mat &gray,const cv::Mat &mask) {
    constexpr int pad=patch_radius+search_radius+2;
    RingPatchView out;
    cv::copyMakeBorder(gray,out.gray,0,0,pad,pad,cv::BORDER_WRAP);
    cv::Mat inside;
    cv::erode(mask,inside,cv::Mat::ones(2*patch_radius+1,2*patch_radius+1,CV_8U),
              {-1,-1},1,cv::BORDER_CONSTANT,cv::Scalar(0));
    cv::copyMakeBorder(inside,out.valid_centres,0,0,pad,pad,cv::BORDER_WRAP);
    return out;
}

std::optional<cv::Point> unique_patch(const RingPatchView &from,const RingPatchView &to,cv::Point a,
                                      int horizontal_radius=search_radius) {
    constexpr int pad=patch_radius+search_radius+2,side=2*patch_radius+1,extent=2*search_radius+1;
    if (a.y<patch_radius+search_radius || a.y>=height-patch_radius-search_radius ||
        !from.valid_centres.at<std::uint8_t>(a.y,a.x+pad)) return {};
    const auto patch=from.gray(cv::Rect(a.x+pad-patch_radius,a.y-patch_radius,side,side));
    cv::Scalar mean,sigma;
    cv::meanStdDev(patch,mean,sigma);
    // The same noise, saturation, correlation and uniqueness checks as the native seam audit.
    if (sigma[0]<3. || mean[0]<5. || mean[0]>250.) return {};
    const cv::Rect search(a.x+pad-patch_radius-horizontal_radius,a.y-patch_radius-search_radius,
                          side+2*horizontal_radius,side+2*search_radius);
    const auto valid=to.valid_centres(cv::Rect(a.x+pad-horizontal_radius,a.y-search_radius,1+2*horizontal_radius,extent));
    cv::Mat scores;
    cv::matchTemplate(to.gray(search),patch,scores,cv::TM_CCOEFF_NORMED);
    scores.setTo(-2,valid==0);
    double best,second;
    cv::Point at;
    cv::minMaxLoc(scores,nullptr,&best,nullptr,&at);
    if (best<.85 || (horizontal_radius && (at.x==0 || at.x+1==scores.cols)) || at.y==0 || at.y+1==extent) return {};
    cv::rectangle(scores,cv::Rect(at.x-2,at.y-2,5,5),cv::Scalar(-2),cv::FILLED);
    cv::minMaxLoc(scores,nullptr,&second);
    if (best-second<.03) return {};
    return cv::Point{(a.x+at.x-horizontal_radius+width)%width,a.y+at.y-search_radius};
}

std::vector<Rays> match_native_patches(const FactoryRingCharts &charts) {
    constexpr auto pad=patch_radius+search_radius+2;
    const std::array views{patch_view(charts.gray[0],charts.mask[0]),patch_view(charts.gray[1],charts.mask[1])};
    cv::Mat valid;
    cv::bitwise_and(charts.overlap,views[0].valid_centres(cv::Rect(pad,0,width,height)),valid);
    std::vector<Rays> pairs;
    std::set<std::pair<int,int>> cells;
    constexpr int sector_width=width/sectors;
    for (int sector=0;sector<sectors;++sector) {
        const cv::Rect window(sector*sector_width,0,sector_width,height);
        std::vector<cv::Point2f> corners;
        cv::goodFeaturesToTrack(charts.gray[0](window),corners,4096/sectors,.01,8.,valid(window));
        for (const auto corner:corners) {
            const cv::Point a{cvRound(corner.x)+window.x,cvRound(corner.y)};
            const auto b=unique_patch(views[0],views[1],a);
            if (!b || b->x/sector_width!=sector) continue;
            const auto check=unique_patch(views[1],views[0],*b);
            if (!check || std::hypot(std::remainder(double(check->x-a.x),double(width)),double(check->y-a.y))>1.) continue;
            if (cells.emplace(b->x/4,b->y/4).second)
                pairs.push_back({chart_ray(cv::Point2f(a)),chart_ray(cv::Point2f(*b)),sector});
        }
    }
    return pairs;
}

// Corner detection favours the sharper of the two optical images. Add
// reciprocal matches seeded on the other image, giving each cell one vote.
void add_reverse_patches(const FactoryRingCharts& charts,std::vector<Rays>& pairs) {
    FactoryRingCharts reversed{{charts.gray[1],charts.gray[0]}, {charts.mask[1],charts.mask[0]},charts.overlap};
    const auto cell=[](Ray q) {
        const double turn=std::atan2(q[1],q[0])/(2*pi);
        const auto x=int((turn-std::floor(turn))*width);
        const auto y=int(std::asin(q[2])*width/(2*pi)+height*.5);
        return std::pair{x/4,y/4};
    };
    std::set<std::pair<int,int>> first,second;
    for(const auto& p:pairs){first.insert(cell(p.first));second.insert(cell(p.second));}
    for(const auto& p:match_native_patches(reversed)){
        const auto a=cell(p.second), b=cell(p.first);
        if(first.contains(a)||second.contains(b))continue;
        pairs.push_back({p.second,p.first,p.sector});
        first.insert(a); second.insert(b);
    }
}

std::vector<FactoryAxialSample> measure_axial_shift(const FactoryRingCharts& charts,const FactoryRingAlignment& base) {
    using Grid=FactoryDisparityGrid;
    static_assert(width==Grid::period && height==Grid::chart_height);
    cv::Mat map(height,width,CV_32FC2), valid=cv::Mat::zeros(height,width,CV_8U);
    for(int y=0;y<height;++y)for(int x=0;x<width;++x){
        const auto d=base.second_bearing(chart_ray({float(x),float(y)}));
        const float u=float(std::atan2(d[1],d[0])*width/(2*pi)-.5);
        const float v=float(std::asin(d[2])*width/(2*pi)+height*.5-.5);
        map.at<cv::Vec2f>(y,x)={u,v};
        const int row=int(std::floor(v)), col=(int(std::floor(u))+width)%width, next=(col+1)%width;
        if(row>=0 && row+1<height && charts.mask[1].at<uchar>(row,col) && charts.mask[1].at<uchar>(row,next) &&
           charts.mask[1].at<uchar>(row+1,col) && charts.mask[1].at<uchar>(row+1,next))
            valid.at<uchar>(y,x)=255;
    }
    cv::Mat projected;
    cv::remap(charts.gray[1],projected,map,{},cv::INTER_LINEAR,cv::BORDER_WRAP);
    const auto a=patch_view(charts.gray[0],charts.mask[0]), b=patch_view(projected,valid);
    std::vector<FactoryAxialSample> samples;
    for(int j=1;j<Grid::rows-1;++j)for(int i=0;i<Grid::columns;++i){
        const cv::Point p{i*Grid::spacing,j*Grid::spacing};
        const auto q=unique_patch(a,b,p,0);
        if(!q)continue;
        const auto back=unique_patch(b,a,*q,0);
        if(back && std::abs(back->y-p.y)<=1)
            samples.push_back({i,j,(double(q->y-p.y)+q->y-back->y)*.5});
    }
    return samples;
}

double angular_error(const FactoryRingAlignment &model,const Rays &pair) {
    const auto projected=model.second_bearing(pair.first);
    return pixel_scale*std::atan2(cv::norm(projected.cross(pair.second)),projected.dot(pair.second));
}

FactoryRingAlignment model_of(const cv::Vec<double,8> &parameters) {
    Rotation rotation;
    cv::Rodrigues(Ray{parameters[0],parameters[1],parameters[2]},rotation);
    return {rotation,Ray{parameters[3],parameters[4],parameters[5]},{parameters[6],parameters[7]}};
}

std::optional<FactoryRingAlignment> fit(std::span<const Rays> pairs,int excluded) {
    cv::Vec<double,8> parameters{};
    for (int iteration=0;iteration<25;++iteration) {
        const auto model=model_of(parameters);
        std::array<FactoryRingAlignment,8> probes;
        constexpr double delta=1.e-6;
        for (int j=0;j<8;++j) {
            auto shifted=parameters;
            shifted[j]+=delta;
            probes[j]=model_of(shifted);
        }
        cv::Matx<double,8,8> normal=cv::Matx<double,8,8>::zeros();
        cv::Vec<double,8> rhs{};
        for (const auto &pair:pairs) {
            if (pair.sector%2==excluded) continue;
            const auto projected=model.second_bearing(pair.first);
            const auto error=angular_error(model,pair)/tolerance;
            const double weight=1./(1.+error*error);
            std::array<Ray,8> derivative;
            for (int j=0;j<8;++j)
                derivative[j]=(probes[j].second_bearing(pair.first)-projected)/delta;
            for (int j=0;j<8;++j) {
                rhs[j]+=weight*derivative[j].dot(pair.second-projected);
                for (int k=0;k<8;++k) normal(j,k)+=weight*derivative[j].dot(derivative[k]);
            }
        }
        cv::Vec<double,8> step;
        if (!cv::solve(normal,rhs,step,cv::DECOMP_CHOLESKY)) return {};
        parameters+=step;
        // Bound the perturbation of the oriented surface Jacobian. This also
        // excludes a zero-length direction and folded mappings outside the overlap.
        const auto harmonic=std::hypot(parameters[6],parameters[7]);
        const auto displacement=cv::norm(Ray{parameters[3],parameters[4],parameters[5]})+harmonic;
        if (!cv::checkRange(cv::Mat(parameters)) || displacement+2.*harmonic*(1.+displacement)>=1.) return {};
        if (cv::norm(step)<1.e-8) return model_of(parameters);
    }
    return model_of(parameters);
}

// A small common change to both native lens projections, in addition to
// the relative pose. Its axial term vanishes at both optical poles.
Ray deform_shared(Ray ray,Ray coefficients) {
    const auto z=ray[2];
    return cv::normalize(ray+Ray{coefficients[0]*(1.+z),coefficients[1]*(1.+z),coefficients[2]*(1.-z*z)});
}

using Parameters=cv::Vec<double,6>;
struct SharedOpticalAdjustment {
    Parameters value{};
    Rotation pose() const {
        return capture_calibration::turn_z(value[2])*capture_calibration::turn_y(value[1])*
               capture_calibration::turn_x(value[0]);
    }

    Ray observed(const FactoryCapture &capture,std::size_t source,Ray world) const {
        const auto &camera=capture.camera[source];
        const auto ray=camera.t()*deform_shared(camera*world,{value[3],value[4],value[5]});
        return source?pose()*ray:ray;
    }
};

Ray mismatch(const FactoryCapture &capture,const SharedOpticalAdjustment &model,const FactoryRingMatch &match) {
    return model.observed(capture,0,match.first)-model.observed(capture,1,match.second);
}

std::optional<SharedOpticalAdjustment> fit_shared(const FactoryCapture& capture,
        std::span<const FactoryRingMatch> pairs,int holdout) {
    SharedOpticalAdjustment solution;
    for(int i=0;i<16;++i){
        cv::Matx<double,6,6> normal=cv::Matx<double,6,6>::zeros();
        Parameters rhs{};
        constexpr double delta=1e-5;
        auto probes=std::array<SharedOpticalAdjustment,6>{};
        for(std::size_t p=0;p<probes.size();++p){
            probes[p]=solution;
            probes[p].value[int(p)]+=delta;
        }
        for(const auto& match:pairs){
            if(match.sector%2==holdout)continue;
            const auto residual=mismatch(capture,solution,match);
            const auto error=cv::norm(residual)*pixel_scale/tolerance;
            const auto weight=1./(1.+error*error);
            std::array<Ray,6> derivative;
            for(std::size_t p=0;p<probes.size();++p)
                derivative[p]=(mismatch(capture,probes[p],match)-residual)/delta;
            for(int p=0;p<6;++p){
                rhs[p]-=weight*derivative[p].dot(residual);
                for(int q=0;q<6;++q)normal(p,q)+=weight*derivative[p].dot(derivative[q]);
            }
        }
        // Regularize the shared lens terms towards the measured factory profile.
        for(int p=3;p<6;++p){
            normal(p,p)+=1.;
            rhs[p]-=solution.value[p];
        }
        Parameters step{};
        if(!cv::solve(normal,rhs,step,cv::DECOMP_CHOLESKY))return {};
        solution.value+=step;
        if(!cv::checkRange(cv::Mat(solution.value)) || cv::norm(solution.value)>.2)return {};
        if(cv::norm(step)<1.e-7)break;
    }
    return solution;
}

struct Distribution { std::size_t count,inliers; double median,p95; };
Distribution measure(std::vector<double> errors) {
    std::ranges::sort(errors);
    return {errors.size(),std::size_t(std::ranges::upper_bound(errors,tolerance)-errors.begin()),
            errors[(errors.size()-1)/2],errors[(errors.size()-1)*95/100]};
}
} // namespace

struct FactoryLocalResidualGrid {
    static constexpr int cols=FactoryDisparityGrid::columns,rows=FactoryDisparityGrid::rows;
    static constexpr double angle=2.*std::numbers::pi/cols;
    static constexpr double middle=(rows-1)*.5;
    std::array<Ray,cols*rows> values{};

    static cv::Point2d coordinate(Ray world) {
        return {std::atan2(world[1],world[0])/angle,
                std::asin(std::clamp(world[2],-1.,1.))/angle+middle};
    }

    static Ray direction(int col,int row) {
        const auto a=col*angle,b=(row-middle)*angle;
        return {std::cos(a)*std::cos(b),std::sin(a)*std::cos(b),std::sin(b)};
    }

    static int fold(Ray world) {
        return (int(std::floor(coordinate(world).x))+cols)%2;
    }

    Ray at(Ray world) const {
        const auto p=coordinate(world);
        if (p.y<=0.||p.y>=rows-1.) return {};
        const auto x=int(std::floor(p.x)),y=int(std::floor(p.y));
        const auto a=p.x-x,b=p.y-y;
        const auto at=[&](int u,int v){return values[std::size_t(v*cols+(u+cols)%cols)];};
        return (1.-b)*((1.-a)*at(x,y)+a*at(x+1,y))+b*((1.-a)*at(x,y+1)+a*at(x+1,y+1));
    }
};

Ray FactorySharedOptics::camera_ray(const FactoryCapture &capture,std::size_t source,Ray world) const {
    double weight=1.;
    if (!protected_axes.empty()) {
        double closest=-1.;
        for (auto site:protected_axes) closest=std::max(closest,site.dot(world));
        if (closest>=inner_cosine) return capture.camera[source]*world;
        if (closest>outer_cosine) {
            const auto t=(inner_cosine-closest)/(inner_cosine-outer_cosine);
            weight=t*t*(3.-2.*t);
        }
    }
    const auto &camera=capture.camera[source];
    auto sampled=world;
    if (source && (local_residual || axial_residual)) {
        const auto local=local_residual?local_residual->at(world):Ray{};
        const auto axial=axial_residual?axial_residual->apply(world)-world:Ray{};
        const auto have_both=cv::norm(local)>1.e-9 && cv::norm(axial)>1.e-9;
        sampled=cv::normalize(world+(local+axial)*(have_both?.5:1.));
    }
    const auto adjusted=camera*(source?second_to_world.t()*sampled:sampled);
    auto native=cv::normalize(adjusted);
    for (int i=0;i<8;++i)
        native=cv::normalize(native+adjusted-deform_shared(native,coefficients));
    return weight<1. ? cv::normalize((1.-weight)*(camera*world)+weight*native) : native;
}

namespace {
struct ResidualSample {Ray reference,delta;};

std::shared_ptr<FactoryLocalResidualGrid> estimate_local_residual(
        std::span<const ResidualSample> samples,int heldout,double support_radius) {
    using Grid=FactoryLocalResidualGrid;
    auto grid=std::make_shared<Grid>();
    const auto minimum_dot=std::cos(support_radius);
    for (int y=1;y<Grid::rows-1;++y) for (int x=0;x<Grid::cols;++x) {
        const auto node=Grid::direction(x,y);
        std::vector<const ResidualSample*> nearby;
        for (const auto& item:samples)
            if (Grid::fold(item.reference)!=heldout && item.reference.dot(node)>minimum_dot)
                nearby.push_back(&item);
        if (nearby.size()<3) continue;

        Ray median{};
        for (int component=0;component<3;++component) {
            std::vector<double> values;
            for (const auto item:nearby) values.push_back(item->delta[component]);
            std::ranges::sort(values);
            median[component]=values[values.size()/2];
        }
        Ray sum{};
        double total=0.;
        std::size_t supporting=0;
        for (const auto item:nearby) {
            if (cv::norm(item->delta-median)*pixel_scale>tolerance) continue;
            const auto t=(item->reference.dot(node)-minimum_dot)/(1.-minimum_dot);
            const auto weight=t*t;
            sum+=weight*item->delta;
            total+=weight;
            ++supporting;
        }
        if (supporting>=3 && supporting*2>nearby.size() && total>0.)
            grid->values[std::size_t(y*Grid::cols+x)]=sum/total;
    }
    return grid;
}

std::shared_ptr<const FactoryLocalResidualGrid> fit_local_residual(const FactoryCapture &capture,
         const FactorySharedOptics &model,std::span<const FactoryRingMatch> pairs,double support_radius,
         const std::filesystem::path &log) {
    using Grid=FactoryLocalResidualGrid;
    std::vector<ResidualSample> measurements;
    for (const auto& pair:pairs) {
        const auto first=capture.camera[0].t()*deform_shared(capture.camera[0]*pair.first,model.coefficients);
        const auto second=model.second_to_world*capture.camera[1].t()*deform_shared(capture.camera[1]*pair.second,model.coefficients);
        measurements.push_back({first,second-first});
    }
    std::ofstream out(log);
    out<<"held_out_fold,matches,prior_p95_px,proposed_p95_px,prior_inliers,proposed_inliers,prior_sum_px,proposed_sum_px,accepted\n"
       <<std::setprecision(17);
    bool accepted=true;
    for (int fold:{0,1}) {
        const auto residual=estimate_local_residual(measurements,fold,support_radius);
        std::vector<double> prior,proposal;
        for (const auto& observation:measurements) if (Grid::fold(observation.reference)==fold) {
            prior.push_back(cv::norm(observation.delta)*pixel_scale);
            proposal.push_back(cv::norm(observation.delta-residual->at(observation.reference))*pixel_scale);
        }
        if (prior.size()<8) {
            out<<fold<<','<<prior.size()<<",,,,,,,false\n";
            accepted=false;
            continue;
        }
        const auto old_sum=std::accumulate(prior.begin(),prior.end(),0.);
        const auto new_sum=std::accumulate(proposal.begin(),proposal.end(),0.);
        const auto a=measure(std::move(prior)),b=measure(std::move(proposal));
        const bool passed=b.p95<=a.p95 && b.inliers>=a.inliers && new_sum<old_sum;
        out<<fold<<','<<a.count<<','<<a.p95<<','<<b.p95<<','<<a.inliers<<','<<b.inliers<<','
           <<old_sum<<','<<new_sum<<','<<std::boolalpha<<passed<<'\n';
        accepted&=passed;
    }
    out.close();
    if (!out) throw std::runtime_error("Could not write local optical verification");
    return accepted?estimate_local_residual(measurements,-1,support_radius):nullptr;
}

struct AxialLayer {
    cv::Mat gray,masks;
};

AxialLayer axial_layer(const cv::Mat &gray,const cv::Mat &mask) {
    constexpr int margin=32;
    AxialLayer result;
    cv::copyMakeBorder(gray,result.gray,0,0,margin,margin,cv::BORDER_WRAP);
    cv::copyMakeBorder(mask,result.masks,0,0,margin,margin,cv::BORDER_WRAP);
    return result;
}

std::optional<cv::Point> measure_axial_offset(const AxialLayer &a,const AxialLayer &b,
                                              cv::Point centre,int radius) {
    constexpr int vertical=24,horizontal=2;
    const auto size=2*radius+1;
    const cv::Rect target(centre.x-radius,centre.y-radius,size,size);
    const cv::Rect window(target.x-horizontal,target.y-vertical,size+2*horizontal,size+2*vertical);
    if ((window&cv::Rect(0,0,b.gray.cols,b.gray.rows))!=window ||
        cv::countNonZero(a.masks(target))!=target.area()) return {};
    const auto patch=a.gray(target);
    cv::Scalar mean,sigma;
    cv::meanStdDev(patch,mean,sigma);
    if (sigma[0]<3.||mean[0]<5.||mean[0]>250.) return {};
    cv::Mat scores;
    cv::matchTemplate(b.gray(window),patch,scores,cv::TM_CCOEFF_NORMED);
    for (int y=0;y<scores.rows;++y) for (int x=0;x<scores.cols;++x)
        if (cv::countNonZero(b.masks({window.x+x,window.y+y,size,size}))!=target.area())
            scores.at<float>(y,x)=-2.f;
    double best=0.,second=0.;
    cv::Point location;
    cv::minMaxLoc(scores,nullptr,&best,nullptr,&location);
    if (best<.85||location.y==0||location.y==scores.rows-1) return {};
    cv::rectangle(scores,{location.x-2,location.y-2,5,5},cv::Scalar(-2.f),cv::FILLED);
    cv::minMaxLoc(scores,nullptr,&second);
    if (best-second<.03) return {};
    return cv::Point{location.x-horizontal,location.y-vertical};
}

std::shared_ptr<const FactoryDisparityGrid> fit_shared_axial(const FactoryCapture &capture,
        const FactorySharedOptics &model,const std::filesystem::path &log) {
    using Grid=FactoryDisparityGrid;
    const auto charts=project_factory_overlap(capture,&model);
    const auto a=axial_layer(charts.gray[0],charts.mask[0]),b=axial_layer(charts.gray[1],charts.mask[1]);
    std::vector<FactoryAxialSample> samples;
    for (int y=1;y<Grid::rows-1;++y) for (int x=0;x<Grid::columns;++x) {
        const cv::Point site{32+x*Grid::spacing,y*Grid::spacing};
        const auto forward=measure_axial_offset(a,b,site,10);
        if (!forward) continue;
        const auto reverse=measure_axial_offset(b,a,site+*forward,10);
        const auto wide=measure_axial_offset(a,b,site,17);
        if (!reverse||!wide||cv::norm(*forward+*reverse)>1.||cv::norm(*forward-*wide)>1.) continue;
        samples.push_back({x,y,.5*(forward->y-reverse->y)});
    }
    std::ofstream folds(log);
    const auto result=validate_factory_disparity(samples,folds);
    folds.close();
    if (!folds) throw std::runtime_error("Could not write shared axial verification");
    return result;
}
} // namespace

std::optional<FactoryRingAlignment> refine_factory_shared_optics(const FactoryCapture &capture,
        const FactoryRingAlignment &shared,std::span<const FactoryRingMatch> pairs,
        double support_radius,const std::filesystem::path &local_metrics,const std::filesystem::path &axial_metrics) {
    if (!shared.shared_optics) return {};
    auto refined=shared;
    auto &model=*refined.shared_optics;
    model.protected_axes.clear();
    auto local=fit_local_residual(capture,model,pairs,support_radius,local_metrics);
    auto axial=fit_shared_axial(capture,model,axial_metrics);
    if (!local && !axial) return {};
    model.local_residual=std::move(local);
    model.axial_residual=std::move(axial);
    return refined;
}

void FactorySharedOptics::write_residuals(const std::filesystem::path &directory) const {
    if (local_residual) {
        std::ofstream out(directory/"ring-refined-local-grid.csv");
        out<<"cell,dx,dy,dz\n"<<std::setprecision(17);
        for (std::size_t cell=0;cell<local_residual->values.size();++cell) {
            const auto value=local_residual->values[cell];
            if (cv::norm(value)>1.e-12) out<<cell<<','<<value[0]<<','<<value[1]<<','<<value[2]<<'\n';
        }
        out.close();
        if (!out) throw std::runtime_error("Could not write local optical residuals");
    }
    if (axial_residual) {
        std::ofstream out(directory/"ring-refined-axial-grid.csv");
        axial_residual->write(out);
        out.close();
        if (!out) throw std::runtime_error("Could not write axial optical residuals");
    }
}

std::optional<FactoryRingAlignment> fit_factory_shared_optics(const FactoryCapture &capture,
        std::span<const FactoryRingMatch> pairs,const std::filesystem::path &sector_metrics) {
    std::ofstream out(sector_metrics);
    out<<std::setprecision(17)<<"held_out_fold,matches,prior_inliers,proposed_inliers,prior_median_px,"
             "proposed_median_px,prior_p95_px,proposed_p95_px,supported_sectors,accepted\n";
    bool accepted=true;
    for (int fold:{0,1}) {
        const auto model=fit_shared(capture,pairs,fold);
        std::vector<double> prior,proposal;
        std::array<bool,sectors> supported{};
        if (model) for (const auto &pair:pairs) {
            if (pair.sector%2!=fold) continue;
            prior.push_back(cv::norm(pair.first-pair.second)*pixel_scale);
            const auto error=cv::norm(mismatch(capture,*model,pair))*pixel_scale;
            proposal.push_back(error);
            supported.at(std::size_t(pair.sector))|=error<=tolerance;
        }
        if (prior.empty()) {
            out<<fold<<",0,0,0,,,,,0,false\n";
            accepted=false;
            continue;
        }
        const auto a=measure(std::move(prior)),b=measure(std::move(proposal));
        const auto support=std::ranges::count(supported,true);
        const bool passed=b.inliers>=8 && b.inliers>a.inliers && b.median<a.median &&
                          b.p95<a.p95 && support>=3;
        out<<fold<<','<<a.count<<','<<a.inliers<<','<<b.inliers<<','<<a.median<<','<<b.median
           <<','<<a.p95<<','<<b.p95<<','<<support<<','<<std::boolalpha<<passed<<'\n';
        accepted&=passed;
    }
    out.close();
    if (!out) throw std::runtime_error("Could not write shared optical verification");
    const auto result=accepted?fit_shared(capture,pairs,-1):std::nullopt;
    if (!result) return {};
    FactoryRingAlignment alignment{Rotation::eye(),Ray{}};
    alignment.shared_optics=FactorySharedOptics{result->pose(),{result->value[3],result->value[4],result->value[5]}};
    return alignment;
}

std::optional<FactoryRingAlignment> validate_factory_ring(std::span<const FactoryRingMatch> pairs,std::ostream &log) {
    log<<"held_out_fold,sector,matches,prior_inliers,proposed_inliers,prior_median_px,proposed_median_px,prior_p95_px,proposed_p95_px\n"
       <<std::setprecision(17);
    const FactoryRingAlignment nominal{Rotation::eye(),Ray{}};
    bool accepted=true;
    for (int fold=0;fold<2;++fold) {
        const auto fitted=fit(pairs,fold);
        if (!fitted) {accepted=false;continue;}
        unsigned improved_sectors=0;
        for (int sector=-1;sector<sectors;++sector) {
            if (sector>=0 && sector%2!=fold) continue;
            std::vector<double> prior,proposal;
            for (const auto &p:pairs) if(p.sector%2==fold && (sector<0 || p.sector==sector)) {
                prior.push_back(angular_error(nominal,p));
                proposal.push_back(angular_error(*fitted,p));
            }
            if (prior.empty()) {
                log<<fold<<','<<sector<<",0,0,0,,,,\n";
                if (sector<0) accepted=false;
                continue;
            }
            const auto a=measure(std::move(prior)),b=measure(std::move(proposal));
            log<<fold<<','<<sector<<','<<a.count<<','<<a.inliers<<','<<b.inliers<<','<<a.median<<','<<b.median
               <<','<<a.p95<<','<<b.p95<<'\n';
            if (sector<0) {
                accepted &= b.inliers>=8 && b.inliers>a.inliers && b.median<=tolerance && b.p95<a.p95;
            } else if (a.count>=8) {
                accepted &= b.median<=a.median && b.inliers>=a.inliers;
                improved_sectors+=b.median<a.median;
            }
        }
        accepted &= improved_sectors>=3;
    }
    return accepted ? fit(pairs,-1) : std::nullopt;
}

std::optional<FactoryRingAlignment> fit_factory_ring(const FactoryRingCharts &charts,RingMatcher matcher,
                                                      const std::filesystem::path &sector_metrics,
                                                      std::vector<FactoryRingMatch>* forward_patches) {
    std::ofstream log(sector_metrics);
    std::vector<Rays> pairs;
    if(matcher==RingMatcher::sift) pairs=match_overlap(charts);
    else {
        if(matcher==RingMatcher::axial && forward_patches) pairs=*forward_patches;
        else pairs=match_native_patches(charts);
        if(matcher==RingMatcher::patch && forward_patches) *forward_patches=pairs;
        if(matcher==RingMatcher::axial) add_reverse_patches(charts,pairs);
    }
    auto result=validate_factory_ring(pairs,log);
    log.close();
    if (!log) throw std::runtime_error("Could not record held-out ring evidence");
    if (result) result->patch_correlations=matcher!=RingMatcher::sift;
    if(result && matcher==RingMatcher::axial) {
        std::ofstream folds(sector_metrics.parent_path()/"ring-axial-folds.csv");
        result->disparity=validate_factory_disparity(measure_axial_shift(charts,*result),folds);
        folds.close();
        if(!folds)throw std::runtime_error("Could not write axial validation");
        if(!result->disparity)return {};
    }
    return result;
}
}
