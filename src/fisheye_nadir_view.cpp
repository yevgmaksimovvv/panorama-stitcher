#include "fisheye_nadir_view.hpp"
#include "fisheye_commands.hpp"
#include "fisheye_duplicate_audit.hpp"
#include "panorama/spherical_view.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include "seam_pair.hpp"
#include "panorama/seam.hpp"
#include "panorama/native_blend.hpp"
#include "panorama/image.hpp"
#include "panorama/codecs.hpp"
#include "panorama/resampling.hpp"
#include "panorama/detail/fisheye_native_matching.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <limits>
#include <fstream>
#include <iomanip>
#include <locale>
#include <map>
#include <queue>
#include <set>
#include <sstream>
#include <tuple>

namespace panorama::fisheye_cli {
namespace {
constexpr int side=720;
constexpr double fov=112.*std::numbers::pi/180.;
constexpr double middle=(side-1)*.5;
constexpr double feather=12.;
const double step=2*std::tan(fov/2)/side;

struct NadirFrame {
    SphericalViewConfig view{side,side,0.,-std::numbers::pi/2,fov};
    Direction3d forward{0,1,0},right{1,0,0},vertical{0,0,-1};
};
double scalar_product(Direction3d a,Direction3d b) {
    return a.x*b.x+a.y*b.y+a.z*b.z;
}
std::optional<NadirFrame> nadir_frame(Direction3d down,bool aligned) {
    NadirFrame out;
    if (!aligned)
        return out;
    const auto norm=std::hypot(down.x,down.y,down.z);
    if (!(norm>0.) || !std::isfinite(norm))
        return {};
    out.forward={down.x/norm,down.y/norm,down.z/norm};
    const auto yaw=std::atan2(out.forward.x,out.forward.z);
    const auto pitch=std::atan2(-out.forward.y,std::hypot(out.forward.x,out.forward.z));
    out.view.yaw=yaw;
    out.view.pitch=pitch;
    out.right={std::cos(yaw),0.,-std::sin(yaw)};
    out.vertical={std::sin(pitch)*std::sin(yaw),std::cos(pitch),std::sin(pitch)*std::cos(yaw)};
    return out;
}
cv::Mat chart_rgb(const SphericalView &view) {
    return cv::Mat(side,side,CV_8UC3,const_cast<std::uint8_t*>(view.rgb.pixels.data()));
}


using ResidualWarp=std::array<cv::Vec2d,10>;
std::array<double,10> warp_terms(cv::Point2d p) {
    const auto x=(p.x-middle)/(side*.5),y=(p.y-middle)/(side*.5);
    return {1.,x,y,x*x,x*y,y*y,x*x*x,x*x*y,x*y*y,y*y*y};
}
cv::Vec2d residual_at(const ResidualWarp &warp,cv::Point2d p) {
    const auto terms=warp_terms(p);
    cv::Vec2d result{0,0};
    for (std::size_t t=0;t<warp.size();++t)
        result+=terms[t]*warp[t];
    return result;
}

struct Registration {
    cv::Matx33d fixed_to_donor;
    std::size_t training=0,validation=0;
    double before=0.,after=0.;
    std::vector<cv::Point2f> support_hull;
    std::optional<ResidualWarp> residual;

    std::optional<cv::Point2d> map(cv::Point2d p) const {
        const auto q=fixed_to_donor*cv::Vec3d(p.x,p.y,1.);
        if (!(q[2]>0.))
            return {};
        cv::Point2d mapped(q[0]/q[2],q[1]/q[2]);
        if (residual) {
            const auto delta=residual_at(*residual,p);
            if (cv::norm(delta)>12.)
                return {};
            mapped+=cv::Point2d(delta[0],delta[1]);
        }
        return mapped;
    }
};

std::optional<ResidualWarp> fit_residual_warp(std::span<const cv::Point2f> source,
        std::span<const cv::Point2f> target,std::span<const cv::Point2f> projected) {
    ResidualWarp coeff{};
    constexpr auto support=3.;
    if (source.size()<2*coeff.size())
        return {};
    cv::Mat a(int(source.size()),int(coeff.size()),CV_64F),b(int(source.size()),2,CV_64F),out;
    // Huber reweighting limits the influence of repeated or occluded texture.
    for (int iteration=0;iteration<12;++iteration) {
        for (std::size_t row=0;row<source.size();++row) {
            const cv::Vec2d observed(target[row].x-projected[row].x,target[row].y-projected[row].y);
            const auto error=cv::norm(observed-residual_at(coeff,source[row]));
            const auto weight=std::sqrt(error>support ? support/error : 1.);
            const auto terms=warp_terms(source[row]);
            for (std::size_t t=0;t<coeff.size();++t)
                a.at<double>(int(row),int(t))=weight*terms[t];
            for (int c=0;c<2;++c)
                b.at<double>(int(row),c)=weight*observed[c];
        }
        if (!cv::solve(a,b,out,cv::DECOMP_SVD))
            return {};
        for (std::size_t t=0;t<coeff.size();++t)
            coeff[t]={out.at<double>(int(t),0),out.at<double>(int(t),1)};
    }
    return coeff;
}

bool regular_floor_warp(const Registration &registration) {
    const auto area=cv::boundingRect(registration.support_hull);
    for (int y=area.y;y<area.y+area.height;y+=8)
        for (int x=area.x;x<area.x+area.width;x+=8) {
            const cv::Point2f origin(float(x)+.5f,float(y)+.5f);
            if (cv::pointPolygonTest(registration.support_hull,origin,false)<0.)
                continue;
            const auto p=registration.map(origin),a=registration.map(origin+cv::Point2f(1,0)),
                       b=registration.map(origin+cv::Point2f(0,1));
            if (!p || !a || !b || (*a-*p).cross(*b-*p)<=0.)
                return false;
        }
    return true;
}
double median(std::vector<double> &values) {
    const auto mid=values.begin()+values.size()/2;
    std::nth_element(values.begin(),mid,values.end());
    return *mid;
}

std::optional<Registration> register_floor(const SphericalView &fixed,const SphericalView &moved,
        const cv::Mat &distance,double gap_diameter,NadirRegistrationEvidence *evidence,cv::Point phase={}) {
    const bool check_full_windows=!distance.empty();
    cv::Mat a,b;
    cv::cvtColor(chart_rgb(fixed),a,cv::COLOR_RGB2GRAY);
    cv::cvtColor(chart_rgb(moved),b,cv::COLOR_RGB2GRAY);
    cv::GaussianBlur(a,a,{5,5},1.);
    cv::GaussianBlur(b,b,{5,5},1.);
    if (check_full_windows) {
        const auto remove_illumination=[](cv::Mat &image) {
            cv::Mat low;
            image.convertTo(image,CV_32F);
            cv::GaussianBlur(image,low,{0,0},3.);
            cv::subtract(image,low,image);
        };
        remove_illumination(a);
        remove_illumination(b);
    }

    const auto gradient=[](const cv::Mat &mono) {
        cv::Mat x,y,combined;
        cv::Sobel(mono,x,CV_32F,1,0,3,0.125);
        cv::Sobel(mono,y,CV_32F,0,1,3,0.125);
        cv::merge(std::vector<cv::Mat>{mono,x,y},combined);
        return combined;
    };
    const cv::Rect image(0,0,side,side);
    constexpr int half=12,search=112;
    const auto support=[&](const SphericalView &view) {
        cv::Mat mask(side,side,CV_8UC1);
        for (int y=0;y<side;++y)
            for(int x=0;x<side;++x)
                mask.at<std::uint8_t>(y,x)=255*(view.coverage[std::size_t(y)*side+x]>=1.-1e-12);
        cv::erode(mask,mask,cv::getStructuringElement(cv::MORPH_RECT,{2*half+1,2*half+1}),
                  {},1,cv::BORDER_CONSTANT,cv::Scalar(0));
        return mask;
    };
    const auto fixed_support=check_full_windows ? support(fixed) : cv::Mat{};
    auto moved_support=check_full_windows ? support(moved) : cv::Mat{};
    cv::Mat eligible=fixed_support;
    if (check_full_windows) {
        // Select reference corners only on the observed collar around the
        // inferred plane gap. Points on raised surfaces far away are irrelevant.
        eligible=fixed_support.clone();
        eligible.setTo(0,distance>gap_diameter);
    }
    const auto locate=[&](const cv::Mat &needle,const cv::Mat &hay,const cv::Mat &valid,
                          cv::Point p,cv::Point hint,int radius) ->std::optional<cv::Point2f> {
        const cv::Rect patch(p-cv::Point(half,half),cv::Size(2*half+1,2*half+1));
        const auto region=cv::Rect(hint-cv::Point(half+radius,half+radius),
                                   cv::Size(2*(half+radius)+1,2*(half+radius)+1))
                          & image;
        if ((patch&image)!=patch || region.width<patch.width || region.height<patch.height)
            return {};
        cv::Mat scores;
        cv::matchTemplate(hay(region),needle(patch),scores,cv::TM_CCOEFF_NORMED);
        if (!valid.empty())
            scores.setTo(-1,valid(cv::Rect(region.tl()+cv::Point(half,half),scores.size()))==0);
        double strongest=0.,second=0.;
        cv::Point best;
        cv::minMaxLoc(scores,nullptr,&strongest,nullptr,&best);
        const auto match=best+region.tl()+cv::Point(half,half);
        cv::Point2f shift;
        if (check_full_windows && best.x>0 && best.x+1<scores.cols && best.y>0 && best.y+1<scores.rows) {
            const auto parabola=[&](cv::Point axis) {
                const double a=scores.at<float>(best-axis),b=scores.at<float>(best+axis);
                const double denominator=a+b-2*strongest;
                return denominator<-1e-9 && a>-1. && b>-1.
                    ? float(std::clamp((a-b)/(2*denominator),-.5,.5)) : 0.f;
            };
            shift={parabola({1,0}),parabola({0,1})};
        }
        scores(cv::Rect(best-cv::Point(4,4),cv::Size(9,9))&cv::Rect(0,0,scores.cols,scores.rows)).setTo(-1);
        cv::minMaxLoc(scores,nullptr,&second);
        if (strongest<.63 || strongest-second<.04)
            return {};
        return cv::Point2f(match)+shift;
    };
    const auto covered=[&](cv::Point p){return moved.coverage[std::size_t(p.y)*side+p.x]>=1.-1e-12;};
    std::vector<cv::Point2f> corners,source,target,hold_source,hold_target;
    cv::goodFeaturesToTrack(a,corners,750,.005,10,eligible);
    if (check_full_windows) {
        a=gradient(a);
        b=gradient(b);
    }
    const auto remap=[](const cv::Matx33d &mapping,cv::Point p)->std::optional<cv::Point> {
        const auto q=mapping*cv::Vec3d(p.x,p.y,1.);
        if (!(q[2]>0.))
            return {};
        const auto x=q[0]/q[2],y=q[1]/q[2];
        if (!std::isfinite(x) || !std::isfinite(y) || x<-side || y<-side || x>2*side || y>2*side)
            return {};
        return cv::Point(int(std::lround(x)),int(std::lround(y)));
    };
    const auto collect=[&](const cv::Matx33d &forward,const cv::Matx33d &backward,int radius) {
        source.clear(); target.clear(); hold_source.clear(); hold_target.clear();
        for (const auto point:corners) {
            const cv::Point p(point);
            if (check_full_windows ? !fixed_support.at<std::uint8_t>(p) : !covered(p))
                continue;
            if (check_full_windows) {
                // The full blurred patch must belong to a single spatial fold.
                constexpr int fold_size=64, margin=half+2;
                const int x=(p.x+phase.x)%fold_size,y=(p.y+phase.y)%fold_size;
                if (x<margin || y<margin || x>=fold_size-margin || y>=fold_size-margin)
                    continue;
            }
            const auto expected=remap(forward,p);
            if (!expected)
                continue;
            const auto q=locate(a,b,moved_support,p,*expected,radius);
            if (!q || (!check_full_windows && !covered(*q)))
                continue;
            const auto back=remap(backward,*q);
            if (!back)
                continue;
            const auto reverse=locate(b,a,fixed_support,*q,*back,radius);
            if (!reverse || cv::norm(*reverse-cv::Point2f(p))>2.)
                continue;
            const bool held_out=((p.x+phase.x)/64+(p.y+phase.y)/64)%2!=0;
            (held_out ? hold_source : source).push_back(point);
            (held_out ? hold_target : target).push_back(*q);
        }
    };
    collect(cv::Matx33d::eye(),cv::Matx33d::eye(),search);
    if (check_full_windows && source.size()>=8) {
        const auto initial=cv::findHomography(source,target,cv::USAC_MAGSAC,3.);
        if (!initial.empty()) {
            cv::Mat warped,warped_valid;
            cv::warpPerspective(b,warped,initial,{side,side},cv::INTER_LINEAR|cv::WARP_INVERSE_MAP);
            cv::warpPerspective(moved_support,warped_valid,initial,{side,side},
                                cv::INTER_NEAREST|cv::WARP_INVERSE_MAP);
            b=std::move(warped);
            moved_support=std::move(warped_valid);
            collect(cv::Matx33d::eye(),cv::Matx33d::eye(),half);
            cv::perspectiveTransform(target,target,initial);
            cv::perspectiveTransform(hold_target,hold_target,initial);
        }
    }
    if (evidence) {
        evidence->training=source.size();
        evidence->validation=hold_source.size();
        evidence->decision="too_few_mutual_ground_windows";
    }
    if (source.size()<8 || hold_source.size()<8)
        return {};
    if (evidence) evidence->decision="ground_homography_lost_training_support";
    cv::Mat inliers;
    const auto transform=cv::findHomography(source,target,cv::USAC_MAGSAC,3.,inliers);
    const auto training_inliers=std::size_t(cv::countNonZero(inliers));
    if (evidence) evidence->training_inliers=training_inliers;
    if (transform.empty())
        return {};
    if (!check_full_windows) {
        if (4*training_inliers<3*source.size())
            return {};
        std::vector<cv::Point2f> fitted;
        cv::perspectiveTransform(hold_source,fitted,transform);
        std::vector<double> before,after;
        for (std::size_t i=0;i<fitted.size();++i) {
            before.push_back(cv::norm(hold_source[i]-hold_target[i]));
            after.push_back(cv::norm(fitted[i]-hold_target[i]));
        }
        if (evidence)
            evidence->validated=std::ranges::count_if(after,[](double error){return error<=3.;});
        const auto baseline=median(before),corrected=median(after);
        if (!(corrected<baseline && corrected<=3.))
            return {};
        return Registration{cv::Matx33d(transform),source.size(),hold_source.size(),baseline,corrected,{},{}};
    }
    Registration result{cv::Matx33d(transform),source.size(),hold_source.size(),0.,0.,{},{}};
    std::vector<cv::Point2f> training_projection;
    if (4*training_inliers<3*source.size()) {
        cv::perspectiveTransform(source,training_projection,transform);
        result.residual=fit_residual_warp(source,target,training_projection);
        if (!result.residual)
            return {};
    }
    std::vector<cv::Point2f> fit_support;
    for (std::size_t i=0;i<source.size();++i) {
        const auto p=result.map(source[i]);
        if (p && cv::norm(*p-cv::Point2d(target[i]))<=3.)
            fit_support.push_back(source[i]);
    }
    if (result.residual && 4*fit_support.size()<3*source.size())
        return {};
    if (evidence) evidence->training_inliers=fit_support.size();
    std::vector<double> before,after;
    std::size_t validated=0;
    for (std::size_t i=0;i<hold_source.size();++i) {
        if (check_full_windows && std::ranges::any_of(target,[&](const auto &p) {
            const auto d=p-hold_target[i];
            return std::max(std::abs(d.x),std::abs(d.y))<2*(half+2)+1;
        }))
            continue;
        const auto p=result.map(hold_source[i]);
        before.push_back(cv::norm(hold_source[i]-hold_target[i]));
        after.push_back(p ? cv::norm(*p-cv::Point2d(hold_target[i]))
                           : std::numeric_limits<double>::infinity());
        if (after.back()<=3.) {
            fit_support.push_back(hold_source[i]);
            ++validated;
        }
    }
    if (check_full_windows) {
        if (evidence) {
            evidence->validation=after.size();
            evidence->validated=validated;
            evidence->decision="too_few_independent_ground_windows_passed";
        }
        if (after.size()<8 || 5*validated<4*after.size())
            return {};
        cv::convexHull(fit_support,result.support_hull);
        if (evidence) evidence->decision="non_regular_certified_floor_mapping";
        if (result.support_hull.size()<3 || !regular_floor_warp(result))
            return {};
    }
    result.validation=before.size();
    result.before=median(before);
    result.after=median(after);
    if (evidence) evidence->decision="ground_homography_did_not_improve_holdout";
    if (!(result.after<result.before && result.after<=3.))
        return {};
    return result;
}

cv::Mat obstruction(const SphericalView &fixed,Direction3d down) {
    if (!(down.y>.85))
        return {};
    const cv::Point centre(int(std::lround(middle+down.x/(step*down.y))),
                           int(std::lround(middle-down.z/(step*down.y))));
    const int radius=int(std::lround(std::tan(12.*std::numbers::pi/180.)/step));
    const auto region=cv::Rect(centre.x-radius,centre.y-radius,2*radius+1,2*radius+1);
    if ((region&cv::Rect(0,0,side,side))!=region)
        return {};
    cv::Mat gray,dark,labels;
    cv::cvtColor(chart_rgb(fixed)(region),gray,cv::COLOR_RGB2GRAY);
    cv::threshold(gray,dark,0,255,cv::THRESH_BINARY_INV|cv::THRESH_OTSU);
    cv::morphologyEx(dark,dark,cv::MORPH_CLOSE,cv::Mat(),{},2);
    cv::connectedComponents(dark,labels);
    const auto seed=labels.at<int>(radius,radius);
    if (!seed)
        return {};
    cv::Mat component;
    cv::compare(labels,seed,component,cv::CMP_EQ);
    if (cv::countNonZero(component)>region.area()/2)
        return {};
    cv::dilate(component,component,cv::getStructuringElement(cv::MORPH_ELLIPSE,{9,9}));
    cv::Mat mask(side,side,CV_8U,cv::Scalar(0));
    component.copyTo(mask(region));
    return mask;
}

cv::Mat observed_floor_gap(const SphericalView &reference,Direction3d down) {
    if (!(down.y>.85))
        return {};
    const cv::Point centre(int(std::lround(middle+down.x/(step*down.y))),
                           int(std::lround(middle-down.z/(step*down.y))));
    if (!cv::Rect(0,0,side,side).contains(centre))
        return {};
    cv::Mat missing(side,side,CV_8UC1),labels;
    for (int y=0;y<side;++y)
        for (int x=0;x<side;++x)
            missing.at<std::uint8_t>(y,x)=255*(reference.coverage[std::size_t(y)*side+x]<1.-1e-12);
    cv::connectedComponents(missing,labels,4,CV_32S);
    const auto seed=labels.at<int>(centre);
    if (seed==0)
        return {};
    cv::Mat gap;
    cv::compare(labels,seed,gap,cv::CMP_EQ);
    if (cv::countNonZero(gap.row(0)) || cv::countNonZero(gap.row(side-1)) ||
        cv::countNonZero(gap.col(0)) || cv::countNonZero(gap.col(side-1)))
        return {};
    return gap;
}

std::optional<std::array<double,3>> match_floor_rgb(const SphericalView &fixed,const SphericalView &moved,
                                      const Registration &registration,const cv::Mat &distance) {
    cv::Mat aligned;

    cv::Mat covered(side,side,CV_8U),aligned_coverage;
    for (int y=0;y<side;++y)
        for (int x=0;x<side;++x)
            covered.at<std::uint8_t>(y,x)=moved.coverage[y*side+x]>=1.-1e-12 ? 255:0;
    if (registration.residual) {
        cv::Mat map(side,side,CV_32FC2,cv::Scalar(-1,-1));
        for (int y=0;y<side;++y)
            for (int x=0;x<side;++x)
                if (const auto p=registration.map({double(x),double(y)}))
                    map.at<cv::Vec2f>(y,x)={float(p->x),float(p->y)};
        cv::remap(chart_rgb(moved),aligned,map,{},cv::INTER_LINEAR);
        cv::remap(covered,aligned_coverage,map,{},cv::INTER_LINEAR);
    } else {
        cv::warpPerspective(chart_rgb(moved),aligned,registration.fixed_to_donor,{side,side},
                            cv::INTER_LINEAR|cv::WARP_INVERSE_MAP);
        cv::warpPerspective(covered,aligned_coverage,registration.fixed_to_donor,{side,side},
                            cv::INTER_LINEAR|cv::WARP_INVERSE_MAP);
    }
    std::array<std::vector<double>,3> ratios;
    const auto original=chart_rgb(fixed);
    for (int y=0;y<side;++y)
        for (int x=0;x<side;++x) {
            const auto d=distance.at<float>(y,x);
            if (d<feather || d>3*feather || aligned_coverage.at<std::uint8_t>(y,x)!=255)
                continue;
            const auto a=original.at<cv::Vec3b>(y,x),b=aligned.at<cv::Vec3b>(y,x);
            for (int c=0;c<3;++c)
                if (a[c]>8 && b[c]>8 && a[c]<247 && b[c]<247)
                    ratios[c].push_back(double(a[c])/b[c]);
        }
    std::array<double,3> scale;
    for (std::size_t c=0;c<3;++c) {
        if (ratios[c].size()<128)
            return {};
        scale[c]=median(ratios[c]);
    }
    return scale;
}

cv::Mat choose_captured_floor(const SphericalView &fixed,const SphericalView &moved,
        const Registration &registration,const cv::Mat &distance,const std::array<double,3> &gain,
        int collar,NadirRegistrationEvidence *evidence) {
    if (evidence) evidence->cut_attempted=true;
    cv::Mat map(side,side,CV_32FC2,cv::Scalar(-1,-1));
    cv::Mat retained(side,side,CV_8UC1),source(side,side,CV_8UC1);
    for (int y=0;y<side;++y)
        for (int x=0;x<side;++x) {
            const auto i=std::size_t(y)*side+x;
            retained.at<std::uint8_t>(y,x)=255*(fixed.coverage[i]>=1.-1e-12);
            source.at<std::uint8_t>(y,x)=255*(moved.coverage[i]>=1.-1e-12);
            const cv::Point2f point{float(x),float(y)};
            if (distance.at<float>(y,x)>collar ||
                cv::pointPolygonTest(registration.support_hull,point,false)<0.)
                continue;
            if (const auto q=registration.map(point))
                map.at<cv::Vec2f>(y,x)={float(q->x),float(q->y)};
        }

    cv::Mat aligned,available;
    cv::remap(chart_rgb(moved),aligned,map,{},cv::INTER_LINEAR);
    cv::remap(source,available,map,{},cv::INTER_LINEAR);
    cv::compare(available,255,available,cv::CMP_EQ);
    for (int y=0;y<side;++y)
        for (int x=0;x<side;++x)
            if (available.at<std::uint8_t>(y,x)) {
                auto &pixel=aligned.at<cv::Vec3b>(y,x);
                for (int c=0;c<3;++c)
                    pixel[c]=cv::saturate_cast<std::uint8_t>(pixel[c]*gain[c]);
            }

    // Only donor-supported pixels are variables. The first reliable strip
    // outside the helper photo's validated footprint stays on the base image.
    cv::Mat indices(side,side,CV_32SC1,cv::Scalar(-1));
    std::vector<cv::Point> region;
    for (int y=0;y<side;++y)
        for (int x=0;x<side;++x)
            if (available.at<std::uint8_t>(y,x)) {
                indices.at<int>(y,x)=int(region.size());
                region.emplace_back(x,y);
            }
    if (region.empty() || region.size()>300000)
        return {};
    const auto base=chart_rgb(fixed);
    std::array<double,256> linear;
    for (std::size_t i=0;i<linear.size();++i)
        linear[i]=srgb_to_linear(i/255.);
    const auto gap=[&](const cv::Vec3b &a,const cv::Vec3b &b) {
        double result=0.;
        for (int c=0;c<3;++c)
            result=std::max(result,std::abs(linear[a[c]]-linear[b[c]]));
        return result;
    };
    const auto known=[&](cv::Point p){return retained.at<std::uint8_t>(p)!=0;};
    const auto donor=[&](cv::Point p){return available.at<std::uint8_t>(p)!=0;};
    constexpr auto limit=NativeBlendConfig{}.maximum_colour_difference;
    const auto contrast=[&](cv::Point p,cv::Point q) {
        double result=0.;
        if (known(p) && known(q))
            result=gap(base.at<cv::Vec3b>(p),base.at<cv::Vec3b>(q));
        if (donor(p) && donor(q))
            result=std::max(result,gap(aligned.at<cv::Vec3b>(p),aligned.at<cv::Vec3b>(q)));
        return result;
    };
    const auto matches=[&](cv::Point old,cv::Point replacement) {
        return known(old) && donor(replacement) &&
            gap(base.at<cv::Vec3b>(old),aligned.at<cv::Vec3b>(replacement))<=contrast(old,replacement)+limit;
    };
    const auto point_cost=[&](cv::Point p) {

        const auto a=base.at<cv::Vec3b>(p),b=aligned.at<cv::Vec3b>(p);
        return cv::norm(cv::Vec3d(a[0]-b[0],a[1]-b[1],a[2]-b[2]));
    };
    std::vector<double> keep(region.size()),replace(region.size());
    std::vector<std::uint8_t> access(region.size());
    std::vector<DirectedSeamEdge> edges;
    edges.reserve(2*region.size());
    for (std::size_t i=0;i<region.size();++i) {
        const auto p=region[i];
        access[i]=known(p) ? 3:2;
        for (const auto offset:{cv::Point(1,0),cv::Point(0,1),cv::Point(-1,0),cv::Point(0,-1)}) {
            const auto q=p+offset;
            if (!cv::Rect(0,0,side,side).contains(q))
                continue;
            const auto j=indices.at<int>(q);

            const bool incomplete=!known(p) || !known(q) || !donor(p) || !donor(q);
            const double cost=1.+point_cost(p)+point_cost(q)+(incomplete ? 1000.:0.);
            if (j<0) {
                if (known(q)) {
                    replace[i]+=cost;
                }
            } else if (i<std::size_t(j))
                edges.push_back({i,std::size_t(j),cost,cost,true,true});
        }
        if (!access[i])
            return {};
    }
    const std::vector<std::uint32_t> groups(region.size());
    const auto proposed=vendor::opencv_seams::propose_colour_seam(base,aligned,retained,available);
    BinaryCut cut;
    cut.labels.reserve(region.size());
    for(std::size_t i=0;i<region.size();++i) {
        const auto p=region[i];
        const bool use_donor=access[i]==2 || proposed.at<std::uint8_t>(p);
        cut.labels.push_back(use_donor ? 2:1);
    }

    // Audit the proposed seam against independently sampled neighbouring
    // pixels. Retain the proposal outside the footprints of failed crossings.
    cv::Mat editable(side,side,CV_8UC1,cv::Scalar(0));
    std::size_t failures=0;
    const auto revise=[&](cv::Point p) {cv::circle(editable,p,int(feather),cv::Scalar(255),cv::FILLED);};
    auto permitted=access;
    for (std::size_t i=0;i<region.size();++i) {
        const auto p=region[i];
        for (const auto offset:{cv::Point(1,0),cv::Point(0,1),cv::Point(-1,0),cv::Point(0,-1)}) {
            const auto q=p+offset;
            if (cv::Rect(0,0,side,side).contains(q) && !donor(q) && known(q) && !matches(q,p)) {
                permitted[i]&=1;
                if (cut.labels[i]==2) {++failures;revise(p);}
            }
        }
    }
    for(auto &edge:edges) {
        const auto p=region[edge.a],q=region[edge.b];
        edge.allow_ab=matches(p,q);
        edge.allow_ba=matches(q,p);
        edge.cost_ab=edge.cost_ba=0.;
        const auto a=cut.labels[edge.a],b=cut.labels[edge.b];
        if ((a==1 && b==2 && !edge.allow_ab) || (a==2 && b==1 && !edge.allow_ba)) {
            ++failures;
            revise(p);
            revise(q);
        }
    }
    if (evidence) evidence->cut_initial_conflicts=failures;
    if (failures) {
        for (std::size_t i=0;i<region.size();++i) {
            const auto original=cut.labels[i];
            if (!editable.at<std::uint8_t>(region[i]))
                permitted[i]&=original;
            keep[i]=original==1 ? 0.:1.;
            replace[i]=original==2 ? 0.:1.;
        }
        const auto checked=grouped_directed_binary_cut(keep,replace,edges,groups,permitted);
        if (!checked.constraints_satisfied)
            return {};
        if (evidence) evidence->cut_repaired_labels=std::size_t(std::lround(checked.energy));
        cut=checked;
    }
    cv::Mat owner(side,side,CV_8UC1,cv::Scalar(0));
    for (std::size_t i=0;i<region.size();++i)
        if (cut.labels[i]==2)
            owner.at<std::uint8_t>(region[i])=255;
    if (evidence) evidence->cut_applied=true;
    return owner;
}
cv::Mat match_boundary_luminance(const SphericalView &fixed,const SphericalView &donor,
        const Registration &registration,const std::array<double,3> &gain,const cv::Mat &owner,
        NadirRegistrationEvidence *evidence) {
    if (owner.empty())
        return {};
    cv::Mat inside,outside;
    cv::distanceTransform(owner,inside,cv::DIST_L2,cv::DIST_MASK_PRECISE);
    cv::distanceTransform(255-owner,outside,cv::DIST_L2,cv::DIST_MASK_PRECISE);
    cv::Mat numerator(side,side,CV_32FC1,cv::Scalar(0)),denominator=numerator.clone(),validation=numerator.clone();
    cv::Mat held(side,side,CV_8UC1,cv::Scalar(0));
    auto luminance=[](const cv::Vec3b &pixel,const std::array<double,3> &scale) {
        const auto linear=[&](int c){return srgb_to_linear(std::clamp(scale[c]*pixel[c]/255.,0.,1.));};
        return .2126*linear(0)+.7152*linear(1)+.0722*linear(2);
    };
    const auto a=chart_rgb(fixed),b=chart_rgb(donor);
    for(int y=0;y<side;++y)
        for(int x=0;x<side;++x) {
            const auto band=inside.at<float>(y,x)+outside.at<float>(y,x);
            if (band>2*feather || fixed.coverage[std::size_t(y)*side+x]<1.-1e-12)
                continue;
            const auto map=registration.map({double(x),double(y)});
            if (!map)
                continue;
            const cv::Point p(*map);
            if (!cv::Rect(0,0,side,side).contains(p) || donor.coverage[std::size_t(p.y)*side+p.x]<1.-1e-12)
                continue;
            const auto delta=luminance(a.at<cv::Vec3b>(y,x),{1.,1.,1.})-
                             luminance(b.at<cv::Vec3b>(p),gain);
            if (((x/32+y/32)&1)!=0) {
                validation.at<float>(y,x)=float(delta);
                held.at<std::uint8_t>(y,x)=255;
            } else {
                numerator.at<float>(y,x)=float(delta);
                denominator.at<float>(y,x)=1.f;
            }
        }
    cv::GaussianBlur(numerator,numerator,{0,0},feather);
    cv::GaussianBlur(denominator,denominator,{0,0},feather);
    cv::Mat correction(side,side,CV_32FC1,cv::Scalar(0));
    double before=0.,after=0.;
    std::size_t checked=0,failures_before=0,failures_after=0;
    constexpr auto limit=NativeBlendConfig{}.maximum_colour_difference;
    for(int y=0;y<side;++y)
        for(int x=0;x<side;++x) {
            const auto support=denominator.at<float>(y,x);
            if (support<=std::numeric_limits<float>::epsilon())
                continue;
            const auto distance=inside.at<float>(y,x)+outside.at<float>(y,x);
            const auto r=distance/(2*feather);
            if(r>=1.)
                continue;
            const auto t=1.-r;
            const auto shift=t*t*(3.-2.*t)*numerator.at<float>(y,x)/support;
            correction.at<float>(y,x)=float(shift);
            if (held.at<std::uint8_t>(y,x)) {
                const auto residual=validation.at<float>(y,x);
                before+=std::abs(residual);
                after+=std::abs(residual-shift);
                failures_before+=std::abs(residual)>limit;
                failures_after+=std::abs(residual-shift)>limit;
                ++checked;
            }
        }
    if (evidence) {
        evidence->luminance_samples=checked;
        evidence->luminance_before=before;
        evidence->luminance_after=after;
        evidence->luminance_bad_before=failures_before;
        evidence->luminance_bad_after=failures_after;
    }
    if (checked<128 || after>=before || failures_after>failures_before)
        return {};
    return correction;
}

struct FloorToneTrial {
    std::vector<std::uint8_t> rgb,floor,donor;
};

template<class Visit>
void visit_floor_neighbours(std::size_t p,std::size_t width,std::size_t count,const Visit &visit) {
    const auto x=p%width,row=p-x;
    visit(row+(x+1)%width,true);
    visit(row+(x+width-1)%width,true);
    if (p>=width) visit(p-width,false);
    if (p+width<count) visit(p+width,false);
}

template<class Active>
void propagate_floor_caps(std::span<double> field,std::size_t width,std::span<const double> horizontal_step,
                          double vertical_step,const Active &active) {
    using QueueEntry=std::pair<double,std::size_t>;
    std::priority_queue<QueueEntry,std::vector<QueueEntry>,std::greater<>> todo;
    const auto relax=[&](std::size_t p) {
        if (!active(p)) return;
        visit_floor_neighbours(p,width,field.size(),[&](std::size_t q,bool horizontal) {
            const auto cap=field[p]+(horizontal ? horizontal_step[p/width] : vertical_step);
            if (active(q) && cap<field[q]) {
                field[q]=cap;
                todo.emplace(cap,q);
            }
        });
    };
    for (std::size_t p=0;p<field.size();++p)
        relax(p);
    while (!todo.empty()) {
        const auto [value,p]=todo.top();
        todo.pop();
        if (value==field[p])
            relax(p);
    }
}

std::size_t limit_floor_tone(FloorToneTrial &candidate,const RegisteredNadirView &base,
                            std::span<const std::uint8_t> recorded) {
    const auto w=base.rgb.width,h=base.rgb.height,area=w*h;
    std::array<double,256> linear;
    for (std::size_t i=0;i<linear.size();++i)
        linear[i]=srgb_to_linear(i/255.);
    const auto y=[&](const std::uint8_t *rgb) {
        return .2126*linear[rgb[0]]+.7152*linear[rgb[1]]+.0722*linear[rgb[2]];
    };
    const auto active=[&](std::size_t p) {return candidate.donor[p] && base.floor[p];};
    std::vector<double> proposed(area),positive(area),negative(area);
    for (std::size_t p=0;p<area;++p)
        if (active(p)) {
            proposed[p]=y(candidate.rgb.data()+3*p)-y(base.rgb.pixels.data()+3*p);
            positive[p]=std::max(0.,proposed[p]);
            negative[p]=std::max(0.,-proposed[p]);
        }
    const auto edge=[&](std::size_t a,std::size_t b) {
        if (recorded[4*a+3]!=255 || recorded[4*b+3]!=255) {
            if (bool(base.floor[a])!=bool(base.floor[b])) {
                const auto donor=base.floor[a]?a:b;
                positive[donor]=negative[donor]=0.;
            }
            return;
        }
        if (candidate.donor[a]==candidate.donor[b])
            return;
        if (!candidate.donor[a]) std::swap(a,b);
        const auto raw_gradient=y(recorded.data()+4*a)-y(recorded.data()+4*b);
        const auto base_gradient=y(base.rgb.pixels.data()+3*a)-y(base.rgb.pixels.data()+3*b);
        const auto error=base_gradient-raw_gradient;
        positive[a]=std::min(positive[a],std::max(0.,-error));
        negative[a]=std::min(negative[a],std::max(0.,error));
    };
    for (std::size_t p=0;p<area;++p) {
        edge(p,p-p%w+(p%w+1)%w);
        if (p+w<area) edge(p,p+w);
    }
    // Cap the correction on the decoded boundary, then propagate those caps
    // into the connected donor region. Keep its sign and never increase the
    // original colour proposal. Distances follow the equirectangular sphere.
    std::vector<double> horizontal_step(h);
    constexpr auto step_limit=.5*NativeBlendConfig{}.maximum_native_gradient;
    for (std::size_t row=0;row<h;++row)
        horizontal_step[row]=step_limit*std::sin((row+.5)*std::numbers::pi/h);
    propagate_floor_caps(positive,w,horizontal_step,step_limit,active);
    propagate_floor_caps(negative,w,horizontal_step,step_limit,active);
    std::size_t edits=0;
    for (std::size_t p=0;p<area;++p) {
        const auto *original=base.rgb.pixels.data()+3*p;
        auto *colour=candidate.rgb.data()+3*p;
        const auto amount=active(p) && proposed[p]!=0.
            ? std::clamp((positive[p]-negative[p])/proposed[p],0.,1.) : 0.;
        if (!amount) {
            std::copy_n(original,3,colour);
            continue;
        }
        for (int c=0;c<3;++c)
            colour[c]=cv::saturate_cast<std::uint8_t>(255.*linear_to_srgb(
                std::lerp(linear[original[c]],linear[colour[c]],amount)));
        for (int c=0;c<3;++c)
            if (colour[c]!=original[c] && (colour[c]==0 || colour[c]==255)) {
                std::copy_n(original,3,colour);
                break;
            }
        edits+=!std::equal(original,original+3,colour);
    }
    candidate.floor=base.floor;
    const auto safe_detail=[&](std::size_t a,std::size_t b) {
        const auto *first=base.rgb.pixels.data()+3*a,*second=base.rgb.pixels.data()+3*b;
        const auto *changed_a=candidate.rgb.data()+3*a,*changed_b=candidate.rgb.data()+3*b;
        const bool changed=!std::equal(first,first+3,changed_a) || !std::equal(second,second+3,changed_b);
        if (!changed)
            return true;
        if (bool(base.floor[a])!=bool(base.floor[b]))
            return recorded[4*a+3]==255 && recorded[4*b+3]==255;
        constexpr auto limit=NativeBlendConfig{}.maximum_colour_difference;
        for (int c=0;c<3;++c)
            if (std::abs((linear[first[c]]-linear[second[c]])-
                        (linear[changed_a[c]]-linear[changed_b[c]]))>limit)
                return false;
        return true;
    };
    for (std::size_t p=0;p<area;++p)
        if (!safe_detail(p,p-p%w+(p%w+1)%w) || (p+w<area && !safe_detail(p,p+w)))
            return 0;
    return edits;
}

bool verify_exported_floor_tone(const FloorToneTrial &candidate,const RgbImage &base,
        std::span<const std::uint8_t> recorded,NadirRegistrationEvidence *evidence) {
    std::array<double,256> linear;
    for (std::size_t i=0;i<linear.size();++i)
        linear[i]=srgb_to_linear(i/255.);
    const auto luminance=[&](const std::uint8_t *p) {
        return .2126*linear[p[0]]+.7152*linear[p[1]]+.0722*linear[p[2]];
    };
    constexpr auto limit=NativeBlendConfig{}.maximum_colour_difference;
    std::size_t checked=0,new_outliers=0;
    double before=0.,after=0.;
    const auto edge=[&](std::size_t a,std::size_t b) {
        if (candidate.donor[a]==candidate.donor[b] || recorded[4*a+3]!=255 || recorded[4*b+3]!=255)
            return;
        const auto gradient=luminance(recorded.data()+4*a)-luminance(recorded.data()+4*b);
        const auto error=[&](const std::vector<std::uint8_t> &rgb) {
            return std::abs(luminance(rgb.data()+3*a)-luminance(rgb.data()+3*b)-gradient);
        };
        const auto previous=error(base.pixels),next=error(candidate.rgb);
        before+=previous;
        after+=next;
        new_outliers+=previous<=limit && next>limit;
        ++checked;
    };
    for (std::size_t y=0;y<base.height;++y)
        for (std::size_t x=0;x<base.width;++x) {
            const auto p=y*base.width+x;
            edge(p,y*base.width+(x+1)%base.width);
            if (y+1<base.height)
                edge(p,p+base.width);
        }
    if (evidence) {
        evidence->luminance_export_edges=checked;
        evidence->luminance_export_before=before;
        evidence->luminance_export_after=after;
        evidence->luminance_export_new_outliers=new_outliers;
    }
    return checked && after<=before && !new_outliers;
}

std::size_t blend_native_floor_samples(std::span<const std::uint8_t> recorded,
                                      const RegisteredNadirView &direct,RegisteredNadirView &base) {
    if (direct.coverage!=base.coverage)
        return 0;
    const auto w=base.rgb.width,h=base.rgb.height,area=w*h;
    const auto linear=panorama::detail::native_fisheye::linear_table();
    constexpr auto channel_limit=.5*NativeBlendConfig{}.maximum_colour_difference;
    double quantum=0.;
    for (std::size_t i=1;i<linear.size();++i)
        quantum=std::max(quantum,linear[i]-linear[i-1]);
    if (quantum>=channel_limit)
        return 0;
    const auto decode=[&](const auto *rgb) {
        return cv::Vec3d{linear[rgb[2]],linear[rgb[1]],linear[rgb[0]]};
    };
    const auto luminance=[](const cv::Vec3d &bgr) {return .0722*bgr[0]+.7152*bgr[1]+.2126*bgr[2];};
    const auto owns=[&](std::size_t p){return base.floor[p]!=0;};
    const auto original=[&](std::size_t p){return base.rgb.pixels.data()+3*p;};
    const auto difference=[&](std::size_t p) {
        const auto *from=original(p);
        auto delta=decode(direct.rgb.pixels.data()+3*p)-decode(from);
        for (int c=0;c<3;++c)
            if (from[2-c]==0 || from[2-c]==255)
                delta[c]=0.;
        return delta;
    };
    std::vector<double> blend(area);
    for (std::size_t p=0;p<area;++p) {
        if (base.floor[p]!=255 || direct.floor[p]!=255 || base.coverage[p]!=255)
            continue;
        const auto from=decode(original(p)),delta=difference(p);
        auto &cap=blend[p];
        cap=1.;
        for (const double value:delta.val)
            if (value!=0.)
                cap=std::min(cap,(channel_limit-quantum)/std::abs(value));
        const auto shift=luminance(delta);
        visit_floor_neighbours(p,w,area,[&](std::size_t q,bool) {
            if (owns(q)) return;
            if (recorded[4*p+3]!=255 || recorded[4*q+3]!=255) {
                cap=0.;
                return;
            }
            const auto expected=luminance(decode(recorded.data()+4*p)-decode(recorded.data()+4*q));
            const auto error=luminance(from-decode(original(q)))-expected;
            if (shift*error<0.)
                cap=std::min(cap,std::abs(error/shift));
            else if (shift!=0.)
                cap=0.;
        });
    }
    std::vector<double> horizontal_step(h);
    for (std::size_t row=0;row<h;++row)
        horizontal_step[row]=std::sin((row+.5)*std::numbers::pi/h)/feather;
    propagate_floor_caps(blend,w,horizontal_step,1./feather,owns);

    auto selected=base.rgb.pixels;
    std::size_t changed=0;
    for (std::size_t p=0;p<area;++p) {
        if (blend[p]<=0.) continue;
        const auto *old=original(p);
        const auto from=decode(old),delta=difference(p);
        double weight=blend[p];
        for (std::size_t attempt=0;attempt<SeriesRefinementConfig{}.maximum_damping_trials;++attempt,weight*=.5) {
            std::array<std::uint8_t,3> rgb;
            bool safe=true;
            for (int c=0;c<3;++c) {
                rgb[2-c]=cv::saturate_cast<std::uint8_t>(255.*linear_to_srgb(
                    std::clamp(from[c]+weight*delta[c],0.,1.)));
                const auto code=rgb[2-c];
                safe&=std::abs(linear[code]-from[c])<=channel_limit &&
                      (code==old[2-c] || (code!=0 && code!=255));
            }
            visit_floor_neighbours(p,w,area,[&](std::size_t q,bool) {
                if (!safe || owns(q)) return;
                if (recorded[4*p+3]!=255 || recorded[4*q+3]!=255) {
                    safe=false;
                    return;
                }
                const auto expected=luminance(decode(recorded.data()+4*p)-decode(recorded.data()+4*q));
                const auto other=luminance(decode(original(q)));
                const auto before=std::abs(luminance(from)-other-expected);
                const auto after=std::abs(luminance(decode(rgb.data()))-other-expected);
                safe=after<=before+1e-12;
            });
            if (safe) {
                changed+=!std::equal(rgb.begin(),rgb.end(),old);
                std::copy(rgb.begin(),rgb.end(),selected.begin()+3*p);
                break;
            }
        }
    }
    base.rgb.pixels.swap(selected);
    return changed;
}

using FloorColour=std::array<std::uint8_t,3>;
using FloorEdge=std::array<std::size_t,2>;

template<class DonorSample>
FloorGridCutAudit cut_registered_floor_grid(std::span<const std::uint8_t> recorded,
        std::span<const std::uint8_t> display,RegisteredNadirView &base,const DonorSample &sample_donor) {
    const auto w=base.rgb.width,h=base.rgb.height,area=w*h;
    const auto linear=panorama::detail::native_fisheye::linear_table();
    constexpr auto limit=NativeBlendConfig{}.maximum_colour_difference;
    constexpr std::size_t max_cut_nodes=300000;  // Directed flow solver budget.
    const auto decode=[](const std::uint8_t *p)->FloorColour {return {p[0],p[1],p[2]};};
    const auto before=[&](std::size_t p){return decode(base.rgb.pixels.data()+3*p);};
    const auto scene=[&](std::size_t p){return decode(display.data()+4*p);};
    const auto owned=[&](std::size_t p){return base.floor[p]!=0;};
    const auto observed=[&](std::size_t p,std::size_t q){return recorded[4*p+3]==255 && recorded[4*q+3]==255;};
    const auto luma=[&](FloorColour v){return .2126*linear[v[0]]+.7152*linear[v[1]]+.0722*linear[v[2]];};
    const auto error=[&](std::size_t p,std::size_t q,FloorColour a,FloorColour b) {
        return std::abs(luma(a)-luma(b)-(luma(decode(recorded.data()+4*p))-luma(decode(recorded.data()+4*q))));
    };
    const auto gap=[&](FloorColour a,FloorColour b) {
        double result=0.;
        for (std::size_t c=0;c<3;++c)
            result=std::max(result,std::abs(linear[a[c]]-linear[b[c]]));
        return result;
    };
    const auto preserves_gradient=[&](std::size_t p,std::size_t q,FloorColour a,FloorColour b) {
        const auto u=before(p),v=before(q);
        for (std::size_t c=0;c<3;++c)
            if (std::abs((linear[u[c]]-linear[v[c]])-(linear[a[c]]-linear[b[c]]))>limit)
                return false;
        return true;
    };
    const auto visit_edges=[&](const auto &visit) {
        for (std::size_t p=0;p<area;++p) {
            visit(p,p-p%w+(p%w+1)%w);
            if (p+w<area) visit(p,p+w);
        }
    };
    const auto edge_key=[](std::size_t a,std::size_t b)->FloorEdge {return {std::min(a,b),std::max(a,b)};};
    FloorGridCutAudit audit;
    visit_edges([&](std::size_t p,std::size_t q) {
        if (owned(p)!=owned(q) && observed(p,q) && error(p,q,before(p),before(q))>limit)
            audit.residuals.push_back({p,q});
    });
    audit.conflicts_before=audit.conflicts_after=audit.residuals.size();
    if (audit.residuals.empty())
        return audit;

    std::map<std::size_t,std::optional<FloorColour>> sampled;
    const auto donor=[&](std::size_t p)->std::optional<FloorColour> {
        if (base.floor[p]==255)
            return before(p);
        const auto found=sampled.find(p);
        if (found!=sampled.end())
            return found->second;
        return sampled.emplace(p,sample_donor(p)).first->second;
    };
    const auto colour=[&](std::size_t p,bool owner) {
        return owner==owned(p) ? before(p) : owner ? donor(p).value() : scene(p);
    };
    const auto movable=[&](std::size_t p) {
        if ((base.floor[p]!=0 && base.floor[p]!=255) || display[4*p+3]!=255 ||
            recorded[4*p+3]!=255 || base.coverage[p]!=255)
            return false;
        bool complete=true;
        visit_floor_neighbours(p,w,area,[&](std::size_t q,bool){complete&=observed(p,q);});
        const auto alternate=complete?donor(p):std::nullopt;
        if (!alternate)
            return false;
        const auto old=before(p),replacement=owned(p)?scene(p):*alternate;
        for (std::size_t c=0;c<3;++c)
            if (replacement[c]!=old[c] && (replacement[c]==0 || replacement[c]==255))
                return false;
        return true;
    };
    const auto compatible=[&](std::size_t p,std::size_t q,bool a,bool b) {
        if (a==b || (a==owned(p) && b==owned(q))) return true;
        if (!observed(p,q)) return false;
        const auto x=colour(p,a),y=colour(q,b);
        if (error(p,q,x,y)>limit) return false;
        const auto left=donor(p),right=donor(q);
        const auto recorded_gap=display[4*p+3]==255 && display[4*q+3]==255?gap(scene(p),scene(q)):0.;
        const auto donor_gap=left && right?gap(*left,*right):0.;
        return gap(x,y)<=std::max(recorded_gap,donor_gap)+limit;
    };

    std::vector<bool> isolated(area);
    std::map<std::size_t,bool> selection;
    std::size_t nodes_used=0;
    for (const auto &seed:audit.residuals) {
        if (isolated[seed[0]] || isolated[seed[1]])
            continue;
        using Visit=std::pair<double,std::size_t>;
        std::priority_queue<Visit,std::vector<Visit>,std::greater<>> pending;
        std::map<std::size_t,double> reached{{seed[0],0.},{seed[1],0.}};
        pending.emplace(0.,seed[0]);
        pending.emplace(0.,seed[1]);
        while (!pending.empty() && reached.size()<=max_cut_nodes-nodes_used) {
            const auto [distance,p]=pending.top();
            pending.pop();
            if (distance!=reached.at(p)) continue;
            visit_floor_neighbours(p,w,area,[&](std::size_t q,bool horizontal) {
                const auto next=distance+(horizontal?std::sin((p/w+.5)*std::numbers::pi/h):1.);
                if (next>=feather || isolated[q] || !movable(q)) return;
                const auto [entry,inserted]=reached.try_emplace(q,next);
                if (inserted || next<entry->second) {
                    entry->second=next;
                    pending.emplace(next,q);
                }
            });
        }
        if (!pending.empty() || reached.size()>max_cut_nodes-nodes_used)
            break;
        nodes_used+=reached.size();
        std::map<std::size_t,std::size_t> indices;
        for (const auto &[p,distance]:reached) {
            (void)distance;
            if (movable(p) && !isolated[p]) indices.emplace(p,indices.size());
            isolated[p]=true;
        }
        if (indices.empty()) continue;
        std::vector<double> keep(indices.size()),replace(indices.size());
        std::vector<std::uint8_t> domain(indices.size(),3);
        std::vector<DirectedSeamEdge> edges;
        std::set<FloorEdge> exposed;
        for (const auto &[p,i]:indices)
            visit_floor_neighbours(p,w,area,[&](std::size_t q,bool) {
                const auto physical=edge_key(p,q);
                exposed.insert(physical);
                const auto allowed=[&](bool a,bool b) {
                    if (a!=b && physical==edge_key(seed[0],seed[1]) &&
                        ((a==owned(p) && b==owned(q)) || error(p,q,colour(p,a),colour(q,b))>limit))
                        return false;
                    if (a!=b && owned(p)==owned(q) && !preserves_gradient(p,q,colour(p,a),colour(q,b)))
                        return false;
                    return compatible(p,q,a,b);
                };
                const auto cost=[&](bool a,bool b) {
                    return (a!=b || owned(p)!=owned(q)) && observed(p,q)
                        ? error(p,q,colour(p,a),colour(q,b)) : 0.;
                };
                const auto other=indices.find(q);
                if (other==indices.end()) {
                    if (!allowed(false,owned(q))) domain[i]&=2;
                    if (!allowed(true,owned(q))) domain[i]&=1;
                    keep[i]+=cost(false,owned(q));
                    replace[i]+=cost(true,owned(q));
                } else if (i<other->second) {
                    const auto aa=cost(false,false),bb=cost(true,true);
                    auto ab=cost(false,true),ba=cost(true,false);
                    // Keep the old labelling's cost exact when completing the
                    // non-submodular term to a graph-representable upper bound.
                    const auto deficit=std::max(0.,aa+bb-ab-ba);
                    if (!owned(p) && owned(q)) ba+=deficit;
                    else ab+=deficit;
                    const auto transition=std::max(0.,(ab+ba-aa-bb)/2.);
                    replace[i]+=ba-aa-transition;
                    replace[other->second]+=ab-aa-transition;
                    edges.push_back({i,other->second,transition,transition,allowed(false,true),allowed(true,false)});
                }
            });
        for (std::size_t i=0;i<indices.size();++i) {
            const auto offset=std::min(keep[i],replace[i]);
            keep[i]-=offset;
            replace[i]-=offset;
        }
        const std::vector<std::uint32_t> groups(indices.size());
        for (std::size_t pass=0;pass<indices.size();++pass) {
            const auto cut=grouped_directed_binary_cut(keep,replace,edges,groups,domain);
            if (!cut.constraints_satisfied) break;
            std::map<std::size_t,bool> moves;
            for (const auto &[p,i]:indices)
                if (owned(p)!=(cut.labels[i]==2))
                    moves.emplace(p,cut.labels[i]==2);
            const auto label=[&](std::size_t p) {
                const auto i=moves.find(p);
                return i==moves.end()?owned(p):i->second;
            };
            std::size_t removed=0,added=0,detail_errors=0;
            double old_error=0.,new_error=0.;
            for (const auto &[p,q]:exposed) {
                if (!moves.contains(p) && !moves.contains(q)) continue;
                const auto a=label(p),b=label(q);
                if ((a!=b || owned(p)!=owned(q)) && observed(p,q)) {
                    const auto was=error(p,q,before(p),before(q));
                    const auto next=error(p,q,colour(p,a),colour(q,b));
                    const bool had_error=owned(p)!=owned(q) && was>limit;
                    const bool has_error=a!=b && next>limit;
                    removed+=had_error && !has_error;
                    added+=!had_error && has_error;
                    old_error+=was;
                    new_error+=next;
                }
                if (owned(p)==owned(q) && !preserves_gradient(p,q,colour(p,a),colour(q,b))) {
                    ++detail_errors;
                    for (const auto j:{p,q})
                        if (moves.contains(j)) domain[indices.at(j)]&=owned(j)?2:1;
                }
            }
            if (detail_errors) continue;
            if (removed && !added && new_error<=old_error) {
                selection.insert(moves.begin(),moves.end());
                for (const auto &[p,value]:moves) {
                    (void)value;
                    visit_floor_neighbours(p,w,area,[&](std::size_t q,bool){isolated[q]=true;});
                }
            }
            break;
        }
    }
    if (selection.empty()) return audit;
    std::vector<FloorEdge> remaining;
    bool safe=true;
    double old_error=0.,new_error=0.;
    visit_edges([&](std::size_t p,std::size_t q) {
        const auto first=selection.find(p),second=selection.find(q);
        const bool a=first==selection.end()?owned(p):first->second;
        const bool b=second==selection.end()?owned(q):second->second;
        const bool touched=first!=selection.end() || second!=selection.end();
        if (!observed(p,q)) {
            safe&=!(touched && a!=b);
            return;
        }
        if (touched && owned(p)==owned(q))
            safe&=preserves_gradient(p,q,colour(p,a),colour(q,b));
        if (a==b && owned(p)==owned(q)) return;
        const auto was=error(p,q,before(p),before(q));
        const auto next=error(p,q,colour(p,a),colour(q,b));
        old_error+=was;
        new_error+=next;
        if (a!=b && next>limit) {
            safe&=owned(p)!=owned(q) && was>limit;
            remaining.push_back({p,q});
        }
    });
    if (!safe || new_error>old_error || remaining.size()>=audit.conflicts_before)
        return audit;
    for (const auto &[p,owner]:selection) {
        const auto rgb=colour(p,owner);
        std::copy(rgb.begin(),rgb.end(),base.rgb.pixels.begin()+3*p);
        base.floor[p]=owner?255:0;
    }
    audit.changed_owners=selection.size();
    audit.conflicts_after=remaining.size();
    audit.residuals=std::move(remaining);
    audit.boundary_error_before=old_error;
    audit.boundary_error_after=new_error;
    return audit;
}
using SourcePair=std::pair<std::size_t,std::size_t>;
using ChartEdge=std::pair<cv::Point,cv::Point>;
using ChartSeams=std::map<SourcePair,std::vector<ChartEdge>>;

Direction3d floor_chart_ray(const NadirFrame &chart,double scale,double x,double y) {
    const auto u=(x-middle)*scale,v=(y-middle)*scale;
    return {chart.forward.x+u*chart.right.x+v*chart.vertical.x,
            chart.forward.y+u*chart.right.y+v*chart.vertical.y,
            chart.forward.z+u*chart.right.z+v*chart.vertical.z};
}

ChartSeams floor_chart_seams(const NadirFrame &chart,double scale,const RgbImage &owners,
                           std::span<const std::uint8_t> rgba) {
    cv::Mat lookup(side,side,CV_32FC2);
    for (int y=0;y<side;++y) for (int x=0;x<side;++x) {
        const auto q=equirectangular_coordinate(floor_chart_ray(chart,scale,x,y),owners.width,owners.height);
        lookup.at<cv::Vec2f>(y,x)={float(q.x),float(q.y)};
    }
    cv::Mat source(int(owners.height),int(owners.width),CV_8UC3,const_cast<std::uint8_t*>(owners.pixels.data()));
    cv::Mat raster(int(owners.height),int(owners.width),CV_8UC4,const_cast<std::uint8_t*>(rgba.data()));
    cv::Mat green,labels,projected;
    cv::extractChannel(source,green,1);
    cv::remap(green,labels,lookup,{},cv::INTER_NEAREST,cv::BORDER_WRAP);
    cv::remap(raster,projected,lookup,{},cv::INTER_LINEAR,cv::BORDER_WRAP);
    ChartSeams seams;
    for (int y=0;y+1<side;++y) for (int x=0;x+1<side;++x) {
        const cv::Point p{x,y};
        const auto a=labels.at<std::uint8_t>(p);
        if (!a || projected.at<cv::Vec4b>(p)[3]!=255)
            continue;
        for (const auto q:{p+cv::Point(1,0),p+cv::Point(0,1)}) {
            const auto b=labels.at<std::uint8_t>(q);
            if (b && a!=b && projected.at<cv::Vec4b>(q)[3]==255)
                seams[std::minmax(std::size_t(a-1),std::size_t(b-1))].emplace_back(p,q);
        }
    }
    return seams;
}

std::optional<SphericalView> project_floor_source(const std::filesystem::path &path,const DuplicateAuditCamera &camera,
                                                  const NadirFrame &chart,double scale) {
    using namespace panorama::detail::native_fisheye;
    const auto photo=read_rgb8(path,maximum_resampling_source_pixels);
    if (photo.width!=camera.width || photo.height!=camera.height ||
        rgb8_fingerprint(photo,maximum_resampling_source_pixels)!=camera.fingerprint)
        throw std::runtime_error("Original RGB differs from floor seam camera: "+path.string());
    const auto measured=measure_fisheye_aperture(photo,true,false);
    if (!measured.aperture && !measured.rectangular_corners)
        return {};
    const FisheyeAcquiredAperture aperture{photo.width,photo.height,measured.aperture};
    const auto linear=linear_table();
    SphericalView view{RgbImage{side,side,std::vector<std::uint8_t>(3*side*side)},
                       std::vector<double>(side*side),{},{}};
    for (std::size_t p=0;p<view.coverage.size();++p) {
        const auto native=camera.native_coordinate(floor_chart_ray(chart,scale,p%side,p/side));
        if (!native || !aperture.contains_interpolation_taps(*native))
            continue;
        const auto rgb=native_rgb(photo,*native,linear);
        for (std::size_t c=0;c<rgb.size();++c)
            view.rgb.pixels[3*p+c]=std::uint8_t(std::lround(255*linear_to_srgb(std::clamp(rgb[c],0.,1.))));
        view.coverage[p]=1;
    }
    return view;
}

struct FloorSeamSupport {
    std::size_t edges=0;
    double shift=0.,feathered_shift=0.;
};

FloorSeamSupport support_floor_seam(std::span<const ChartEdge> edges,const Registration &fit,
                                    const SphericalView &fixed,const SphericalView &moving) {
    FloorSeamSupport support;
    for (const auto &[p,other]:edges) {
        const auto margin=cv::pointPolygonTest(fit.support_hull,p,true);
        if (margin<0.)
            continue;
        const auto q=fit.map(p);
        if (!q || q->x<0 || q->y<0 || q->x>side-1 || q->y>side-1 ||
            fixed.coverage[p.y*side+p.x]<1. || moving.coverage[cvRound(q->y)*side+cvRound(q->x)]<1.)
            continue;
        ++support.edges;
        const auto shift=cv::norm(*q-cv::Point2d(p));
        support.shift+=shift;
        const auto weight=std::clamp(margin/(2*feather),0.,1.);
        support.feathered_shift+=shift*weight*weight*(3.-2.*weight);
    }
    return support;
}

void write_floor_plane(const std::filesystem::path &path,const NadirFrame &chart,double scale,const Registration &fit) {
    std::ofstream plane(path);
    plane.imbue(std::locale::classic());
    plane<<std::setprecision(17);
    for (const auto ray:{chart.forward,chart.right,chart.vertical})
        plane<<ray.x<<' '<<ray.y<<' '<<ray.z<<'\n';
    plane<<scale<<'\n';
    for (const auto coefficient:fit.fixed_to_donor.val)
        plane<<coefficient<<' ';
    plane<<'\n'<<fit.support_hull.size()<<'\n';
    for (const auto p:fit.support_hull)
        plane<<p.x<<' '<<p.y<<'\n';
    plane.close();
    if (!plane)
        throw std::runtime_error("Could not save the floor plane mapping");
}
struct FloorPlaneProposal {
    int degrees;
    std::size_t from,to,edges,holdout;
    double before,after,gain;
    std::string file;
};

std::set<SourcePair> previously_lost_pairs(const std::filesystem::path &path,std::size_t cameras) {
    if (path.empty())
        return {};
    std::ifstream stream(path);
    std::string line;
    if (!std::getline(stream,line) || line!="source,target,x,y,prior_pass,pass")
        throw std::runtime_error("Invalid original RGB holdout ledger for floor seam geometry");
    std::set<SourcePair> pairs;
    while (std::getline(stream,line)) {
        std::ranges::replace(line,',',' ');
        std::istringstream row(line);
        std::size_t a,b;
        double x,y;
        bool prior,kept;
        if (!(row>>a>>b>>x>>y>>prior>>kept) || !(row>>std::ws).eof() || a>=cameras || b>=cameras || a==b)
            throw std::runtime_error("Invalid source pair in floor seam holdout ledger");
        if (prior && !kept)
            pairs.emplace(std::minmax(a,b));
    }
    if (!stream.eof())
        throw std::runtime_error("Could not read original RGB holdout ledger");
    return pairs;
}

std::vector<FloorSeamChain> write_floor_plane_plan(const std::filesystem::path &path,std::span<const FloorPlaneProposal> proposals,
                           const std::set<SourcePair> &lost) {
    std::ofstream plan(path);
    plan.imbue(std::locale::classic());
    plan<<std::setprecision(12);
    const FloorPlaneProposal *seed=nullptr,*next=nullptr,*single=nullptr;
    std::vector<std::pair<const FloorPlaneProposal *,const FloorPlaneProposal *>> ranked;
    for (const auto &first:proposals) {
        if (first.before<=3.)
            continue;
        if (!single || std::tie(first.gain,first.edges,first.holdout)>
                       std::tie(single->gain,single->edges,single->holdout))
            single=&first;
        for (const auto &second:proposals) {
            if (second.degrees!=first.degrees || second.from!=first.to || second.to==first.from)
                continue;
            const SourcePair pair=std::minmax(second.from,second.to);
            const bool connects_lost=lost.size()==1 && lost.contains(pair);
            if (lost.empty() ? second.before<=3. : !connects_lost)
                continue;
            ranked.emplace_back(&first,&second);
        }
    }
    std::ranges::stable_sort(ranked,std::greater{},[](const auto &p){return p.first->gain+p.second->gain;});
    if (!ranked.empty())
        std::tie(seed,next)=ranked.front();
    else if (lost.empty())
        seed=single;
    const auto write=[&](const FloorPlaneProposal &p) {
        plan<<"{\"fixed\":"<<p.from<<",\"moving\":"<<p.to<<",\"supported_edges\":"<<p.edges
            <<",\"heldout_windows\":"<<p.holdout<<",\"before_px\":"<<p.before<<",\"after_px\":"<<p.after
            <<",\"angular_improvement_rad\":"<<p.gain<<",\"plane\":\""<<p.file<<"\"}";
    };
    plan<<"{\"status\":\""<<(next?"two_supported_seams":seed?"single_supported_seam":
                      lost.empty()?"no_verified_floor_displacement":"no_supported_chain_for_protected_source_pairs")<<"\"";
    if (seed) {
        plan<<",\"field_of_view\":"<<seed->degrees<<",\"seed\":";
        write(*seed);
        plan<<",\"continuation\":";
        if (next) write(*next); else plan<<"null";
    }
    plan<<",\"proposals\":"<<proposals.size()<<",\"previously_lost_pairs\":[";
    bool comma=false;
    for (const auto &[a,b]:lost) {
        if (comma) plan<<',';
        plan<<'['<<a<<','<<b<<']';
        comma=true;
    }
    plan<<"],\"requires_export_replay\":true}\n";
    plan.close();
    if (!plan)
        throw std::runtime_error("Could not save floor seam geometry plan");
    std::vector<FloorSeamChain> result;
    for (const auto &[a,b]:ranked)
        result.push_back({a->from,a->to,b->to,path.parent_path()/a->file,path.parent_path()/b->file,a->gain+b->gain});
    return result;
}
} // namespace

std::vector<FloorSeamChain> write_floor_seam_proposals(const RgbImage &owners,std::span<const std::uint8_t> rgba,
        std::span<const std::filesystem::path> originals,const std::filesystem::path &rig,
        const VerifiedHorizon &horizon,const std::filesystem::path &output,
        const std::filesystem::path &original_windows) {
    namespace fs=std::filesystem;
    const auto cameras=read_duplicate_audit_cameras(rig);
    if (!owners.height || owners.width!=2*owners.height || owners.pixels.size()!=3*owners.width*owners.height ||
        rgba.size()!=4*owners.width*owners.height || cameras.size()!=originals.size())
        throw std::invalid_argument("Floor seam geometry needs matching camera, ownership and RGBA rasters");
    auto chart=nadir_frame(horizon_down(horizon),true);
    if (!chart)
        throw std::invalid_argument("Invalid floor chart orientation");
    const auto lost=previously_lost_pairs(original_windows,cameras.size());
    std::vector<FloorPlaneProposal> proposals;
    if (!fs::create_directory(output))
        throw std::runtime_error("Floor seam geometry output already exists");
    std::ofstream records(output/"pairs.csv");
    records.imbue(std::locale::classic());
    records<<std::setprecision(12)
           <<"fov,from,to,phase_x,phase_y,actual_edges,supported_edges,mean_shift_px,training,holdout,pass,before_px,after_px,applied_shift_px,status,plane\n";
    for (const int degrees:{112,78}) {
        chart->view.horizontal_fov=degrees*std::numbers::pi/180.;
        const auto scale=2*std::tan(chart->view.horizontal_fov/2)/side;
        const auto seams=floor_chart_seams(*chart,scale,owners,rgba);
        for (const auto &[pair,edges]:seams) {
            const auto &[a,b]=pair;
            if (b>=cameras.size() || !cameras[a] || !cameras[b])
                throw std::invalid_argument("Floor seam refers to a camera missing from its rig");
            const auto first=project_floor_source(originals[a],*cameras[a],*chart,scale);
            const auto second=project_floor_source(originals[b],*cameras[b],*chart,scale);
            if (!first || !second)
                continue;
            cv::Mat binary(side,side,CV_8UC1,cv::Scalar(255)),distance,common(side,side,CV_8UC1);
            for (const auto &[p,q]:edges)
                binary.at<std::uint8_t>(p)=binary.at<std::uint8_t>(q)=0;
            cv::distanceTransform(binary,distance,cv::DIST_L2,cv::DIST_MASK_PRECISE);
            for (std::size_t p=0;p<first->coverage.size();++p)
                common.ptr<std::uint8_t>()[p]=255*(first->coverage[p]>=1. && second->coverage[p]>=1.);
            const auto overlap=cv::boundingRect(common);
            const auto radius=std::min(overlap.width,overlap.height)/2;
            for (const bool reverse:{false,true}) {
                const auto &fixed=reverse?*second:*first;
                const auto &moving=reverse?*first:*second;
                const auto from=reverse?b:a,to=reverse?a:b;
                for (const auto phase:{cv::Point{0,0},cv::Point{32,0},cv::Point{0,32},cv::Point{32,32}}) {
                    NadirRegistrationEvidence evidence;
                    const auto fit=radius>0 ? register_floor(fixed,moving,distance,radius,&evidence,phase) : std::nullopt;
                    const auto support=fit ? support_floor_seam(edges,*fit,fixed,moving) : FloorSeamSupport{};
                    records<<degrees<<','<<from<<','<<to<<','<<phase.x<<','<<phase.y<<','<<edges.size()<<','
                           <<support.edges<<','<<(support.edges?support.shift/support.edges:0.)<<','<<evidence.training<<','
                           <<evidence.validation<<','<<evidence.validated<<','<<(fit?fit->before:-1.)<<','
                           <<(fit?fit->after:-1.)<<','<<support.feathered_shift<<',';
                    if (fit && !fit->residual && support.edges) {
                        const auto name=std::to_string(degrees)+"-"+std::to_string(from)+"-"+std::to_string(to)+"-"+
                            std::to_string(phase.x)+"-"+std::to_string(phase.y)+".txt";
                        write_floor_plane(output/name,*chart,scale,*fit);
                        proposals.push_back({degrees,from,to,support.edges,evidence.validated,fit->before,fit->after,
                                             (fit->before-fit->after)*scale,name});
                        records<<"supported_plane,"<<name;
                    } else {
                        records<<(fit ? (fit->residual ? "nonplanar_residual" : "no_supported_export_edges")
                                      : (radius>0 ? evidence.decision : "no_original_overlap"))<<',';
                    }
                    records<<'\n';
                }
            }
        }
    }
    records.close();
    if (!records)
        throw std::runtime_error("Could not save the floor seam evidence");
    return write_floor_plane_plan(output/"plan.json",proposals,lost);
}

std::optional<RegisteredNadirView> register_nadir_view(std::span<const std::uint8_t> recorded,
        std::span<const std::uint8_t> display,const FloorPreviewGuide &guide,Direction3d down,
        bool fill_observed_gap,NadirRegistrationEvidence *evidence,bool align_to_verified_down,
        bool guard_floor_tone,bool native_floor_samples,bool cut_floor_grid) try {
    const auto w=guide.width,h=guide.height,area=w*h;
    if (recorded.size()!=4*area || display.size()!=4*area || guide.rgba.size()!=4*area)
        return {};
    const auto frame=nadir_frame(down,align_to_verified_down);
    if (!frame)
        return {};
    const auto chart=[&](std::span<const std::uint8_t> rgba){return render_spherical_view(w,h,rgba,frame->view);};
    const auto reference=chart(recorded),old_view=chart(display),donor=chart(guide.rgba);
    if (evidence) evidence->decision="floor_gap_not_bounded";
    const auto local_down=align_to_verified_down ? Direction3d{0,1,0} : down;
    const auto mask=fill_observed_gap ? observed_floor_gap(reference,local_down) : obstruction(reference,local_down);
    if (mask.empty())
        return {};
    cv::Mat outside,distance;
    cv::compare(mask,0,outside,cv::CMP_EQ);
    cv::distanceTransform(outside,distance,cv::DIST_L2,cv::DIST_MASK_PRECISE);
    const auto bounds=cv::boundingRect(mask);
    const auto registration=register_floor(reference,donor,fill_observed_gap ? distance : cv::Mat{},
                                           std::max(bounds.width,bounds.height),evidence);
    if (!registration)
        return {};
    if (evidence) evidence->decision="insufficient_observed_boundary_colour";
    const auto gain=match_floor_rgb(old_view,donor,*registration,distance);
    if (!gain)
        return {};
    cv::Mat donor_owner;
    if (fill_observed_gap)
        donor_owner=choose_captured_floor(old_view,donor,*registration,distance,*gain,
                                          std::max(bounds.width,bounds.height),evidence);
    const auto luminance=match_boundary_luminance(old_view,donor,*registration,*gain,donor_owner,evidence);
    const auto render=[&](const RgbImage *photo,NadirRegistrationEvidence *render_evidence)
        ->std::optional<RegisteredNadirView> {
        const auto linear=photo ? panorama::detail::native_fisheye::linear_table() : std::array<double,256>{};
        RegisteredNadirView result{{w,h,std::vector<std::uint8_t>(3*area)},std::vector<std::uint8_t>(area),
            registration->training,registration->validation,0,registration->before,registration->after,{},0};
        if (render_evidence) render_evidence->decision="floor_gap_escaped_verified_source_or_support_hull";
        result.coverage.resize(area);
        for (std::size_t p=0;p<area;++p) {
            std::copy_n(display.begin()+4*p,3,result.rgb.pixels.begin()+3*p);
            result.coverage[p]=display[4*p+3];
        }
        std::optional<FloorToneTrial> tone;
        if (!luminance.empty())
            tone.emplace(FloorToneTrial{result.rgb.pixels,std::vector<std::uint8_t>(area),std::vector<std::uint8_t>(area)});
        std::size_t lighter=0;
        for (std::size_t y=align_to_verified_down ? 0 : h/2;y<h;++y)
            for (std::size_t x=0;x<w;++x) {
                const auto p=y*w+x;
                const auto ray=equirectangular_direction({double(x),double(y)},w,h);
                const auto depth=align_to_verified_down ? scalar_product(ray,frame->forward) : ray.y;
                if (depth<.6)
                    continue;
                const double px=(align_to_verified_down ? scalar_product(ray,frame->right) : ray.x)/(depth*step)+middle;
                const double py=(align_to_verified_down ? scalar_product(ray,frame->vertical) : -ray.z)/(depth*step)+middle;
                const int qx=int(std::lround(px)),qy=int(std::lround(py));
                if (qx<0 || qx>=side || qy<0 || qy>=side)
                    continue;
                const double d=distance.at<float>(qy,qx);
                const bool cut=!donor_owner.empty() && donor_owner.at<std::uint8_t>(qy,qx)!=0;
                if (!cut && d>=feather)
                    continue;
                // The chart mask is sampled on a discrete grid. Include the
                // adjacent chart cell only when the original sphere is uncovered.
                const bool fill_boundary=fill_observed_gap && display[4*p+3]<255 && d<=1.f;
                const bool write_full=d==0. || fill_boundary;
                if (fill_observed_gap) {
                    if (cv::pointPolygonTest(registration->support_hull,{float(px),float(py)},false)<0.) {
                        if (write_full && display[4*p+3]<255)
                            return {};
                        continue;
                    }
                    if (display[4*p+3]<255 && !write_full)
                        continue;
                }
                const auto mapped=registration->map({px,py});
                if (!mapped)
                    return {};
                const auto u=(mapped->x-middle)*step,v=(mapped->y-middle)*step;
                const auto world_ray=align_to_verified_down
                    ? Direction3d{frame->forward.x+u*frame->right.x+v*frame->vertical.x,
                                  frame->forward.y+u*frame->right.y+v*frame->vertical.y,
                                  frame->forward.z+u*frame->right.z+v*frame->vertical.z}
                    : Direction3d{u,1.,-v};
                const auto source=equirectangular_coordinate(world_ray,w,h);
                const double sx=source.x,sy=std::clamp(source.y,0.,double(h-1));
                const auto ix=int(std::floor(sx)),iy=int(std::floor(sy));
                std::array<double,3> rgb{};
                bool covered=true;
                for (int dy=0;dy<2;++dy)
                    for (int dx=0;dx<2;++dx) {
                        const double weight=(dx ? sx-ix : 1.-(sx-ix))*(dy ? sy-iy : 1.-(sy-iy));
                        if (weight==0.) continue;
                        const auto b=std::size_t(iy+dy)*w+std::size_t((ix+dx+int(w))%int(w));
                        covered&=guide.rgba[4*b+3]==255;
                        for (unsigned c=0;c<3;++c)
                            rgb[c]+=weight*guide.rgba[4*b+c]*(*gain)[c];
                    }
                if (!covered) {
                    if (write_full) return {};
                    continue;
                }
                if (photo && (write_full || cut)) {
                    const auto point=guide.original->coordinate(*photo,world_ray);
                    if (point) {
                        const auto native=panorama::detail::native_fisheye::native_rgb(*photo,*point,linear);
                        for (std::size_t c=0;c<rgb.size();++c)
                            rgb[c]=255.*linear_to_srgb(std::clamp(native[c],0.,1.))*(*gain)[c];
                    }
                }
                if (write_full) {
                    ++result.fully_replaced;
                    result.holes_filled+=result.coverage[p]<255;
                    result.coverage[p]=255;
                    lighter+=rgb[0]+rgb[1]+rgb[2]>recorded[4*p]+recorded[4*p+1]+recorded[4*p+2];
                }
                auto adjusted=rgb;
                if (tone && (write_full || cut)) {
                    const double shift=luminance.at<float>(qy,qx);
                    bool clipped=false;
                    for (auto &channel:adjusted) {
                        const auto linear=srgb_to_linear(std::clamp(channel/255.,0.,1.))+shift;
                        clipped|=linear<0. || linear>1.;
                        channel=255.*linear_to_srgb(std::clamp(linear,0.,1.));
                    }
                    if (clipped)
                        adjusted=rgb;
                }
                const auto t=write_full || cut ? 1. : !donor_owner.empty() ? 0. : 1.-d/feather,weight=t*t*(3.-2.*t);
                const auto encode=[&](auto colour,std::vector<std::uint8_t> &pixels,
                                      std::vector<std::uint8_t> &mask) {
                    bool changed=false;
                    for (std::size_t c=0;c<3;++c) {
                        const auto code=cv::saturate_cast<std::uint8_t>(std::lerp(double(display[4*p+c]),colour[c],weight));
                        changed|=code!=display[4*p+c];
                        pixels[3*p+c]=code;
                    }
                    if (changed || result.coverage[p]!=display[4*p+3])
                        mask[p]=cv::saturate_cast<std::uint8_t>(std::max(1.,255*weight));
                };
                encode(rgb,result.rgb.pixels,result.floor);
                if (tone && weight>0.) {
                    tone->donor[p]=1;
                    encode(adjusted,tone->rgb,tone->floor);
                }
            }
        if (!result.fully_replaced ||
            (fill_observed_gap ? !result.holes_filled : 2*lighter<=result.fully_replaced))
            return {};
        if (tone) {
            auto accepted=verify_exported_floor_tone(*tone,result.rgb,recorded,render_evidence);
            if (!accepted && guard_floor_tone) {
                const auto edits=limit_floor_tone(*tone,result,recorded);
                accepted=edits && verify_exported_floor_tone(*tone,result.rgb,recorded,render_evidence);
                if (render_evidence) render_evidence->luminance_guarded_pixels=edits;
            }
            if (accepted) {
                result.rgb.pixels.swap(tone->rgb);
                result.floor.swap(tone->floor);
                if (render_evidence) render_evidence->luminance_applied=true;
            }
        }
        if (render_evidence) render_evidence->decision="accepted";
        return result;
    };

    const auto observe_final_boundary=[&](const RegisteredNadirView &result) {
        if (!evidence || !evidence->final_boundary)
            return;
        const auto donor_sample=[&](std::size_t p)->std::optional<std::array<double,3>> {
            const auto ray=equirectangular_direction({double(p%w),double(p/w)},w,h);
            const auto depth=align_to_verified_down ? scalar_product(ray,frame->forward) : ray.y;
            if (depth<.6)
                return {};
            const double x=(align_to_verified_down ? scalar_product(ray,frame->right) : ray.x)/(depth*step)+middle;
            const double y=(align_to_verified_down ? scalar_product(ray,frame->vertical) : -ray.z)/(depth*step)+middle;
            if (x<0. || y<0. || x>=side || y>=side ||
                (!registration->support_hull.empty() &&
                 cv::pointPolygonTest(registration->support_hull,{float(x),float(y)},false)<0.))
                return {};
            const auto mapped=registration->map({x,y});
            if (!mapped)
                return {};
            const auto u=(mapped->x-middle)*step,v=(mapped->y-middle)*step;
            const Direction3d direction{
                frame->forward.x+u*frame->right.x+v*frame->vertical.x,
                frame->forward.y+u*frame->right.y+v*frame->vertical.y,
                frame->forward.z+u*frame->right.z+v*frame->vertical.z
            };
            const auto source=equirectangular_coordinate(direction,w,h);
            const auto sy=std::clamp(source.y,0.,double(h-1));
            const int ix=int(std::floor(source.x)),iy=int(std::floor(sy));
            std::array<double,3> rgb{};
            for (int dy=0;dy<2;++dy)
                for (int dx=0;dx<2;++dx) {
                    const double weight=(dx ? source.x-ix : 1.-(source.x-ix))*(dy ? sy-iy : 1.-(sy-iy));
                    if (weight==0.)
                        continue;
                    const auto q=std::size_t(iy+dy)*w+std::size_t((ix+dx+int(w))%int(w));
                    if (guide.rgba[4*q+3]!=255)
                        return {};
                    for (std::size_t c=0;c<rgb.size();++c)
                        rgb[c]+=weight*guide.rgba[4*q+c]*(*gain)[c];
                }
            for (double &code:rgb)
                code=srgb_to_linear(cv::saturate_cast<std::uint8_t>(code)/255.);
            return rgb;
        };
        std::map<std::size_t,std::optional<std::array<double,3>>> cache;
        const auto sample=[&](std::size_t p) {
            if (const auto found=cache.find(p);found!=cache.end())
                return found->second;
            return cache.emplace(p,donor_sample(p)).first->second;
        };
        const auto add=[&](std::size_t p,std::size_t q) {
            const auto a=result.floor[p],b=result.floor[q];
            // Inspect where donor participation begins and where it becomes complete.
            // An edge with no feathering is recorded once.
            if (bool(a)==bool(b) && (a==255)==(b==255))
                return;
            RegisteredFloorBoundaryEdge edge{p,q,{}};
            const auto first=sample(p),second=sample(q);
            if (first && second) {
                std::array<double,3> gradient;
                for (std::size_t c=0;c<gradient.size();++c)
                    gradient[c]=(*first)[c]-(*second)[c];
                edge.donor_gradient=gradient;
            }
            evidence->final_boundary->push_back(edge);
        };
        for (std::size_t p=0;p<area;++p) {
            add(p,p-p%w+(p%w+1)%w);
            if (p+w<area)
                add(p,p+w);
        }
    };

    auto base=render(nullptr,evidence);
    if (!base)
        return {};
    if (!native_floor_samples || !guide.original) {
        observe_final_boundary(*base);
        return base;
    }
    const auto &source=*guide.original;
    const auto original=read_rgb8(source.path,maximum_resampling_source_pixels);
    if (rgb8_fingerprint(original,maximum_resampling_source_pixels)!=source.fingerprint)
        return {};
    const auto direct=render(&original,nullptr);
    const auto edits=direct ? blend_native_floor_samples(recorded,*direct,*base) : 0;
    if (evidence) evidence->native_sample_pixels=edits;
    if (cut_floor_grid && direct) {
        const auto native_table=panorama::detail::native_fisheye::linear_table();
        const auto original_sample=[&](std::size_t p)->std::optional<FloorColour> {
            if (recorded[4*p+3]!=255 || display[4*p+3]!=255)
                return {};
            const auto ray=equirectangular_direction({double(p%w),double(p/w)},w,h);
            const auto depth=align_to_verified_down ? scalar_product(ray,frame->forward) : ray.y;
            if (depth<.6)
                return {};
            const auto x=(align_to_verified_down ? scalar_product(ray,frame->right):ray.x)/(depth*step)+middle;
            const auto y=(align_to_verified_down ? scalar_product(ray,frame->vertical):-ray.z)/(depth*step)+middle;
            if (x<0. || y<0. || x>=side || y>=side ||
                cv::pointPolygonTest(registration->support_hull,{float(x),float(y)},false)<0.)
                return {};
            const auto mapped=registration->map({x,y});
            if (!mapped)
                return {};
            const auto u=(mapped->x-middle)*step,v=(mapped->y-middle)*step;
            const auto world_ray=align_to_verified_down
                ? Direction3d{frame->forward.x+u*frame->right.x+v*frame->vertical.x,
                              frame->forward.y+u*frame->right.y+v*frame->vertical.y,
                              frame->forward.z+u*frame->right.z+v*frame->vertical.z}
                : Direction3d{u,1.,-v};
            const auto coordinate=equirectangular_coordinate(world_ray,w,h);
            const auto sx=coordinate.x,sy=std::clamp(coordinate.y,0.,double(h-1));
            const int ix=int(std::floor(sx)),iy=int(std::floor(sy));
            for (int dy=0;dy<2;++dy)
                for (int dx=0;dx<2;++dx) {
                    const auto weight=(dx?sx-ix:1.-(sx-ix))*(dy?sy-iy:1.-(sy-iy));
                    if (weight==0.) continue;
                    const auto q=std::size_t(iy+dy)*w+std::size_t((ix+dx+int(w))%int(w));
                    if (guide.rgba[4*q+3]!=255) return {};
                }
            const auto point=source.coordinate(original,world_ray);
            if (!point) return {};
            const auto rgb=panorama::detail::native_fisheye::native_rgb(original,*point,native_table);
            FloorColour result;
            for (std::size_t c=0;c<3;++c)
                result[c]=cv::saturate_cast<std::uint8_t>(
                    255.*linear_to_srgb(std::clamp(rgb[c],0.,1.))*(*gain)[c]);
            return result;
        };
        auto audited=cut_registered_floor_grid(recorded,display,*base,original_sample);
        if (evidence) evidence->grid_cut=std::move(audited);
    }
    observe_final_boundary(*base);
    return base;
} catch (const cv::Exception &) {
    return {};
}

std::optional<AlignedFloorBase> align_floor_source_pair(std::span<const std::uint8_t> frozen,
        std::span<const std::uint8_t> display,const FloorContourSources &sources,Direction3d down,
        std::size_t w,std::size_t h,bool align_to_verified_down,FloorContourProjection *projection) try {
    const auto area=w*h;
    if (frozen.size()!=4*area || display.size()!=4*area || sources.original_owner.size()!=area ||
        sources.selected_owner.size()!=area || sources.rgba[0].size()!=4*area || sources.rgba[1].size()!=4*area ||
        (!align_to_verified_down && !(down.y>.85)))
        return {};

    std::array<std::size_t,2> selected{};
    for (std::size_t p=0;p<area;++p) {
        const auto s=sources.selected_owner[p];
        if (s && s!=sources.original_owner[p])
            ++selected[s-1];
    }
    if (selected[0]==selected[1])
        return {};
    const auto anchor=selected[1]>selected[0]?1u:0u;
    const auto moving=1-anchor;
    const auto yaw=std::atan2(down.x,down.z),pitch=-std::asin(std::clamp(down.y,-1.,1.));
    const Direction3d right{std::cos(yaw),0.,-std::sin(yaw)},
        vertical{std::sin(pitch)*std::sin(yaw),std::cos(pitch),std::sin(pitch)*std::cos(yaw)};
    const auto chart=[&](std::span<const std::uint8_t> rgba) {
        return render_spherical_view(w,h,rgba,{side,side,yaw,pitch,fov});
    };
    const auto world=[&](cv::Point2d p) {
        const auto u=(p.x-middle)*step,v=(p.y-middle)*step;
        return Direction3d{down.x+u*right.x+v*vertical.x,down.y+v*vertical.y,down.z+u*right.z+v*vertical.z};
    };
    const auto dot=[](Direction3d a,Direction3d b){return a.x*b.x+a.y*b.y+a.z*b.z;};
    const auto base=chart(frozen),reference=chart(sources.rgba[anchor]),other=chart(sources.rgba[moving]);
    const auto hole=observed_floor_gap(base,{0,1,0});
    if (hole.empty())
        return {};
    cv::Mat labels(side,side,CV_8UC1),seam(side,side,CV_8UC1,cv::Scalar(255)),distance;
    for(int y=0;y<side;++y)
        for(int x=0;x<side;++x) {
            const auto p=equirectangular_coordinate(world({double(x),double(y)}),w,h);
            const auto row=std::size_t(std::clamp(std::lround(p.y),0L,long(h-1)));
            const auto col=std::size_t((std::lround(p.x)+long(w))%long(w));
            labels.at<std::uint8_t>(y,x)=sources.original_owner[row*w+col];
        }
    std::size_t crossings=0;
    for(int y=0;y<side-1;++y)
        for(int x=0;x<side-1;++x) {
            const cv::Point p(x,y);
            const auto a=labels.at<std::uint8_t>(p);
            if (!a)
                continue;
            for(const auto q:{p+cv::Point(1,0),p+cv::Point(0,1)}) {
                const auto b=labels.at<std::uint8_t>(q);
                if(b && a!=b) {
                    seam.at<std::uint8_t>(p)=seam.at<std::uint8_t>(q)=0;
                    ++crossings;
                }
            }
        }
    if (!crossings)
        return {};
    cv::distanceTransform(seam,distance,cv::DIST_L2,cv::DIST_MASK_PRECISE);
    const auto bounds=cv::boundingRect(hole);
    NadirRegistrationEvidence evidence;
    const auto registration=register_floor(reference,other,distance,std::max(bounds.width,bounds.height),&evidence);
    if (!registration || registration->residual)
        return {};

    const auto displacement=[&](cv::Point2d p,double width)->std::optional<cv::Point2d> {
        const auto edge=cv::pointPolygonTest(registration->support_hull,cv::Point2f(p),true);
        if(edge<=0.)
            return p;
        const auto mapped=registration->map(p);
        if(!mapped)
            return {};
        const auto t=std::min(1.,edge/width);
        return p+(*mapped-p)*(t*t*(3.-2.*t));
    };
    const auto support=cv::boundingRect(registration->support_hull);
    const auto nonfolding=[&](double width) {
        for (int y=support.y;y<support.y+support.height;++y)
            for (int x=support.x;x<support.x+support.width;++x) {
                const cv::Point2d p(x,y);
                const auto u=displacement(p,width),v=displacement(p+cv::Point2d(1,0),width),
                           t=displacement(p+cv::Point2d(0,1),width);
                if(!u || !v || !t || (*v-*u).cross(*t-*u)<=0.)
                    return false;
            }
        return true;
    };
    // Begin with the two-sided width of the registration window. A wider
    // transition is required if the measured map would otherwise fold.
    double taper=24.;
    for (;taper<=side && !nonfolding(taper);taper*=2.) {}
    if (taper>side)
        return {};

    AlignedFloorBase output{std::vector<std::uint8_t>(display.begin(),display.end()),0,evidence.validation,
        evidence.validated,registration->before,registration->after,taper};
    constexpr double chroma_limit=NativeBlendConfig{}.maximum_colour_difference;
    const auto &input=sources.rgba[moving],&fixed=sources.rgba[anchor];
    if(projection) {
        projection->moving=moving;
        projection->warped_rgba=input;
    }
    for (std::size_t p=0;p<area;++p) {
        if (display[4*p+3]!=255 || (!projection && sources.selected_owner[p]!=moving+1))
            continue;
        const auto ray=equirectangular_direction({double(p%w),double(p/w)},w,h);
        const auto depth=dot(ray,down);
        if (depth<=0.)
            continue;
        const cv::Point2f point{float(dot(ray,right)/(depth*step)+middle),
                                float(dot(ray,vertical)/(depth*step)+middle)};
        if (cv::pointPolygonTest(registration->support_hull,point,false)<=0.)
            continue;
        const auto adjusted=displacement(point,taper);
        if (!adjusted)
            continue;
        const auto q=equirectangular_coordinate(world(*adjusted),w,h);
        const auto x=long(std::floor(q.x)),y=long(std::floor(q.y));
        std::array<double,3> predicted{};
        bool acquired=true;
        for(int j=0;j<2;++j)
            for (int i=0;i<2;++i) {
                const auto col=std::size_t((x+i+long(w))%long(w)),row=std::size_t(std::clamp(y+j,0L,long(h-1)));
                const auto pos=4*(row*w+col);
                const auto weight=(i?q.x-x:1.+x-q.x)*(j?q.y-y:1.+y-q.y);
                acquired &= input[pos+3]==255;
                for(std::size_t c=0;c<predicted.size();++c)
                    predicted[c]+=weight*srgb_to_linear(input[pos+c]/255.);
            }
        if (!acquired)
            continue;
        if (fixed[4*p+3]==255) {
            std::array<double,3> residual{};
            for(std::size_t c=0;c<residual.size();++c)
                residual[c]=predicted[c]-srgb_to_linear(fixed[4*p+c]/255.);
            const auto [lo,hi]=std::minmax_element(residual.begin(),residual.end());
            if (*hi-*lo>chroma_limit)
                continue;
        }
        if(projection) {
            for(std::size_t c=0;c<predicted.size();++c)
                projection->warped_rgba[4*p+c]=std::uint8_t(std::lround(255*linear_to_srgb(predicted[c])));
            projection->warped_rgba[4*p+3]=255;
        }
        if(sources.selected_owner[p]!=moving+1)
            continue;
        for(std::size_t c=0;c<predicted.size();++c)
            output.rgba[4*p+c]=std::uint8_t(std::lround(255*linear_to_srgb(predicted[c])));
        ++output.pixels;
    }
    if (!output.pixels)
        return {};
    return output;
} catch (const cv::Exception &) {
    return {};
}
RgbImage make_nadir_review_mask(std::size_t width,std::size_t height,Direction3d down) {
    const auto area=checked_area(width,height);
    RgbImage review{width,height,std::vector<std::uint8_t>(3*area)};
    const auto threshold=std::cos(nadir_review_radius_degrees*std::numbers::pi/180.);
    for (std::size_t i=0;i<area;++i) {
        const auto ray=equirectangular_direction({double(i%width),double(i/width)},width,height);
        if (ray.x*down.x+ray.y*down.y+ray.z*down.z>=threshold)
            std::fill_n(review.pixels.begin()+3*i,3,255);
    }
    return review;
}

Direction3d horizon_down(const VerifiedHorizon &orientation) {
    constexpr auto rad=std::numbers::pi/180.;
    const auto pitch=orientation.pitch*rad,roll=orientation.roll*rad;
    return {std::sin(roll),std::cos(roll)*std::cos(pitch),-std::cos(roll)*std::sin(pitch)};
}

namespace {
enum class HorizonSeed { estimated, nominal, signed_polar_depth };
std::optional<VerifiedHorizon> verify_horizon_from_axis(std::span<const std::uint8_t> rgba,
        std::size_t width,std::size_t height,Direction3d down,bool align_sampling_charts,
        HorizonSeed seed_kind,bool use_covered_headings=false) try {
    const bool require_bidirectional_refinement=seed_kind!=HorizonSeed::estimated;
    constexpr double rad=std::numbers::pi/180.;
    const auto norm=std::hypot(down.x,down.y,down.z);
    if (!std::isfinite(norm) || norm<=0.)
        return {};
    cv::Vec3d axis{down.x/norm,down.y/norm,down.z/norm};
    const auto tilt=std::acos(std::clamp(axis[1],-1.,1.));
    if ((!require_bidirectional_refinement && tilt<.5*rad) || (!align_sampling_charts && tilt>45*rad))
        return {};

    // Camera positions propose the axis. Architectural lines, which were
    // not used to select that axis, decide whether the browser should use it.
    constexpr int width_chart=840,height_chart=620;
    constexpr double fov_chart=68*rad;
    const auto segment_tilt=align_sampling_charts ? 16*rad : std::min(45*rad,tilt+16*rad);
    const cv::Vec3d seed=std::abs(axis[2])<.9 ? cv::Vec3d{0.,0.,1.} : cv::Vec3d{1.,0.,0.};
    const auto tangent=cv::normalize(seed-axis.dot(seed)*axis),perpendicular=axis.cross(tangent);
    const double pixel=2*std::tan(fov_chart/2)/width_chart;
    const auto lsd=cv::createLineSegmentDetector(cv::LSD_REFINE_STD);
    const auto incidence=[](cv::Vec3d plane,cv::Vec3d vertical) {
        return std::asin(std::clamp(std::abs(plane.dot(vertical)),0.,1.));
    };
    std::size_t improved_directions=0,measured=0,before_inliers=0,after_inliers=0;
    double before_loss=0.,after_loss=0.;
    std::array<std::vector<cv::Vec3d>,12> line_planes;
    // A cyclic shift changes the chart origin and the camera longitude together.
    // Using the exact sphere columns keeps the measurement tied to the same rays.
    double support_phase = 0.;
    if (use_covered_headings && axis[1]>0.) {
        if (!width || !height || width > rgba.size()/4/height)
            return {};
        cv::Vec2d moment{};
        std::size_t acquired=0;
        for (std::size_t x=0;x<width;++x) {
            const auto longitude=2.*std::numbers::pi*((x+.5)/width-.5);
            const auto sin_lon=std::sin(longitude),cos_lon=std::cos(longitude);
            const auto latitude=std::atan2(axis[0]*sin_lon+axis[2]*cos_lon,axis[1]);
            const auto y=std::lround((.5-latitude/std::numbers::pi)*height-.5);
            if (y<0 || y>=long(height) || rgba[4*(std::size_t(y)*width+x)+3]!=255)
                continue;
            const auto cos_lat=std::cos(latitude);
            const cv::Vec3d ray(cos_lat*sin_lon,-std::sin(latitude),cos_lat*cos_lon);
            moment+=cv::Vec2d(ray.dot(tangent),ray.dot(perpendicular));
            ++acquired;
        }
        if (acquired && acquired<width && cv::norm(moment)>1.e-8)
            support_phase=std::atan2(moment[1],moment[0]);
    }
    for (int heading=0;heading<360;heading+=30) {
        const auto yaw=heading*rad+support_phase;
        SphericalViewConfig view{width_chart,height_chart,yaw,0.,fov_chart};
        cv::Vec3d forward{std::sin(yaw),0.,std::cos(yaw)},right{std::cos(yaw),0.,-std::sin(yaw)},vertical{0.,1.,0.};
        if (align_sampling_charts) {
            forward=std::cos(yaw)*tangent+std::sin(yaw)*perpendicular;
            right=axis.cross(forward);
            vertical=axis;
            view.yaw=std::atan2(forward[0],forward[2]);
            view.pitch=std::atan2(-forward[1],std::hypot(forward[0],forward[2]));
            const cv::Vec3d straight_right{std::cos(view.yaw),0.,-std::sin(view.yaw)};
            const cv::Vec3d straight_down{std::sin(view.pitch)*std::sin(view.yaw),std::cos(view.pitch),
                                          std::sin(view.pitch)*std::cos(view.yaw)};
            view.roll=std::atan2(axis.dot(straight_right),axis.dot(straight_down));
        }
        const auto chart=render_spherical_view(width,height,rgba,view);
        cv::Mat rgb(height_chart,width_chart,CV_8UC3,const_cast<std::uint8_t *>(chart.rgb.pixels.data()));
        cv::Mat gray;
        cv::cvtColor(rgb,gray,cv::COLOR_RGB2GRAY);
        std::vector<cv::Vec4f> lines;
        lsd->detect(gray,lines);
        std::ranges::sort(lines,[](const auto &a,const auto &b) {
            return std::abs(a[3]-a[1])>std::abs(b[3]-b[1]);
        });
        const auto direction=[&](double x,double y) {
            const auto u=(x+.5-width_chart*.5)*pixel,v=(y+.5-height_chart*.5)*pixel;
            if (align_sampling_charts)
                return forward+u*right+v*vertical;
            return cv::Vec3d{std::sin(yaw)+u*std::cos(yaw),v,std::cos(yaw)-u*std::sin(yaw)};
        };
        const auto covered=[&](cv::Point2f p) {
            const int x=int(std::lround(p.x)),y=int(std::lround(p.y));
            return x>=0 && x<width_chart && y>=0 && y<height_chart &&
                chart.coverage[std::size_t(y)*width_chart+x]>.99;
        };
        std::vector<cv::Point2f> sampled;
        double before_direction=0.,after_direction=0.;
        for (const auto &line:lines) {
            const cv::Point2f start(line[0],line[1]),end(line[2],line[3]),middle=(start+end)*.5f;
            const auto delta=end-start;
            if (std::abs(delta.y)<34 || std::abs(delta.x)>std::tan(segment_tilt)*std::abs(delta.y) ||
                std::abs(std::atan((middle.x+.5-width_chart*.5)*pixel))>13*rad ||
                !covered(start) || !covered(middle) || !covered(end) ||
                std::ranges::any_of(sampled,[&](const auto &p){return cv::norm(p-middle)<28;}))
                continue;
            auto plane=direction(start.x,start.y).cross(direction(end.x,end.y));
            plane/=cv::norm(plane);
            if (align_sampling_charts)
                line_planes[heading/30].push_back(plane);
            const auto original=incidence(plane,{0,1,0}),adjusted=incidence(plane,axis);
            before_inliers+=original<=1.5*rad;
            after_inliers+=adjusted<=1.5*rad;
            before_direction+=std::min(original,4*rad);
            after_direction+=std::min(adjusted,4*rad);
            sampled.push_back(middle);
        }
        measured+=sampled.size();
        improved_directions+=after_direction<before_direction;
        before_loss+=before_direction;
        after_loss+=after_direction;
    }
    std::size_t heldout_before=0,heldout_after=0;
    std::optional<VerifiedPolarAxis> retained_polar_axis;
    if (align_sampling_charts) {
        struct Score {
            std::size_t directions=0,support=0;
            double loss=0.;
            auto order() const {return std::tuple{directions,support,-loss};}
        };
        const auto score=[&](cv::Vec3d candidate,std::size_t fold) {
            Score out;
            for (std::size_t i=fold;i<line_planes.size();i+=2) {
                const auto count=out.support;
                for (auto plane:line_planes[i]) {
                    const auto error=incidence(plane,candidate);
                    out.support+=error<=1.5*rad;
                    out.loss+=std::min(error,4*rad);
                }
                out.directions+=out.support>count;
            }
            return out;
        };
        if (seed_kind==HorizonSeed::signed_polar_depth) {
            // Sign comes from original-camera parallax, not from these lines.
            // Each disjoint fold must independently support the unchanged axis.
            VerifiedPolarAxis evidence;
            const cv::Vec3d nominal{0.,1.,0.};
            constexpr std::array<std::size_t,2> folds{0,1};
            if (std::ranges::all_of(folds,[&](std::size_t fold) {
                    const auto before=score(nominal,fold),after=score(axis,fold);
                    evidence.directions[fold]=after.directions;
                    evidence.before[fold]=before.support;
                    evidence.after[fold]=after.support;
                    return after.directions>=3 && after.support>before.support && after.loss<before.loss;
                }))
                retained_polar_axis=evidence;
        }
        const auto propose=[&](std::size_t fold) {
            std::vector<std::pair<std::size_t,cv::Vec3d>> training;
            for (std::size_t slot=fold;slot<line_planes.size();slot+=2)
                for (const auto &plane:line_planes[slot])
                    training.emplace_back(slot,plane);
            auto proposed=axis;
            auto best=score(axis,fold);
            const auto consider=[&](cv::Vec3d candidate) {
                const auto length=cv::norm(candidate);
                if (length<1e-12)
                    return;
                candidate/=length;
                if (candidate.dot(axis)<0)
                    candidate=-candidate;
                if (candidate.dot(axis)<std::cos(segment_tilt))
                    return;
                const auto candidate_score=score(candidate,fold);
                if (candidate_score.order()>best.order()) {
                    proposed=candidate;
                    best=candidate_score;
                }
            };
            // Intersections from separate headings whose central strips do not overlap.
            for (std::size_t i=0;i<training.size();++i)
                for (std::size_t j=i+1;j<training.size();++j) {
                    const auto candidate=training[i].second.cross(training[j].second);
                    if (training[i].first!=training[j].first && cv::norm(candidate)>.25)
                        consider(candidate);
                }
            return std::pair{proposed,best};
        };
        const auto [proposed,best]=propose(0);
        if (best.directions>=3) {
            const auto prior_check=score(axis,1),proposal_check=score(proposed,1);
            if (proposal_check.directions>=3 && proposal_check.support>prior_check.support &&
                proposal_check.loss<prior_check.loss) {
                bool agrees=true;
                if (require_bidirectional_refinement) {
                    // Both groups must find and independently confirm the correction.
                    const auto [reverse,reverse_fit]=propose(1);
                    const auto reverse_check=score(reverse,0),nominal_check=score(axis,0);
                    agrees=proposed.dot(axis)<=std::cos(.5*rad) && reverse_fit.directions>=3 &&
                        reverse.dot(proposed)>=std::cos(1.5*rad) && reverse_check.directions>=3 &&
                        reverse_check.support>nominal_check.support && reverse_check.loss<nominal_check.loss;
                }
                if (!agrees && !retained_polar_axis)
                    return {};
                if (agrees) {
                    retained_polar_axis.reset();
                    axis=proposed;
                    heldout_before=prior_check.support;
                    heldout_after=proposal_check.support;
                    after_inliers=0;
                    after_loss=0.;
                    improved_directions=0;
                    for (const auto &heading:line_planes) {
                        double initial=0.,updated=0.;
                        for (auto plane:heading) {
                            const auto residual=incidence(plane,axis);
                            after_inliers+=residual<=1.5*rad;
                            initial+=std::min(incidence(plane,{0,1,0}),4*rad);
                            updated+=std::min(residual,4*rad);
                        }
                        after_loss+=updated;
                        improved_directions+=updated<initial;
                    }
                }
            }
        }
    }
    if (require_bidirectional_refinement && !heldout_after && !retained_polar_axis)
        return {};
    if (improved_directions<3 || after_inliers<=before_inliers || after_loss>=before_loss)
        return {};
    // Pannellum rotates its physical pole in panorama coordinates. In the
    // C++ projection the Y axis points down and the Z axis points forward.
    return VerifiedHorizon{std::atan2(-axis[2],axis[1])/rad,std::asin(axis[0])/rad,
        std::acos(std::clamp(axis[1],-1.,1.))/rad,measured,improved_directions,before_inliers,after_inliers,
        heldout_before,heldout_after,retained_polar_axis};
} catch (const cv::Exception &) {
    return {};
}
} // namespace

std::optional<VerifiedHorizon> verify_horizon(std::span<const std::uint8_t> rgba,
        std::size_t width,std::size_t height,Direction3d down,bool align_sampling_charts) {
    return verify_horizon_from_axis(rgba,width,height,down,align_sampling_charts,HorizonSeed::estimated);
}

std::optional<VerifiedHorizon> verify_horizon_in_covered_headings(std::span<const std::uint8_t> rgba,
        std::size_t width,std::size_t height,Direction3d down) {
    return verify_horizon_from_axis(rgba,width,height,down,true,HorizonSeed::estimated,true);
}

std::optional<VerifiedHorizon> verify_nominal_line_horizon(std::span<const std::uint8_t> rgba,
        std::size_t width,std::size_t height) {
    return verify_horizon_from_axis(rgba,width,height,{0,1,0},true,HorizonSeed::nominal);
}

std::optional<VerifiedHorizon> verify_partial_ring_line_horizon(std::span<const std::uint8_t> rgba,
        std::size_t width,std::size_t height,Direction3d ring_down) {
    return verify_horizon_from_axis(rgba,width,height,ring_down,true,HorizonSeed::signed_polar_depth);
}

} // namespace panorama::fisheye_cli
