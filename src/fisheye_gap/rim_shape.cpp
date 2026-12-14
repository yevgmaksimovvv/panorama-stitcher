#include "rim_shape.hpp"
#include "median9.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>
#include <opencv2/imgproc.hpp>
#include <nlohmann/json.hpp>

namespace missing {
namespace {
template<class Pixel> int peak(Pixel p) {
    return std::max({int(p[0]),int(p[1]),int(p[2])});
}

struct Residual {
    std::array<std::size_t,256> histogram{};
    std::size_t count=0;
    double sum=0.;
    void add(int v) {
        ++histogram.at(v);
        ++count;
        sum+=v*v;
    }
    int p90() const {
        if (!count) throw std::invalid_argument("No samples for peak error");
        std::size_t k=(count-1)*9/10;
        for (std::size_t i=0;i<histogram.size();++i) {
            if (k<histogram[i]) return int(i);
            k-=histogram[i];
        }
        throw std::logic_error("Invalid peak histogram");
    }
    double rms() const { return std::sqrt(sum/count); }
};

cv::Point neighbour(cv::Size size,cv::Point p) {
    // Crossing a pole reflects the row and shifts longitude by half a turn.
    if (p.y<0 || p.y>=size.height) {
        p.y=p.y<0?-1-p.y:2*size.height-1-p.y;
        p.x+=size.width/2;
    }
    p.x=(p.x+size.width)%size.width;
    return p;
}

cv::Mat depth(const cv::Mat& mask) {
    // This guard is only a feather width, not an estimate of spherical area.
    const int guard=std::max(1,mask.rows/4);
    cv::Mat band(mask.rows+2*guard,mask.cols+2*guard,CV_8U);
    for (int y=0;y<band.rows;++y) {
        auto* row=band.ptr<uchar>(y);
        auto p=neighbour(mask.size(),{-guard,y-guard});
        const auto* src=mask.ptr<uchar>(p.y);
        for (int x=0;x<band.cols;++x) {
            row[x]=src[p.x];
            if (++p.x==mask.cols)p.x=0;
        }
    }
    cv::Mat dist;
    cv::distanceTransform(band,dist,cv::DIST_L2,cv::DIST_MASK_PRECISE);
    return dist(cv::Rect(guard,guard,mask.cols,mask.rows)).clone();
}

struct GradientAgreement {
    double dot=0.,signal=0.,estimate=0.;
    std::size_t count=0;
    void add(int a,int b) {
        dot+=a*b;
        signal+=a*a;
        estimate+=b*b;
        ++count;
    }
    double similarity() const {
        return signal>0. && estimate>0. ? dot/std::sqrt(signal*estimate) : 0.;
    }
};
} // namespace

double measuredPeakNoise(const cv::Mat& wanted,const cv::Mat& estimated,const cv::Mat& holdout) {
    if (wanted.type()!=CV_8UC3 || wanted.type()!=estimated.type() || holdout.type()!=CV_8U ||
        wanted.size()!=estimated.size() || wanted.size()!=holdout.size())
        throw std::invalid_argument("Invalid held rim appearance");
    Residual differences;
    for (int y=0;y<wanted.rows;++y)
        for (int x=0;x<wanted.cols;++x)
            if (holdout.at<uchar>(y,x))
                differences.add(std::abs(peak(wanted.at<cv::Vec3b>(y,x))-peak(estimated.at<cv::Vec3b>(y,x))));
    return differences.p90();
}

RimShapeResult proposeRimShape(const cv::Mat& measured,const cv::Mat& prior,
                              const cv::Mat& wider,const cv::Mat& component,
                              double heldoutNoise,nlohmann::json& evidence) {
    const auto size=measured.size();
    if (size.width!=2*size.height || size.height<4 || measured.type()!=CV_8UC4 ||
        prior.type()!=CV_8UC4 || wider.type()!=CV_8UC4 || component.type()!=CV_8U ||
        prior.size()!=size || wider.size()!=size || component.size()!=size ||
        !std::isfinite(heldoutNoise) || heldoutNoise<0. || heldoutNoise>255.)
        throw std::invalid_argument("Invalid optical-shape layer or holdout");
    auto reject=[&](const char* reason){
        evidence["status"]=reason;
        return RimShapeResult{};
    };
    cv::Mat rim=cv::Mat::zeros(size,CV_8U);
    Residual before,after;
    std::vector<cv::Point> points;
    cv::findNonZero(component,points);
    if (points.empty()) return reject("no_component");
    for (const auto p:points) {
        const auto sample=measured.at<cv::Vec4b>(p);
        if (component.at<uchar>(p)!=255 || prior.at<cv::Vec4b>(p)[3]!=255 ||
            wider.at<cv::Vec4b>(p)[3]!=255 || (sample[3]!=0 && sample[3]!=255))
            throw std::invalid_argument("Incomplete component input");
        if (!sample[3]) continue;
        rim.at<uchar>(p)=255;
        const int known=peak(sample);
        before.add(std::max(0,known-peak(prior.at<cv::Vec4b>(p))));
        after.add(std::max(0,known-peak(wider.at<cv::Vec4b>(p))));
    }
    if (!before.count || before.count==points.size()) return reject("need_gap_and_recorded_margin");
    evidence.update({{"margin_pixels",before.count},{"collar_p90",heldoutNoise},
                     {"prior_deficit_p90",before.p90()},{"wider_deficit_p90",after.p90()},
                     {"prior_deficit_rms",before.rms()},{"wider_deficit_rms",after.rms()}});
    if (before.p90()<=heldoutNoise || after.p90()>=before.p90() || after.rms()>=before.rms())
        return reject("no_repeatable_peak_deficit");

    const auto rimDepth=depth(rim);
    std::vector<float> depths;
    depths.reserve(before.count);
    for (const auto p:points) if (rim.at<uchar>(p)) depths.push_back(rimDepth.at<float>(p));
    auto middle=depths.begin()+depths.size()/2;
    std::nth_element(depths.begin(),middle,depths.end());
    const auto scale=std::max(1.,double(*middle));
    const auto interior=depth(component);
    auto hypothesis=prior.clone();
    cv::Mat changed=cv::Mat::zeros(size,CV_8U);
    std::size_t locked=0;
    // A brighter recorded channel contradicts an invented dark silhouette.
    // This is a one-sided appearance cue, not a radiometric calibration.
    const auto guide=[&](cv::Point p){
        auto v=peak(wider.at<cv::Vec4b>(p));
        if (rim.at<uchar>(p)) v=std::max(v,peak(measured.at<cv::Vec4b>(p)));
        return static_cast<uchar>(v);
    };
    for (const auto p:points) {
        const auto distance=interior.at<float>(p);
        if (distance<=1.) {++locked;continue;}
        std::array<std::uint8_t,9> window{};
        int k=0;
        for (int dy=-1;dy<=1;++dy)
            for (int dx=-1;dx<=1;++dx)
                window[k++]=guide(neighbour(size,p+cv::Point(dx,dy)));
        const auto& b=wider.at<cv::Vec4b>(p);
        const int lift=int(panorama::vendor::opencv_median::median9(window))-peak(b);
        auto t=std::clamp((distance-1.)/scale,0.,1.);
        t*=t*(3.-2.*t);
        auto& current=hypothesis.at<cv::Vec4b>(p);
        for (int i=0;i<3;++i) {
            const auto v=cv::saturate_cast<uchar>(int(b[i])+lift);
            current[i]=cv::saturate_cast<uchar>((1.-t)*current[i]+t*v);
        }
        if (current!=prior.at<cv::Vec4b>(p))changed.at<uchar>(p)=255;
    }
    // Require improvement on the actual recorded margin, not the invisible
    // interior. Derivatives only use pairs of recorded neighbours.
    GradientAgreement a,b;
    Residual revised;
    for (const auto p:points) {
        if (!rim.at<uchar>(p)) continue;
        revised.add(std::max(0,peak(measured.at<cv::Vec4b>(p))-peak(hypothesis.at<cv::Vec4b>(p))));
        for (const auto delta:{cv::Point(1,0),cv::Point(0,1)}) {
            const auto lo=neighbour(size,p-delta),hi=neighbour(size,p+delta);
            if (!rim.at<uchar>(lo)||!rim.at<uchar>(hi)) continue;
            const auto diff=[&](const cv::Mat& img){
                return peak(img.at<cv::Vec4b>(hi))-peak(img.at<cv::Vec4b>(lo));
            };
            const int gradient=diff(measured);
            a.add(gradient,diff(prior));
            b.add(gradient,diff(hypothesis));
        }
    }
    evidence.update({{"first_ring_locked",locked},{"changed_pixels",cv::countNonZero(changed)},
                     {"gradient_samples",a.count},{"prior_correlation",a.similarity()},
                     {"candidate_correlation",b.similarity()},{"corrected_deficit_p90",revised.p90()},
                     {"corrected_deficit_rms",revised.rms()}});
    if (!locked || !a.count || b.similarity()<=std::max(0.,a.similarity()) ||
        revised.p90()>after.p90() || revised.rms()>=after.rms())
        return reject("unconfirmed_recorded_contour");
    evidence["status"]="synthetic_review_only";
    return {hypothesis,changed};
}
} // namespace missing
