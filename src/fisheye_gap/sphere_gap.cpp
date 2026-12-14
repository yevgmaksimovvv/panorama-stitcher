#include "sphere_gap.hpp"

#include "panorama/rotation_camera.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <optional>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace missing {
namespace {
constexpr double degrees=180./std::numbers::pi;

cv::Vec3d rayAt(cv::Point pixel,cv::Size size) {
    const auto d=panorama::equirectangular_direction({double(pixel.x),double(pixel.y)},size.width,size.height);
    return {d.x,d.y,d.z};
}

panorama::Direction3d direction(cv::Vec3d ray) {
    const auto s=cv::norm(ray);
    return {ray[0]/s,ray[1]/s,ray[2]/s};
}

cv::Vec3d heading(double yaw,double pitch) {
    const auto value=panorama::angles_direction({yaw/degrees,pitch/degrees});
    return {value.x,value.y,value.z};
}

double angle(cv::Vec3d a,cv::Vec3d b) {
    return degrees*std::acos(std::clamp(a.dot(b),-1.,1.));
}

cv::Point wrap(cv::Point pixel,cv::Size size) {
    if (pixel.y<0) { pixel.y=-pixel.y-1; pixel.x+=size.width/2; }
    if (pixel.y>=size.height) { pixel.y=2*size.height-pixel.y-1; pixel.x+=size.width/2; }
    pixel.x=(pixel.x%size.width+size.width)%size.width;
    return pixel;
}

struct Basis {
    cv::Vec3d forward,right,up;
    explicit Basis(cv::Vec3d axis) : forward(axis) {
        right=cv::Vec3d(0,1,0).cross(forward);
        if (cv::norm(right)<1.e-6) right={1,0,0};
        right/=cv::norm(right);
        up=right.cross(forward);
    }

    cv::Point2d project(cv::Vec3d ray) const {
        const auto depth=forward.dot(ray);
        return {right.dot(ray)/depth,up.dot(ray)/depth};
    }
    panorama::Direction3d lift(double u,double v) const {return direction(forward+right*u+up*v);}
};

double boundaryChroma(const cv::Mat& image,const cv::Mat& known,double chartStep,double region) {
    cv::Mat lab,distance;
    cv::cvtColor(image,lab,cv::COLOR_BGR2Lab);
    cv::distanceTransform(known,distance,cv::DIST_L2,cv::DIST_MASK_PRECISE);
    std::array<std::vector<std::uint8_t>,2> near,outer;
    const cv::Point2d center((image.cols-1)*.5,(image.rows-1)*.5);
    for (int y=0;y<image.rows;++y) for (int x=0;x<image.cols;++x) {
        const auto angle=degrees*std::atan(distance.at<float>(y,x)*chartStep);
        const auto fromCenter=cv::norm(cv::Point2d(x,y)-center)*chartStep;
        if (fromCenter>region) continue;
        auto* bin=angle>0. && angle<=.65?&near:angle>=1.3 && angle<=2.6?&outer:nullptr;
        if (!bin) continue;
        const auto sample=lab.at<cv::Vec3b>(y,x);
        (*bin)[0].push_back(sample[1]);
        (*bin)[1].push_back(sample[2]);
    }
    if (near[0].size()<24 || outer[0].size()<24) return -1.;
    const auto median=[](auto& values) {
        const auto mid=values.begin()+values.size()/2;
        std::nth_element(values.begin(),mid,values.end());
        return double(*mid);
    };
    return std::hypot(median(near[0])-median(outer[0]),median(near[1])-median(outer[1]));
}

struct UncertainFootprint {
    const cv::Mat& mask;
    bool touched=false;
};

cv::Vec3b sample(const cv::Mat& bgr,const cv::Mat& known,panorama::Direction3d ray,bool& valid,
                 UncertainFootprint* footprint=nullptr) {
    const auto at=panorama::equirectangular_coordinate(ray,bgr.cols,bgr.rows);
    const int x=int(std::floor(at.x)), y=int(std::floor(at.y));
    const double u=at.x-x,v=at.y-y;
    const std::array pts{cv::Point(x,y),cv::Point(x+1,y),cv::Point(x,y+1),cv::Point(x+1,y+1)};
    const std::array weights{(1.-u)*(1.-v),u*(1.-v),(1.-u)*v,u*v};
    cv::Vec3d rgb;
    valid=true;
    for (std::size_t i=0;i<pts.size();++i) {
        if (weights[i]<=1.e-10) continue;
        const auto p=wrap(pts[i],bgr.size());
        if (footprint && !footprint->touched) footprint->touched=footprint->mask.at<std::uint8_t>(p)!=0;
        if (!known.empty() && !known.at<std::uint8_t>(p)) valid=false;
        else rgb+=cv::Vec3d(bgr.at<cv::Vec3b>(p))*weights[i];
    }
    return valid?cv::Vec3b(rgb):cv::Vec3b{};
}
}

std::vector<SphereHole> sphereHoles(const cv::Mat& mask) {
    if (mask.type()!=CV_8U || mask.cols!=2*mask.rows || (mask.cols&1))
        throw std::runtime_error("Expected a 2:1 8-bit equirectangular mask");
    const auto size=mask.size();
    cv::Mat visited=cv::Mat::zeros(size,CV_8U);
    constexpr std::array offsets{std::array{1,0},std::array{-1,0},std::array{0,1},std::array{0,-1}};
    std::vector<SphereHole> holes;
    for (int y=0;y<size.height;++y) for (int x=0;x<size.width;++x) {
        if (!mask.at<std::uint8_t>(y,x) || visited.at<std::uint8_t>(y,x)) continue;
        SphereHole hole{{cv::Point(x,y)},{},0.,90.,-90.,false,false,false};
        visited.at<std::uint8_t>(y,x)=255;
        cv::Vec3d sum;
        for (std::size_t index=0;index<hole.pixels.size();++index) {
            const auto p=hole.pixels[index];
            const auto ray=rayAt(p,size);
            const auto pitch=(.5-(p.y+.5)/size.height)*180.;
            sum+=ray*std::cos(pitch/degrees);
            hole.minimumPitch=std::min(hole.minimumPitch,pitch);
            hole.maximumPitch=std::max(hole.maximumPitch,pitch);
            hole.zenith|=p.y==0;
            hole.nadir|=p.y==size.height-1;
            for (const auto& step:offsets) {
                const auto raw=p+cv::Point(step[0],step[1]);
                const auto neighbor=wrap(raw,size);
                if (!mask.at<std::uint8_t>(neighbor)) continue;
                hole.wraps|=raw.x<0 || raw.x>=size.width;
                if (visited.at<std::uint8_t>(neighbor)) continue;
                visited.at<std::uint8_t>(neighbor)=255;
                hole.pixels.push_back(neighbor);
            }
        }
        if (cv::norm(sum)>1.e-6) {
            hole.direction=sum/cv::norm(sum);
            for (const auto p:hole.pixels)
                hole.radiusDegrees=std::max(hole.radiusDegrees,angle(hole.direction,rayAt(p,size)));
        } else {
            hole.direction=rayAt(hole.pixels.front(),size);
            hole.radiusDegrees=180.;
        }
        holes.push_back(std::move(hole));
    }
    return holes;
}

std::optional<GapChart> makeGapChart(const SphereHole& hole,const cv::Mat& bgr,const cv::Mat& observed,
                                     const cv::Mat& uncertain) {
    // Limit local gnomonic stretch at the target (sec^2(30°) = 4/3).
    // Inradius and context, not this chart bound alone, gate synthesis.
    if (hole.radiusDegrees>tangentChartRadiusLimitDegrees) return {};
    if (!uncertain.empty() && (uncertain.size()!=bgr.size() || uncertain.type()!=CV_8U))
        throw std::invalid_argument("Uncertainty mask does not match the tangent chart input");
    const Basis basis(hole.direction);
    std::vector<cv::Point2d> plane;
    double extent=0.;
    for (const auto p:hole.pixels) {
        const auto projected=basis.project(rayAt(p,bgr.size()));
        extent=std::max(extent,std::max(std::abs(projected.x),std::abs(projected.y)));
        plane.push_back(projected);
    }
    extent=std::max(2.5*extent,std::tan(9./degrees));
    constexpr int chartSide=300;
    constexpr double center=(chartSide-1)*.5;
    const double step=extent/center;
    cv::Mat shape=cv::Mat::zeros(bgr.size(),CV_8U);
    for (const auto p:hole.pixels) shape.at<std::uint8_t>(p)=255;
    GapChart chart{cv::Mat::zeros(chartSide,chartSide,CV_8UC3),cv::Mat::zeros(chartSide,chartSide,CV_8U),
        cv::Mat::zeros(chartSide,chartSide,CV_8U),{},0.,0.,-1.};
    for (const auto at:plane)
        chart.targets.emplace_back(float(at.x/step+center),float(at.y/step+center));
    UncertainFootprint footprint{uncertain};
    auto* traceFootprint=uncertain.empty()?nullptr:&footprint;
    for (int y=0;y<chartSide;++y) for (int x=0;x<chartSide;++x) {
        bool valid=false;
        const auto direction=basis.lift((x-center)*step,(y-center)*step);
        chart.pixels.at<cv::Vec3b>(y,x)=sample(bgr,observed,direction,valid,traceFootprint);
        chart.observed.at<std::uint8_t>(y,x)=valid?255:0;
        const auto at=panorama::equirectangular_coordinate(direction,bgr.cols,bgr.rows);
        chart.targetShape.at<std::uint8_t>(y,x)=shape.at<std::uint8_t>(wrap({cvRound(at.x),cvRound(at.y)},bgr.size()));
    }
    chart.touchesUncertainContext=footprint.touched;
    const int known=cv::countNonZero(chart.observed);
    if (!known || known==chartSide*chartSide) return {};
    cv::Mat distance;
    cv::distanceTransform(255-chart.observed,distance,cv::DIST_L2,cv::DIST_MASK_PRECISE);
    for (const auto location:chart.targets)
        chart.maxMissingDepthDegrees=std::max(chart.maxMissingDepthDegrees,
            degrees*std::atan(distance.at<float>(cv::Point(location))*step));
    // Measure visible context in each angular sector around the hole. This
    // catches gaps that reach another hole or the edge of real coverage.
    int observedSectors=0;
    constexpr int sectors=24;
    for (int k=0;k<sectors;++k) {
        const double a=k*2*std::numbers::pi/sectors;
        bool support=false;
        for (double fraction:{.5,.7,.9}) {
            const cv::Point at(cvRound(center*(1.+fraction*std::cos(a))),
                               cvRound(center*(1.+fraction*std::sin(a))));
            support|=chart.observed.at<std::uint8_t>(at)!=0;
        }
        observedSectors+=support;
    }
    chart.boundaryObservedFraction=double(observedSectors)/sectors;
    chart.nearContextChromaDeviation=boundaryChroma(chart.pixels,chart.observed,step,
        std::tan((hole.radiusDegrees+4.)/degrees));
    return chart;
}

std::optional<GapChart> makeComponentCompletionChart(const SphereHole& hole,const cv::Mat& bgr,
                                                      const cv::Mat& observed) {
    if (hole.radiusDegrees>=179. || hole.pixels.empty()) return std::nullopt;
    constexpr int side=512;
    constexpr double center=(side-1)*.5;
    const Basis basis(hole.direction);
    // Keep an entire hemisphere finite without choosing a longitude cut.
    const auto radialExtent=std::tan(hole.radiusDegrees/(2.*degrees));
    const auto halfSide=std::max(1.5*radialExtent,std::tan(12./(2.*degrees)));
    const auto step=halfSide/center;
    GapChart chart{};
    chart.pixels=cv::Mat::zeros(side,side,CV_8UC3);
    chart.observed=cv::Mat::zeros(side,side,CV_8U);
    for (int y=0;y<side;++y) for (int x=0;x<side;++x) {
        const auto u=(x-center)*step,v=(center-y)*step;
        const auto square=u*u+v*v;
        const auto ray=direction((1.-square)*basis.forward+2.*u*basis.right+2.*v*basis.up);
        bool valid=false;
        chart.pixels.at<cv::Vec3b>(y,x)=sample(bgr,observed,ray,valid);
        chart.observed.at<std::uint8_t>(y,x)=valid?255:0;
    }
    if (!cv::countNonZero(chart.observed) || cv::countNonZero(chart.observed)==side*side)
        return std::nullopt;
    chart.targets.reserve(hole.pixels.size());
    for (const auto p:hole.pixels) {
        const auto ray=rayAt(p,bgr.size());
        const auto inverseDepth=1./(1.+basis.forward.dot(ray));
        const auto u=basis.right.dot(ray)*inverseDepth,v=basis.up.dot(ray)*inverseDepth;
        chart.targets.emplace_back(float(center+u/step),float(center-v/step));
    }
    return chart;
}

void compositeGap(const SphereHole& hole,const GapChart& chart,const GapPredictor& predictor,cv::Mat& rgba) {
    const cv::Mat patch=predictor(chart.pixels,chart.observed);
    if (patch.type()!=CV_8UC3 || patch.size()!=chart.pixels.size())
        throw std::runtime_error("Prediction does not match the tangent chart");
    constexpr int rowSize=256;
    const int rows=int((chart.targets.size()+rowSize-1)/rowSize);
    cv::Mat lookup(rows,rowSize,CV_32FC2,cv::Scalar(0,0)),projected;
    std::copy(chart.targets.begin(),chart.targets.end(),lookup.ptr<cv::Point2f>());
    cv::remap(patch,projected,lookup,{},cv::INTER_LINEAR,cv::BORDER_REPLICATE);
    for (std::size_t i=0;i<hole.pixels.size();++i) {
        auto& current=rgba.at<cv::Vec4b>(hole.pixels[i]);
        if (current[3]!=0) throw std::runtime_error("Synthetic pixels would overwrite acquired content");
        const auto colour=projected.at<cv::Vec3b>(int(i/rowSize),int(i%rowSize));
        current={colour[0],colour[1],colour[2],255};
    }
}

cv::Mat makePerspectiveView(const cv::Mat& sphere,double yaw,double pitch,double fieldOfView) {
    cv::Mat colour, result(330,440,CV_8UC3);
    cv::cvtColor(sphere,colour,cv::COLOR_BGRA2BGR);
    const Basis basis(heading(yaw,pitch));
    const double scale=std::tan(fieldOfView/(2*degrees))/(.5*result.cols);
    for (int y=0;y<result.rows;++y) for (int x=0;x<result.cols;++x) {
        bool valid;
        // Tangent-space v grows upwards; image rows grow downwards. Do not
        // change the chart sampling used by the synthesis algorithms.
        result.at<cv::Vec3b>(y,x)=sample(colour,{},basis.lift((x+.5-result.cols*.5)*scale,
                                                            (result.rows*.5-y-.5)*scale),valid);
    }
    return result;
}

cv::Mat angularDisk(cv::Size size,double yaw,double pitch,double radius) {
    const auto center=heading(yaw,pitch);
    const auto threshold=std::cos(radius/degrees);
    cv::Mat mask=cv::Mat::zeros(size,CV_8U);
    for (int y=0;y<size.height;++y) for (int x=0;x<size.width;++x)
        if (rayAt({x,y},size).dot(center)>=threshold) mask.at<std::uint8_t>(y,x)=255;
    return mask;
}

cv::Mat rotateObservedSphere(const cv::Mat& reference,const cv::Matx33d& referenceFromTarget,
                            cv::Size targetSize) {
    cv::Mat bgr,alpha;
    cv::cvtColor(reference,bgr,cv::COLOR_BGRA2BGR);
    cv::extractChannel(reference,alpha,3);
    const cv::Mat known=alpha==255;
    cv::Mat result=cv::Mat::zeros(targetSize,CV_8UC4);
    for (int y=0;y<result.rows;++y) for (int x=0;x<result.cols;++x) {
        bool valid=false;
        const auto colour=sample(bgr,known,direction(referenceFromTarget*rayAt({x,y},targetSize)),valid);
        if (valid) result.at<cv::Vec4b>(y,x)={colour[0],colour[1],colour[2],255};
    }
    return result;
}
} // namespace missing
