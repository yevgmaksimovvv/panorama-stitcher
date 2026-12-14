#include "sphere_gap_validation.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include <nlohmann/json.hpp>
#include <opencv2/imgproc.hpp>

namespace missing {
namespace {
using Json=nlohmann::json;

cv::Mat edges(const cv::Mat& colour) {
    cv::Mat gray,map;
    cv::cvtColor(colour,gray,cv::COLOR_BGR2GRAY);
    cv::Canny(gray,map,45.,120.,3,true);
    return map;
}

struct RecordedContours { cv::Mat known,dx,dy,lines; };

RecordedContours recordedContours(const cv::Mat& pixels,const cv::Mat& observed) {
    cv::Mat grey;
    RecordedContours result;
    cv::cvtColor(pixels,grey,cv::COLOR_BGR2GRAY);
    cv::erode(observed,result.known,cv::getStructuringElement(cv::MORPH_RECT,{3,3}));
    cv::Sobel(grey,result.dx,CV_16S,1,0,3);
    cv::Sobel(grey,result.dy,CV_16S,0,1,3);
    result.dx.setTo(0,255-result.known);
    result.dy.setTo(0,255-result.known);
    cv::Canny(result.dx,result.dy,result.lines,45.,120.,true);
    result.lines&=result.known;
    return result;
}

std::size_t enteringContours(const cv::Mat& pixels,const cv::Mat& observed,const cv::Mat& shape) {
    const auto [known,dx,dy,lines]=recordedContours(pixels,observed);
    cv::Mat neighbourhood;
    cv::dilate(shape,neighbourhood,cv::getStructuringElement(cv::MORPH_ELLIPSE,{13,13}));
    std::vector<cv::Point> candidates;
    cv::findNonZero(lines&neighbourhood,candidates);
    cv::Mat adjacentLine;
    cv::dilate(lines,adjacentLine,cv::getStructuringElement(cv::MORPH_RECT,{3,3}));
    const cv::Rect bounds({},observed.size());
    std::size_t support=0;
    for (const auto p:candidates) {
        const float x=dx.at<short>(p),y=dy.at<short>(p);
        const float length=std::hypot(x,y);
        if (length==0.f) continue;
        const cv::Point2f origin(p),tangent(-y/length,x/length);
        for (const auto d:{tangent,-tangent}) {
            bool enters=false;
            for (float step=1.f;step<=6.f;++step) {
                const cv::Point q(origin+d*step);
                if (!bounds.contains(q)) break;
                if (shape.at<std::uint8_t>(q)) {enters=true;break;}
                if (!observed.at<std::uint8_t>(q)) break;
            }
            if (!enters) continue;
            // Endpoints are supported by the recorded line away from the
            // mouth of the hole, not by the artificial edge of its alpha.
            int measuredSupport=0;
            for (float step:{2.f,4.f,6.f}) {
                const cv::Point q(origin-d*step);
                if (bounds.contains(q) && known.at<std::uint8_t>(q) && adjacentLine.at<std::uint8_t>(q))
                    ++measuredSupport;
            }
            if (measuredSupport>=2) {++support;break;}
        }
    }
    return support;
}

cv::Mat offsetShape(const cv::Mat& shape,cv::Rect region,cv::Point offset) {
    cv::Mat test=cv::Mat::zeros(shape.size(),CV_8U);
    shape(region).copyTo(test(region+offset));
    return test;
}

cv::Mat collar(const cv::Mat& shape,const cv::Mat& observed) {
    cv::Mat dilation;
    cv::dilate(shape,dilation,cv::getStructuringElement(cv::MORPH_ELLIPSE,{13,13}));
    return dilation & ~shape & observed;
}

double fraction(const cv::Mat& hits,const cv::Mat& scope) {
    return double(cv::countNonZero(hits & scope))/std::max(1,cv::countNonZero(scope));
}

Json difference(const cv::Mat& wanted,const cv::Mat& estimate,const cv::Mat& mask,bool includeMedian=false) {
    if (estimate.size()!=wanted.size() || estimate.type()!=CV_8UC3)
        throw std::runtime_error("Local probe predictor returned an incompatible raster");
    const cv::Mat trueEdges=edges(wanted)&mask, estimatedEdges=edges(estimate)&mask;
    const auto tolerance=cv::getStructuringElement(cv::MORPH_ELLIPSE,{5,5});
    cv::Mat trueNeighbourhood,estimatedNeighbourhood;
    cv::dilate(trueEdges,trueNeighbourhood,tolerance);
    cv::dilate(estimatedEdges,estimatedNeighbourhood,tolerance);
    const auto precision=fraction(trueNeighbourhood,estimatedEdges);
    const auto recall=fraction(estimatedNeighbourhood,trueEdges);
    const int count=cv::countNonZero(trueEdges);
    cv::Mat wantedLab,estimateLab;
    cv::cvtColor(wanted,wantedLab,cv::COLOR_BGR2Lab);
    cv::cvtColor(estimate,estimateLab,cv::COLOR_BGR2Lab);
    std::vector<cv::Point> scored;
    cv::findNonZero(mask,scored);
    std::vector<double> errors;
    errors.reserve(scored.size());
    for (const auto p:scored) errors.push_back(cv::norm(cv::Vec3d(wantedLab.at<cv::Vec3b>(p))-
                                                       cv::Vec3d(estimateLab.at<cv::Vec3b>(p))));
    if(errors.empty())throw std::invalid_argument("No samples for local comparison");
    const auto p90=errors.begin()+9*(errors.size()-1)/10;
    std::nth_element(errors.begin(),p90,errors.end());
    Json score={{"mae_rgb",cv::norm(wanted,estimate,cv::NORM_L1,mask)/(3.*cv::countNonZero(mask))},
        {"p90_delta_e_lab8",*p90},
        {"reference_edge_pixels",count},
        {"estimated_edge_pixels",cv::countNonZero(estimatedEdges)},
        {"edge_f1_2px",count?Json(precision+recall>0.?2.*precision*recall/(precision+recall):0.):Json(nullptr)}};
    if(includeMedian) {
        const auto middle=errors.begin()+errors.size()/2;
        std::nth_element(errors.begin(),middle,errors.end());
        score["median_delta_e_lab8"]=*middle;
        score["pixels"]=scored.size();
    }
    return score;
}
}

nlohmann::json reviewOpticalPrediction(const cv::Mat& wanted,const cv::Mat& estimate,const cv::Mat& mask) {
    return difference(wanted,estimate,mask,true);
}

std::vector<cv::Point> localHoldoutDirections(const GapChart& chart) {
    std::vector<cv::Point> supported;
    const auto region=cv::boundingRect(chart.targetShape);
    if (region.empty()) return supported;
    const cv::Rect bounds({},chart.observed.size());
    // Test the same silhouette on the nearest measured side in each
    // direction, not a random round hole selected for an easy result.
    const std::array offsets{cv::Point{region.width+8,0},cv::Point{-region.width-8,0},
                             cv::Point{0,region.height+8},cv::Point{0,-region.height-8}};
    const auto pixels=cv::countNonZero(chart.targetShape);
    for (const auto offset:offsets) {
        const auto destination=region+offset;
        if ((destination&bounds)!=destination) continue;
        if (cv::countNonZero(chart.targetShape(region) & chart.observed(destination))==pixels)
            supported.push_back(offset);
    }
    return supported;
}

GapStructureSupport measureStructureSupport(const GapChart& chart) {
    GapStructureSupport support{enteringContours(chart.pixels,chart.observed,chart.targetShape),0};
    if (!support.enteringContourSamples) return support;
    const auto region=cv::boundingRect(chart.targetShape);
    const auto measuredEdges=recordedContours(chart.pixels,chart.observed).lines;
    for (const auto offset:localHoldoutDirections(chart)) {
        const auto test=offsetShape(chart.targetShape,region,offset);
        if (!cv::countNonZero(measuredEdges&test)) continue;
        const cv::Mat after=chart.observed & ~test;
        support.representativeControls+=enteringContours(chart.pixels,after,test)>0;
    }
    return support;
}

GapToneSupport measureToneSupport(const GapChart& chart) {
    cv::Mat depth,lab,lightness;
    cv::distanceTransform(chart.targetShape,depth,cv::DIST_L2,cv::DIST_MASK_PRECISE);
    double reach=0.;
    cv::minMaxLoc(depth,nullptr,&reach);
    const int span=std::max(1,int(std::ceil(reach)));
    const auto kernel=cv::getStructuringElement(cv::MORPH_ELLIPSE,{2*span+1,2*span+1});
    cv::cvtColor(chart.pixels,lab,cv::COLOR_BGR2Lab);
    cv::extractChannel(lab,lightness,0);
    const auto contrast=[&](const cv::Mat& shape) {
        cv::Mat nearby;
        cv::dilate(shape,nearby,kernel);
        std::vector<cv::Point> samples;
        cv::findNonZero(nearby&chart.observed&~shape,samples);
        if (samples.empty()) return 0;
        std::vector<std::uint8_t> values;
        values.reserve(samples.size());
        for (const auto p:samples) values.push_back(lightness.at<std::uint8_t>(p));
        std::ranges::sort(values);
        return int(values[9*(values.size()-1)/10])-values[(values.size()-1)/10];
    };
    GapToneSupport result{contrast(chart.targetShape),{},0};
    const auto region=cv::boundingRect(chart.targetShape);
    for (const auto offset:localHoldoutDirections(chart)) {
        const auto control=contrast(offsetShape(chart.targetShape,region,offset));
        result.controlContrasts.push_back(control);
        result.representativeControls+=control+1>=result.observedContrast;
    }
    return result;
}

Json probeLocalGeneralization(const GapChart& chart,const GapPredictor& predictor) {
    const auto region=cv::boundingRect(chart.targetShape);
    Json checks=Json::array();
    if (region.empty()) return {{"checks",checks},{"reason","target escaped local chart"}};
    cv::Mat derivativeSupport;
    cv::erode(chart.observed,derivativeSupport,cv::getStructuringElement(cv::MORPH_RECT,{3,3}));
    const cv::Mat measuredEdges=edges(chart.pixels)&derivativeSupport;
    const double originalBoundaryDensity=fraction(measuredEdges,collar(chart.targetShape,chart.observed));
    const auto pixels=cv::countNonZero(chart.targetShape);
    for (const auto offset:localHoldoutDirections(chart)) {
        const auto test=offsetShape(chart.targetShape,region,offset);
        const auto nearby=collar(test,chart.observed);
        const double testBoundaryDensity=fraction(measuredEdges,nearby);
        cv::Mat hid=chart.pixels.clone();
        hid.setTo(cv::Scalar::all(0),test);
        const cv::Mat known=chart.observed & ~test;
        auto candidate=predictor(hid,known);
        cv::Mat restored=chart.pixels.clone();
        candidate.copyTo(restored,test);
        auto report=difference(chart.pixels,restored,test);
        report["offset_xy"]=Json::array({offset.x,offset.y});
        report["test_boundary_edge_density"]=testBoundaryDensity;
        checks.push_back(std::move(report));
    }
    return {{"target_boundary_edge_density",originalBoundaryDensity},{"masked_texels_per_probe",pixels},
        {"checks",checks},{"scope","neighbouring observed same-shape holdouts; not a claim about missing content"}};
}
bool passesLocalQuality(const Json& check) {
    const auto& edge=check.at("edge_f1_2px");
    const bool preservesEdges=edge.is_number()?edge.get<double>()>=minimumLocalEdgeF1:
        check.at("estimated_edge_pixels").get<int>()==0;
    return preservesEdges && check.at("p90_delta_e_lab8").get<double>()<=maximumContextChromaShiftLab8;
}
Json probeGapCollar(const GapChart& chart,const GapPredictor& predictor,const cv::Mat& originalPrediction) {
    const cv::Mat target=chart.targetShape&~chart.observed;
    const auto box=cv::boundingRect(target);
    Json tests=Json::array();
    if (box.empty()) return {{"checks",tests},{"passed",false}};
    cv::Mat innerDepth,outerDistance,derivativeSupport;
    cv::distanceTransform(target,innerDepth,cv::DIST_L2,cv::DIST_MASK_PRECISE);
    cv::distanceTransform(255-target,outerDistance,cv::DIST_L2,cv::DIST_MASK_PRECISE);
    double inradius=0.;
    cv::minMaxLoc(innerDepth,nullptr,&inradius);
    const auto band=std::max(3.,std::ceil(inradius/4.));
    cv::erode(chart.observed,derivativeSupport,cv::getStructuringElement(cv::MORPH_RECT,{3,3}));
    const cv::Mat nearby=(outerDistance<=band)&derivativeSupport;
    std::array<cv::Mat,4> sides;
    for (auto& side:sides) side=cv::Mat::zeros(target.size(),CV_8U);
    const cv::Point2d center(box.x+.5*box.width,box.y+.5*box.height);
    std::vector<cv::Point> points;
    cv::findNonZero(nearby,points);
    for (const auto p:points) {
        const double x=(p.x-center.x)/box.width,y=(p.y-center.y)/box.height;
        const int index=std::abs(x)>=std::abs(y)?int(x<0.):2+int(y<0.);
        sides[index].at<std::uint8_t>(p)=255;
    }
    bool stable=true;
    for (std::size_t i=0;i<sides.size();++i) {
        const auto count=cv::countNonZero(sides[i]);
        if (count<8) {stable=false;continue;}
        auto hidden=chart.pixels.clone();
        hidden.setTo(cv::Scalar::all(0),sides[i]);
        const auto prediction=predictor(hidden,chart.observed&~sides[i]);
        const auto collarScore=difference(chart.pixels,prediction,sides[i]);
        const auto stability=difference(originalPrediction,prediction,target);
        const bool passes=passesLocalQuality(collarScore) && passesLocalQuality(stability);
        stable&=passes;
        tests.push_back({{"sector",i},{"heldout_texels",count},{"recorded_collar",collarScore},
                         {"synthetic_centre_stability",stability},{"passed",passes}});
    }
    return {{"checks",tests},{"passed",stable},{"band_texels",band},
        {"scope","four disjoint observed sectors; actual hidden centre never read"}};
}
} // namespace missing
