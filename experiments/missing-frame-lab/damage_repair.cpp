#include "damage_repair.hpp"

#include <opencv2/imgproc.hpp>

namespace missing {
namespace {

cv::Mat localEnergy(const cv::Mat& grey, double sigma) {
    cv::Mat smoothed, x, y, energy;
    cv::GaussianBlur(grey,smoothed,{},sigma);
    cv::Sobel(smoothed,x,CV_32F,1,0,3,1./8.);
    cv::Sobel(smoothed,y,CV_32F,0,1,3,1./8.);
    cv::boxFilter(x.mul(x)+y.mul(y),energy,CV_32F,{15,15});
    return energy;
}

bool hasAbruptBoundary(const cv::Mat& component,const cv::Mat& edgeStrength) {
    cv::Mat outer,inner;
    const auto kernel=cv::getStructuringElement(cv::MORPH_CROSS,{3,3});
    cv::dilate(component,outer,kernel);
    cv::erode(component,inner,kernel);
    const cv::Mat boundary=outer & ~inner;
    const int pixels=cv::countNonZero(boundary);
    return pixels>0 && cv::countNonZero(boundary & (edgeStrength>35))*3>=pixels;
}

cv::Mat largestChannelDifference(const cv::Mat& first, const cv::Mat& second) {
    cv::Mat difference;
    cv::absdiff(first,second,difference);
    std::vector<cv::Mat> channels;
    cv::split(difference,channels);
    cv::max(channels[0],channels[1],difference);
    cv::max(difference,channels[2],difference);
    return difference;
}

} // namespace

cv::Mat clippedPixels(const cv::Mat& image) {
    cv::Mat dark, bright;
    cv::inRange(image,cv::Scalar::all(0),cv::Scalar::all(8),dark);
    cv::inRange(image,cv::Scalar::all(247),cv::Scalar::all(255),bright);
    return dark | bright;
}

DamageRepair locateDamage(const cv::Mat& captured, const cv::Mat& donor,
                          const cv::Mat& corroborated, const cv::Mat& domain) {
    cv::Mat observed, alternative;
    cv::cvtColor(captured,observed,cv::COLOR_BGR2GRAY);
    cv::cvtColor(donor,alternative,cv::COLOR_BGR2GRAY);
    const auto difference=largestChannelDifference(captured,donor);
    const auto patchKernel=cv::getStructuringElement(cv::MORPH_ELLIPSE,{7,7});
    const auto neighbourhood=cv::getStructuringElement(cv::MORPH_ELLIPSE,{19,19});
    cv::Mat reliableInterior;
    cv::erode(corroborated,reliableInterior,neighbourhood);
    const auto targetFine=localEnergy(observed,1.);
    const auto donorFine=localEnergy(alternative,1.);
    const auto targetCoarse=localEnergy(observed,3.);
    const auto donorCoarse=localEnergy(alternative,3.);
    // Smearing removes fine structure while leaving some coarse structure.
    // If even coarse appearance conflicts, keep the captured content: it may be a real occluder.
    const cv::Mat blur=(donorFine>9.) & (targetFine<.22*donorFine)
        & (targetCoarse>.12*donorCoarse) & (targetCoarse<2.5*donorCoarse)
        & (difference<35) & reliableInterior;
    const auto clippedSamples=clippedPixels(captured);
    cv::Mat candidates=clippedSamples & domain;
    cv::morphologyEx(candidates,candidates,cv::MORPH_OPEN,patchKernel);
    cv::Mat blurSuspect;
    cv::morphologyEx(blur,blurSuspect,cv::MORPH_OPEN,patchKernel);
    blurSuspect&=domain & ~clippedSamples;
    DamageRepair result{cv::Mat::zeros(domain.size(),CV_8U),cv::Mat::zeros(domain.size(),CV_8U),
        (difference>35) & corroborated & domain,blurSuspect};
    cv::Mat labels, stats, centres;
    const int regions=cv::connectedComponentsWithStats(candidates,labels,stats,centres);
    const cv::Mat usable=corroborated & ~clippedPixels(donor);
    cv::Mat edgeStrength;
    cv::morphologyEx(observed,edgeStrength,cv::MORPH_GRADIENT,
                     cv::getStructuringElement(cv::MORPH_RECT,{3,3}));
    for (int label=1;label<regions;++label) {
        if (stats.at<int>(label,cv::CC_STAT_AREA)<64) continue;
        const cv::Mat component=labels==label;
        result.suspect|=component;
        // A smooth roll into saturated codes is ordinary highlight clipping,
        // not independent evidence that the scene changed.
        if (!hasAbruptBoundary(component,edgeStrength)) continue;
        cv::Mat neighbourhoodMask;
        cv::dilate(component,neighbourhoodMask,neighbourhood);
        const cv::Mat boundary=neighbourhoodMask & ~candidates & usable & domain;
        const auto boundaryPixels=cv::countNonZero(boundary);
        if (boundaryPixels<24 ||
            cv::countNonZero(boundary & (difference<=35))*2<boundaryPixels ||
            cv::countNonZero(boundary & (donorFine>4.))<12) continue;
        result.replace|=component & usable;
    }
    return result;
}

} // namespace missing
