#include "../src/fisheye_gap/loss_policy.hpp"
#include "../src/fisheye_gap/loss_graph.hpp"
#include "affine_ecc.hpp"
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
}

int main() try {
    using namespace missing;
    cv::setNumThreads(1);
    loss::HeldPair pair;
    pair.trials=pair.inliers=32;
    for (int i=0;i<32;++i)pair.observe({10.,10.,11.,11.});
    require(pair.duplicates()==31 && !pair.recheck({200,200},{200,200}).accepted(),
            "Repeated inliers invented an extra camera connection");
    pair.unique.clear();pair.rows=0;
    for(int y=0;y<4;++y)for(int x=0;x<8;++x)
        pair.observe({10.+x*22,10.+y*50,11.+x*22,11.+y*50});
    require(pair.recheck({200,200},{200,200}).accepted(),"Distinct distributed controls refused");
    ++pair.inliers;++pair.trials;
    bool truncated=false;
    try { (void)pair.recheck({200,200},{200,200}); }
    catch(const std::invalid_argument&){truncated=true;}
    require(truncated,"Truncated holdouts accepted");
    loss::Evidence evidence{true,false,false,0,0,0,0,true};
    require(loss::rejection(evidence).empty(),"Good graph refused");
    evidence.ambiguous=true;
    require(!loss::rejection(evidence).empty(),"Ambiguous geometry accepted");
    evidence.ambiguous=false;evidence.uncertain=8;
    require(!loss::rejection(evidence).empty(),"Unexplained uncertainty accepted");
    evidence.uncertain_aperture=8;
    require(loss::rejection(evidence).empty(),"Review of a located aperture not possible");
    evidence.unexported=1;
    require(!loss::rejection(evidence).empty(),"An available observation was painted over");
    evidence.unexported=0;evidence.all_inputs_accounted_for=false;
    require(!loss::rejection(evidence).empty(),"Unplaced camera counted as absent");
    evidence.all_inputs_accounted_for=true;evidence.disconnected=true;
    require(!loss::rejection(evidence).empty(),"Disconnected graph accepted");
    GapChart chart{};
    chart.boundaryObservedFraction=1.;chart.nearContextChromaDeviation=0.;
    SphereHole h{};h.radiusDegrees=2.;
    require(loss::has_context(h,chart),"Supported visible rim refused");
    h.radiusDegrees=2.*tangentChartRadiusLimitDegrees;
    require(!loss::has_context(h,chart),"Blind sector accepted");
    h.radiusDegrees=2.;chart.boundaryObservedFraction=.5;
    require(!loss::has_context(h,chart),"Half a rim accepted");
    chart.boundaryObservedFraction=1.;chart.nearContextChromaDeviation=-1.;
    require(!loss::has_context(h,chart),"Unavailable context accepted");

    // Cover a subpixel move on a reproducible nonperiodic intensity field.
    cv::Mat source(180,240,CV_8U),mask(180,240,CV_8U,cv::Scalar(255));
    cv::RNG rng(61042);rng.fill(source,cv::RNG::UNIFORM,20,190);
    cv::GaussianBlur(source,source,{7,7},1.6);
    cv::Mat image;
    const cv::Matx23f truth(1.f,.005f,1.25f,-.004f,1.f,-.75f);
    cv::warpAffine(source,image,truth,source.size(),cv::INTER_LINEAR,cv::BORDER_REFLECT);
    image+=10;
    cv::rectangle(mask,{70,35,48,100},cv::Scalar::all(0),cv::FILLED);
    const auto frozen=source.clone();
    cv::Mat pose=cv::Mat::eye(2,3,CV_32F);
    const auto score=panorama::vendor::opencv_ecc::align_affine(source,image,pose,
        {cv::TermCriteria::COUNT|cv::TermCriteria::EPS,100,1.e-6},mask);
    // At the outer border the test transform has no acquired bilinear
    // neighbour. Check the estimated pose there, not a correlation score
    // against padding. For the photometric check hold back that border.
    require(std::isfinite(score) && cv::norm(cv::Mat(truth),pose,cv::NORM_INF)<.2,
            "ECC missed a known transform");
    cv::rectangle(mask,{0,0,mask.cols,mask.rows},cv::Scalar::all(0),11);
    pose=cv::Mat::eye(2,3,CV_32F);
    const auto interior=panorama::vendor::opencv_ecc::align_affine(source,image,pose,
        {cv::TermCriteria::COUNT|cv::TermCriteria::EPS,100,1.e-6},mask);
    require(interior>.95 && cv::norm(cv::Mat(truth),pose,cv::NORM_INF)<.2,
            "Failed the acquired-pixel photometric check");
    require(!cv::norm(source,frozen,cv::NORM_INF),"Changed registration source");
    bool refused=false;
    try{
        cv::Mat bad=cv::Mat::eye(3,3,CV_32F);
        panorama::vendor::opencv_ecc::align_affine(source,image,bad,{cv::TermCriteria::COUNT,10,0.},mask);
    }catch(const cv::Exception&){refused=true;}
    require(refused,"Invalid transformation accepted");
    return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
