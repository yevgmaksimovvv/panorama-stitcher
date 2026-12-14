#include "fisheye_factory_export_review.hpp"
#include <opencv2/imgproc.hpp>
#include <iostream>
#include <stdexcept>

int main() try {
    using panorama::fisheye_cli::export_review::measure;
    cv::Mat source(220,320,CV_8U);
    cv::RNG rng(245);
    rng.fill(source,cv::RNG::UNIFORM,16,240);
    const auto mask=cv::Mat(source.size(),CV_8U,cv::Scalar(255));
    const cv::Point left{80,100},right{240,100},shift{13,2};
    cv::Mat shifted,broken=source.clone();
    cv::warpAffine(source,shifted,cv::Matx23d{1,0,double(shift.x),0,1,double(shift.y)},source.size());
    const cv::Rect half(160,0,160,source.rows);
    shifted(half).copyTo(broken(half));

    auto clean=measure(source,source,broken,mask,left);
    auto torn=measure(source,source,broken,mask,right);
    if(!clean||clean->export_from_first!=left||clean->export_from_second!=left||
       !torn||torn->other_sensor!=right||torn->export_from_first-right!=shift||
       torn->export_from_second-right!=shift)
        throw std::runtime_error("Local displacement in encoded pixels must survive unchanged native alignment");
    auto parallax=measure(source,shifted,source,mask,right);
    if(!parallax||parallax->other_sensor-right!=shift||parallax->export_from_first!=right||
       parallax->export_from_second!=right)
        throw std::runtime_error("Source parallax confused with two different export positions");
    cv::Mat flat(source.size(),CV_8U,cv::Scalar(60)),none=cv::Mat::zeros(source.size(),CV_8U);
    if(measure(source,source,flat,mask,right) || measure(flat,flat,flat,mask,right) ||
       measure(source,source,source,none,right))
        throw std::runtime_error("Absent texture or missing coverage supplied a landmark");
    cv::Mat repeated;
    cv::repeat(source(cv::Rect(0,0,12,source.rows)),1,28,repeated);
    if(measure(repeated,repeated,repeated,cv::Mat(repeated.size(),CV_8U,cv::Scalar(255)),right))
        throw std::runtime_error("Repeated patterns supplied a unique landmark");
    std::cout<<"Encoded landmark controls passed\n";
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
