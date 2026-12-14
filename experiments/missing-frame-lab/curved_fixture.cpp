#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <filesystem>
#include <stdexcept>

int main(int argc,char** argv) {
    if (argc!=2) return 2;
    const std::filesystem::path dir=argv[1];
    if (!std::filesystem::create_directory(dir)) return 3;
    constexpr int width=224,height=150;
    cv::Mat truth(height,width,CV_8UC3),mask=cv::Mat::zeros(height,width,CV_8U),alpha,strict;
    for (int x=0;x<width;++x) {
        const double dx=x-112.;
        const double border=74.+.007*dx*dx;
        for (int y=0;y<height;++y) {
            const auto t=std::clamp((y-border+.9)/1.8,0.,1.);
            truth.at<cv::Vec3b>(y,x)=cv::Vec3b(204-134*t,214-124*t,232-111*t);
        }
    }
    cv::ellipse(mask,{112,82},{25,19},0.,0.,360.,255,cv::FILLED);
    alpha=255-mask;
    cv::cvtColor(truth,strict,cv::COLOR_BGR2BGRA);
    cv::insertChannel(alpha,strict,3);
    strict.setTo(cv::Scalar::all(0),mask);
    const cv::Mat domain(height,width,CV_8U,cv::Scalar(255));
    const auto write=[&](const char* name,const cv::Mat& image) {
        if (!cv::imwrite((dir/name).string(),image)) throw std::runtime_error(name);
    };
    write("heldout.png",truth);
    write("strict.png",strict);
    write("synthetic-mask.png",mask);
    write("target-domain.png",domain);
}
