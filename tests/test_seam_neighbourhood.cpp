#include "fisheye_seam_neighbourhood.hpp"
#include "panorama/codecs.hpp"
#include <opencv2/imgproc.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace {
namespace fs=std::filesystem;
using namespace panorama;
using namespace fisheye_cli;
constexpr int width=1024, height=512;
void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}

SeamNeighbourhoodReview check_case(const fs::path& out,const cv::Mat& texture,
                                   int second_shift,int export_shift,bool invalidate) {
    fs::create_directories(out);
    RgbImage original[2]{{width+2,height,std::vector<std::uint8_t>(3*(width+2)*height)},
                         {width+2,height,std::vector<std::uint8_t>(3*(width+2)*height)}};
    RgbImage rgb{width,height,std::vector<std::uint8_t>(3*width*height)},owners=rgb,alpha=rgb;
    for(int y=0;y<height;++y)for(int col=-1;col<=width;++col){
        const int x=(col+width)%width;
        for(int f:{0,1}){
            const auto code=texture.at<std::uint8_t>(std::clamp(y-f*second_shift,0,height-1),x);
            std::fill_n(original[f].pixels.data()+3*(y*(width+2)+col+1),3,code);
        }
        if(col!=x)continue;
        const int offset=3*(y*width+x),f=x>=width/2;
        owners.pixels[offset+1]=std::uint8_t(f+1);
        std::fill_n(alpha.pixels.data()+offset,3,std::uint8_t{255});
        const auto v=texture.at<std::uint8_t>(std::clamp(y-f*second_shift-export_shift,0,height-1),x);
        std::fill_n(rgb.pixels.data()+offset,3,v);
    }
    const auto file=out/"selected.png";
    write_coverage_png(file,rgb,alpha);
    std::ifstream input(file,std::ios::binary);
    const std::vector<std::uint8_t> bytes{std::istreambuf_iterator<char>(input),{}};
    const std::array<const RgbImage*,2> photos{&original[0],&original[1]};
    return review_seam_neighbourhood(out,bytes,owners,photos,[&](std::size_t f,capture_calibration::Ray ray)->std::optional<cv::Point2d>{
        if(invalidate && f==1)return {};
        double x=(.5+std::atan2(ray[0],ray[2])/(2*CV_PI))*width-.5;
        double y=(.5+std::asin(std::clamp(ray[1],-1.,1.))/CV_PI)*height-.5;
        if(y<0||y>=height-1)return {};
        return cv::Point2d{x+1,y};
    });
}
}
int main(int argc,char** argv)try{
    if(argc!=2)return 2;
    cv::Mat texture(height,width,CV_8U);
    cv::RNG(5103).fill(texture,cv::RNG::UNIFORM,16,240);
    cv::GaussianBlur(texture,texture,{3,3},.65);
    const fs::path dir=argv[1];
    auto clean=check_case(dir/"aligned",texture,0,0,false);
    require(clean.confirmed && !clean.native_displaced && !clean.export_displaced,"Correct sources and export rejected");
    auto raw=check_case(dir/"displaced-native",texture,3,0,false);
    require(raw.native_displaced && raw.crossing_displaced && !raw.supports_verification(),"Displaced native views missed");
    auto export_error=check_case(dir/"displaced-export",texture,0,3,false);
    require(!export_error.native_displaced && export_error.export_displaced && !export_error.supports_verification(),"Shift caused by export missed");
    auto occluded=check_case(dir/"unobserved",texture,3,0,true);
    require(!occluded.confirmed && !occluded.native_displaced && occluded.unmeasured_faces && !occluded.supports_verification(),"Unacquired source counted as evidence");
    std::ifstream points(dir/"aligned/seam-neighbourhood.csv");std::string line;
    bool wrap=false;std::getline(points,line);
    while(std::getline(points,line)){
        if(line.find(",confirmed,")==std::string::npos)continue;
        std::size_t start=0;for(int n=0;n<4;++n)start=line.find(',',start)+1;
        int x=std::stoi(line.substr(start));wrap|=x<=16||x>=width-17;
    }
    require(wrap,"Longitude wrap missed");
    std::cout<<"clean "<<clean.confirmed<<", split offsets "<<raw.crossing_displaced<<", export offsets "<<export_error.export_displaced<<'\n';
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
