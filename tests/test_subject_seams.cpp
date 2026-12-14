#include "fisheye_subject_band.hpp"
#include "fisheye_subject_tone.hpp"
#include "panorama/image.hpp"
#include <iostream>

using namespace panorama::fisheye_cli::subject;
namespace {
void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}

void intact_subject(int shift) {
    constexpr int w=512,h=256;
    std::vector<Label> old(w*h),locked(w*h);
    auto select_x=[&](int p){return (p%w-shift+w)%w;};
    auto foreground=[&](int p){const int x=select_x(p),y=p/w;return x>=253&&x<=258&&y>=96&&y<156;};
    for(int p=0;p<w*h;++p){old[p]=select_x(p)<256?0:1;locked[p]=p/w<2 || p/w>=h-2;}
    auto read=[&](Label f,int p)->std::optional<RGB>{
        if(p/w<1||p/w>=h-1)return {};
        const auto v=std::uint8_t(f==0&&foreground(p)?37:120);
        return RGB{v,v,v};
    };
    std::array<double,256> linear{};for(int i=0;i<256;++i)linear[i]=panorama::srgb_to_linear(i/255.);
    const auto next=propose(w,h,old,locked,linear,read);
    std::array<std::size_t,2> counts{};
    for(int p=0;p<w*h;++p){
        if(foreground(p))++counts.at(next[p]);
        if(locked[p])require(next[p]==old[p],"Locked boundary changed ownership");
    }
    require(!counts[0]||!counts[1],"Optimised seam still split the moving subject");
}

void donor_detail(){
    constexpr int w=16,h=8;
    cv::Mat prior(h,w,CV_8UC4,cv::Scalar(95,95,95,255)),edited=prior.clone();
    std::vector<int> pixels,index(w*h,-1);std::vector<Label> owners(w*h,0);
    for(int y=2;y<6;++y)for(int x=5;x<10;++x)pixels.push_back(y*w+x);
    const auto sample=[](Label,int p)->std::optional<RGB>{
        const std::uint8_t v=p==3*w+7?40:105;return RGB{v,v,v};
    };
    require(colour_component(prior,edited,pixels,owners,sample,index),"Measured donor was refused");
    for(int p=0;p<w*h;++p){
        const auto v=edited.ptr<RGBA>()[p];require(v[3]==255,"Alpha changed");
        require(v[0]==(p==3*w+7?30:95),"Boundary colour or donor contrast was lost");
        require(index[p]==-1,"Stale component membership");
    }
    edited=prior.clone();
    require(!colour_component(prior,edited,pixels,owners,[&](Label f,int p)->std::optional<RGB>{
        return p==w+5?std::nullopt:sample(f,p);},index),"Missing donor footprint was accepted");
    require(cv::norm(prior,edited,cv::NORM_INF)==0,"Failed solve altered pixels");
}
}
int main()try{
    intact_subject(0);intact_subject(256);donor_detail();
    std::cout<<"Subject, longitude wrap, protected regions and source contrast passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
