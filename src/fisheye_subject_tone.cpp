#include "fisheye_subject_tone.hpp"
#include "fisheye_subject_band.hpp"
#include <algorithm>
#include <cmath>

namespace panorama::fisheye_cli::subject {

bool colour_component(const cv::Mat& prior,cv::Mat& edited,std::span<const int> pixels,
                      std::span<const Label> owners,const NativeColour& read,std::vector<int>& index) {
    const auto w=prior.cols, h=prior.rows;
    std::vector<cv::Vec3d> offsets(pixels.size()), boundary(pixels.size());
    std::vector<int> degree(pixels.size());
    std::vector<std::array<int,4>> adjacent(pixels.size());
    std::vector<RGB> donor(pixels.size());
    for(std::size_t i=0;i<pixels.size();++i)index[pixels[i]]=int(i);
    std::size_t sides=0;
    bool supported=true;
    for(std::size_t i=0;i<pixels.size();++i){
        const int p=pixels[i];
        const auto src=read(owners[p],p);
        if(!src){supported=false;break;}
        donor[i]=*src;
        neighbours(p,w,h,[&](int q){
            if(index[q]>=0 && owners[q]==owners[p]){
                adjacent[i][degree[i]++]=index[q];return;
            }
            const auto context=read(owners[p],q);
            const auto previous=prior.ptr<RGBA>()[q];
            if(!context||previous[3]!=255){supported=false;return;}
            for(int ch=0;ch<3;++ch)boundary[i][ch]+=int(previous[ch])-(*context)[ch];
            ++sides;
        });
    }
    for(int p:pixels)index[p]=-1;
    if(!supported||!sides)return false;
    cv::Vec3d mean{};for(const auto& v:boundary)mean+=v;
    std::fill(offsets.begin(),offsets.end(),mean/double(sides));
    // Discrete Dirichlet problem for each donor. Its gradients supply the
    // detail; the offset reconciles the photographed boundary colours.
    for(int iteration=0;iteration<4000;++iteration){
        double largest=0.;
        for(std::size_t i=0;i<pixels.size();++i){
            auto next=boundary[i];
            for(int j=0;j<degree[i];++j)next+=offsets[adjacent[i][j]];
            const int y=pixels[i]/w;
            const auto change=next/double(4-(y==0)-(y==h-1))-offsets[i];
            largest=std::max(largest,cv::norm(change,cv::NORM_INF));
            offsets[i]+=1.75*change;
        }
        if(largest>=.001)continue;
        for(std::size_t i=0;i<pixels.size();++i){
            auto& out=edited.ptr<RGBA>()[pixels[i]];
            for(int ch=0;ch<3;++ch)out[ch]=std::clamp(std::lround(donor[i][ch]+offsets[i][ch]),0L,255L);
        }
        return true;
    }
    return false;
}
}
