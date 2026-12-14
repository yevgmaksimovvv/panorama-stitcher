#include "fisheye_packed_seams.hpp"
#include "panorama/detail/fisheye_native_matching.hpp"
#include "panorama/native_blend.hpp"
#include "panorama/resampling.hpp"
#include "panorama/seam.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace panorama::fisheye_cli {
namespace {
using Ray=cv::Vec3d;
using Colour=cv::Vec3d;
using Rgba=cv::Vec4b;
using Label=std::uint8_t;
constexpr auto limit=NativeBlendConfig{}.maximum_colour_difference;
constexpr int patch_margin=seam_template_radius+1; // include interpolation taps
constexpr int search_band=seam_template_radius+seam_search_radius;
constexpr std::size_t graph_budget=300'000;
const auto linear=detail::native_fisheye::linear_table();

Ray direction(int p,int w,int h) {
    const auto d=equirectangular_direction({double(p%w),double(p/w)},w,h);
    return {d.x,d.y,d.z};
}
Colour decoded_colour(Rgba c) { return {linear[c[0]],linear[c[1]],linear[c[2]]}; }
Rgba encode(Colour c) {
    Rgba out;
    for(int k=0;k<3;++k)out[k]=cv::saturate_cast<Label>(255*linear_to_srgb(c[k]));
    out[3]=255;
    return out;
}

template<class Visit>
void neighbours(int p,int w,int area,Visit&& visit) {
    const int x=p%w;
    visit(p-x+(x+w-1)%w);visit(p-x+(x+1)%w);
    if(p>=w)visit(p-w);
    if(p+w<area)visit(p+w);
}

struct Window {
    SeamChart chart;
    cv::Point2d minimum,maximum;
    bool contains(cv::Point2d p,int margin=0) const {
        return p.x>=minimum.x-margin&&p.x<=maximum.x+margin&&p.y>=minimum.y-margin&&p.y<=maximum.y+margin;
    }
};
Window footprint(const SeamLandmark& feature) {
    const auto p=feature.first,q=feature.status==SeamLandmarkStatus::confirmed?p:feature.second;
    return {seam_chart(feature.yaw,feature.pitch),
        {double(std::min(p.x,q.x)-patch_margin),double(std::min(p.y,q.y)-patch_margin)},
        {double(std::max(p.x,q.x)+patch_margin),double(std::max(p.y,q.y)+patch_margin)}};
}

using Observed=std::array<std::optional<Colour>,2>;
double excess(Colour a,Colour b,const Observed& first,const Observed& second,bool signed_gradient) {
    if(signed_gradient){
        Colour low{},high{};
        bool measured=false;
        for(int lens:{0,1})if(first[lens]&&second[lens]){
            const auto gradient=*first[lens]-*second[lens];
            if(!measured)low=high=gradient;
            else for(int channel=0;channel<3;++channel){
                low[channel]=std::min(low[channel],gradient[channel]);
                high[channel]=std::max(high[channel],gradient[channel]);
            }
            measured=true;
        }
        if(!measured)return std::numeric_limits<double>::infinity();
        const auto gradient=a-b;
        double error=0.;
        for(int channel=0;channel<3;++channel)
            error=std::max({error,low[channel]-gradient[channel],gradient[channel]-high[channel]});
        return error;
    }
    Colour natural{};
    for(int lens:{0,1})if(first[lens]&&second[lens])
        for(int ch=0;ch<3;++ch)
            natural[ch]=std::max(natural[ch],std::abs((*first[lens])[ch]-(*second[lens])[ch]));
    double error=0.;
    for(int ch=0;ch<3;++ch)error=std::max(error,std::abs(a[ch]-b[ch])-natural[ch]);
    return error;
}

struct Pixel {
    int index;
    Observed samples;
};
}

static PackedSeamCandidate propose_seams(const cv::Mat& prior,const RgbImage& owner_map,
        std::span<const SeamLandmark> landmarks,const PackedSeamSample& sample,bool signed_gradient,
        std::span<const Label> protected_pixels={}) {
    if(prior.type()!=CV_8UC4 || !prior.isContinuous() || !prior.rows || prior.cols!=2*prior.rows ||
       owner_map.width!=std::size_t(prior.cols)||owner_map.height!=std::size_t(prior.rows)||
       owner_map.pixels.size()!=3*prior.total()||prior.total()>8'000'000)
        throw std::invalid_argument("Unsupported packed seam grid");

    PackedSeamCandidate trial;
    if(std::ranges::none_of(landmarks,[](const auto& p){return p.status==SeamLandmarkStatus::crossing_displaced;}))
        return trial;

    const int w=prior.cols,h=prior.rows,area=int(prior.total());
    std::vector<Ray> rays(area);
    std::vector<Label> original(area),locked(area),protection_checked(area);
    std::vector<int> index(area,-1);
    if(!protected_pixels.empty()) {
        if(protected_pixels.size()!=locked.size())
            throw std::invalid_argument("Protected seam mask differs from the selected raster");
        std::copy(protected_pixels.begin(),protected_pixels.end(),locked.begin());
    }
    for(int i=0;i<area;++i) {
        rays[i]=direction(i,w,h);
        original[i]=owner_map.pixels[3*i+1];
        if(original[i]>2||prior.ptr<Rgba>()[i][3]!=255)
            throw std::invalid_argument("Packed seam repair requires an opaque two-lens export");
    }
    auto labels=original;
    trial.rgba=prior.clone();
    const auto* basis=prior.ptr<Rgba>();
    auto* out=trial.rgba.ptr<Rgba>();

    std::vector<Window> protected_windows;
    for(const auto& item:landmarks)
        if(item.status==SeamLandmarkStatus::confirmed||item.status==SeamLandmarkStatus::single_source_displaced)
            protected_windows.push_back(footprint(item));

    for(const auto& item:landmarks) {
        if(item.status!=SeamLandmarkStatus::crossing_displaced)continue;
        const auto shape=footprint(item);
        ++trial.proposals;
        bool feasible=false;
        for(int band:{search_band,2*search_band,4*search_band}) {
            std::vector<Pixel> pixels;
            std::vector<std::uint32_t> group;
            for(int p=0;p<area;++p) {
                if(!labels[p]||rays[p].dot(shape.chart.forward)<.35)continue;
                const auto point=shape.chart.coordinate(rays[p]);
                if(!shape.contains(point,band))continue;
                if(pixels.size()==graph_budget)break;
                if(!protection_checked[p]) {
                    if(std::ranges::any_of(protected_windows,[&](const auto& region){
                        return rays[p].dot(region.chart.forward)>.35&&region.contains(region.chart.coordinate(rays[p]));
                    }))locked[p]=255;
                    protection_checked[p]=255;
                }
                index[p]=int(pixels.size());
                group.push_back(shape.contains(point));
                pixels.push_back({p,{sample(0,rays[p]),sample(1,rays[p])}});
            }
            if(pixels.size()==graph_budget||std::ranges::none_of(group,[](auto g){return g!=0;})) {
                for(const auto& pixel:pixels)index[pixel.index]=-1;
                continue;
            }

            std::array cost{std::vector<double>(pixels.size()), std::vector<double>(pixels.size())};
            std::vector<Label> allowed(pixels.size());
            for(std::size_t i=0;i<pixels.size();++i) {
                const auto& pixel=pixels[i];
                const int p=pixel.index,lens=labels[p]-1;
                const auto a=pixel.samples[lens],b=pixel.samples[1-lens];
                allowed[i]=labels[p];
                if(locked[p]||!a||!b)continue;
                const auto actual=decoded_colour(out[p]);
                if(cv::norm(actual-*a,cv::NORM_INF)>limit)continue;
                bool clipped=false;
                for(int ch=0;ch<3;++ch)
                    clipped|=((*b)[ch]<=linear[0]&&actual[ch]>linear[0])||((*b)[ch]>=linear[255]&&actual[ch]<linear[255]);
                if(clipped)continue;
                allowed[i]=3;
                cost[1-lens][i]=cv::norm(actual-*b,cv::NORM_L2SQR)+1e-6;
            }

            const auto render=[&](const Pixel& n,int lens){
                if(original[n.index]==lens+1)return decoded_colour(basis[n.index]);
                if(n.samples[lens])return decoded_colour(encode(*n.samples[lens]));
                return decoded_colour(out[n.index]); // this label is pinned out by the allowed mask
            };
            std::vector<DirectedSeamEdge> edges;
            for(std::size_t i=0;i<pixels.size();++i) {
                const auto& left=pixels[i];
                neighbours(left.index,w,area,[&](int q){
                    const int j=index[q];
                    if(j<0){allowed[i]&=labels[left.index];return;}
                    if(j<=int(i))return;
                    const auto& right=pixels[std::size_t(j)];
                    const auto permit=[&](int a,int b){
                        if(labels[left.index]==a+1&&labels[q]==b+1)return true;
                        return excess(render(left,a),render(right,b),left.samples,right.samples,signed_gradient)<=limit;
                    };
                    double weight=1e-6;
                    for(const auto* vertex:{&left,&right}) {
                        const auto retained=decoded_colour(out[vertex->index]);
                        weight+=cv::norm(vertex->samples[0].value_or(retained)-vertex->samples[1].value_or(retained),cv::NORM_L2SQR);
                    }
                    edges.push_back({i,std::size_t(j),weight,weight,permit(0,1),permit(1,0)});
                });
            }

            const auto cut=grouped_directed_binary_cut(cost[0],cost[1],edges,group,allowed);
            for(const auto& pixel:pixels)index[pixel.index]=-1;
            if(!cut.constraints_satisfied)continue;
            feasible=true;
            for(std::size_t i=0;i<pixels.size();++i) {
                const auto& pixel=pixels[i];
                const int p=pixel.index;
                const auto label=cut.labels[i];
                if(labels[p]!=label){
                    if(label==original[p]) out[p]=basis[p];
                    else out[p]=encode(pixel.samples.at(label-1).value());
                    labels[p]=label;
                }
                if(group[i])locked[p]=255;
            }
            break;
        }
        trial.rejected+=!feasible;
    }
    trial.owners=owner_map;
    trial.changes.resize(std::size_t(area));
    for(int p=0;p<area;++p)if(labels[p]!=original[p]){
        trial.owners.pixels[3*p+1]=labels[p];
        trial.changes[p]=255;
        ++trial.moved;
    }
    return trial;
}

static std::size_t audit_seams(const cv::Mat& before,const PackedSeamCandidate& candidate,
        const RgbImage& old_owners,const PackedSeamSample& sample,bool signed_gradient) {
    if(before.type()!=CV_8UC4||before.size()!=candidate.rgba.size()||candidate.rgba.type()!=CV_8UC4||
       before.total()!=candidate.changes.size()||old_owners.pixels.size()!=3*before.total()||
       candidate.owners.pixels.size()!=old_owners.pixels.size())
        throw std::invalid_argument("Packed seam colour audit differs from the selected grid");
    const auto* a=before.ptr<Rgba>(),*b=candidate.rgba.ptr<Rgba>();
    const int w=before.cols,h=before.rows,area=int(before.total());
    const auto& owners=candidate.owners.pixels;
    std::size_t rejected=0;
    for(int p=0;p<area;++p) {
        const auto lens=owners[3*p+1];
        const bool changed=lens!=old_owners.pixels[3*p+1];
        if(a[p][3]!=b[p][3]||changed!=(candidate.changes[p]!=0)||(!changed&&a[p]!=b[p]))
            throw std::runtime_error("Packed seam repair changed undeclared pixels");
        if(changed){
            if(lens==0||lens>2)throw std::runtime_error("Invalid selected lens");
            const auto rgb=sample(lens-1,direction(p,w,h));
            if(!rgb||b[p]!=encode(*rgb))throw std::runtime_error("Selected sample differs from the acquired lens");
        }
        for(const int q:{p-p%w+(p%w+1)%w,p+w}) {
            if(q>=area || (!candidate.changes[p]&&!candidate.changes[q]) || lens==owners[3*q+1])continue;
            const auto vp=direction(p,w,h),vq=direction(q,w,h);
            const Observed u{sample(0,vp),sample(1,vp)},v{sample(0,vq),sample(1,vq)};
            if((!u[0]||!v[0])&&(!u[1]||!v[1])){++rejected;continue;}
            const auto old=excess(decoded_colour(a[p]),decoded_colour(a[q]),u,v,signed_gradient);
            const auto fresh=excess(decoded_colour(b[p]),decoded_colour(b[q]),u,v,signed_gradient);
            rejected+=fresh>limit&&fresh>old+1e-12;
        }
    }
    return rejected;
}

PackedSeamCandidate propose_packed_seams(const cv::Mat& prior,const RgbImage& owner_map,
        std::span<const SeamLandmark> landmarks,const PackedSeamSample& sample) {
    return propose_seams(prior,owner_map,landmarks,sample,false);
}

PackedSeamCandidate propose_signed_factory_seams(const cv::Mat& prior,const RgbImage& owner_map,
        std::span<const SeamLandmark> landmarks,const PackedSeamSample& sample,
        std::span<const std::uint8_t> protected_pixels) {
    return propose_seams(prior,owner_map,landmarks,sample,true,protected_pixels);
}

std::size_t audit_packed_seam_colours(const cv::Mat& before,const PackedSeamCandidate& candidate,
        const RgbImage& old_owners,const PackedSeamSample& sample) {
    return audit_seams(before,candidate,old_owners,sample,false);
}

std::size_t audit_signed_factory_seam_colours(const cv::Mat& before,const PackedSeamCandidate& candidate,
        const RgbImage& old_owners,const PackedSeamSample& sample) {
    return audit_seams(before,candidate,old_owners,sample,true);
}

}
