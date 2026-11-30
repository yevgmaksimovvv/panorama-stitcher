#include "fisheye_registered_contour.hpp"
#include "fisheye_commands.hpp"
#include "panorama/native_blend.hpp"
#include "panorama/resampling.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <map>
#include <set>

namespace panorama::fisheye_cli {
namespace {

constexpr auto limit=NativeBlendConfig{}.maximum_colour_difference;
constexpr auto detail_limit=NativeBlendConfig{}.maximum_native_gradient;
using Codes=std::array<double,3>;
using Edge=std::pair<std::size_t,std::size_t>;

struct ContourRaster {
    const RegisteredNadirView &view;
    std::span<const std::uint8_t> blended;
    const FloorContourSources &sources;
    const FloorContourProjection &projection;
    std::array<double,256> lin;

    const auto *reference(std::size_t p) const {return blended.data()+4*p;}
    const auto *selected(std::size_t p) const {return view.rgb.pixels.data()+3*p;}
    bool observed(std::size_t p) const {return reference(p)[3]==255;}
    bool edited(std::size_t p,const RgbImage &candidate) const {
        const auto *pixel=candidate.pixels.data()+3*p;
        return !view.floor[p] && !std::equal(pixel,pixel+3,reference(p));
    }
    std::optional<Codes> gradient(std::size_t p,std::size_t q,bool aligned) const {
        const std::array<std::span<const std::uint8_t>,2> samples{
            sources.rgba[1-projection.moving],
            aligned?std::span<const std::uint8_t>(projection.warped_rgba):
                    std::span<const std::uint8_t>(sources.rgba[projection.moving])};
        Codes result{};
        bool acquired=false;
        for(const auto &sample:samples){
            const auto *a=sample.data()+4*p,*b=sample.data()+4*q;
            if(a[3]!=255 || b[3]!=255)continue;
            acquired=true;
            for(std::size_t c=0;c<3;++c)
                result[c]=std::max(result[c],std::abs(lin[a[c]]-lin[b[c]]));
        }
        return acquired?std::optional(result):std::nullopt;
    }
    double excess(const std::uint8_t *a,const std::uint8_t *b,const Codes &g) const {
        double excess=0.;
        for(std::size_t c=0;c<3;++c)excess=std::max(excess,std::abs(lin[a[c]]-lin[b[c]])-g[c]);
        return excess;
    }
    void neighbours(std::size_t p,const auto &op) const {
        const auto w=view.rgb.width,area=w*view.rgb.height,x=p%w,row=p-x;
        op(row+(x+w-1)%w);
        op(row+(x+1)%w);
        if(p>=w)op(p-w);
        if(p+w<area)op(p+w);
    }
    bool protects_donor(std::size_t p) const {
        bool result=view.floor[p];
        neighbours(p,[&](auto q){result|=bool(view.floor[q]);});
        return result;
    }
};

struct ObservedAudit {
    std::size_t samples=0,unknown=0;
    std::set<Edge> defects;
};

ObservedAudit inspect(const ContourRaster &r,const RgbImage &candidate) {
    ObservedAudit audit;
    const auto w=candidate.width,area=w*candidate.height;
    const auto edge=[&](std::size_t a,std::size_t b) {
        if(!r.observed(a)||!r.observed(b)||r.view.floor[a]||r.view.floor[b]||
            (!r.edited(a,candidate)&&!r.edited(b,candidate)))
            return;
        const auto before=r.gradient(a,b,false),after=r.gradient(a,b,true);
        if(!before||!after){++audit.unknown;return;}
        ++audit.samples;
        const auto original=r.excess(r.reference(a),r.reference(b),*before);
        if(r.excess(candidate.pixels.data()+3*a,candidate.pixels.data()+3*b,*after)>std::max(original,limit))
            audit.defects.emplace(std::min(a,b),std::max(a,b));
    };
    for(std::size_t p=0;p<area;++p) {
        edge(p,p-p%w+(p%w+1)%w);
        if(p+w<area)edge(p,p+w);
    }
    return audit;
}

struct Arc {std::size_t to;double bound;};

// An interval on a pair's luminance change is two difference inequalities.
// Relax from the unchanged image, rejecting any negative cycle.
std::optional<std::vector<double>> feasible(const std::vector<std::vector<Arc>> &graph) {
    std::deque<std::size_t> next;
    const auto n=graph.size();
    std::vector<bool> queued(n,true);
    std::vector<std::size_t> visits(n,1);
    std::vector<double> costs(n,0.);
    for(std::size_t i=0;i<n;++i)next.push_back(i);
    while(!next.empty()) {
        const auto v=next.front();
        next.pop_front();
        queued[v]=false;
        for(const auto &edge:graph[v]) {
            const auto proposal=costs[v]+edge.bound;
            if(proposal>=costs[edge.to]-1.e-12)continue;
            costs[edge.to]=proposal;
            if(queued[edge.to])continue;
            if(++visits[edge.to]>n)return {};
            queued[edge.to]=true;
            next.push_back(edge.to);
        }
    }
    const auto stationary=costs.front();
    for(auto &v:costs)v-=stationary;
    return costs;
}

bool propose(const ContourRaster &r,const std::set<Edge> &defects,RgbImage &candidate) {
    const auto w=r.view.rgb.width,h=r.view.rgb.height;
    const auto radius=int(std::ceil(limit/detail_limit));
    const auto &labels=r.sources.selected_owner;
    std::vector<std::size_t> pixels{0};
    std::map<std::size_t,std::size_t> nodes;
    const auto populate=[&](std::size_t centre) {
        for(int dy=-radius;dy<=radius;++dy)for(int dx=-radius;dx<=radius;++dx) {
            if(dx*dx+dy*dy>radius*radius)continue;
            const auto y=int(centre/w)+dy,x=(int(centre%w)+dx+int(w))%int(w);
            if(y<0||y>=int(h))continue;
            const auto p=std::size_t(y)*w+x;
            if(!labels[p]||!r.observed(p)||r.view.coverage[p]!=255||r.protects_donor(p))
                continue;
            const auto *rgb=r.selected(p);
            if(std::any_of(rgb,rgb+3,[](auto v){return v==0||v==255;}))continue;
            if(nodes.emplace(p,pixels.size()).second)pixels.push_back(p);
        }
    };
    for(const auto &[a,b]:defects) {
        if(!labels[a]||!labels[b]||labels[a]==labels[b])return false;
        populate(a);
        populate(b);
    }
    if(nodes.empty())return false;

    std::vector<std::vector<Arc>> graph(pixels.size());
    const auto constrain=[&](std::size_t a,std::size_t b,double low,double high) {
        if(low>high)return false;
        graph[a].push_back({b,high});
        graph[b].push_back({a,-low});
        return true;
    };
    const auto index=[&](std::size_t p){const auto it=nodes.find(p);return it==nodes.end()?0:it->second;};
    std::set<Edge> affected;
    for(const auto &[p,node]:nodes) {
        const auto *rgb=r.selected(p);
        double low=-limit,high=limit;
        for(std::size_t c=0;c<3;++c) {
            low=std::max(low,r.lin[1]-r.lin[rgb[c]]);
            high=std::min(high,r.lin[254]-r.lin[rgb[c]]);
        }
        if(!constrain(0,node,low,high))return false;
        r.neighbours(p,[&](auto q){affected.emplace(std::min(p,q),std::max(p,q));});
    }
    const auto rounding=[&](std::uint8_t code) {
        const auto maximum=std::min(.999,r.lin[code]+limit);
        const auto hi=std::min(std::ptrdiff_t(254),std::ranges::lower_bound(r.lin,maximum)-r.lin.begin());
        return .5*(r.lin[hi+1]-r.lin[hi]);
    };
    for(const auto &[p,q]:affected) {
        const auto a=index(p),b=index(q);
        const auto before=r.gradient(p,q,false),after=r.gradient(p,q,true);
        if(!labels[p]||!labels[q]||r.view.floor[p]||r.view.floor[q]||!before||!after) {
            constrain(0,a,0.,0.);
            constrain(0,b,0.,0.);
            continue;
        }
        const auto upper=labels[p]==labels[q]?detail_limit:2.*limit;
        double low=-upper,high=upper;
        const auto prior=std::max(limit,r.excess(r.reference(p),r.reference(q),*before));
        const auto *x=r.selected(p),*y=r.selected(q);
        const bool target=defects.contains({p,q});
        for(std::size_t c=0;c<3;++c){
            const auto current=r.lin[y[c]]-r.lin[x[c]];
            const auto possible=(*after)[c]+prior-(target?rounding(x[c])+rounding(y[c]):0.);
            low=std::max(low,-possible-current);
            high=std::min(high,possible-current);
        }
        if(!constrain(a,b,low,high))return false;
    }
    const auto shifts=feasible(graph);
    if(!shifts)return false;
    for(const auto &[p,node]:nodes) {
        auto *rgb=candidate.pixels.data()+3*p;
        const auto *before=r.selected(p);
        for(std::size_t c=0;c<3;++c) {
            const auto adjusted=std::clamp(r.lin[before[c]]+(*shifts)[node],0.,1.);
            rgb[c]=std::uint8_t(std::lround(255.*linear_to_srgb(adjusted)));
            if(!rgb[c]||rgb[c]==255)return false;
        }
    }
    return true;
}

bool validate_tone(const ContourRaster &r,const RgbImage &candidate,RegisteredContourAudit &audit) {
    const auto half_code=[](std::uint8_t c){
        const auto centre=srgb_to_linear(c/255.);
        return std::max(srgb_to_linear(std::min(255.,c+.5)/255.)-centre,
                        centre-srgb_to_linear(std::max(0.,c-.5)/255.));
    };
    const auto area=candidate.width*candidate.height;
    const auto &labels=r.sources.selected_owner;
    for(std::size_t p=0;p<area;++p) {
        const auto *a=r.selected(p),*b=candidate.pixels.data()+3*p;
        if(std::equal(a,a+3,b))continue;
        ++audit.corrected_pixels;
        if(!labels[p]||r.protects_donor(p)||r.view.coverage[p]!=255)
            return false;
        double low=-limit,high=limit;
        for(std::size_t c=0;c<3;++c) {
            if(!b[c]||b[c]==255)return false;
            low=std::max(low,srgb_to_linear((b[c]-.5)/255.)-r.lin[a[c]]);
            high=std::min(high,srgb_to_linear((b[c]+.5)/255.)-r.lin[a[c]]);
        }
        if(low>high)return false;
        bool detail=true;
        r.neighbours(p,[&](auto q) {
            if(labels[p]!=labels[q])return;
            if(q<p&&!std::equal(r.selected(q),r.selected(q)+3,candidate.pixels.data()+3*q))
                return;
            ++audit.detail_edges;
            const auto *x=r.selected(q),*y=candidate.pixels.data()+3*q;
            for(std::size_t c=0;c<3;++c) {
                const auto drift=(r.lin[y[c]]-r.lin[x[c]])-(r.lin[b[c]]-r.lin[a[c]]);
                detail&=std::abs(drift)<=detail_limit+half_code(b[c])+half_code(y[c])+1.e-12;
            }
        });
        if(!detail)return false;
    }
    return true;
}

} // namespace

RegisteredContourAudit verify_registered_contour(RegisteredNadirView &view,
    std::span<const std::uint8_t> blended_before_contour,
    const FloorContourSources &sources,const FloorContourProjection &projection) {
    RegisteredContourAudit result;
    const auto area=view.rgb.width*view.rgb.height;
    if(!area||projection.moving>=2||projection.warped_rgba.size()!=4*area||
        blended_before_contour.size()!=4*area||sources.selected_owner.size()!=area||
        sources.rgba[0].size()!=4*area||sources.rgba[1].size()!=4*area||
        view.coverage.size()!=area||view.floor.size()!=area||view.rgb.pixels.size()!=3*area)
        return result;
    ContourRaster raster{view,blended_before_contour,sources,projection,{}};
    for(std::size_t c=0;c<raster.lin.size();++c)raster.lin[c]=srgb_to_linear(c/255.);
    const auto before=inspect(raster,view.rgb);
    result.conflicts_before=before.defects.size();
    result.conflicts_after=before.defects.size();
    result.observed_edges=before.samples;
    result.unmeasured=before.unknown;
    if(!before.samples || before.unknown)
        return result;
    if(!before.defects.empty()) {
        auto candidate=view.rgb;
        if(!propose(raster,before.defects,candidate)||!validate_tone(raster,candidate,result)){
            result.decision="no_protected_colour_solution";
            return result;
        }
        const auto after=inspect(raster,candidate);
        result.conflicts_after=after.defects.size();
        result.observed_edges=after.samples;
        result.unmeasured=after.unknown;
        if(after.unknown||!after.defects.empty()){
            result.decision="encoded_colour_not_preserved";
            return result;
        }
        view.rgb=std::move(candidate);
    }
    result.decision="verified";
    return result;
}
} // namespace panorama::fisheye_cli
