#pragma once

#include <opencv2/core.hpp>
#include "gcgraph.hpp"
#include "panorama/native_blend.hpp"
#include "panorama/seam.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <vector>

namespace panorama::fisheye_cli::subject {
using RGB=cv::Vec3b;
using RGBA=cv::Vec4b;
using Label=std::uint8_t;
constexpr Label missing=255;
constexpr double seam_colour_limit=NativeBlendConfig{}.maximum_colour_difference;

template<class Visit>
void neighbours(int p,int w,int h,Visit visit) {
    const int x=p%w;
    visit(p-x+(x+w-1)%w); visit(p-x+(x+1)%w);
    if(p>=w)visit(p-w);
    if(p+w<w*h)visit(p+w);
}

inline double colour_distance(RGB a,RGB b) {
    const auto delta=cv::Vec3i(a)-cv::Vec3i(b);
    return delta.dot(delta);
}

// Projected samples already include the camera's measured gains. Use the
// locally built OpenCV GCGraph and its COST_COLOR pairwise term on the final
// angular grid. Forbid direction-specific cuts which invent a new colour jump.
template<class Read>
std::vector<Label> propose(int w,int h,std::span<const Label> original,std::span<const Label> locked,
                           const std::array<double,256>& linear,Read read) {
    std::vector<Label> owners(original.begin(),original.end());
    std::map<std::pair<Label,Label>,std::vector<int>> seeds;
    for(int p=0;p<w*h;++p)if(!locked[p]&&owners[p]!=missing)neighbours(p,w,h,[&](int q){
        if(p<q&&!locked[q]&&owners[q]!=missing&&owners[p]!=owners[q]){
            auto& starts=seeds[std::minmax(owners[p],owners[q])];
            starts.push_back(p); starts.push_back(q);
        }
    });
    const auto excess=[&](RGB a,RGB b,RGB c,RGB d){
        double worst=0.;
        for(int i=0;i<3;++i)worst=std::max(worst,std::abs(linear[a[i]]-linear[d[i]])-
            std::max(std::abs(linear[a[i]]-linear[c[i]]),std::abs(linear[b[i]]-linear[d[i]])));
        return worst;
    };
    const int radius=std::max(2,w/64);
    std::vector<int> index(w*h,-1);
    for(const auto& [pair,starts]:seeds){
        const auto [a,b]=pair;
        struct Node {int pixel,depth;RGB first,second;Label allowed;};
        std::vector<Node> nodes;
        const auto add=[&](int p,int depth){
            if(index[p]!=-1 || locked[p] || (owners[p]!=a && owners[p]!=b))return;
            const auto v=read(a,p),u=read(b,p);
            if(!v||!u){index[p]=-2;return;}
            const auto current=owners[p]==a?*v:*u, alternative=owners[p]==a?*u:*v;
            Label allowed=3;
            for(int c=0;c<3;++c)if((current[c]!=255&&alternative[c]==255)||(current[c]!=0&&alternative[c]==0))
                allowed=owners[p]==a?1:2;
            index[p]=int(nodes.size());nodes.push_back({p,depth,*v,*u,allowed});
        };
        for(int p:starts)add(p,0);
        for(std::size_t k=0;k<nodes.size();++k) {
            const auto node=nodes[k];
            if(node.depth<radius)neighbours(node.pixel,w,h,[&](int q){add(q,node.depth+1);});
        }
        if(!nodes.empty()){
            cv::detail::GCGraph<double> graph(int(nodes.size()),int(nodes.size()*4));
            double hard=2.;
            for(const auto& n:nodes){graph.addVtx();hard+=4.*(1+2*colour_distance(n.first,n.second));}
            const auto weight=[](const Node& n,const Node& m){
                return 1.+colour_distance(n.first,n.second)+colour_distance(m.first,m.second);};
            std::size_t arcs=0;
            const auto constraint=[&](const Node& n,const Node& m){
                const int p=n.pixel,q=m.pixel;
                return DirectedSeamEdge{std::size_t(index[p]),std::size_t(index[q]),weight(n,m),weight(n,m),
                    (owners[p]==a && owners[q]==b)||excess(n.first,n.second,m.first,m.second)<=seam_colour_limit,
                    (owners[p]==b && owners[q]==a)||excess(n.second,n.first,m.second,m.first)<=seam_colour_limit};
            };
            for(std::size_t k=0;k<nodes.size();++k){
                auto& n=nodes[k];const int p=n.pixel;
                neighbours(p,w,h,[&](int q){
                    const int j=index[q];
                    if(j<0){n.allowed=owners[p]==a?1:2;return;}
                    if(j<=int(k))return;
                    const auto edge=constraint(n,nodes[j]);
                    graph.addEdges(int(k),j,edge.allow_ab?edge.cost_ab:hard,edge.allow_ba?edge.cost_ba:hard);
                    ++arcs;
                });
                graph.addTermWeights(int(k),n.allowed==1?hard:0.,n.allowed==2?hard:0.);
            }
            if(!arcs){std::fill(index.begin(),index.end(),-1);continue;}
            const auto flow=graph.maxFlow();
            std::vector<Label> next(nodes.size());bool safe=true;
            for(std::size_t k=0;k<nodes.size();++k){
                const int code=graph.inSourceSegment(int(k))?1:2;
                next[k]=code==1?a:b;safe &= (nodes[k].allowed&code)!=0;
            }
            double before=0.,after=0.;
            for(std::size_t k=0;k<nodes.size();++k){
                const auto& n=nodes[k];
                neighbours(n.pixel,w,h,[&](int q){
                    const int j=index[q];if(j<=int(k))return;
                    const auto& m=nodes[j];
                    if(owners[n.pixel]!=owners[q])before+=weight(n,m);
                    if(next[k]==next[j])return;
                    after+=weight(n,m);
                    if(next[k]==owners[n.pixel]&&next[j]==owners[q])return;
                    const double error=next[k]==a?excess(n.first,n.second,m.first,m.second)
                                                :excess(n.second,n.first,m.second,m.first);
                    safe &= error<=seam_colour_limit;
                });
            }
            // On a flat cost plateau the upstream tree labels may not
            // realise the computed flow. Recover an exact feasible cut on
            // the same graph with the project's directed cut solver.
            if(!safe || after!=flow){
                std::vector<DirectedSeamEdge> edges;edges.reserve(arcs);
                std::vector<Label> allowed;
                for(std::size_t k=0;k<nodes.size();++k){
                    const auto& n=nodes[k];allowed.push_back(n.allowed);
                    neighbours(n.pixel,w,h,[&](int q){
                        if(index[q]>int(k))edges.push_back(constraint(n,nodes[index[q]]));
                    });
                }
                const std::vector<double> zeros(nodes.size());
                const std::vector<std::uint32_t> independent(nodes.size());
                const auto exact=grouped_directed_binary_cut(zeros,zeros,edges,independent,allowed);
                safe=exact.constraints_satisfied && exact.energy==flow;
                if(safe){after=exact.energy;for(std::size_t k=0;k<nodes.size();++k)next[k]=exact.labels[k]==1?a:b;}
            }
            if(safe&&after<before)
                for(std::size_t k=0;k<nodes.size();++k)owners[nodes[k].pixel]=next[k];
        }
        std::fill(index.begin(),index.end(),-1);
    }
    return owners;
}
} // namespace panorama::fisheye_cli::subject
