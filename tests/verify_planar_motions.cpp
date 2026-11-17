#include "native_probe_io.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <optional>

// No production homography/lens/sampler/J-linkage library is linked.
using namespace verification::native_io;
namespace {
using R=long double;
using Matrix=std::array<R,9>;
struct Point{R x=0,y=0;};
struct Pair{Point source,target;std::size_t cluster=0;};
Matrix inverse(const Matrix &h){
    Matrix c{h[4]*h[8]-h[5]*h[7],h[2]*h[7]-h[1]*h[8],h[1]*h[5]-h[2]*h[4],
              h[5]*h[6]-h[3]*h[8],h[0]*h[8]-h[2]*h[6],h[2]*h[3]-h[0]*h[5],
              h[3]*h[7]-h[4]*h[6],h[1]*h[6]-h[0]*h[7],h[0]*h[4]-h[1]*h[3]};
    require(h[0]*c[0]+h[1]*c[3]+h[2]*c[6]!=0,"Independent motion H is singular");return c;
}
std::optional<Point> project(const Matrix &h,Point p){const auto z=h[6]*p.x+h[7]*p.y+h[8];if(z==0)return {};return Point{(h[0]*p.x+h[1]*p.y+h[2])/z,(h[3]*p.x+h[4]*p.y+h[5])/z};}
struct Lens{
    R x=0,y=0,r2=0,beta=0;
    Point ideal(Point p)const{if(beta==0)return p;const auto dx=p.x-x,dy=p.y-y,d=1+beta*(dx*dx+dy*dy)/r2;return {x+dx/d,y+dy/d};}
    std::optional<Point> native_near_sensor(Point p,R threshold)const{
        if(beta==0)return p;const auto dx=p.x-x,dy=p.y-y,norm=std::hypot(dx,dy);
        if(norm==0)return Point{x,y};
        R low=0,high=std::sqrt(r2)+threshold;
        high=std::min(high,std::sqrt(r2/std::abs(beta))*(1-1e-15L));
        if(norm>high/(1+beta*high*high/r2))return {};
        for(unsigned k=0;k<100;++k){const auto r=(low+high)/2;if(r/(1+beta*r*r/r2)<norm)low=r;else high=r;}
        const auto gain=(low+high)/(2*norm);return Point{x+dx*gain,y+dy*gain};
    }
};
R error(const Matrix &h,const Matrix &back,const Pair &p,const Lens &a,const Lens &b,R threshold){
    const auto ideal_a=a.ideal(p.source),ideal_b=b.ideal(p.target);
    const auto x=project(h,ideal_a),y=project(back,ideal_b);
    const auto q=x?b.native_near_sensor(*x,threshold):std::nullopt,r=y?a.native_near_sensor(*y,threshold):std::nullopt;
    if(!q||!r)return INFINITY;
    return std::max(std::hypot(q->x-p.target.x,q->y-p.target.y),std::hypot(r->x-p.source.x,r->y-p.source.y));
}
Matrix matrix(const std::vector<std::string>&r,std::size_t first){Matrix h{};for(unsigned k=0;k<9;++k)h[k]=number(r[first+k]);return h;}
struct Node{bool active=true;std::vector<std::uint64_t> preference;std::vector<std::size_t> members;};
struct Link{std::size_t a=0,b=0,intersection=0,united=0;};
std::optional<Link> best_link(const std::vector<Node>&nodes){
    std::optional<Link> best;
    for(std::size_t a=0;a<nodes.size();++a)if(nodes[a].active)
        for(std::size_t b=a+1;b<nodes.size();++b)if(nodes[b].active){
            Link c{a,b};for(std::size_t k=0;k<nodes[a].preference.size();++k){
                c.intersection+=std::popcount(nodes[a].preference[k]&nodes[b].preference[k]);
                c.united+=std::popcount(nodes[a].preference[k]|nodes[b].preference[k]);}
            if(c.intersection&&(!best||c.intersection*best->united>best->intersection*c.united))best=c;
        }
    return best;
}
}
int main(int argc,char**argv){try{
    require(argc==3,"Supply motion discovery output and NEW independent proof JSON");
    const auto root=fs::canonical(argv[1]),output=fs::weakly_canonical(argv[2]);require(!fs::exists(output),"Motion proof must be new");
    const auto config=csv(root/"configuration.csv",6),scores=csv(root/"pair-scores.csv",13),
        lens_rows=csv(root/"source-lenses.csv",4),raw=csv(root/"raw-points.csv",9),
        hypotheses=csv(root/"hypotheses.csv",11,64'000'000),samples=csv(root/"samples.csv",8,32'000'000),
        merges=csv(root/"merges.csv",6),clusters=csv(root/"clusters.csv",17);
    require(config.size()==1&&number(config[0][3])==2.5,"Motion proof requires unchanged 2.5px geometry threshold");
    const R threshold=number(config[0][3]);std::vector<Lens> lenses;
    for(std::size_t f=0;f<lens_rows.size();++f){const auto&r=lens_rows[f];const R w=number(r[1]),h=number(r[2]),beta=number(r[3]);require(index(r[0])==f&&std::abs(beta)<1,"Invalid motion lens source");lenses.push_back({(w-1)/2,(h-1)/2,(w*w+h*h)/4,beta});}
    std::size_t point_total=0,preference_bits=0,merge_total=0,refit_total=0,sample_total=0;R maximum_refit_difference=0,maximum_minimal_set_error=0;
    for(std::size_t pair=0;pair<scores.size();++pair){
        const auto&s=scores[pair];require(index(s[0])==pair&&index(s[1])<index(s[2])&&index(s[2])<lenses.size()&&index(s[10])&&!index(s[11]),"Motion pair is incomplete");
        const auto&a=lenses[index(s[1])],&b=lenses[index(s[2])];std::vector<Pair> points;
        for(const auto&r:raw)if(index(r[0])==pair){require(index(r[1])==points.size()&&r[2]==s[1]&&r[3]==s[2],"Motion source query identity changed");points.push_back({{number(r[4]),number(r[5])},{number(r[6]),number(r[7])},index(r[8])});}
        require(points.size()==index(s[3]),"Motion proof lost raw points");
        std::vector<Matrix> models,back;
        for(const auto&r:hypotheses)if(index(r[0])==pair){require(index(r[1])==models.size(),"Motion hypothesis order changed");models.push_back(matrix(r,2));back.push_back(inverse(models.back()));}
        require(models.size()==index(s[7]),"Motion proof lost hypotheses");
        std::vector<Node> nodes(points.size());
        for(std::size_t i=0;i<points.size();++i){nodes[i].members.push_back(i);nodes[i].preference.resize(std::max<std::size_t>(1,(models.size()+63)/64));
            for(std::size_t m=0;m<models.size();++m){++preference_bits;if(error(models[m],back[m],points[i],a,b,threshold)<threshold)nodes[i].preference[m/64]|=std::uint64_t(1)<<(m%64);}}
        std::size_t sample=0,uniform=0,local=0;std::vector<bool> seen_model(models.size());
        for(const auto&r:samples)if(index(r[0])==pair){require(index(r[1])==sample&&index(r[2])==(sample%2==0),"Motion sampling order or fixed mixture changed");
            std::array<std::size_t,4> ids{};for(unsigned k=0;k<4;++k){ids[k]=index(r[k+3]);require(ids[k]<points.size(),"MSS row missing");}
            auto sorted=ids;std::sort(sorted.begin(),sorted.end());require(std::adjacent_find(sorted.begin(),sorted.end())==sorted.end(),"MSS reused an observation");
            if(r[7]!="-1"){const auto m=index(r[7]);require(m<models.size()&&!seen_model[m],"MSS hypothesis binding duplicated or missing");seen_model[m]=true;
                for(auto id:ids){const auto e=error(models[m],back[m],points[id],a,b,threshold);require(e<threshold,"MSS hypothesis does not explain its own original fitting rows");maximum_minimal_set_error=std::max(maximum_minimal_set_error,e);}}
            index(r[2])?++uniform:++local;++sample;
        }
        require(sample==index(s[4])&&uniform==index(s[5])&&local==index(s[6])&&std::all_of(seen_model.begin(),seen_model.end(),[](bool x){return x;}),"Motion sampling ledger is incomplete");sample_total+=sample;
        std::size_t step=0;
        for(const auto&r:merges)if(index(r[0])==pair){const auto best=best_link(nodes);require(best&&index(r[1])==step&&index(r[2])==best->a&&index(r[3])==best->b&&index(r[4])==best->intersection&&index(r[5])==best->united,"Saved J-linkage merge differs from independent exhaustive best Jaccard pair");
            auto&x=nodes[best->a];auto&y=nodes[best->b];for(std::size_t k=0;k<x.preference.size();++k)x.preference[k]&=y.preference[k];x.members.insert(x.members.end(),y.members.begin(),y.members.end());y.active=false;++step;}
        require(!best_link(nodes),"J-linkage stopped before disjoint preference sets");merge_total+=step;
        std::vector<std::vector<std::string>> declared;
        for(const auto&r:clusters)if(index(r[0])==pair)declared.push_back(r);
        std::size_t ordinal=0,refits=0;
        for(const auto&node:nodes)if(node.active){require(ordinal<declared.size(),"Final motion cluster missing");const auto&r=declared[ordinal];std::size_t common=0;for(auto w:node.preference)common+=std::popcount(w);
            require(index(r[1])==ordinal&&index(r[2])==node.members.size()&&index(r[3])==common,"Final motion membership/preference cardinality differs");
            for(auto id:node.members)require(points[id].cluster==ordinal,"Raw motion row reassigned or dropped");
            if(index(r[7])){require(index(r[4])&&node.members.size()>=8&&common,"Retained motion refit has no shared hypothesis");const auto h=matrix(r,8),inv=inverse(h);std::vector<R> errors;for(auto id:node.members)errors.push_back(error(h,inv,points[id],a,b,threshold));std::sort(errors.begin(),errors.end());require(errors.back()<threshold,"Declared all-member refit fails native pixel threshold");const auto tail=errors[std::size_t(.95*(errors.size()-1))];const auto difference=std::max(std::abs(errors.back()-number(r[5])),std::abs(tail-number(r[6])));maximum_refit_difference=std::max(maximum_refit_difference,difference);require(difference<1e-7L,"Saved refit errors differ from independent sensor-coordinate projection");++refits;}
            ++ordinal;}
        require(ordinal==declared.size()&&ordinal==index(s[8])&&refits==index(s[9]),"Motion cluster summary differs");point_total+=points.size();refit_total+=refits;
        std::cout<<"Independent J-linkage pair "<<pair<<" / points "<<points.size()<<" / exhaustive merges "<<step<<std::endl;
    }
    require(point_total==raw.size()&&sample_total==samples.size()&&merge_total==merges.size(),"Extra or unassigned motion records");
    std::ofstream proof(output);proof<<std::setprecision(17)<<"{\"verified\":true,\"all_pairs\":"<<scores.size()<<",\"all_raw_points\":"<<point_total<<",\"geometric_preference_bits_recomputed\":"<<preference_bits<<",\"all_mss_records_checked\":"<<sample_total<<",\"all_exhaustive_jaccard_merges\":"<<merge_total<<",\"all_member_refits_checked\":"<<refit_total<<",\"maximum_refit_error_difference_px\":"<<double(maximum_refit_difference)<<",\"maximum_minimal_set_error_px\":"<<double(maximum_minimal_set_error)<<",\"production_geometry_lens_clustering_calls\":false,\"inverse_lens_by_bisection\":true,\"rgb_thresholds_changed\":false,\"panorama_adopted\":false}\n";finish(proof);
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
