#include "mesh_fixture.hpp"
#include "pair_support.hpp"
#include "reference_source_mesh.hpp"
#include <iomanip>
#include <iostream>
namespace {
using namespace verification::native_io;
using P = std::array<long double, 2>;
using H = std::array<long double, 9>;
constexpr H identity{1,0,0,0,1,0,0,0,1};
H product(const H &a, const H &b) {
    H c{};
    for (unsigned y=0;y<3;++y) for(unsigned x=0;x<3;++x)
        for(unsigned k=0;k<3;++k) c[3*y+x]+=a[3*y+k]*b[3*k+x];
    return c;
}
H inverse(const H &m) {
    std::array<std::array<long double,6>,3> a{};
    for(unsigned y=0;y<3;++y) for(unsigned x=0;x<3;++x) {a[y][x]=m[3*y+x];a[y][x+3]=y==x;}
    for(unsigned k=0;k<3;++k) {
        auto pivot=k;
        for(unsigned y=k+1;y<3;++y) if(std::abs(a[y][k])>std::abs(a[pivot][k])) pivot=y;
        std::swap(a[pivot],a[k]);require(a[k][k]!=0,"Singular evaluation matrix");
        const auto scale=a[k][k];for(auto &v:a[k]) v/=scale;
        for(unsigned y=0;y<3;++y) if(y!=k) {const auto t=a[y][k];for(unsigned x=0;x<6;++x)a[y][x]-=t*a[k][x];}
    }
    H result{};for(unsigned y=0;y<3;++y)for(unsigned x=0;x<3;++x)result[3*y+x]=a[y][x+3];
    return result;
}
P projected(const H &h,P p) {
    const auto z=h[6]*p[0]+h[7]*p[1]+h[8];require(std::isfinite(z)&&z!=0,"Reference evaluation crossed a pole");
    return {(h[0]*p[0]+h[1]*p[1]+h[2])/z,(h[3]*p[0]+h[4]*p[1]+h[5])/z};
}
long double distance(P a,P b) {return std::hypot(a[0]-b[0],a[1]-b[1]);}
long double error(const H &h,P p,P q) {return std::max(distance(projected(h,p),q),distance(projected(inverse(h),q),p));}
H read_h(const fs::path &file) {
    H h{};std::ifstream in(file);for(auto &v:h)require(bool(in>>v)&&std::isfinite(v),"Invalid published matrix");
    std::string extra;require(!(in>>extra),"Extra published matrix payload");return h;
}
std::vector<H> poses(const fs::path &file) {
    std::vector<H> out;
    for(const auto &r:csv(file,10)) {require(index(r[0])==out.size(),"Pose order differs");H h{};
        for(unsigned k=0;k<9;++k)h[k]=number(r[k+1]);out.push_back(h);}
    return out;
}
P mesh_forward(const verification::mesh_oracle::Map &map,P p) {
    const auto u=(p[0]+.5L)/map.width*(map.columns-1),v=(p[1]+.5L)/map.height*(map.rows-1);
    require(u>=0&&v>=0&&u<=map.columns-1&&v<=map.rows-1,"Evaluation left acquired source mesh");
    const auto x=std::min(std::size_t(u),map.columns-2),y=std::min(std::size_t(v),map.rows-2);
    const auto a=u-x,b=v-y;const auto &c=map.cells[y*(map.columns-1)+x];
    return {c.a[0]+c.b[0]*a+c.c[0]*b+c.d[0]*a*b,c.a[1]+c.b[1]*a+c.c[1]*b+c.d[1]*a*b};
}
long double mesh_error(const std::vector<verification::mesh_oracle::Map> &maps,std::size_t a,std::size_t b,P p,P q) {
    if(maps.empty())return -1;
    if(p[0]<-.5L||p[1]<-.5L||p[0]>maps[a].width-.5L||p[1]>maps[a].height-.5L||
       q[0]<-.5L||q[1]<-.5L||q[0]>maps[b].width-.5L||q[1]>maps[b].height-.5L)return -1;
    const auto forward=maps[b].inverse(mesh_forward(maps[a],p)),back=maps[a].inverse(mesh_forward(maps[b],q));
    return forward&&back?std::max(distance(*forward,q),distance(*back,p)):-1;
}
Table observations(const fs::path &path) {
    require(fs::file_size(path)<64'000'000,"Oversize native observations");std::ifstream in(path);std::string line;
    require(bool(std::getline(in,line))&&row(line).size()==26,"Invalid native observation header");Table data;
    while(std::getline(in,line)){auto r=row(line);require(r.size()==26,"Invalid native observation row");data.push_back(std::move(r));}
    require(!in.bad(),"Native observation read failed");return data;
}
void evaluate(const fs::path &run,const fs::path &inputs,const fs::path &output) {
    require(!fs::exists(output),"Reference evaluation output must be new");
    const auto binding=csv(inputs,4),original=csv(run/"native-global-baseline/sources.csv",4);
    require(binding.size()==original.size(),"Published/source binding count differs");
    std::vector<H> truth;
    for(std::size_t f=0;f<binding.size();++f) {
        const auto &r=binding[f];require(index(r[0])==f&&index(original[f][0])==f,"Published/source order differs");
        const auto image=panorama::read_rgb8(r[1]),raw=verification::read_ppm(r[2]);
        require(image.width==raw.width&&image.height==raw.height&&image.pixels==raw.pixels&&
            image.width==index(original[f][1])&&image.height==index(original[f][2])&&
            std::to_string(panorama::rgb8_fingerprint(image))==original[f][3],"Published image bytes do not match actual audit originals");
        truth.push_back(r[3]=="identity"?identity:read_h(r[3]));
    }
    const auto before=poses(run/"native-global-baseline/poses.csv"),
               after=poses(fs::exists(run/"native-global-proposal/poses.csv") ? run/"native-global-proposal/poses.csv" : run/"native-geometry/poses.csv");
    const auto config=csv(run/"native-global-baseline/config.csv",15);
    require(config.size()==1,"Missing immutable baseline limits");
    const auto native_limit=number(config[0][12]);
    require(before.size()==truth.size()&&after.size()==truth.size(),"Reference pose slots differ");
    std::vector<verification::mesh_oracle::Map> maps;
    if(fs::exists(run/"native-mesh-proposal/source-mesh"))
        for(const auto &m:verification::source_mesh_fixture(run/"native-mesh-proposal/source-mesh"))maps.emplace_back(m);
    require(maps.empty()||maps.size()==truth.size(),"Reference mesh slots differ");
    fs::create_directories(output);
    std::ofstream points(output/"frozen-target-diagnosis.csv"),summary(output/"summary.csv");
    points<<std::setprecision(17)<<"observation,pair,source,target,sx,sy,mx,my,reference_target_error_origin0,reference_target_error_origin1,baseline_frozen_error,global_frozen_error,mesh_frozen_error,global_newly_exceeded,mesh_newly_exceeded,baseline_reference_error_origin0,global_reference_error_origin0,mesh_reference_error_origin0,baseline_reference_error_origin1,global_reference_error_origin1,mesh_reference_error_origin1\n";
    std::array<std::vector<long double>,6> errors;
    std::size_t count=0,global_exceeded=0,mesh_exceeded=0;
    const auto data=observations(run/"native-global-baseline/observations.csv");
    for(std::size_t i=0;i<data.size();++i) {
        const auto &r=data[i];if(index(r[24])==0)continue;
        const auto a=index(r[3]),b=index(r[4]);const P p{number(r[5]),number(r[6])},q{number(r[9]),number(r[10])};
        require(a<truth.size()&&b<truth.size(),"Reference observation frame differs");
        const auto old=product(inverse(before[b]),before[a]),proposal=product(inverse(after[b]),after[a]);
        const auto eb=error(old,p,q),eg=error(proposal,p,q),em=mesh_error(maps,a,b,p,q);
        // The reverse IMAGE search is a separate noisy observation. Its
        // measured shift is not the geometric inverse transfer of this fixed
        // target. Check the exact forward identity, then evaluate both frozen
        // directions independently as the production guard does.
        const auto forward=distance(projected(old,p),q);
        require(std::abs(forward-number(r[20]))<1e-6L*std::max(1.L,forward),"Independent forward error differs from producer");
        const auto bound=std::max(eb,static_cast<long double>(native_limit));const bool gx=eg>bound+1e-8L,mx=em>=0&&em>bound+1e-8L;
        global_exceeded+=gx;mesh_exceeded+=mx;++count;
        std::array<long double,2> anchor{};std::array<long double,6> sample{};
        const auto relative=product(truth[b],inverse(truth[a]));
        for(unsigned origin=0;origin<2;++origin) {
            auto plus=identity,minus=identity;plus[2]=plus[5]=origin;minus[2]=minus[5]=-static_cast<long double>(origin);
            const auto gt=product(minus,product(relative,plus));anchor[origin]=error(gt,p,q);const auto target=projected(gt,p);
            sample[3*origin]=error(old,p,target);sample[3*origin+1]=error(proposal,p,target);
            sample[3*origin+2]=mesh_error(maps,a,b,p,target);
            for(unsigned k=0;k<3;++k)if(sample[3*origin+k]>=0)errors[3*origin+k].push_back(sample[3*origin+k]);
        }
        points<<i<<','<<r[0]<<','<<a<<','<<b<<','<<p[0]<<','<<p[1]<<','<<q[0]<<','<<q[1]<<','
              <<anchor[0]<<','<<anchor[1]<<','<<eb<<','<<eg<<','<<em<<','<<gx<<','<<mx;
        for(auto v:sample)points<<','<<v;points<<'\n';
    }
    summary<<std::setprecision(17)<<"model,reference_coordinate_origin,samples,unproved,median_native_px,p95_native_px,maximum_native_px\n";
    constexpr std::array<const char*,3> names{"initial_H","proposed_global_H","proposed_source_mesh"};
    for(std::size_t k=0;k<errors.size();++k) {
        auto &v=errors[k];
        if(v.empty()){summary<<names[k%3]<<','<<k/3<<",0,"<<count<<",-1,-1,-1\n";continue;}
        std::sort(v.begin(),v.end());
        summary<<names[k%3]<<','<<k/3<<','<<v.size()<<','<<count-v.size()<<','<<v[(v.size()-1)/2]<<','<<v[(v.size()-1)*95/100]<<','<<v.back()<<'\n';
    }
    finish(points);finish(summary);
    std::ofstream state(output/"evaluation.json");
    state<<"{\"evaluation_only\":true,\"published_H_used_for_fit_or_selection\":false,\"coordinate_origins_both_reported\":true,\"mesh_evaluated\":"<<(maps.empty()?"false":"true")<<",\"frozen_targets\":"<<count
         <<",\"global_newly_exceeded\":"<<global_exceeded<<",\"mesh_newly_exceeded\":"<<mesh_exceeded<<"}\n";finish(state);
    std::cout<<"Independent published-H evaluation: "<<count<<" frozen matches; global/mesh newly exceeded "<<global_exceeded<<'/'<<mesh_exceeded<<'\n';
}
void self_test() {
    H a{2,0,13,0,2,-7,0,0,1};const P p{5,9};const auto q=projected(a,p);
    require(distance(q,{23,11})<1e-12L&&distance(projected(inverse(a),q),p)<1e-12L&&error(a,p,q)<1e-12L,
        "Independent projective evaluation identity failed");
    std::cout<<"Independent projective evaluation self-test passed\n";
}
}
int main(int argc,char **argv) {
    try {if(argc==2&&std::string_view(argv[1])=="--self-test")self_test();
        else {require(argc==4,"Usage: panorama_evaluate_published_geometry RUN EVALUATION_INPUTS_CSV NEW_OUTPUT");
            evaluate(fs::canonical(argv[1]),fs::canonical(argv[2]),fs::absolute(argv[3]));}}
    catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
}
