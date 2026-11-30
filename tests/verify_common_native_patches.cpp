#include "native_probe_io.hpp"
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <limits>
#include <unordered_map>
#include <map>
// Deliberately no production geometry, footprint, filtering, descriptor,
// matching, normalization, or native-audit header/library is used.
using namespace verification::native_io;
namespace {
using R=long double;using Matrix=std::array<R,9>;using Metric=std::array<R,4>;
std::size_t endpoint_roundoff_cases=0;R maximum_endpoint_adjustment=0;
struct Point{R x=0,y=0;};
struct Grid{std::size_t w=0,h=0;std::vector<float> values;};
Matrix multiply(const Matrix &a,const Matrix &b){Matrix c{};for(unsigned i=0;i<3;++i)for(unsigned j=0;j<3;++j)for(unsigned k=0;k<3;++k)c[3*i+j]+=a[3*i+k]*b[3*k+j];return c;}
Matrix inverse(const Matrix &m){R a[3][6]{};for(unsigned i=0;i<3;++i){for(unsigned j=0;j<3;++j)a[i][j]=m[3*i+j];a[i][i+3]=1;}
    for(unsigned k=0;k<3;++k){unsigned p=k;for(unsigned i=k+1;i<3;++i)if(std::abs(a[i][k])>std::abs(a[p][k]))p=i;require(a[p][k]!=0,"Singular independent sampling/model matrix");for(unsigned j=0;j<6;++j)std::swap(a[k][j],a[p][j]);const auto d=a[k][k];for(auto &v:a[k])v/=d;for(unsigned i=0;i<3;++i)if(i!=k){const auto d=a[i][k];for(unsigned j=0;j<6;++j)a[i][j]-=d*a[k][j];}}
    Matrix result{};for(unsigned i=0;i<3;++i)for(unsigned j=0;j<3;++j)result[3*i+j]=a[i][j+3];return result;}
Point project(const Matrix &h,Point p){const auto z=h[6]*p.x+h[7]*p.y+h[8];require(z!=0,"Independent map pole at a stored finite patch");return {(h[0]*p.x+h[1]*p.y+h[2])/z,(h[3]*p.x+h[4]*p.y+h[5])/z};}
struct Source{std::size_t w=0,h=0;R beta=0;Matrix pose{};};
Point mapped(const Source &a,const Source &b,const Matrix &relative,Point p){const R ax=(a.w-1)/2.L,ay=(a.h-1)/2.L,ar2=R(a.w)*a.w/4+R(a.h)*a.h/4;
    const auto dx=p.x-ax,dy=p.y-ay,d=1+a.beta*(dx*dx+dy*dy)/ar2;auto q=project(relative,{ax+dx/d,ay+dy/d});
    if(b.beta!=0){const R bx=(b.w-1)/2.L,by=(b.h-1)/2.L,x=q.x-bx,y=q.y-by,norm=std::hypot(x,y),r2=R(b.w)*b.w/4+R(b.h)*b.h/4;
        if(norm>0){R low=0,high=std::sqrt(r2/std::abs(b.beta));require(b.beta<0||norm<high/2,"Independent inverse radial branch unavailable");for(unsigned k=0;k<100;++k){const auto r=(low+high)/2;if(r/(1+b.beta*r*r/r2)<norm)low=r;else high=r;}const auto gain=(low+high)/(2*norm);q={bx+x*gain,by+y*gain};}}
    return q;}
Metric invert(Metric m){const auto d=m[0]*m[3]-m[1]*m[2];require(d!=0,"Singular frozen local metric");return {m[3]/d,-m[1]/d,-m[2]/d,m[0]/d};}
R triangle_integral(R x){if(x<=-1)return 0;if(x<0)return (x+1)*(x+1)/2;if(x<1)return 1-(1-x)*(1-x)/2;return 1;}
R aperture_response(R x){return triangle_integral(x+.5L)-triangle_integral(x-.5L);}
struct Tap{int x,y;R weight;};
std::vector<Tap> kernel(Metric transform){const auto back=invert(transform);
    require(1.5L*(std::abs(back[0])+std::abs(back[1]))<=64&&1.5L*(std::abs(back[2])+std::abs(back[3]))<=64,"Independent fixed aperture integration window exceeded");
    std::vector<Tap> taps;R mass=0;
    // A fixed generous window, independent of production tap bounds.
    for(int y=-64;y<=64;++y)for(int x=-64;x<=64;++x){const auto w=aperture_response(transform[0]*x+transform[1]*y)*aperture_response(transform[2]*x+transform[3]*y);if(w>0){taps.push_back({x,y,w});mass+=w;}}
    require(mass>0,"Independent aperture response has no mass");for(auto &t:taps)t.weight/=mass;return taps;}
struct Footprint{std::vector<Tap> source,target;Metric basis;};
Footprint footprint(const Matrix &h,Point p){const auto q=project(h,p);const auto z=h[6]*p.x+h[7]*p.y+h[8];const Metric j{(h[0]-q.x*h[6])/z,(h[1]-q.x*h[7])/z,(h[3]-q.y*h[6])/z,(h[4]-q.y*h[7])/z};const auto back=invert(j);
    const auto xx=back[0]*back[0]+back[1]*back[1],yy=back[2]*back[2]+back[3]*back[3],xy=back[0]*back[2]+back[1]*back[3];
    const auto angle=std::atan2(2*xy,xx-yy)/2,c=std::cos(angle),s=std::sin(angle),gap=std::hypot(xx-yy,2*xy);
    const auto high_eigen=(xx+yy+gap)/2,low_eigen=(xx*yy-xy*xy)/high_eigen;
    const auto high=std::sqrt(std::max(R(1),high_eigen)),low=std::sqrt(std::max(R(1),low_eigen));
    return {kernel(j),kernel(back),{high*c*c+low*s*s,(high-low)*c*s,(high-low)*c*s,high*s*s+low*c*c}};
}
struct Filter {
    const Grid &raw;const std::vector<Tap> &taps;std::unordered_map<std::size_t,float> cache;
    int minx=0,maxx=0,miny=0,maxy=0;
    Filter(const Grid &image,const std::vector<Tap>&kernel):raw(image),taps(kernel){for(const auto&t:taps){minx=std::min(minx,t.x);maxx=std::max(maxx,t.x);miny=std::min(miny,t.y);maxy=std::max(maxy,t.y);}}
    R at(std::size_t x,std::size_t y){const auto index=y*raw.w+x;const auto found=cache.find(index);if(found!=cache.end())return found->second;R sum=0;
        for(const auto &t:taps){const auto xx=static_cast<long long>(x)+t.x,yy=static_cast<long long>(y)+t.y;require(xx>=0&&yy>=0&&xx<static_cast<long long>(raw.w)&&yy<static_cast<long long>(raw.h),"Independent aperture filter escaped acquired pixels");sum+=t.weight*raw.values[std::size_t(yy)*raw.w+std::size_t(xx)];}
        const auto value=float(sum);cache.emplace(index,value);return value;}
    R sample(Point p){
        // The public sampler receives binary64 coordinates. An independently
        // evaluated endpoint can straddle the last acquired centre by a few
        // double-roundoff units. Record that numerical enclosure; never allow
        // a physical missing-pixel extension or an intensity-dependent mask.
        p={R(double(p.x)),R(double(p.y))};
        const auto snap=[&](R x,R lo,R hi){const auto q=std::clamp(x,lo,hi),delta=std::abs(q-x);
            require(delta<=128*std::numeric_limits<double>::epsilon()*std::max(raw.w,raw.h),"Independent sample exceeds acquired filter support beyond binary64 roundoff");
            if(delta>0){++endpoint_roundoff_cases;maximum_endpoint_adjustment=std::max(maximum_endpoint_adjustment,delta);}return q;};
        p={snap(p.x,-minx,R(raw.w-1)-maxx),snap(p.y,-miny,R(raw.h-1)-maxy)};
        require(p.x>=0&&p.y>=0&&p.x<=raw.w-1&&p.y<=raw.h-1,"Independent filtered bilinear sample outside image");const auto x=std::size_t(p.x),y=std::size_t(p.y),xx=std::min(x+1,raw.w-1),yy=std::min(y+1,raw.h-1);const auto u=p.x-x,v=p.y-y;
        R value=0;const std::array<std::size_t,4> xs{x,xx,x,xx},ys{y,y,yy,yy};
        const std::array<R,4> weights{(1-u)*(1-v),u*(1-v),(1-u)*v,u*v};
        // An exact integer coordinate has no dependency on the unused next
        // filtered centre. Its NONZERO kernel taps must all remain acquired.
        for(unsigned k=0;k<4;++k)if(weights[k]>0)value+=weights[k]*at(xs[k],ys[k]);return value;}
};
std::vector<R> gaussian(std::span<const R> input,std::size_t side){require(side>=7&&input.size()==side*side,"Independent descriptor grid shape differs");std::array<R,7>w{};R total=0;for(int k=-3;k<=3;++k)total+=w[k+3]=std::exp(-R(k*k)/2);for(auto &v:w)v/=total;const auto size=side-6;
    // Direct 2D quadrature, independent of the production separable passes.
    std::vector<R> output(size*size);for(std::size_t y=0;y<size;++y)for(std::size_t x=0;x<size;++x)for(unsigned yy=0;yy<7;++yy)for(unsigned xx=0;xx<7;++xx)output[y*size+x]+=w[yy]*w[xx]*input[(y+yy)*side+x+xx];return output;}
struct Patch{std::vector<R> values;R deviation=0,corner=0;};
Patch source_patch(Filter &image,Point centre,Metric basis,std::size_t radius){const auto r=radius+4,side=2*r+1;std::vector<R> raw(side*side);
    for(std::size_t y=0;y<side;++y)for(std::size_t x=0;x<side;++x){const auto dx=R(x)-r,dy=R(y)-r;raw[y*side+x]=image.sample({centre.x+basis[0]*dx+basis[1]*dy,centre.y+basis[2]*dx+basis[3]*dy});}
    const auto filtered=gaussian(raw,side);const auto width=side-6;Patch p;R mean=0,xx=0,xy=0,yy=0;
    for(std::size_t y=1;y+1<width;++y)for(std::size_t x=1;x+1<width;++x){const auto v=filtered[y*width+x],gx=(filtered[y*width+x+1]-filtered[y*width+x-1])/2,gy=(filtered[(y+1)*width+x]-filtered[(y-1)*width+x])/2;p.values.push_back(v);mean+=v;xx+=gx*gx;xy+=gx*gy;yy+=gy*gy;}
    mean/=p.values.size();R squared=0;for(auto &v:p.values){v-=mean;squared+=v*v;}p.deviation=std::sqrt(squared/p.values.size());const auto trace=xx+yy;p.corner=trace>0?std::max(R(0),(trace-std::hypot(xx-yy,2*xy))/(2*trace)):0;
    require(squared>0,"Independent source patch has zero contrast");for(auto &v:p.values)v/=std::sqrt(squared);return p;}
template<class Map>std::pair<R,R> descriptor_cost(const Patch &source,Filter &target,Point centre,Metric basis,std::size_t radius,const Map &map,Point shift){const auto r=radius+3,side=2*r+1;std::vector<R> raw(side*side);
    for(std::size_t y=0;y<side;++y)for(std::size_t x=0;x<side;++x){const auto dx=R(x)-r,dy=R(y)-r;auto q=map(Point{centre.x+basis[0]*dx+basis[1]*dy,centre.y+basis[2]*dx+basis[3]*dy});q.x+=shift.x;q.y+=shift.y;raw[y*side+x]=target.sample(q);}
    auto values=gaussian(raw,side);R mean=std::accumulate(values.begin(),values.end(),R(0))/values.size(),squared=0;for(auto &v:values){v-=mean;squared+=v*v;}const auto deviation=std::sqrt(squared/values.size());if(!(squared>0))return {-1,deviation};R error=0;for(std::size_t i=0;i<values.size();++i){const auto v=values[i]/std::sqrt(squared)-source.values[i];error+=v*v;}return {std::sqrt(error),deviation};}
}
int main(int argc,char **argv){try{
    require(argc==4,"Supply RGB series, common-footprint native audit and NEW independent patch proof");const auto series=fs::canonical(argv[1]),root=fs::canonical(argv[2]),output=fs::weakly_canonical(argv[3]);require(!fs::exists(output),"Common patch proof must be new");
    const auto config=csv(root/"config.csv",15),descriptor=csv(root/"descriptor-operator.csv",7),policy=csv(root/"sampling.csv",5),input=csv(root/"sources.csv",4),pose_rows=csv(root/"poses.csv",10),sampling=csv(root/"sampling-poses.csv",10),pairs=csv(root/"pairs.csv",17);
    require(config.size()==1&&descriptor.size()==1&&descriptor[0]==std::vector<std::string>{"gaussian_grid","1","1","3","frozen_source_lattice","none","after_filter"}&&policy.size()==1&&policy[0][0]=="common_footprint"&&(policy[0][1]=="2"||policy[0][1]=="3")&&policy[0][2]=="unit_box_bilinear_quadratic_bspline"&&policy[0][3]=="spd_common_lattice","Independent oracle only certifies the declared fixed sigma1 common-footprint operator");
    const auto radius=index(config[0][2]);const auto columns=index(config[0][0]),rows=index(config[0][1]);
    require(radius>=3&&radius<=12&&columns&&rows&&columns<=4096/rows&&input.size()>=2&&input.size()<=15&&input.size()==pose_rows.size()&&input.size()==sampling.size()&&!pairs.empty()&&pairs.size()<=105,"Common oracle dimensions differ");
    const auto cells=columns*rows;std::vector<std::size_t> measured_eligible(pairs.size()),measured_valid(pairs.size());
    struct DeclaredDomain{std::array<R,4> bounds{};std::size_t sides=0;bool checked=false;};
    std::map<std::size_t,DeclaredDomain> domains;
    const bool acquired=fs::exists(root/"search-support.csv");
    bool shifted_reverse=false;
    if(acquired) {
        const auto support=csv(root/"search-support.csv",5),records=csv(root/"search-domains.csv",7,8'000'000);
        require(support.size()==1&&support[0][0]=="acquired_translations"&&
            (support[0][1]=="1"||support[0][1]=="2")&&support[0][2]=="0"&&support[0][3]=="0"&&
            support[0][4]=="0","Unknown acquired search policy");
        shifted_reverse=support[0][1]=="2";
        for(const auto&r:records){const auto key=2*index(r[0])+index(r[1]);require(index(r[1])<2&&!domains.contains(key),"Duplicate acquired search domain");DeclaredDomain d;for(unsigned k=0;k<4;++k)d.bounds[k]=number(r[k+2]);d.sides=index(r[6]);domains.emplace(key,d);}
    }
    for(std::size_t p=0;p<pairs.size();++p)require(index(pairs[p][0])==p&&index(pairs[p][1])<index(pairs[p][2])&&index(pairs[p][2])<input.size()&&index(pairs[p][6])==2*cells,"Common oracle pair obligations differ");
    std::vector<Grid> gray;std::vector<Source> sources;std::vector<Matrix> reference;
    std::array<R,256> lut;for(unsigned k=0;k<256;++k){const R x=k/255.L;lut[k]=x<=.04045L?x/12.92L:std::pow((x+.055L)/1.055L,2.4L);}
    for(std::size_t f=0;f<input.size();++f){const auto image=panorama::read_rgb8(series/("F"+std::to_string(f)+".png"));require(index(input[f][0])==f&&image.width==index(input[f][1])&&image.height==index(input[f][2])&&std::stoull(input[f][3])==rgb8_fingerprint(image),"Common oracle source RGB changed");Grid g{image.width,image.height,{}};g.values.resize(g.w*g.h);for(std::size_t k=0;k<g.values.size();++k)g.values[k]=float(.2126L*lut[image.pixels[3*k]]+.7152L*lut[image.pixels[3*k+1]]+.0722L*lut[image.pixels[3*k+2]]);gray.push_back(std::move(g));Source s;s.w=image.width;s.h=image.height;Matrix h{};for(unsigned k=0;k<9;++k){s.pose[k]=number(pose_rows[f][k+1]);h[k]=number(sampling[f][k+1]);}sources.push_back(s);reference.push_back(h);}
    if(fs::exists(root/"source-projective-lenses.csv")){const auto models=csv(root/"source-projective-lenses.csv",19);require(models.size()==sources.size(),"Common oracle nonlinear model count differs");for(std::size_t f=0;f<models.size();++f){sources[f].beta=number(models[f][4]);for(unsigned k=0;k<9;++k)require(sources[f].pose[k]==number(models[f][k+6]),"Common oracle ideal source H differs");}}
    require(!fs::exists(root/"source-cameras.csv")&&!fs::exists(root/"source-mesh"),"This oracle is for exact projective division or plain maps, not camera/mesh snapshots");
    std::vector<std::vector<Matrix>> model(sources.size(),std::vector<Matrix>(sources.size())),frozen=model;
    for(std::size_t a=0;a<sources.size();++a)for(std::size_t b=0;b<sources.size();++b){model[a][b]=multiply(inverse(sources[b].pose),sources[a].pose);frozen[a][b]=multiply(inverse(reference[b]),reference[a]);}
    std::ifstream ledger(root/"observations.csv");std::string line;require(bool(std::getline(ledger,line))&&row(line).size()==26,"Common oracle observation schema changed");std::size_t planned=0,eligible=0,predicted=0,best=0,reverse=0;R max_distance=0,max_std=0,max_corner=0;
    const auto check=[&](R actual,const std::string &saved){const auto difference=std::abs(actual-number(saved));max_distance=std::max(max_distance,difference);require(difference<=5e-5L,"Saved patch distance differs from independent raw-RGB aperture/Gaussian oracle");};
    std::size_t checked_domains=0;R max_domain_difference=0;
    const auto check_domain=[&](std::size_t key,std::size_t from,std::size_t to,Point centre,const Footprint &f) {
        auto found=domains.find(key);require(found!=domains.end(),"Missing acquired search domain");
        int minx=0,maxx=0,miny=0,maxy=0;for(const auto&t:f.target){minx=std::min(minx,t.x);maxx=std::max(maxx,t.x);miny=std::min(miny,t.y);maxy=std::max(maxy,t.y);}
        Point low{INFINITY,INFINITY},high{-INFINITY,-INFINITY};const auto r=static_cast<int>(radius+3);
        for(int y=-r;y<=r;++y)for(int x=-r;x<=r;++x){const auto p=mapped(sources[from],sources[to],model[from][to],
            {centre.x+f.basis[0]*x+f.basis[1]*y,centre.y+f.basis[2]*x+f.basis[3]*y});
            low.x=std::min(low.x,p.x);low.y=std::min(low.y,p.y);high.x=std::max(high.x,p.x);high.y=std::max(high.y,p.y);}
        const R limit=index(config[0][3]);const std::array<R,4> physical{-R(minx)-low.x,R(sources[to].w-1)-maxx-high.x,-R(miny)-low.y,R(sources[to].h-1)-maxy-high.y};
        const std::array<R,4> expected{std::max(-limit,physical[0]),std::min(limit,physical[1]),std::max(-limit,physical[2]),std::min(limit,physical[3])};
        const bool zero_acquired=expected[0]<=1e-7L&&expected[1]>=-1e-7L&&
            expected[2]<=1e-7L&&expected[3]>=-1e-7L;
        require(zero_acquired||(shifted_reverse&&key%2==1),"Unexpected unobserved nominal search support");
        for(unsigned k=0;k<4;++k){const auto difference=std::abs(expected[k]-found->second.bounds[k]);max_domain_difference=std::max(max_domain_difference,difference);
            require(difference<1e-7L,"Recorded acquired search bounds differ from original-pixel stencil/filter inequalities");
            const auto boundary=k%2?limit:-limit;const bool active=k%2?physical[k]<=boundary:physical[k]>=boundary;
            if(std::abs(physical[k]-boundary)>1e-7L)require(bool(found->second.sides&(1U<<k))==active,"Recorded acquisition boundary side differs");}
        require(!found->second.checked,"Acquired domain checked more than once");found->second.checked=true;++checked_domains;
    };
    while(std::getline(ledger,line)){const auto r=row(line);require(r.size()==26,"Malformed common oracle row");const auto pair=planned/(2*cells),direction=(planned%(2*cells))/cells;require(pair<pairs.size()&&index(r[0])==pair&&index(r[1])==direction&&index(r[2])==planned%cells&&index(r[3])==index(pairs[pair][1+direction])&&index(r[4])==index(pairs[pair][2-direction])&&index(r[23])<=1&&index(r[24])<=index(r[23]),"Common oracle source query was lost, duplicated or reordered");++planned;measured_eligible[pair]+=index(r[23]);measured_valid[pair]+=index(r[24]);if(!index(r[23]))continue;++eligible;const auto a=index(r[3]),b=index(r[4]);const Point centre{number(r[5]),number(r[6])};const auto f=footprint(frozen[a][b],centre);Filter source{gray[a],f.source},target{gray[b],f.target};const auto p=source_patch(source,centre,f.basis,radius);max_std=std::max(max_std,std::abs(p.deviation-number(r[13])));max_corner=std::max(max_corner,std::abs(p.corner-number(r[14])));require(std::abs(p.deviation-number(r[13]))<5e-6L&&std::abs(p.corner-number(r[14]))<5e-5L,"Saved source statistics differ from independent pixels");
        const auto map=[&](Point q){return mapped(sources[a],sources[b],model[a][b],q);};
        if(acquired)check_domain(2*(planned-1),a,b,centre,f);
        if(number(r[15])>=0){const auto cost=descriptor_cost(p,target,centre,f.basis,radius,map,{});check(cost.first,r[15]);++predicted;}
        if(number(r[16])>=0){const Point shift{number(r[9])-number(r[7]),number(r[10])-number(r[8])};const auto cost=descriptor_cost(p,target,centre,f.basis,radius,map,shift);check(cost.first,r[16]);++best;}
        if(number(r[18])>=0){const Point matched{number(r[9]),number(r[10])};const auto back_f=footprint(frozen[b][a],matched);Filter reverse_source{gray[b],back_f.source},reverse_target{gray[a],back_f.target};const auto back_patch=source_patch(reverse_source,matched,back_f.basis,radius);const auto back=[&](Point q){return mapped(sources[b],sources[a],model[b][a],q);};const auto prediction=back(matched);const auto cost=descriptor_cost(back_patch,reverse_target,matched,back_f.basis,radius,back,Point{number(r[11])-prediction.x,number(r[12])-prediction.y});check(cost.first,r[18]);++reverse;}
        if(acquired&&domains.contains(2*(planned-1)+1)) {const Point q{number(r[9]),number(r[10])};check_domain(2*(planned-1)+1,b,a,q,footprint(frozen[b][a],q));}
        if(eligible%500==0)std::cout<<"Independent common patch rows "<<eligible<<std::endl;
    }
    require(!ledger.bad()&&eligible&&best&&planned==pairs.size()*2*cells,"Common oracle did not check every planned attempt");
    for(std::size_t p=0;p<pairs.size();++p)require(measured_eligible[p]==index(pairs[p][7])&&measured_valid[p]==index(pairs[p][8]),"Common oracle pair counts differ from all source queries");
    require(checked_domains==domains.size(),"Unaccounted acquired search domains");
    std::ofstream proof(output);proof<<std::setprecision(17)<<"{\"verified\":true,\"all_planned_rows_read\":"<<planned<<",\"all_eligible_source_patches_checked\":"<<eligible<<",\"predicted_distances\":"<<predicted<<",\"best_shift_distances\":"<<best<<",\"reverse_distances\":"<<reverse<<",\"maximum_distance_difference\":"<<double(max_distance)<<",\"maximum_source_std_difference\":"<<double(max_std)<<",\"maximum_source_corner_difference\":"<<double(max_corner)<<",\"acquired_domains_checked\":"<<checked_domains<<",\"maximum_domain_bound_difference_px\":"<<double(max_domain_difference)<<",\"binary64_endpoint_roundoff_cases\":"<<endpoint_roundoff_cases<<",\"maximum_endpoint_roundoff_adjustment_px\":"<<double(maximum_endpoint_adjustment)<<",\"production_geometry_filter_descriptor_matching_calls\":false,\"scope\":\"saved finite patch costs and complete acquired translation inequalities; exhaustive search optimum is not independently recomputed\",\"numeric_distance_tolerance\":0.00005,\"rgb_acceptance_thresholds_changed\":false,\"complete_pair_and_cell_identity_verified\":true}\n";finish(proof);std::cout<<"Independent common patch oracle complete / distance error "<<double(max_distance)<<'\n';
}catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}}
