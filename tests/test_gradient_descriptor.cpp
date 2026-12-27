#include "panorama/oriented_matching.hpp"
#include "panorama/codecs.hpp"
#include "panorama/match_visualization.hpp"
#include <algorithm>
#include <cmath>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
using namespace panorama;
namespace {
void require(bool v,const char *m){if(!v)throw std::runtime_error(m);}
template<class F>void rejects(F f){bool caught=false;try{f();}catch(const std::invalid_argument&){caught=true;}require(caught,"Invalid descriptor input accepted");}
SobelResult plane(){return {FloatImage(80,72),FloatImage(80,72),FloatImage(80,72),FloatImage(80,72)};}
std::array<long double,128> oracle(const SobelResult &g,long double x,long double y,long double angle) {
    constexpr auto tau=2*std::numbers::pi_v<long double>;std::array<long double,128> out{};
    const auto sample=[](const FloatImage &im,long double xx,long double yy){
        const auto ix=std::size_t(xx),iy=std::size_t(yy);const auto u=xx-ix,v=yy-iy;
        return (1-u)*(1-v)*im.at(ix,iy)+u*(1-v)*im.at(ix+1,iy)+(1-u)*v*im.at(ix,iy+1)+u*v*im.at(ix+1,iy+1);
    };
    for(unsigned yy=0;yy<16;++yy)for(unsigned xx=0;xx<16;++xx){
        const long double u=(xx+.5L-8)*1.5L,v=(yy+.5L-8)*1.5L;
        const auto gx=sample(g.x,x+std::cos(angle)*u-std::sin(angle)*v,y+std::sin(angle)*u+std::cos(angle)*v),
                   gy=sample(g.y,x+std::cos(angle)*u-std::sin(angle)*v,y+std::sin(angle)*u+std::cos(angle)*v);
        auto o=std::fmod((std::atan2(gy,gx)-angle)*8/tau,8.L);if(o<0)o+=8;
        const auto magnitude=std::sqrt(gx*gx+gy*gy)*std::exp(-.5L*((u/12)*(u/12)+(v/12)*(v/12)));
        for(unsigned cy=0;cy<4;++cy)for(unsigned cx=0;cx<4;++cx)for(unsigned bin=0;bin<8;++bin){
            const auto dx=std::abs((xx+.5L)/4-.5L-cx),dy=std::abs((yy+.5L)/4-.5L-cy);
            auto da=std::abs(o-bin);da=std::min(da,8-da);
            out[(cy*4+cx)*8+bin]+=magnitude*std::max(0.L,1-dx)*std::max(0.L,1-dy)*std::max(0.L,1-da);
        }
    }
    long double square=0;for(auto v:out)square+=v*v;const auto norm=std::sqrt(square);square=0;
    for(auto &v:out){v=std::min(.2L,v/norm);square+=v*v;}const auto final_norm=std::sqrt(square);
    for(auto &v:out)v/=final_norm;return out;
}
void oracle_control(){
    auto g=plane();for(std::size_t y=0;y<72;++y)for(std::size_t x=0;x<80;++x){
        g.x.at(x,y)=float(-.12+.003*x-.001*y);g.y.at(x,y)=float(.03+.002*y-.004*x);
    }
    double maximum=0;
    for(double angle:{-.03,.73,2.7,6.27}){
        const auto actual=sample_gradient_descriptor(g,39.25,35.75,angle);require(actual.has_value(),"Observable descriptor missing");
        const auto expected=oracle(g,39.25L,35.75L,angle);
        for(std::size_t k=0;k<128;++k)maximum=std::max(maximum,double(std::abs(actual->values[k]-expected[k])));
    }
    require(maximum<3e-7,"Gradient bins differ from independent dense long-double spatial/circular tent oracle");
    std::cout<<"Dense 4x4x8 gradient oracle maximum "<<maximum<<'\n';
}
void dense_matching() {
    OrientedFeatures a;
    a.descriptor = OrientedDescriptor::gradient_histogram;
    a.groups.resize(128);
    for (std::size_t i = 0; i < a.groups.size(); ++i) {
        auto &d = a.descriptors.emplace_back();
        d.group = i;
        d.gradient.values.fill(1 / std::sqrt(131.0F));
        d.gradient.values[i] *= 2;
    }
    auto b = a;
    std::reverse(b.descriptors.begin(), b.descriptors.end());
    for (std::size_t i = 0; i < b.descriptors.size(); ++i)
        b.descriptors[i].group = i;
    const auto result = match_oriented_features(a, b);
    require(result.matches.size() == a.groups.size(), "Dense gradient correspondence lost");
    for (std::size_t i = 0; i < result.matches.size(); ++i) {
        const auto &p = result.matches[i];
        const auto j = b.groups.size() - 1 - i;
        require(p.query_group == i && p.left_descriptor == i && p.train_group == j && p.right_descriptor == j &&
                    p.distance == 0 && std::abs(p.second_distance - std::sqrt(2.0 / 131)) < 1e-7,
                "Dense gradient matching ignored a bin or chose a wrong neighbour");
    }
}
void invariance(){
    auto a=plane(),rotated=plane(),brighter=plane();
    for(auto &v:a.x.pixels())v=1;for(auto &v:rotated.y.pixels())v=1;for(auto &v:brighter.x.pixels())v=7;
    const auto p=sample_gradient_descriptor(a,40,36,0),q=sample_gradient_descriptor(rotated,40,36,std::numbers::pi/2),
               r=sample_gradient_descriptor(brighter,40,36,0);
    require(p&&q&&r,"Constant nonzero gradient descriptor missing");double norm=0;
    for(std::size_t k=0;k<128;++k){norm+=double(p->values[k])*p->values[k];require(std::abs(p->values[k]-q->values[k])<1e-6&&std::abs(p->values[k]-r->values[k])<1e-6,"Descriptor lost rotation or gain invariance");}
    require(std::abs(norm-1)<1e-6,"Gradient descriptor is not unit normalized");
    for(auto &v:a.y.pixels())v=-1e-8F;const auto left=sample_gradient_descriptor(a,40,36,0);
    for(auto &v:a.y.pixels())v=1e-8F;const auto right=sample_gradient_descriptor(a,40,36,0);
    require(left&&right,"Circular orientation test missing");
    for(std::size_t k=0;k<128;++k)require(std::abs(left->values[k]-right->values[k])<1e-6,"Orientation wrapping introduced a descriptor discontinuity");
}
void invalid(){
    auto g=plane();require(!sample_gradient_descriptor(g,40,36,0),"Flat gradients invented a unit descriptor");
    for(auto &v:g.x.pixels())v=1;
    require(!sample_gradient_descriptor(g,0,0,0),"Descriptor padded unobserved image support");
    rejects([&]{(void)sample_gradient_descriptor(g,40,36,std::numeric_limits<double>::infinity());});
    rejects([&]{(void)sample_gradient_descriptor(g,40,36,0,0);});
    g.x.at(40,36)=std::numeric_limits<float>::quiet_NaN();rejects([&]{(void)sample_gradient_descriptor(g,40,36,0);});
    OrientedFeatures a,b;b.descriptor=OrientedDescriptor::gradient_histogram;rejects([&]{(void)match_oriented_features(a,b);});
    auto c=OrientedConfig{};c.descriptor=static_cast<OrientedDescriptor>(99);rejects([&]{validate_oriented_config(c);});
}
void real(const std::filesystem::path &path,const std::filesystem::path &base){
    const auto output=base/("run-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const auto photo=read_rgb8(path);require(photo.width>=320&&photo.height>=256,"Real photo too small");
    RgbImage a{320,256,std::vector<std::uint8_t>(320*256*3)};
    const auto ox=(photo.width-320)/2,oy=(photo.height-256)/2;
    for(std::size_t y=0;y<a.height;++y)std::copy_n(photo.pixels.begin()+std::ptrdiff_t(3*((y+oy)*photo.width+ox)),3*a.width,a.pixels.begin()+std::ptrdiff_t(3*y*a.width));
    const auto gray=to_grayscale(a);FloatImage rotated(a.height,a.width);
    for(std::size_t y=0;y<a.height;++y)for(std::size_t x=0;x<a.width;++x)rotated.at(a.height-1-y,x)=float(.8*gray.at(x,y)+.03);
    OrientedConfig config;config.descriptor=OrientedDescriptor::gradient_histogram;
    const auto left=extract_oriented_features(gray,config),right=extract_oriented_features(rotated,config);
    const auto matches=match_oriented_features(left,right);std::vector<double> errors;std::vector<CorrespondenceLine> lines;
    for(const auto &m:matches.matches){const auto &p=left.descriptors[m.left_descriptor],&q=right.descriptors[m.right_descriptor];
        const auto error=std::hypot(q.x-(double(a.height)-1-p.y),q.y-p.x);errors.push_back(error);
        lines.push_back({std::size_t(std::lround(p.x)),std::size_t(std::lround(p.y)),std::size_t(std::lround(q.x)),std::size_t(std::lround(q.y)),error<=3?LineAssessment::Consistent:error<=6?LineAssessment::Borderline:LineAssessment::Inconsistent});
    }
    require(errors.size()>=8,"Real-photo gradient matcher lacks projective support");auto ordered=errors;std::sort(ordered.begin(),ordered.end());
    const auto median=ordered[(ordered.size()-1)/2],p95=ordered[(ordered.size()-1)*95/100];
    std::cout<<path.filename()<<" actual real-photo matches "<<errors.size()<<" independent rotated/exposed coordinate errors median/p95/max "<<median<<'/'<<p95<<'/'<<ordered.back()<<'\n';
    require(!std::filesystem::exists(output),"Real gradient output must be new");std::filesystem::create_directories(output);
    RgbImage b{a.height,a.width,std::vector<std::uint8_t>(3*rotated.width()*rotated.height())};
    for(std::size_t p=0;p<rotated.pixels().size();++p)for(unsigned c=0;c<3;++c)b.pixels[3*p+c]=std::uint8_t(std::lround(255*linear_to_srgb(rotated.pixels()[p])));
    write_rgb_png(output/"matches.png",correspondence_image(a,b,lines));
    std::ofstream csv(output/"errors.csv");csv<<std::setprecision(17)<<"match,independent_original_pixel_error\n";for(std::size_t i=0;i<errors.size();++i)csv<<i<<','<<errors[i]<<'\n';
    csv.close();require(bool(csv),"Cannot save independent real-photo gradient errors");
    require(median<=1&&p95<=2,"Real rotated/exposed gradient descriptors failed unchanged native coordinate accuracy limits");
}
}
int main(int argc,char **argv){try{require(argc>=2,"Supply gradient test group");const std::string_view name(argv[1]);
    if(name=="oracle"){oracle_control();dense_matching();}else if(name=="invariance")invariance();else if(name=="invalid")invalid();
    else if(name=="real"){require(argc==4,"Expected photo and new output");real(argv[2],argv[3]);}else throw std::invalid_argument("Unknown gradient test");
}catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}}
