#include "panorama/local_regularity.hpp"
#include "reference_deformed_geometry.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
using namespace panorama;
void require(bool ok,const char *message){if(!ok)throw std::runtime_error(message);}
void controls() {
    LocalDeformation shear{.25,0,{},{{.45,.5},{.55,.5}},{{.08,0},{.08,0}}};
    require(certify_local_deformation(shear) && shear.lipschitz_bound>=1,
            "A globally regular noncontraction was rejected by production validation");
    // Independent GLOBAL triangular-map proof. Between the two centres,
    // opposite x-derivatives cannot exceed one kernel's 0.675. Outside them,
    // both derivatives have the same sign and decrease with |y-.5|. Bound
    // the whole 1D outer interval with its GLOBAL Hessian remainder (51.2).
    long double maximum=0;
    for(unsigned k=0;k<=1000;++k) {
        const auto x=.55L+.25L*k/1000;
        long double derivative=0;
        for(auto centre:{.45L,.55L}) {
            const auto u=x-centre,r=std::abs(u)/.25L;
            if(r<1)derivative+=.08L*20*std::pow(1-r,3)*u/(.25L*.25L);
        }
        maximum=std::max(maximum,derivative);
    }
    const auto horizontal=std::max(.675L,maximum+51.2L*.25L/2000)+1e-12L;
    require(horizontal<1,"Independent triangular oracle did not prove positive horizontal derivative");
    const auto certificate=certify_local_regularity(shear);
    namespace reference=verification::reference_deformation;
    const auto independent_minimum=verification::reference_regularity::minimum_singular(.25L,
        std::vector<reference::Point>{{.45L,.5L},{.55L,.5L}},std::vector<reference::Point>{{.08L,0},{.08L,0}});
    require(independent_minimum>0,"Independent uniform proper-map proof refused a known triangular map");
    const reference::Field independent{.25L,1.35L,{{.45L,.5L},{.55L,.5L}},{{.08L,0},{.08L,0}},1/independent_minimum};
    long double uniform_minimum=1;
    // Independent UNIFORM first-order enclosure, not the production adaptive
    // second-order proof. The analytic Hessian constant 51.2 covers every
    // unsampled point of this fixed triangular control's entire support box.
    constexpr unsigned side=1024;
    for(unsigned y=0;y<side;++y)for(unsigned x=0;x<side;++x) {
        const auto u=.2L+.6L*(x+.5L)/side,v=.25L+.5L*(y+.5L)/side;
        long double a=1,b=0;
        for(auto centre:{.45L,.55L}) {
            const auto px=u-centre,py=v-.5L,r=std::hypot(px,py)/.25L;
            if(r>=1)continue;
            const auto g=-.08L*20*std::pow(1-r,3)/(.25L*.25L);
            a+=g*px;b+=g*py;
        }
        uniform_minimum=std::min(uniform_minimum,a/std::sqrt(a*a+b*b+1));
    }
    uniform_minimum-=51.2L*std::hypot(.6L/side,.5L/side)/2+1e-11L;
    std::cout<<"noncontracting triangular map: global sigma_min >= "<<certificate.minimum_singular_value
             <<" cells "<<certificate.visited_cells<<" independent horizontal bound "<<double(horizontal)
             <<" independent sigma bound "<<double(uniform_minimum)<<'\n';
    require(certificate.certified && certificate.minimum_singular_value>0 &&
                certificate.minimum_singular_value<=uniform_minimum,
            "Global regularity certificate disagrees with the independent triangular-map bound");
    // An explicit point has |D displacement|>1, although det DF remains positive.
    const Point2d p{.5,.57};double dy=0;
    for(auto centre:shear.centres) {
        const auto r=std::hypot(p.x-centre.x,p.y-centre.y)/.25;
        dy+=-.08*20*std::pow(1-r,3)*(p.y-centre.y)/(.25*.25);
    }
    require(std::abs(dy)>1,"Positive control no longer distinguishes regularity from contraction");
    double inverse_error=0;
    for(unsigned y=0;y<=25;++y)for(unsigned x=0;x<=40;++x) {
        const Point2d source{.1+.8*x/40,.2+.6*y/25};
        Point2d target=source;
        for(auto centre:shear.centres) {
            const auto r=std::hypot(source.x-centre.x,source.y-centre.y)/.25;
            if(r<1)target.x+=.08*std::pow(1-r,4)*(1+4*r);
        }
        // Independent scalar bisection: F_y=y and F_x is globally increasing.
        double lo=target.x-.16,hi=target.x;
        for(unsigned k=0;k<80;++k) {
            const auto mid=(lo+hi)/2;double value=mid;
            for(auto centre:shear.centres) {
                const auto r=std::hypot(mid-centre.x,target.y-centre.y)/.25;
                if(r<1)value+=.08*std::pow(1-r,4)*(1+4*r);
            }
            if(value<target.x)lo=mid;else hi=mid;
        }
        const auto inverted=invert_local_point(shear,target,1e-11);
        require(bool(inverted),"Regular production inverse failed its globally unique scalar control");
        inverse_error=std::max(inverse_error,std::hypot(inverted->x-(lo+hi)/2,inverted->y-target.y));
        const auto separate=independent.inverse({target.x,target.y},1e-11L);
        require(std::hypot(separate[0]-(lo+hi)/2,separate[1]-target.y)<=1e-11L,
                "Independent general inverse disagrees with scalar bisection");
    }
    require(inverse_error<=1e-11,"Interval-certified inverse understated its independent position error");
    std::cout<<"regular inverse independent bisection max error "<<inverse_error<<'\n';
    auto forged=shear;forged.lipschitz_bound=.5;
    bool rejected=false;try{(void)deform_local_point(forged,{.5,.5});}catch(const std::invalid_argument &){rejected=true;}
    require(rejected,"A forged gradient bound bypassed the general regularity path");
    LocalDeformation fold{.1,0,{},{{.5,.5}},{{.2,0}}};
    require(!certify_local_regularity(fold).certified,"A genuinely folded compact map was certified");
    require(!certify_local_deformation(fold) && !invert_regular_local_point(fold,{.5,.5}),
            "General inversion accepted an actually folded field");
    LocalDeformation narrow{.0002,0,{},{{0,0},{.123456,.654321}},{{0,0},{.00011,0}}};
    require(!certify_local_regularity(narrow).certified,"A narrow fold escaped adaptive unsampled-cell bounds");
    require(!certify_local_regularity(shear,1,1).certified,"Work exhaustion became geometric success");
    auto zero=shear;zero.coefficients.assign(2,{});
    const auto identity=certify_local_regularity(zero);
    require(identity.certified && identity.minimum_singular_value==1 && identity.inverse_lipschitz_bound==1,
            "Identity regularity bound changed");
}
} // namespace
int main(){try{controls();}catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}}
