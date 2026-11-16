#include "panorama/local_regularity.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace panorama {
namespace {
constexpr auto infinity=std::numeric_limits<double>::infinity();
double down(double x){return std::nextafter(x,-infinity);}
double up(double x){return std::nextafter(x,infinity);}
struct Interval {double lo,hi;};
Interval add(Interval a,Interval b) {
    if(b.lo==0 && b.hi==0)return a;if(a.lo==0 && a.hi==0)return b;
    return {down(a.lo+b.lo),up(a.hi+b.hi)};
}
Interval sub(Interval a,Interval b){return {down(a.lo-b.hi),up(a.hi-b.lo)};}
Interval mul(Interval a,Interval b) {
    const std::array<double,4> terms{a.lo*b.lo,a.lo*b.hi,a.hi*b.lo,a.hi*b.hi};
    return {down(*std::min_element(terms.begin(),terms.end())),up(*std::max_element(terms.begin(),terms.end()))};
}
Interval square(Interval a) {
    const auto small=a.lo<=0 && a.hi>=0?0:std::min(std::abs(a.lo),std::abs(a.hi));
    const auto large=std::max(std::abs(a.lo),std::abs(a.hi));
    return {small==0?0:down(small*small),up(large*large)};
}
double residual_upper(const LocalDeformation &d,Point2d p,Point2d target) {
    Interval rx=p.x==target.x?Interval{0,0}:sub({p.x,p.x},{target.x,target.x});
    Interval ry=p.y==target.y?Interval{0,0}:sub({p.y,p.y},{target.y,target.y});
    for(std::size_t i=0;i<d.centres.size();++i) {
        const auto c=d.coefficients[i];if(c.x==0 && c.y==0)continue;
        const auto x=sub({p.x,p.x},{d.centres[i].x,d.centres[i].x}),y=sub({p.y,p.y},{d.centres[i].y,d.centres[i].y});
        if(x.lo>d.radius || x.hi<-d.radius || y.lo>d.radius || y.hi<-d.radius)continue;
        const auto squared=add(square(x),square(y));
        const auto root_lo=std::max(0.,down(std::sqrt(std::max(0.,squared.lo))));
        const auto root_hi=up(std::sqrt(squared.hi));
        Interval r{std::max(0.,down(root_lo/d.radius)),up(root_hi/d.radius)};
        if(r.lo>=1)continue;
        r.hi=std::min(1.,r.hi);
        auto t=sub({1,1},r);t.lo=std::max(0.,t.lo);t.hi=std::min(1.,t.hi);
        auto phi=mul(square(square(t)),add({1,1},mul({4,4},r)));
        phi.lo=std::max(0.,phi.lo);phi.hi=std::min(1.,phi.hi);
        if(c.x!=0)rx=add(rx,mul({c.x,c.x},phi));
        if(c.y!=0)ry=add(ry,mul({c.y,c.y},phi));
    }
    if(!std::isfinite(rx.lo+rx.hi+ry.lo+ry.hi))return infinity;
    const auto sum=std::max(std::abs(rx.lo),std::abs(rx.hi))+std::max(std::abs(ry.lo),std::abs(ry.hi));
    return sum==0?0:up(sum);
}
std::array<double,6> evaluate(const LocalDeformation &d,Point2d p,Point2d target) {
    std::array<double,6> out{p.x-target.x,p.y-target.y,1,0,0,1};
    for(std::size_t i=0;i<d.centres.size();++i) {
        const auto x=p.x-d.centres[i].x,y=p.y-d.centres[i].y,r=std::hypot(x,y)/d.radius;
        if(r>=1)continue;
        const auto t=1-r,phi=t*t*t*t*(1+4*r),g=-20*t*t*t/(d.radius*d.radius);
        const auto c=d.coefficients[i];
        out[0]+=c.x*phi;out[1]+=c.y*phi;out[2]+=c.x*g*x;out[3]+=c.x*g*y;out[4]+=c.y*g*x;out[5]+=c.y*g*y;
    }
    return out;
}
} // namespace
std::optional<Point2d> invert_regular_local_point(const LocalDeformation &d,Point2d target,double tolerance,
                                                std::size_t maximum_iterations) {
    if(!std::isfinite(target.x) || !std::isfinite(target.y) || !std::isfinite(tolerance) || tolerance<=0 ||
       tolerance>.01 || !maximum_iterations || maximum_iterations>256)
        throw std::invalid_argument("Invalid regular inverse target/budget");
    const auto proof=certify_local_regularity(d);if(!proof.certified)return {};
    auto p=target;
    for(std::size_t iteration=0;iteration<maximum_iterations;++iteration) {
        const auto value=evaluate(d,p,target);
        const auto norm=std::hypot(value[0],value[1]);
        if(norm*proof.inverse_lipschitz_bound<=tolerance) {
            const auto residual=residual_upper(d,p,target);
            const auto error=residual==0?0:up(residual*proof.inverse_lipschitz_bound);
            if(error<=tolerance)return p;
        }
        const auto det=value[2]*value[5]-value[3]*value[4];
        if(!std::isfinite(det) || det<=0)return {};
        const Point2d delta{(value[5]*value[0]-value[3]*value[1])/det,
                            (-value[4]*value[0]+value[2]*value[1])/det};
        if(!std::isfinite(delta.x) || !std::isfinite(delta.y))return {};
        bool moved=false;
        for(unsigned line=0;line<=20;++line) {
            const auto amount=std::ldexp(1.,-int(line));
            const Point2d next{p.x-amount*delta.x,p.y-amount*delta.y};
            const auto check=evaluate(d,next,target);
            if(std::hypot(check[0],check[1])<norm) {p=next;moved=true;break;}
        }
        if(!moved)return {};
    }
    return {};
}
} // namespace panorama
