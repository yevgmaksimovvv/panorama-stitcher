#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

// Independent UNIFORM enclosure, no production certificate, cache, adaptive
// subdivision, singular-value routine or inverse calls. Uses an eigenvalue
// formula for J^T J and a Frobenius Hessian remainder on different axis grids.
namespace verification::reference_regularity {
template <class Points>
long double minimum_singular(long double radius,const Points &centres,const Points &coefficients) {
    using Real=long double;
    Real x0=std::numeric_limits<Real>::infinity(),x1=-x0,y0=x0,y1=-x0;
    bool active=false;
    for(std::size_t i=0;i<centres.size();++i)if(coefficients[i][0]!=0 || coefficients[i][1]!=0) {
        active=true;x0=std::min(x0,centres[i][0]-radius);x1=std::max(x1,centres[i][0]+radius);
        y0=std::min(y0,centres[i][1]-radius);y1=std::max(y1,centres[i][1]+radius);
    }
    if(!active)return 1;
    const auto epsilon=4096*std::numeric_limits<Real>::epsilon()*(1+centres.size());
    const auto delta=epsilon*(1+std::max({std::abs(x0),std::abs(x1),std::abs(y0),std::abs(y1),radius}));
    x0-=delta;x1+=delta;y0-=delta;y1+=delta;
    for(unsigned columns=8;columns<=1024;columns*=2) {
        const auto rows=columns+columns/2;
        const auto dx=(x1-x0)/columns,dy=(y1-y0)/rows,rho=std::hypot(dx,dy)/2+delta;
        Real minimum=1;bool failed=false;
        for(unsigned x=0;x<columns && !failed;++x)for(unsigned y=0;y<rows;++y) {
            const auto px=x0+(x+.5L)*dx,py=y0+(y+.5L)*dy;
            std::array<Real,4> j{1,0,0,1};std::array<Real,6> h{};Real mass=0;
            for(std::size_t i=0;i<centres.size();++i) {
                if(coefficients[i][0]==0 && coefficients[i][1]==0)continue;
                const auto u=px-centres[i][0],v=py-centres[i][1];
                if(std::abs(u)>radius+dx/2+delta || std::abs(v)>radius+dy/2+delta)continue;
                mass+=std::hypot(coefficients[i][0],coefficients[i][1]);
                const auto distance=std::hypot(u,v),r=distance/radius;
                if(r>=1)continue;
                const auto s=1-r,g=-20*s*s*s/(radius*radius),extra=60*r*s*s/(radius*radius);
                j[0]+=coefficients[i][0]*g*u;j[1]+=coefficients[i][0]*g*v;
                j[2]+=coefficients[i][1]*g*u;j[3]+=coefficients[i][1]*g*v;
                const auto a=distance>0?u/distance:0,b=distance>0?v/distance:0;
                const auto xx=g+extra*a*a,xy=extra*a*b,yy=g+extra*b*b;
                h[0]+=coefficients[i][0]*xx;h[1]+=coefficients[i][0]*xy;h[2]+=coefficients[i][0]*yy;
                h[3]+=coefficients[i][1]*xx;h[4]+=coefficients[i][1]*xy;h[5]+=coefficients[i][1]*yy;
            }
            if(mass==0)continue;
            mass*=1+epsilon;
            const auto hessian=20*mass/(radius*radius)*(1+epsilon),third=480*mass/(radius*radius*radius)*(1+epsilon);
            const auto error=epsilon*(1+2.109375L*mass/radius)+hessian*delta;
            const auto det=j[0]*j[3]-j[1]*j[2];
            const auto det_error=error*(std::abs(j[0])+std::abs(j[1])+std::abs(j[2])+std::abs(j[3]))+2*error*error+
                                 epsilon*(1+std::abs(j[0]*j[3])+std::abs(j[1]*j[2]));
            if(det+det_error<=0)return 0;
            const auto aa=j[0]*j[0]+j[2]*j[2],bb=j[1]*j[1]+j[3]*j[3],ab=j[0]*j[1]+j[2]*j[3];
            const auto largest=std::sqrt((aa+bb+std::hypot(aa-bb,2*ab))/2);
            const auto at_mid=det/largest-2*error-epsilon*(1+largest);
            const auto tensor=std::hypot(std::hypot(h[0],std::sqrt(2.L)*h[1],h[2]),
                                          std::hypot(h[3],std::sqrt(2.L)*h[4],h[5]))+
                              epsilon*(1+hessian)+third*delta;
            const auto variation=std::min(hessian*rho,tensor*rho+third*rho*rho/2)*(1+epsilon)+hessian*delta;
            const auto bound=at_mid-variation-epsilon*(1+std::abs(at_mid)+variation);
            if(!(bound>0) || !std::isfinite(bound)) {failed=true;break;}
            minimum=std::min(minimum,bound);
        }
        if(!failed)return minimum;
    }
    return 0;
}
} // namespace verification::reference_regularity
