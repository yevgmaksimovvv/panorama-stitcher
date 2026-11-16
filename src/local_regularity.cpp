#include "panorama/local_regularity.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace panorama {
namespace {
LocalRegularityCertificate compute_regularity(const LocalDeformation &d,std::size_t maximum_cells,
                                                    std::size_t maximum_depth) {
    if(d.centres.empty() || d.centres.size()>128 || d.centres.size()!=d.coefficients.size() ||
       !std::isfinite(d.radius) || d.radius<1e-4 || d.radius>2 || !maximum_cells || maximum_cells>1'000'000 ||
       !maximum_depth || maximum_depth>20)
        throw std::invalid_argument("Invalid global local-regularity parameters/budget");
    using Real=long double;
    const auto finite=[](Point2d p){return std::isfinite(p.x)&&std::isfinite(p.y);};
    Real left=std::numeric_limits<Real>::infinity(),right=-left,top=left,bottom=-left;
    bool active=false;
    for(std::size_t i=0;i<d.centres.size();++i) {
        if(!finite(d.centres[i]) || !finite(d.coefficients[i]))throw std::invalid_argument("Nonfinite regularity parameters");
        if(d.coefficients[i].x==0 && d.coefficients[i].y==0)continue;
        active=true;
        left=std::min(left,Real(d.centres[i].x)-d.radius);right=std::max(right,Real(d.centres[i].x)+d.radius);
        top=std::min(top,Real(d.centres[i].y)-d.radius);bottom=std::max(bottom,Real(d.centres[i].y)+d.radius);
    }
    LocalRegularityCertificate out;
    if(!active) {out.certified=true;out.status="identity_field";out.minimum_singular_value=out.inverse_lipschitz_bound=1;return out;}
    const auto operations=Real(128*(d.centres.size()+1));
    const auto gamma=operations*std::numeric_limits<Real>::epsilon()/(1-operations*std::numeric_limits<Real>::epsilon());
    const auto coordinate_error=gamma*(1+std::max({std::abs(left),std::abs(right),std::abs(top),std::abs(bottom),Real(d.radius)}));
    left-=coordinate_error;right+=coordinate_error;top-=coordinate_error;bottom+=coordinate_error;
    struct Cell {Real x0,x1,y0,y1;std::size_t depth;};
    std::vector<Cell> cells{{left,right,top,bottom,0}};
    Real minimum=1;
    while(!cells.empty()) {
        if(out.visited_cells==maximum_cells) {out.status="refused_regularity_cell_budget";return out;}
        const auto cell=cells.back();cells.pop_back();++out.visited_cells;
        out.maximum_depth=std::max(out.maximum_depth,cell.depth);
        const auto x=(cell.x0+cell.x1)/2,y=(cell.y0+cell.y1)/2;
        const auto hx=(cell.x1-cell.x0)/2,hy=(cell.y1-cell.y0)/2;
        const auto rho=hx+hy+coordinate_error; // L1 radius conservatively covers the Euclidean disk.
        std::array<Real,4> j{1,0,0,1};std::array<Real,6> second{};
        Real mass=0;
        for(std::size_t i=0;i<d.centres.size();++i) {
            const auto coefficient=d.coefficients[i];
            if(coefficient.x==0 && coefficient.y==0)continue;
            const auto px=x-d.centres[i].x,py=y-d.centres[i].y;
            // A kernel outside this outward support BOX is identically zero
            // throughout this cell. No RGB, sample residual or fitted quality
            // selects its participation in the derivative remainder.
            if(std::abs(px)>hx+d.radius+coordinate_error || std::abs(py)>hy+d.radius+coordinate_error)continue;
            mass+=std::abs(Real(coefficient.x))+std::abs(Real(coefficient.y));
            const auto length=std::hypot(px,py),r=length/d.radius;
            if(r>=1)continue;
            const auto t=1-r,g=-20*t*t*t/(Real(d.radius)*d.radius);
            j[0]+=coefficient.x*g*px;j[1]+=coefficient.x*g*py;
            j[2]+=coefficient.y*g*px;j[3]+=coefficient.y*g*py;
            const auto nx=length>0?px/length:0,ny=length>0?py/length:0;
            const auto extra=60*r*t*t/(Real(d.radius)*d.radius);
            const auto xx=g+extra*nx*nx,xy=extra*nx*ny,yy=g+extra*ny*ny;
            second[0]+=coefficient.x*xx;second[1]+=coefficient.x*xy;second[2]+=coefficient.x*yy;
            second[3]+=coefficient.y*xx;second[4]+=coefficient.y*xy;second[5]+=coefficient.y*yy;
        }
        if(mass==0)continue; // Identity on the WHOLE cell, not just at its midpoint.
        mass=std::nextafter(mass*(1+gamma),std::numeric_limits<Real>::infinity());
        const auto first=mass*2.109375L/d.radius;
        const auto hessian=20*mass/(Real(d.radius)*d.radius)*(1+gamma);
        const auto third=480*mass/(Real(d.radius)*d.radius*d.radius)*(1+gamma);
        const auto error=gamma*(1+first)+hessian*coordinate_error;
        const auto determinant=j[0]*j[3]-j[1]*j[2];
        const auto sum=std::abs(j[0])+std::abs(j[1])+std::abs(j[2])+std::abs(j[3]);
        const auto det_error=error*sum+2*error*error+gamma*(1+std::abs(j[0]*j[3])+std::abs(j[1]*j[2]));
        if(determinant+det_error<=0) {out.status="refused_nonpositive_map_jacobian";return out;}
        const auto norm=std::hypot(std::hypot(j[0],j[1]),std::hypot(j[2],j[3]))*(1+gamma)+2*error;
        const auto at_mid=(determinant-det_error)/norm;
        const auto tensor=std::abs(second[0])+2*std::abs(second[1])+std::abs(second[2])+
                          std::abs(second[3])+2*std::abs(second[4])+std::abs(second[5])+gamma*(1+hessian)+third*coordinate_error;
        const auto variation=std::min(hessian*rho,tensor*rho+third*rho*rho/2)*(1+gamma)+hessian*coordinate_error;
        const auto lower=(at_mid-variation)-gamma*(1+std::abs(at_mid)+variation);
        // Refine the enclosure to relative half-width. Mere positivity can
        // leave an arbitrarily tiny certified m and make an otherwise benign
        // inverse numerically unverifiable. This changes proof resolution,
        // never the mathematical admissibility condition m>0.
        if(lower>0 && variation<=at_mid/2 && std::isfinite(lower)) {minimum=std::min(minimum,lower);continue;}
        if(cell.depth==maximum_depth) {out.status="refused_regularity_depth_budget";return out;}
        if(!std::isfinite(x+y+variation+norm) || x==cell.x0 || x==cell.x1 || y==cell.y0 || y==cell.y1) {
            out.status="refused_unbounded_regularity_arithmetic";return out;
        }
        const auto depth=cell.depth+1;
        cells.push_back({x,cell.x1,y,cell.y1,depth});cells.push_back({cell.x0,x,y,cell.y1,depth});
        cells.push_back({x,cell.x1,cell.y0,y,depth});cells.push_back({cell.x0,x,cell.y0,y,depth});
    }
    out.minimum_singular_value=std::nextafter(double(minimum),0.);
    out.inverse_lipschitz_bound=std::nextafter(1/out.minimum_singular_value,std::numeric_limits<double>::infinity());
    out.certified=out.minimum_singular_value>0 && std::isfinite(out.inverse_lipschitz_bound);
    out.status=out.certified?"proper_global_diffeomorphism":"refused_unbounded_inverse_norm";
    return out;
}
} // namespace
LocalRegularityCertificate certify_local_regularity(const LocalDeformation &d,std::size_t maximum_cells,
                                                    std::size_t maximum_depth) {
    if(d.centres.empty() || d.centres.size()>128 || d.centres.size()!=d.coefficients.size() ||
       !std::isfinite(d.radius) || d.radius<1e-4 || d.radius>2 || !maximum_cells || maximum_cells>1'000'000 ||
       !maximum_depth || maximum_depth>20)
        throw std::invalid_argument("Invalid global local-regularity parameters/budget");
    struct Memo {
        double radius=0;
        std::size_t cells=0,depth=0;
        std::vector<Point2d> centres,coefficients;
        LocalRegularityCertificate result;
    };
    // At most 15 frames are supported by the series APIs. Sixteen value-owned
    // entries cover a complete series without per-pixel proof recomputation.
    static thread_local std::array<Memo,16> memo;
    static thread_local std::size_t replacement=0;
    for(const auto &m:memo) {
        if(m.radius!=d.radius || m.cells!=maximum_cells || m.depth!=maximum_depth || m.centres.size()!=d.centres.size())continue;
        bool same=true;
        for(std::size_t i=0;i<d.centres.size() && same;++i)
            same=m.centres[i].x==d.centres[i].x && m.centres[i].y==d.centres[i].y &&
                 m.coefficients[i].x==d.coefficients[i].x && m.coefficients[i].y==d.coefficients[i].y;
        if(same)return m.result;
    }
    const auto result=compute_regularity(d,maximum_cells,maximum_depth);
    memo[replacement++%memo.size()]={d.radius,maximum_cells,maximum_depth,d.centres,d.coefficients,result};
    return result;
}
} // namespace panorama
