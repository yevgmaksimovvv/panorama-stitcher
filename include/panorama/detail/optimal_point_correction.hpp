#pragma once
#include "panorama/geometry.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>

namespace panorama::detail {
struct PointCorrectionMap {
    Point2d target;
    std::array<double, 4> jacobian;
    double coordinate_error_bound = 0;
};
struct OptimalPointCorrection {
    Point2d source, target;
    std::array<double, 4> jacobian, residual;
    double squared_error = 0;
    std::size_t iterations = 0;
    double objective_resolution = 0;
};
// Fitting only: min_p ||p-source||^2 + ||map(p)-target||^2. Both
// measurements remain immutable. A bounded local Gauss-Newton solve, not a
// claim of a global optimum on an arbitrary nonlinear chart. A nonstationary
// solve fails explicitly; no row may disappear from the outer objective.
template<class Map>
std::optional<OptimalPointCorrection> optimal_point_correction(Point2d source, Point2d target,
                                                              const Map &map) {
    const auto at = [&](Point2d p) -> std::optional<OptimalPointCorrection> {
        const auto m = map(p);
        if (!m) return {};
        OptimalPointCorrection out{p,m->target,m->jacobian,
            {p.x-source.x,p.y-source.y,m->target.x-target.x,m->target.y-target.y}};
        for (auto r : out.residual) out.squared_error += r*r;
        if (!std::isfinite(out.squared_error) ||
            !std::all_of(out.jacobian.begin(),out.jacobian.end(),[](double v){return std::isfinite(v);})) return {};
        if(!std::isfinite(m->coordinate_error_bound)||m->coordinate_error_bound<0)return {};
        const auto magnitude=std::max({1.,std::abs(source.x),std::abs(source.y),std::abs(target.x),std::abs(target.y),
            std::abs(p.x),std::abs(p.y),std::abs(m->target.x),std::abs(m->target.y)});
        double derivative=1;for(auto v:m->jacobian)derivative=std::max(derivative,std::abs(v));
        // Resolution of the evaluated objective, NOT an image acceptance
        // tolerance. Includes the caller's certified coordinate-inverse error.
        const auto coordinate_roundoff=64*std::numeric_limits<double>::epsilon()*magnitude*(1+derivative)+m->coordinate_error_bound;
        out.objective_resolution=4*coordinate_roundoff*(1+std::sqrt(out.squared_error)+coordinate_roundoff);
        return out;
    };
    auto current = at(source);
    if (!current) return {};
    for (std::size_t iteration=0;iteration<32;++iteration) {
        const auto &j=current->jacobian; const auto &r=current->residual;
        const double gx=r[0]+j[0]*r[2]+j[2]*r[3], gy=r[1]+j[1]*r[2]+j[3]*r[3];
        const double tolerance=1e-8*(1+std::sqrt(current->squared_error));
        if (std::hypot(gx,gy)<=tolerance) return current;
        const double xx=1+j[0]*j[0]+j[2]*j[2], xy=j[0]*j[1]+j[2]*j[3],
                     yy=1+j[1]*j[1]+j[3]*j[3], determinant=xx*yy-xy*xy;
        if (!(determinant>0) || !std::isfinite(determinant)) return {};
        const Point2d step{(-yy*gx+xy*gy)/determinant,(xy*gx-xx*gy)/determinant};
        bool improved=false;
        for (unsigned trial=0;trial<=20;++trial) {
            const double scale=std::ldexp(1.,-int(trial));
            auto next=at({current->source.x+scale*step.x,current->source.y+scale*step.y});
            if (next && next->squared_error<current->squared_error) {
                next->iterations=iteration+1;current=std::move(next);improved=true;break;
            }
        }
        if (!improved) {
            const auto predicted_decrease=-(gx*step.x+gy*step.y);
            if(predicted_decrease>=0&&predicted_decrease<=current->objective_resolution)return current;
            return {};
        }
    }
    return {};
}
// QR elimination of the two latent source-coordinate increments from
// [I; J] delta_p + A delta_model = rhs. The last two transformed rows
// contain the complete reduced least-squares problem, without normal equations
// or adding two unknowns per feature to the dense camera/field solve.
inline void eliminate_point_correction(const std::array<double,4> &j,
                                       std::array<std::span<double>,4> rows,
                                       std::array<double,4> &rhs) {
    if (std::any_of(rows.begin(),rows.end(),[&](auto r){return r.size()!=rows[0].size();}))
        throw std::invalid_argument("Point correction row dimensions differ");
    std::array<std::array<double,2>,4> nuisance{{{1,0},{0,1},{j[0],j[1]},{j[2],j[3]}}};
    for (unsigned k=0;k<2;++k) for (unsigned i=4;i-- > k+1;) {
        const auto a=nuisance[k][k],b=nuisance[i][k]; if (b==0) continue;
        const auto norm=std::hypot(a,b),c=a/norm,s=b/norm;
        for (unsigned column=k;column<2;++column) {
            const auto u=nuisance[k][column],v=nuisance[i][column];
            nuisance[k][column]=c*u+s*v;nuisance[i][column]=-s*u+c*v;
        }
        for (std::size_t column=0;column<rows[k].size();++column) {
            const auto u=rows[k][column],v=rows[i][column];
            rows[k][column]=c*u+s*v;rows[i][column]=-s*u+c*v;
        }
        const auto u=rhs[k],v=rhs[i];rhs[k]=c*u+s*v;rhs[i]=-s*u+c*v;
    }
}
} // namespace panorama::detail
