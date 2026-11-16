#include "panorama/detail/local_kernel_prior.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace panorama::detail {
LocalKernelPrior local_kernel_prior(std::span<const Point2d> centres,double radius) {
    const auto n=centres.size();
    if(!n || n>128 || !std::isfinite(radius) || radius<1e-4 || radius>2)
        throw std::invalid_argument("Invalid native kernel-prior dictionary");
    for(auto p:centres)if(!std::isfinite(p.x) || !std::isfinite(p.y))throw std::invalid_argument("Nonfinite kernel-prior centre");
    std::vector<double> lower(n*n);
    const auto gauge=16*n*n*std::numeric_limits<double>::epsilon();
    LocalKernelPrior out;
    for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<=i;++j) {
        const auto distance=std::hypot(centres[i].x-centres[j].x,centres[i].y-centres[j].y)/radius;
        const auto t=std::max(0.,1-distance);
        auto value=distance>=1?0:std::clamp(t*t*t*t*(1+4*distance),0.,1.);
        if(i==j)value+=gauge;
        for(std::size_t k=0;k<j;++k)value-=lower[i*n+k]*lower[j*n+k];
        if(i==j) {
            if(!(value>0) || !std::isfinite(value)) {out.status="refused_kernel_prior_numerical_rank";return out;}
            lower[i*n+j]=std::sqrt(value);
        } else lower[i*n+j]=value/lower[j*n+j];
    }
    out.upper.resize(n*n);
    for(std::size_t i=0;i<n;++i)for(std::size_t j=i;j<n;++j)out.upper[i*n+j]=lower[j*n+i];
    out.available=true;out.status="native_kernel_space_prior";
    return out;
}
} // namespace panorama::detail
