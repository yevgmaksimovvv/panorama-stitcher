#include "bounded_lm.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
// exp(x) is monotone, but the first undamped proposal can leave the domain.
// The same scenario occurs for the exponential radial derivative constraint.
struct PositiveCurve : cv::LMSolver::Callback {
    enum class Domain { Bounded, RejectAllTrials, RejectStart };
    Domain domain;
    explicit PositiveCurve(Domain value) : domain(value) {}
    bool compute(cv::InputArray param,cv::OutputArray residual,cv::OutputArray derivative) const override {
        const double x=param.getMat().at<double>(0);
        if(domain==Domain::RejectStart || x>2. ||
           (domain==Domain::RejectAllTrials && !derivative.needed()))return false;
        residual.create(1,1,CV_64F);
        residual.getMat().at<double>(0)=std::exp(x)-2.;
        if(derivative.needed()){
            derivative.create(1,1,CV_64F);
            derivative.getMat().at<double>(0)=std::exp(x);
        }
        return true;
    }
};
}

int main() try {
    using Domain=PositiveCurve::Domain;
    using panorama::vendor::opencv_lm::retryBounded;
    const auto seed=[](){return cv::Mat(1,1,CV_64F,cv::Scalar(-4.));};
    auto p=seed();
    const auto solved=retryBounded(PositiveCurve(Domain::Bounded),p,100,1.e-7);
    if(!solved.converged || !solved.rejectedDomainSteps || std::abs(std::exp(p.at<double>(0))-2.)>1.e-6)
        throw std::runtime_error("An invalid proposal must not abandon the valid starting model");
    for(auto domain:{Domain::RejectAllTrials,Domain::RejectStart}){
        p=seed();
        const auto failed=retryBounded(PositiveCurve(domain),p,30,1.e-7);
        if(failed.converged || p.at<double>(0)!=-4.)
            throw std::runtime_error("A rejected or exhausted solve changed the input");
    }
    p=seed();
    if(retryBounded(PositiveCurve(Domain::Bounded),p,4,1.e-7).converged || p.at<double>(0)!=-4.)
        throw std::runtime_error("Do not expose an intermediate update on exhaustion");
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
