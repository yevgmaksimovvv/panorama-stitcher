#include "ring_trajectory.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

#include <opencv2/calib3d.hpp>

namespace missing {
namespace {
constexpr double tau=2.*std::numbers::pi;
constexpr double toDegrees=180./std::numbers::pi;

Rotation exponential(cv::Vec3d vector) {
    Rotation result;
    cv::Rodrigues(vector,result);
    return result;
}

cv::Vec3d logarithm(const Rotation& rotation) {
    cv::Vec3d result;
    cv::Rodrigues(rotation,result);
    return result;
}

struct PhaseFit {
    Rotation phase;
    std::vector<Rotation> perAnchor;
    double cost;
};

struct SpinAxis {
    cv::Vec3d direction;
    double medianResidual;
};

SpinAxis estimateSpinAxis(const std::vector<PoseAnchor>& anchors) {
    cv::Vec3d down;
    std::vector<cv::Vec3d> axes;
    for (std::size_t i=0;i<anchors.size();++i) {
        down+=anchors[i].rotation*cv::Vec3d(0.,1.,0.);
        for (std::size_t j=0;j<i;++j) {
            const auto v=logarithm(anchors[i].rotation*anchors[j].rotation.t());
            const auto angle=cv::norm(v);
            if (angle>1.e-6) axes.push_back(v/angle);
        }
    }
    if (axes.empty()) return {{},180.};
    // Recovery must not assume a level camera: relative rotations share an axis
    // even if the camera was tilted during the whole sweep.
    const auto residual=[&](const cv::Vec3d& axis) {
        std::vector<double> errors;
        for (const auto& observed:axes)
            errors.push_back(toDegrees*std::acos(std::clamp(std::abs(axis.dot(observed)),0.,1.)));
        std::ranges::sort(errors);
        return .5*(errors[errors.size()/2]+errors[(errors.size()-1)/2]);
    };
    auto axis=axes.front();
    auto best=residual(axis);
    for (const auto& candidate:axes) {
        const auto error=residual(candidate);
        if (error<best) { axis=candidate; best=error; }
    }
    cv::Vec3d sum;
    for (const auto& candidate:axes) {
        const auto alignment=axis.dot(candidate);
        if (std::abs(alignment)>=std::cos(std::max(best,1.)/toDegrees))
            sum+=alignment>0.?candidate:-candidate;
    }
    if (cv::norm(sum)>1.e-6) axis=sum/cv::norm(sum);
    if (axis.dot(down)<0.) axis=-axis;
    return {axis,residual(axis)};
}

PhaseFit fitPhase(double step,const cv::Vec3d& axis,const std::vector<PoseAnchor>& anchors) {
    std::vector<Rotation> residual;
    for (const auto& anchor:anchors) residual.push_back(exponential(-step*anchor.slot*axis)*anchor.rotation);
    auto phase=residual.front();
    auto best=std::numeric_limits<double>::infinity();
    for (const auto& candidate:residual) {
        double cost=0.;
        for (const auto& pose:residual) cost+=angularError(candidate,pose);
        if (cost<best) { best=cost; phase=candidate; }
    }
    return {phase,std::move(residual),best};
}

// Monotone first derivative in each component of the common logarithmic chart.
double slope(double left,double right,double h0,double h1) {
    if (left*right<=0.) return 0.;
    const auto a=2.*h1+h0,b=h1+2.*h0;
    return (a+b)/(a/left+b/right);
}

struct Knot {
    int slot;
    cv::Vec3d value;
};

cv::Vec3d velocity(const Knot& a,const Knot& b,const Knot& c) {
    const auto h0=b.slot-a.slot,h1=c.slot-b.slot;
    cv::Vec3d result;
    for (int k=0;k<3;++k)
        result[k]=slope((b.value[k]-a.value[k])/h0,(c.value[k]-b.value[k])/h1,h0,h1);
    return result;
}
}

double angularError(Rotation a,Rotation b) {
    const auto d=a.t()*b;
    const auto cosine=.5*(d(0,0)+d(1,1)+d(2,2)-1.);
    return toDegrees*std::acos(std::clamp(cosine,-1.,1.));
}

std::optional<RingTrajectory> fitRing(int period,const std::vector<PoseAnchor>& anchors) {
    if (anchors.size()<2) return {};
    const auto spin=estimateSpinAxis(anchors);
    const auto axis=spin.direction;
    if (axis.dot(axis)<.99) return {};
    const double speed=tau/period;
    const auto forward=fitPhase(speed,axis,anchors);
    const auto backward=fitPhase(-speed,axis,anchors);
    const auto margin=std::abs(forward.cost-backward.cost)/anchors.size();
    // Two diametrically opposed slots cannot distinguish the direction.
    if (margin<.1) return {};
    const auto& fit=forward.cost<backward.cost ? forward : backward;
    RingTrajectory model{period,forward.cost<backward.cost ? speed : -speed,axis,fit.phase,{},{},0.,margin,spin.medianResidual};
    for (std::size_t i=0;i<anchors.size();++i) {
        const auto v=logarithm(fit.phase.t()*fit.perAnchor[i]);
        model.maximumChartAngle=std::max(model.maximumChartAngle,toDegrees*cv::norm(v));
        model.slots.push_back(anchors[i].slot);
        model.residuals.push_back(v);
    }
    // A tangent chart near its branch cut is not an interpolation model.
    if (model.maximumChartAngle>=90.) return {};
    return model;
}

std::array<Rotation,3> RingTrajectory::predict(int slot) const {
    std::vector<Knot> cyclic;
    for (const auto turn:{-1,0,1})
        for (std::size_t i=0;i<slots.size();++i) cyclic.push_back({slots[i]+turn*period,residuals[i]});
    const auto b=std::ranges::find_if(cyclic,[&](const auto& knot){return knot.slot>slot;});
    const auto a=b-1;
    const auto length=b->slot-a->slot;
    const auto t=double(slot-a->slot)/length;
    const auto t2=t*t,t3=t2*t;
    const auto left=velocity(*(a-1),*a,*b),right=velocity(*a,*b,*(b+1));
    const auto linear=(1.-t)*a->value+t*b->value;
    const auto smooth=(2*t3-3*t2+1)*a->value+(t3-2*t2+t)*length*left+
                      (-2*t3+3*t2)*b->value+(t3-t2)*length*right;
    const auto base=exponential(axis*(step*slot))*phase;
    return {base*exponential(linear),base*exponential(smooth),base};
}

std::optional<ModelChoice> checkTrajectories(int period,const std::vector<PoseAnchor>& anchors) {
    if (anchors.size()<3) return {};
    std::array<std::vector<double>,3> distances;
    for (const auto& witness:anchors) {
        auto fit=anchors;
        std::erase_if(fit,[&](const auto& a){return a.slot==witness.slot;});
        const auto ring=fitRing(period,fit);
        if (!ring) continue;
        const auto estimates=ring->predict(witness.slot);
        for (std::size_t i=0;i<estimates.size();++i)
            distances[i].push_back(angularError(estimates[i],witness.rotation));
    }
    if (distances.front().size()<2) return {};
    ModelChoice result{0,{},int(distances.front().size())};
    for (int i=0;i<3;++i) {
        auto& e=distances[i];
        std::ranges::sort(e);
        result.medianDegrees[i]=.5*(e[e.size()/2]+e[(e.size()-1)/2]);
        if (result.medianDegrees[i]<result.medianDegrees[result.index]) result.index=i;
    }
    return result;
}
} // namespace missing
