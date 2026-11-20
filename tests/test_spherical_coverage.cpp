#include "panorama/spherical_coverage.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numbers>
#include <stdexcept>

namespace {
using namespace panorama;

void require(bool condition, const char *failure) {
    if (!condition)
        throw std::runtime_error(failure);
}

std::vector<RotationCamera> cube_rig(double tangent, double beta=0, double heading=0) {
    constexpr std::array<Homography,6> orientations{{
        {0,0,1, 0,1,0, -1,0,0}, {0,0,-1, 0,1,0, 1,0,0},
        {1,0,0, 0,0,1, 0,-1,0}, {1,0,0, 0,0,-1, 0,1,0},
        identity_homography, {-1,0,0, 0,1,0, 0,0,-1}}};
    const auto c=std::cos(heading), s=std::sin(heading);
    const Homography yaw{c,0,s,0,1,0,-s,0,c};
    std::vector<RotationCamera> out;
    for (const auto &face : orientations) {
        Homography r{};
        for (std::size_t i=0;i<3;++i)
            for (std::size_t j=0;j<3;++j)
                for (std::size_t k=0;k<3;++k)
                    r[3*i+j]+=yaw[3*i+k]*face[3*k+j];
        out.emplace_back(PinholeIntrinsics{240,240,120/tangent,120/tangent,119.5,119.5},r,beta);
    }
    return out;
}

Direction3d ray(std::size_t face,double u,double v) {
    if (face<2)
        return {face==0?1.:-1.,u,v};
    if (face<4)
        return {u,face==2?1.:-1.,v};
    return {u,v,face==4?1.:-1.};
}

void full() {
    const auto cameras=cube_rig(1.35);
    const auto exact=certify_spherical_coverage(cameras,{8,0,384});
    require(exact.full() && exact.covered_leaves==384 && exact.covered_fraction_lower==1 &&
                exact.covered_fraction_upper==1 && !exact.budget_exhausted,
            "A six-face pinhole rig with true overlap failed the closed-cell certificate");
    for (const auto beta : {-.15,.2}) {
        const auto rotated=cube_rig(1.28,beta,.247);
        const auto adaptive=certify_spherical_coverage(rotated,{2,7,20000});
        require(adaptive.full() && adaptive.visited_cells>24 && !adaptive.budget_exhausted,
                "Distorted rotated apertures did not prove their covering union by subdivision");
        std::cout<<"distortion "<<beta<<" / proved full over "<<adaptive.visited_cells<<" cells\n";
    }
}

void slit() {
    constexpr double tangent=.96;
    const auto cameras=cube_rig(tangent);
    constexpr std::size_t side=8;
    std::size_t samples=0;
    for (std::size_t face=0;face<6;++face)
        for (std::size_t y=0;y<side;++y)
            for (std::size_t x=0;x<side;++x) {
                const auto d=ray(face,2*(x+.5)/side-1,2*(y+.5)/side-1);
                samples+=std::ranges::any_of(cameras,[&](const auto &camera) {
                    return camera.original_coordinate(d).has_value();
                });
            }
    require(samples==6*side*side,"Analytic slit should not be visible in any of the centre samples");
    const auto proof=certify_spherical_coverage(cameras,{side,6,100000});
    require(!proof.full() && proof.covered_leaves && proof.empty_leaves && proof.covered_fraction_upper<1,
            "Coverage inferred continuity from the centre samples");
    // Nonoverlapping square frusta. Independent exact solid angle of each
    // rectangle is 4 atan2(t^2, sqrt(1 + 2 t^2)).
    const auto exact=6*std::atan2(tangent*tangent,std::sqrt(1+2*tangent*tangent))/std::numbers::pi;
    require(proof.covered_fraction_lower<exact && exact<proof.covered_fraction_upper,
            "Conditional solid angle bounds exclude the known analytic result");
    std::cout<<"centre samples "<<samples<<" / confirmed empty leaves "<<proof.empty_leaves
             <<" / solid angle "<<proof.covered_fraction_lower<<" <= "<<exact
             <<" <= "<<proof.covered_fraction_upper<<'\n';
    require(proof.covered_fraction_lower>.9,
            "Solid angle bounds lost their second-order integration accuracy");
}

void budget() {
    const auto cameras=cube_rig(1.35);
    const auto proof=certify_spherical_coverage(cameras,{8,5,5});
    require(proof.budget_exhausted && proof.visited_cells==5 && !proof.full() &&
                proof.unproved_leaves && proof.covered_fraction_upper==1,
            "Exhausting a coverage budget promoted unexamined directions");
    const auto invalid=[&] {
        try {
            certify_spherical_coverage(cameras,{7,0,400});
        } catch(const std::invalid_argument &) {
            return true;
        }
        return false;
    };
    require(invalid(),"A non-dyadic cubemap silently entered exact boundary verification");
}

void horizon() {
    constexpr double pi=std::numbers::pi;
    constexpr std::size_t samples=4096;
    const auto step=2*pi/samples;
    const auto half_view=pi/4+.4*step;
    const auto focal=120/std::tan(half_view);
    std::vector<RotationCamera> cameras;
    for (auto yaw : {0.,pi/2+step,pi,3*pi/2}) {
        const auto c=std::cos(yaw),s=std::sin(yaw);
        cameras.emplace_back(PinholeIntrinsics{240,240,focal,focal,119.5,119.5},
                             Homography{c,0,s,0,1,0,-s,0,c});
    }
    for (std::size_t i=0;i<samples;++i) {
        const auto yaw=i*step;
        const Direction3d d{std::sin(yaw),0,std::cos(yaw)};
        require(std::ranges::any_of(cameras,[&](const auto &c){return c.original_coordinate(d).has_value();}),
                "Designed gap should be between the ordinary horizon samples");
    }
    const auto gapped=certify_rotation_horizon(cameras,0);
    require(!gapped.full() && gapped.empty && gapped.covered,
            "Missing horizon interval escaped continuous certification");
    const auto full=cube_rig(1.28,.15,.247);
    require(certify_rotation_horizon(full,3).full(),
            "Continuous horizon proof depends on a world-axis aligned sensor");
    std::cout<<"all "<<samples<<" sample rays seen / "<<gapped.empty<<" provably empty horizon segments\n";
}
} // namespace

int main(int argc,char **argv) try {
    require(argc==2,"Supply spherical coverage test");
    const std::string_view test=argv[1];
    if (test=="full") full();
    else if (test=="slit") slit();
    else if (test=="budget") budget();
    else if (test=="horizon") horizon();
    else throw std::invalid_argument("Unknown spherical coverage test");
} catch(const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
