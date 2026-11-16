#include "panorama/coverage_gap.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
namespace {
using namespace panorama;
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
void controls() {
    const auto mesh_at=[](double offset) {
        std::vector<Point2d> vertices;
        for(unsigned y=0;y<3;++y)for(unsigned x=0;x<3;++x)vertices.push_back({-.5+8*x+offset,-8.5+8*y});
        return ForwardSourceMesh(16,16,3,3,vertices);
    };
    const auto first_mesh=mesh_at(-15.1),second_mesh=mesh_at(1.1),observing_mesh=mesh_at(0);
    const std::vector<CoverageGapView> mesh_views{{identity_homography,16,16,nullptr,&first_mesh},
                                                {identity_homography,16,16,nullptr,&second_mesh}};
    const auto mesh_gap=prove_coverage_gap({0,0},{1,0},mesh_views);
    require(mesh_gap.proved && mesh_gap.begin>=.4 && mesh_gap.end<=.6,"Source mesh half-plane proof missed known subpixel gap");
    for(std::size_t f=0;f<mesh_views.size();++f) {
        const auto&proof=mesh_gap.sources[f];
        require(proof.separating_plane && proof.minimum_projection>proof.separating_plane->upper_bound,
                "Mesh gap source has no complete-interval separating witness");
        const auto&plane=*proof.separating_plane;
        for(auto p:mesh_views[f].mesh->vertices())
            require(static_cast<long double>(plane.normal.x)*p.x+static_cast<long double>(plane.normal.y)*p.y<=plane.upper_bound,
                    "Mesh support plane does not enclose every acquired bilinear cell vertex");
        for(unsigned i=0;i<=1000;++i) {
            const long double t=mesh_gap.begin+(mesh_gap.end-mesh_gap.begin)*i/1000.L;
            require(plane.normal.x*t>plane.upper_bound,"Independent interval witness includes an acquired mesh footprint");
        }
    }
    auto filled=mesh_views;filled.push_back({identity_homography,16,16,nullptr,&observing_mesh});
    require(!prove_coverage_gap({0,0},{1,0},filled).proved,"Mesh gap proof ignored a third actual observation");
    const auto overlap_mesh=mesh_at(.7);
    auto mesh_overlap=mesh_views;mesh_overlap[1].mesh=&overlap_mesh;
    require(!prove_coverage_gap({0,0},{1,0},mesh_overlap).proved,"Mesh overlap was manufactured into absent data");
    require(!prove_coverage_gap({0,0},{1,0},mesh_views,1,20).proved,"Exhausted mesh proof forged a complete empty interval");
    std::vector<CoverageGapView> views{{{1, 0, 15.1, 0, 1, 8, 0, 0, 1}, 16, 16, nullptr},
                                       {{1, 0, -1.1, 0, 1, 8, 0, 0, 1}, 16, 16, nullptr}};
    const auto gap = prove_coverage_gap({0, 0}, {1, 0}, views);
    require(gap.proved && gap.begin >= .4 && gap.end <= .6 && gap.end > gap.begin && gap.sources.size() == 2,
            "Interval proof failed an independently known uncovered interval");
    for (std::size_t i = 0; i <= 1000; ++i) {
        const auto t = gap.begin + (gap.end - gap.begin) * i / 1000;
        require(t + 15.1 >= 15.5 && t - 1.1 < -.5, "Gap certificate includes acquired source pixels");
    }
    auto overlap = views;
    overlap[1].chart_to_source[2] = -.7;
    require(!prove_coverage_gap({0, 0}, {1, 0}, overlap).proved, "Overlap was relabelled as a coverage gap");
    auto third = views;
    third.push_back({{1, 0, 0, 0, 1, 8, 0, 0, 1}, 16, 16, nullptr});
    require(!prove_coverage_gap({0, 0}, {1, 0}, third).proved, "Gap proof ignored a third observing camera");
    const auto limited = prove_coverage_gap({0, 0}, {1, 0}, views, 1, 20);
    require(!limited.proved && limited.status == "coverage_proof_work_budget",
            "Incomplete geometry search manufactured absent data");
    const std::array<LocalDisplacement, 1> point{{{{.99, .53125}, {.003, 0}}}};
    const auto deformation = fit_local_deformation(point, .2);
    require(deformation.available, "Smooth control lost injectivity");
    views[0].deformation = &deformation.proposed;
    const auto moved = prove_coverage_gap({0, 0}, {1, 0}, views);
    require(moved.proved && moved.sources.size() == 2, "Nonlinear inverse interval bound missed a real gap");
    const double coefficient = .003 / 1.0001;
    for (std::size_t i = 0; i <= 1000; ++i) {
        const auto t = moved.begin + (moved.end - moved.begin) * i / 1000;
        const auto target = (t + 15.1 + .5) / 16;
        double lo = 0, hi = 1;
        for (int k = 0; k < 80; ++k) {
            const auto s = (lo + hi) / 2, r = std::abs(target - coefficient * s - .99) / .2;
            const auto phi = r >= 1 ? 0 : std::pow(1 - r, 4) * (1 + 4 * r);
            if (s > phi)
                hi = s;
            else
                lo = s;
        }
        const auto original = target - coefficient * (lo + hi) / 2;
        require(original >= 1 && t - 1.1 < -.5,
                "Independent nonlinear inverse refuted the geometric gap certificate");
    }
    LocalDeformation shear{.25,0,{},{{.45,.5},{.55,.5}},{{.08,0},{.08,0}}};
    require(certify_local_deformation(shear) && shear.lipschitz_bound>=1,
            "Noncontraction coverage control lost its global certificate");
    views[0].deformation=&shear;
    const auto regular_gap=prove_coverage_gap({0,0},{1,0},views);
    require(regular_gap.proved && regular_gap.end>regular_gap.begin,
            "A regular noncontraction broke the inverse interval gap proof");
    for(unsigned k=0;k<=1000;++k) {
        const auto t=regular_gap.begin+(regular_gap.end-regular_gap.begin)*k/1000;
        // Both rays are outside the compact supports, hence their inverses
        // are independently EXACT identity. No absence is inferred by sampling.
        require(t+15.1>=15.5 && t-1.1<-.5,"Regular gap proof included an acquired pixel");
    }
}
} // namespace
int main() {
    try {
        controls();
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
