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
