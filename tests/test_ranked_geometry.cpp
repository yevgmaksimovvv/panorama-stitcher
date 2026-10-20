#include "panorama/geometry.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
namespace {
using namespace panorama;
void require(bool b, const char *m) {
    if (!b)
        throw std::runtime_error(m);
}
template <class F> void rejects(F f) {
    bool caught = false;
    try {
        f();
    } catch (const std::invalid_argument &) {
        caught = true;
    }
    require(caught, "Invalid ranked geometry input accepted");
}
std::vector<PointPair> cloud() {
    std::vector<PointPair> out;
    std::mt19937 random(7321);
    std::uniform_real_distribution<double> x(20, 600), y(20, 430);
    for (int i = 0; i < 200; ++i) {
        Point2d p{x(random), y(random)};
        out.push_back({p, i < 80 ? Point2d{p.x + 3, p.y - 2} : Point2d{x(random), y(random)}});
    }
    return out;
}
void verify(const GeometryResult &r) {
    require(r.accepted && r.candidate && r.inlier_count == 80 && r.inliers.size() == 200 && r.errors.size() == 200,
            "Ranked estimator lost the full-data model");
    for (std::size_t i = 0; i < 200; ++i)
        require(bool(r.inliers[i]) == (i < 80), "Bad low-priority data silently removed or accepted");
    require(std::abs(r.inlier_ratio - .4) < 1e-14, "Ranked estimator used weighted instead of full-data inlier ratio");
}
void ranked() {
    const auto p = cloud();
    std::vector<double> q(200, .05);
    std::fill_n(q.begin(), 80, 1.);
    const auto r = estimate_pair_geometry_ranked(p, q, 640, 480, 640, 480);
    verify(r);
    require(r.sampling_mode == "quality_mixed" && r.uniform_trials > 0 && r.ranked_trials > 0 &&
                r.iterations == r.uniform_trials + r.ranked_trials && r.uniform_stop_quota_met,
            "Mixed sampling or uniform stopping quota missing");
    require(r.iterations <= 5000 && r.largest_ranked_pool <= p.size(), "Ranked sampling exceeded its bounds");
    std::cout << "trials=" << r.iterations << " uniform=" << r.uniform_trials << " ranked=" << r.ranked_trials
              << " first_consensus=" << *r.first_minimum_consensus_iteration << '\n';
}
void adversarial() {
    const auto p = cloud();
    std::vector<double> q(200, 1.);
    std::fill_n(q.begin(), 80, .01);
    const auto r = estimate_pair_geometry_ranked(p, q, 640, 480, 640, 480);
    verify(r);
    require(r.uniform_trials > 0, "Adversarial quality disabled the escape sampler");
}
void tied() {
    const auto p = cloud();
    const auto a = estimate_pair_geometry(p, 640, 480, 640, 480),
               b = estimate_pair_geometry_ranked(p, std::vector<double>(200, .5), 640, 480, 640, 480);
    require(a.candidate == b.candidate && a.inliers == b.inliers && a.errors == b.errors &&
                a.iterations == b.iterations && b.sampling_mode == "uniform" && b.ranked_trials == 0,
            "Equal priorities changed legacy behavior");
}
void budget() {
    const auto p = cloud();
    std::vector<double> q(200, .05);
    std::fill_n(q.begin(), 80, 1.);
    GeometryConfig c;
    c.maximum_iterations = 128;
    const auto r = estimate_pair_geometry_ranked(p, q, 640, 480, 640, 480, c);
    verify(r);
    require(r.iterations == 128 && r.uniform_trials == 64 && r.ranked_trials == 64 && r.uniform_stop_target &&
                *r.uniform_stop_target > 64 && !r.uniform_stop_quota_met,
            "Capped mixed sampling pretended to meet its uniform quota");
}
void exhaustive() {
    const auto all = cloud();
    std::vector<PointPair> p(all.begin(), all.begin() + 10);
    std::vector<double> q(10);
    for (std::size_t i = 0; i < q.size(); ++i)
        q[i] = i / 10.;
    const auto a = estimate_pair_geometry(p, 640, 480, 640, 480),
               b = estimate_pair_geometry_ranked(p, q, 640, 480, 640, 480);
    require(a.candidate == b.candidate && a.inliers == b.inliers && a.iterations == 210 && b.iterations == 210 &&
                b.sampling_mode == "exhaustive" && b.ranked_trials == 0,
            "Ranked priorities changed a complete enumeration");
}
void invalid() {
    const auto p = cloud();
    rejects([&] { (void)estimate_pair_geometry_ranked(p, {}, 640, 480, 640, 480); });
    for (auto value : std::array<double, 4>{-1., 1.01, INFINITY, NAN}) {
        std::vector<double> q(200, .5);
        q[5] = value;
        rejects([&] { (void)estimate_pair_geometry_ranked(p, q, 640, 480, 640, 480); });
    }
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc != 2)
            throw std::invalid_argument("Expected ranked geometry test");
        const std::string_view n = argv[1];
        if (n == "ranked")
            ranked();
        else if (n == "adversarial")
            adversarial();
        else if (n == "tied")
            tied();
        else if (n == "budget")
            budget();
        else if (n == "exhaustive")
            exhaustive();
        else if (n == "invalid")
            invalid();
        else
            throw std::invalid_argument("Unknown ranked geometry test");
        std::cout << "ranked_geometry." << n << " passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
