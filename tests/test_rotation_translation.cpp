#include "panorama/rotation_translation.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
using namespace panorama;
using Vec = std::array<double,3>;
constexpr PinholeIntrinsics left_k{683,512,719,690,341,255.5};
constexpr PinholeIntrinsics right_k{755,606,746,712,377,302.5};
constexpr Vec baseline{.24,-.05,.09};
constexpr double yaw = .08, left_beta = -.06, right_beta = .12;

void require(bool pass, const char *message) {
    if (!pass)
        throw std::runtime_error(message);
}
struct Cameras {
    RotationCamera left{left_k,identity_homography,left_beta};
    RotationCamera right{right_k,
        {std::cos(yaw),0,std::sin(yaw), 0,1,0, -std::sin(yaw),0,std::cos(yaw)}, right_beta};
};

Point2d photograph(PinholeIntrinsics k, double beta, long double angle, Vec centre, Vec world) {
    const long double x = world[0]-centre[0], y = world[1]-centre[1], z = world[2]-centre[2];
    const auto c = std::cos(angle), s = std::sin(angle), depth = s*x+c*z;
    const long double u = k.fx*(c*x-s*z)/depth, v = k.fy*y/depth;
    const long double ideal = std::hypot(u,v);
    if (ideal == 0)
        return {k.cx,k.cy};
    long double low = 0, high = std::hypot(.5L*k.width,.5L*k.height);
    const auto limit_squared = high*high;
    require(ideal < high/(1+beta), "Control point leaves the analytic lens");
    for (unsigned i = 0; i < 100; ++i) {
        const auto mid = (low+high)/2;
        if (mid/(1+beta*mid*mid/limit_squared) < ideal)
            low = mid;
        else
            high = mid;
    }
    const auto scale = (low+high)/(2*ideal);
    return {double(k.cx+scale*u),double(k.cy+scale*v)};
}
PointPair pair(Vec world, Vec shift) {
    return {photograph(left_k,left_beta,0,{0,0,0},world), photograph(right_k,right_beta,yaw,shift,world)};
}
Vec scene_point(std::size_t i, bool heldout) {
    return {(.24*(i%11)-1.15)+(heldout ? .071 : 0), .21*((i/11)%8)-.68+(heldout ? .056 : 0),
            4. + 3*(i%3)+(heldout ? .41 : 0)};
}
double alignment(Direction3d b) {
    return (b.x*baseline[0]+b.y*baseline[1]+b.z*baseline[2])/std::hypot(baseline[0],baseline[1],baseline[2]);
}
void translated() {
    const Cameras cameras;
    std::vector<TranslationPairObservation> training;
    for (std::size_t i = 0; i < 88; ++i)
        training.push_back({pair(scene_point(i,false),baseline),1});
    const auto exact = fit_rotation_translation(cameras.left,cameras.right,training);
    require(exact.available && exact.positive_depth_inliers == 88 && exact.opposite_depth_inliers == 0 &&
                alignment(exact.baseline) > 1-1e-10, "Exact translated views did not recover their direction and sign");
    for (std::size_t i = 5; i < training.size(); i += 13) {
        training[i].points.right.x += 27;
        training[i].points.right.y -= 17;
    }
    const auto robust = fit_rotation_translation(cameras.left,cameras.right,training);
    require(robust.available && robust.fitting_rows == training.size() && alignment(robust.baseline) > .999,
            "A minority of bad matches changed the fitted direction");
    double before = 0, after = 0;
    constexpr std::size_t validation = 77;
    for (std::size_t i = 0; i < validation; ++i) {
        const auto point = scene_point(i,true);
        const auto image_pair = pair(point,baseline);
        const auto r = measure_rotation_translation(cameras.left,cameras.right,exact,image_pair);
        const auto test = measure_rotation_translation(cameras.left,cameras.right,robust,image_pair);
        const auto expected_depth = std::hypot(point[0],point[1],point[2]) /
                                    std::hypot(baseline[0],baseline[1],baseline[2]);
        require(r.status == "measured" && r.translation_correction_px < 1e-7 &&
                    std::abs(r.left_depth_in_baselines-expected_depth) < 1e-6,
                "Independent projected scene did not triangulate at the expected scale");
        require(test.status == "measured" && test.translation_correction_px < 1,
                "Robust fit lost an unseen positive-depth point");
        before += test.rotation_correction_px;
        after += test.translation_correction_px;
    }
    std::cout << "Held-out mean original-pixel correction " << before/validation << " -> "
              << after/validation << " / " << validation << " points\n";
}
void pure_rotation() {
    const Cameras cameras;
    std::vector<TranslationPairObservation> training;
    for (std::size_t i = 0; i < 44; ++i)
        training.push_back({pair(scene_point(i,false),{0,0,0}),1});
    const auto fit = fit_rotation_translation(cameras.left,cameras.right,training);
    require(!fit.available && fit.status == "undetermined_baseline_direction",
            "Pure rotation fabricated a baseline or finite depth");
    const auto result = measure_rotation_translation(cameras.left,cameras.right,fit,training.front().points);
    require(result.rotation_correction_px >= 0 && result.rotation_correction_px < 1e-8 &&
                result.translation_correction_px < 0, "Pure rotation did not keep its exact rigid explanation");
}
void opposite_motion() {
    const Cameras cameras;
    std::vector<TranslationPairObservation> training;
    for (std::size_t i = 0; i < 44; ++i)
        training.push_back({pair(scene_point(i,false),baseline),1});
    const auto fit = fit_rotation_translation(cameras.left,cameras.right,training);
    require(fit.available, "Opposite-motion control did not fit the initial direction");
    for (std::size_t i = 0; i < 29; ++i) {
        const auto p = pair(scene_point(i,true),{-baseline[0],-baseline[1],-baseline[2]});
        const auto r = measure_rotation_translation(cameras.left,cameras.right,fit,p);
        require(r.status == "nonpositive_depth" && r.translation_correction_px < 0 &&
                    r.left_depth_in_baselines < 0 && r.right_depth_in_baselines < 0,
                "Opposite motion passed on unsigned epipolar agreement");
    }
}
void rotation_bias() {
    const Cameras cameras;
    const double angle = yaw+.01;
    const RotationCamera biased_right(right_k,
        {std::cos(angle),0,std::sin(angle), 0,1,0, -std::sin(angle),0,std::cos(angle)}, right_beta);
    std::vector<TranslationPairObservation> training;
    for (std::size_t i = 0; i < 88; ++i)
        training.push_back({pair(scene_point(i,false),{0,0,0}),1});
    const auto fit = fit_rotation_translation(cameras.left,biased_right,training);
    require(fit.available, "Rotation bias control did not expose its ambiguity");
    std::size_t apparent_translation = 0;
    for (std::size_t i = 0; i < 77; ++i) {
        const auto p = pair(scene_point(i,true),{0,0,0});
        const auto r = measure_rotation_translation(cameras.left,biased_right,fit,p);
        apparent_translation += r.rotation_correction_px > 2 &&
            r.status == "measured" && r.translation_correction_px < 1;
    }
    require(apparent_translation >= 65,
            "Known rotation error did not exercise the false-translation interpretation");
    std::cout << "Known zero movement with biased yaw: " << apparent_translation
              << " of 77 points would appear to favour translation\n";
}
} // namespace

int main(int argc, char **argv) try {
    require(argc == 2, "Supply a translation geometry test");
    const std::string_view name(argv[1]);
    if (name == "translated")
        translated();
    else if (name == "pure_rotation")
        pure_rotation();
    else if (name == "opposite_motion")
        opposite_motion();
    else if (name == "rotation_bias")
        rotation_bias();
    else
        throw std::invalid_argument("Unknown translation geometry test");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
