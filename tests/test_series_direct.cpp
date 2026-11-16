#include "panorama/detail/direct_patch.hpp"
#include "panorama/series_direct_refinement.hpp"
#include "reference_direct_patch.hpp"
#include "panorama/codecs.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
namespace {
using namespace panorama;
void require(bool v, const char *m) {
    if (!v)
        throw std::runtime_error(m);
}
template <class F> void rejects(F f) {
    bool caught = false;
    try {
        f();
    } catch (const std::exception &) {
        caught = true;
    }
    require(caught, "Invalid direct fitting input accepted");
}
Homography multiply(const Homography &a, const Homography &b) {
    Homography c{};
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            for (std::size_t k = 0; k < 3; ++k)
                c[3 * i + j] += a[3 * i + k] * b[3 * k + j];
    return c;
}
struct PatchFixture {
    FloatImage target{137, 113};
    CanonicalPatch source;
    std::array<Point2d, 81> points;
    Homography h{1.015, .023, .013, -.017, .975, -.029, .008, -.004, 1};
    std::array<Homography, 8> derivative;
    PatchFixture() {
        for (std::size_t y = 0; y < 113; ++y)
            for (std::size_t x = 0; x < 137; ++x)
                target.at(x, y) =
                    float(.45 + .12 * std::sin(.13 * x + .19 * y) + .10 * std::cos(.27 * x - .08 * y) +
                          .06 * std::sin(.51 * x + .37 * y));
        std::array<double, 81> values;
        double mean = 0, energy = 0;
        for (std::size_t i = 0; i < 81; ++i) {
            const double x = 53.37 + (double(i % 9) - 4) * 3, y = 55.23 + (double(i / 9) - 4) * 3;
            points[i] = {2 * x / 136 - 1, 2 * y / 112 - 1};
            values[i] = std::sin(i * .73) + .3 * std::cos(i * .19);
            mean += values[i] / 81;
        }
        for (auto value : values)
            energy += (value - mean) * (value - mean);
        for (std::size_t i = 0; i < 81; ++i)
            source.values[i] = float((values[i] - mean) / std::sqrt(energy));
        for (std::size_t k = 0; k < 8; ++k) {
            Homography basis{};
            basis[k] = 1;
            if (k == 0 || k == 4)
                basis[8] = -1;
            derivative[k] = multiply(basis, h);
        }
    }
};
void patch_oracle() {
    const PatchFixture f;
    const auto actual = detail::linearize_direct_patch(f.target, f.source, f.points, f.h, f.derivative);
    std::array<std::array<double, 2>, 81> locations;
    for (std::size_t i = 0; i < 81; ++i)
        locations[i] = {f.points[i].x, f.points[i].y};
    const auto expected = reference::direct_patch_oracle(137, 113, f.target.pixels(), f.source.values,
                                                         locations, f.h, f.derivative);
    require(actual.observed, "Direct patch oracle case was not measured");
    for (std::size_t i = 0; i < 81; ++i) {
        require(std::abs(actual.residuals[i] - expected.residuals[i]) < 1e-10,
                "Direct residual differs from independent interpolation/normalization");
        for (std::size_t k = 0; k < 8; ++k)
            require(std::abs(actual.jacobian[i][k] - expected.jacobian[i][k]) <
                        1e-5 * std::max(1., std::abs(expected.jacobian[i][k])),
                    "Direct NCC derivative differs from independent central differences");
    }
    for (double scale : {1e-120, 1e120}) {
        auto h = f.h;
        auto d = f.derivative;
        for (auto &v : h)
            v *= scale;
        for (auto &row : d)
            for (auto &v : row)
                v *= scale;
        const auto scaled = detail::linearize_direct_patch(f.target, f.source, f.points, h, d);
        require(scaled.observed && std::abs(scaled.squared_distance - actual.squared_distance) < 1e-10,
                "Direct patch depends on arbitrary projective scale");
    }
}
void patch_invalid() {
    PatchFixture f;
    for (auto &value : f.target.pixels())
        value = .5F + .02F * (value - .45F);
    const auto quality = detail::linearize_direct_patch(f.target, f.source, f.points, f.h, f.derivative);
    const auto numerical =
        detail::linearize_direct_patch(f.target, f.source, f.points, f.h, f.derivative, true, 1e-6);
    require(!quality.observed && quality.target_stddev > 1e-6 && quality.target_stddev < .01 &&
                numerical.observed,
            "Quality selection was conflated with numerical normalization validity");
    for (float value : {0.F, .5F, 1.F}) {
        std::fill(f.target.pixels().begin(), f.target.pixels().end(), value);
        const auto flat = detail::linearize_direct_patch(f.target, f.source, f.points, f.h, f.derivative);
        require(!flat.observed && flat.squared_distance == -1,
                "A flat/saturated direct patch became perfect evidence");
    }
    f = PatchFixture{};
    f.h[2] = 5;
    require(!detail::linearize_direct_patch(f.target, f.source, f.points, f.h, f.derivative).observed,
            "An unobserved direct patch was measured outside image");
    f = PatchFixture{};
    f.source.values.fill(0);
    rejects([&] { (void)detail::linearize_direct_patch(f.target, f.source, f.points, f.h, f.derivative); });
}
struct Fixture {
    std::vector<RgbImage> images;
    std::vector<Homography> poses;
    std::vector<SeriesEdge> edges;
    std::vector<std::uint8_t> eligible;
    SeriesDirectConfig config;
    explicit Fixture(bool biased) {
        config.columns = 7;
        config.rows = 5;
        config.patches.patch_radius = 8;
        config.sampling_margin = 3;
        for (std::size_t i = 0; i < 3; ++i) {
            RgbImage image{160, 128, std::vector<std::uint8_t>(160 * 128 * 3)};
            for (std::size_t y = 0; y < 128; ++y)
                for (std::size_t x = 0; x < 160; ++x) {
                    const double xx = x + 8 * i;
                    const auto value =
                        std::uint8_t(128 + 37 * std::sin(xx * .37 + y * .13) +
                                     29 * std::cos(xx * .17 - y * .43) + 22 * std::sin(xx * .71 + y * .29));
                    for (std::size_t c = 0; c < 3; ++c)
                        image.pixels[3 * (y * 160 + x) + c] = value;
                }
            images.push_back(std::move(image));
            poses.push_back({1, 0, 8. * i + (biased ? .4 * i : 0), 0, 1, biased ? -.25 * i : 0, 0, 0, 1});
        }
        for (std::size_t a = 0; a < 3; ++a)
            for (std::size_t b = a + 1; b < 3; ++b) {
                SeriesEdge e;
                e.source = a;
                e.target = b;
                e.mandatory_pair_gates_passed = true;
                edges.push_back(e);
                eligible.push_back(1);
            }
    }
};
void truth(const SeriesDirectRefinement &r, double tolerance) {
    require(r.fit.proposed.size() == 3, "Direct fitting dropped a frame");
    for (std::size_t i = 0; i < 3; ++i)
        for (auto p : {Point2d{20, 20}, Point2d{80, 64}, Point2d{140, 100}}) {
            const auto &h = r.fit.proposed[i];
            const double w = h[6] * p.x + h[7] * p.y + h[8];
            const double x = (h[0] * p.x + h[1] * p.y + h[2]) / w, y = (h[3] * p.x + h[4] * p.y + h[5]) / w;
            require(std::hypot(x - p.x - 8 * (double(i) - r.fit.reference), y - p.y) < tolerance,
                    "Direct fit did not recover known image coordinates");
        }
    require(r.fit.proposed[r.fit.reference] == identity_homography,
            "Direct fitting moved the fixed reference");
    double last = r.fit.initial_cost;
    for (const auto &step : r.fit.steps)
        if (step.accepted) {
            require(step.cost < last, "Accepted direct step increased the frozen fitting objective");
            last = step.cost;
        }
    for (const auto &p : r.samples)
        if (p.selected)
            require(p.distance_after >= 0, "Direct fit lost a selected observation");
}
void exact() {
    const Fixture f(false);
    const auto r = refine_series_direct(f.images, f.edges, f.eligible, f.poses, 0, f.config);
    truth(r, 1e-5);
    require(!r.fit.improved_fit && r.fit.initial_cost < 1e-10,
            "Exact direct data manufactured a material gain");
}
void convergence() {
    const Fixture f(true);
    for (std::size_t reference : {0, 1}) {
        const auto r = refine_series_direct(f.images, f.edges, f.eligible, f.poses, reference, f.config);
        require(r.fit.improved_fit && r.fit.final_cost < .005 * r.fit.initial_cost,
                "Direct image fitting did not reduce a known pose error");
        truth(r, .02);
    }
}
void luminance_equivalence() {
    const Fixture f(true);
    std::vector<FloatImage> images;
    for (const auto &im : f.images) images.push_back(to_grayscale(im));
    const auto rgb = refine_series_direct(f.images, f.edges, f.eligible, f.poses, 0, f.config);
    const auto linear = refine_series_direct_luminance(images, f.edges, f.eligible, f.poses, 0, f.config);
    require(rgb.fit.proposed == linear.fit.proposed && rgb.fit.initial_cost == linear.fit.initial_cost &&
                rgb.fit.final_cost == linear.fit.final_cost && rgb.initial_normal == linear.initial_normal &&
                rgb.initial_gradient == linear.initial_gradient,
            "Unquantized luminance entry changed the legacy RGB objective or arithmetic");
    images[1].pixels()[12] = -1;
    rejects([&]{(void)refine_series_direct_luminance(images,f.edges,f.eligible,f.poses,0,f.config);});
}
void pyramid_real(const char *path) {
    const auto photo=read_rgb8(path);
    constexpr std::size_t width=353,height=273;
    constexpr std::array<int,3> dx{0,11,23},dy{0,7,13};
    require(photo.width>=width+23&&photo.height>=height+13,"Direct pyramid photograph too small");
    std::vector<RgbImage> images;std::vector<Homography> poses;std::vector<SeriesEdge> edges;std::vector<std::uint8_t> eligible;
    for(std::size_t f=0;f<3;++f){
        RgbImage image{width,height,std::vector<std::uint8_t>(3*width*height)};
        for(std::size_t y=0;y<height;++y)std::copy_n(photo.pixels.begin()+std::ptrdiff_t(3*((y+dy[f])*photo.width+dx[f])),3*width,image.pixels.begin()+std::ptrdiff_t(3*y*width));
        images.push_back(std::move(image));poses.push_back({1,0,dx[f]+.9*f,0,1,dy[f]-.6*f,0,0,1});
    }
    for(std::size_t a=0;a<3;++a)for(std::size_t b=a+1;b<3;++b){SeriesEdge e;e.source=a;e.target=b;e.mandatory_pair_gates_passed=true;edges.push_back(e);eligible.push_back(1);}
    SeriesDirectConfig config;config.sampling=DirectSampling::matched_footprint;
    const auto result=refine_series_direct_pyramid(images,edges,eligible,poses,0,config);
    require(result.improved_fit&&result.levels.size()==3&&result.proposed.size()==3&&result.proposed[0]==identity_homography,
            "Real-photo direct pyramid failed to return a complete nonvacuous native proposal");
    long double maximum=0;
    for(std::size_t f=0;f<3;++f)for(unsigned y=0;y<=12;++y)for(unsigned x=0;x<=16;++x){
        const long double px=-.5L+static_cast<long double>(width)*x/16,py=-.5L+static_cast<long double>(height)*y/12;
        const auto &h=result.proposed[f];const auto z=h[6]*px+h[7]*py+h[8];
        const auto ex=(h[0]*px+h[1]*py+h[2])/z-px-dx[f],ey=(h[3]*px+h[4]*py+h[5])/z-py-dy[f];
        maximum=std::max(maximum,std::hypot(ex,ey));
    }
    for(const auto &level:result.levels){
        double cost=level.refinement.fit.initial_cost;
        for(const auto &step:level.refinement.fit.steps)if(step.accepted){require(step.cost<cost,"Pyramid level accepted a nondecreasing fitting step");cost=step.cost;}
    }
    std::cout<<"Odd-dimension real-photo pyramid: 4,2,1 / 663 independent native source positions / max "<<double(maximum)<<" px\n";
    require(maximum<.25,"Pyramid lift or direct fit failed independent original-pixel accuracy");
}
void pyramid_support_graph() {
    std::vector<RgbImage> images;std::vector<Homography> poses;std::vector<SeriesEdge> edges;
    for(std::size_t f=0;f<3;++f){
        RgbImage image{800,400,std::vector<std::uint8_t>(3*800*400)};
        for(std::size_t y=0;y<400;++y)for(std::size_t x=0;x<800;++x){
            const double xx=x+365*f;
            const auto value=std::uint8_t(128+37*std::sin(.05*xx+.07*y)+29*std::cos(.11*xx-.04*y)+22*std::sin(.17*xx+.08*y));
            for(unsigned c=0;c<3;++c)image.pixels[3*(y*800+x)+c]=value;
        }
        images.push_back(std::move(image));poses.push_back({1,0,365.*f,0,1,0,0,0,1});
    }
    for(std::size_t a=0;a<3;++a)for(std::size_t b=a+1;b<3;++b){SeriesEdge e;e.source=a;e.target=b;e.mandatory_pair_gates_passed=true;edges.push_back(e);}
    const std::vector<std::uint8_t> eligible(3,1);SeriesDirectConfig config;config.maximum_iterations=0;
    const auto result=refine_series_direct_pyramid(images,edges,eligible,poses,0,config);
    const auto &coarse=result.levels.front().refinement;
    require(coarse.fit.initial_cost>=0&&coarse.fit.matches>0&&coarse.selected_per_direction[2]==0&&coarse.selected_per_direction[3]==0,
            "A missing long-range coarse overlap discarded an otherwise connected photometric graph");
    require(coarse.samples.size()==6*config.columns*config.rows,"Weak-edge attempts disappeared from pyramid diagnostics");
    const std::vector<std::uint8_t> disconnected{1,0,0};
    const auto refused=refine_series_direct_pyramid(images,edges,disconnected,poses,0,config);
    require(refused.levels.front().refinement.fit.initial_cost<0&&!refused.improved_fit,
            "Disconnected camera gained support from damping or empty photometric constraints");
    std::cout<<"Connected coarse support retained all cameras and zero-support long-range attempts\n";
}
void gradient(bool angular = false) {
    Fixture f(true);
    // Derivatives of bilinear interpolation are not unique AT integer knots.
    // Keep the solver convergence case at dy=.25, but put the central-
    // difference oracle in a smooth cell interior and assert that explicitly.
    for (std::size_t i = 0; i < f.poses.size(); ++i)
        f.poses[i][5] = -.23 * i;
    auto c = f.config;
    if (angular)
        c.sampling = DirectSampling::gradient_field;
    c.maximum_iterations = 0;
    c.huber_distance = 1;
    const auto base = refine_series_direct(f.images, f.edges, f.eligible, f.poses, 1, c);
    require(base.initial_gradient.size() == 16 && base.initial_normal.size() == 256,
            "Direct diagnostic system dimensions differ");
    for (const auto &sample : base.samples)
        if (sample.selected) {
            const double delta = double(sample.source) - sample.target;
            const double x = sample.centre.x + 8.4 * delta, y = sample.centre.y - .23 * delta;
            require(std::abs(x - std::round(x)) > .001 && std::abs(y - std::round(y)) > .001,
                    "Central-difference fixture touches a bilinear interpolation knot");
        }
    const Homography to{2. / 159, 0, -1, 0, 2. / 127, -1, 0, 0, 1},
        from{159. / 2, 0, 159. / 2, 0, 127. / 2, 127. / 2, 0, 0, 1};
    constexpr double epsilon = 1e-7;
    for (std::size_t frame : {0, 2})
        for (std::size_t k = 0; k < 8; ++k) {
            auto plus = base.fit.initial, minus = base.fit.initial;
            Homography a = identity_homography, b = identity_homography;
            a[k] += epsilon;
            b[k] -= epsilon;
            if (k == 0 || k == 4) {
                a[8] -= epsilon;
                b[8] += epsilon;
            }
            plus[frame] = multiply(from, multiply(a, multiply(to, plus[frame])));
            minus[frame] = multiply(from, multiply(b, multiply(to, minus[frame])));
            const auto p = refine_series_direct(f.images, f.edges, f.eligible, plus, 1, c),
                       m = refine_series_direct(f.images, f.edges, f.eligible, minus, 1, c);
            require(p.samples.size() == base.samples.size() && m.samples.size() == base.samples.size(),
                    "Global direct oracle lost fixed locations");
            for (std::size_t j = 0; j < base.samples.size(); ++j)
                require(p.samples[j].selected == base.samples[j].selected &&
                            m.samples[j].selected == base.samples[j].selected,
                        "Global direct oracle crossed a sampling boundary");
            const double numerical = (p.fit.initial_cost - m.fit.initial_cost) / (2 * epsilon),
                         actual = base.initial_gradient[(frame < 1 ? frame : frame - 1) * 8 + k];
            if (std::abs(numerical - actual) >= 1e-4 * std::max(1., std::abs(numerical)))
                std::cerr << "Direct gradient frame=" << frame << " parameter=" << k
                          << " finite=" << numerical << " analytic=" << actual << '\n';
            require(std::abs(numerical - actual) < 1e-4 * std::max(1., std::abs(numerical)),
                    "Coupled source/target direct gradient differs from finite differences");
        }
}
void invalid_budget() {
    Fixture f(true);
    auto c = f.config;
    c.maximum_iterations = 1;
    c.maximum_damping_trials = 2;
    const auto limited = refine_series_direct(f.images, f.edges, f.eligible, f.poses, 0, c);
    require(limited.fit.steps.size() <= 2 && limited.fit.accepted_steps <= 1,
            "Direct fitting exceeded iteration/damping budget");
    c.maximum_samples = 16;
    rejects([&] { (void)refine_series_direct(f.images, f.edges, f.eligible, f.poses, 0, c); });
    c = f.config;
    c.normalization_stddev_floor = .02;
    rejects([&] { (void)refine_series_direct(f.images, f.edges, f.eligible, f.poses, 0, c); });
    for (auto &image : f.images)
        std::fill(image.pixels.begin(), image.pixels.end(), 128);
    const auto flat = refine_series_direct(f.images, f.edges, f.eligible, f.poses, 0, f.config);
    require(!flat.fit.improved_fit && flat.fit.status == "rejected_insufficient_direct_support" &&
                flat.fit.proposed.size() == 3,
            "Missing direct evidence became an accepted fit or lost frames");
    f = Fixture(true);
    f.eligible = {1, 0, 0};
    const auto disconnected = refine_series_direct(f.images, f.edges, f.eligible, f.poses, 0, f.config);
    require(!disconnected.fit.improved_fit && disconnected.fit.status == "rejected_direct_disconnected_graph",
            "Disconnected direct frames were silently discarded");
    f = Fixture(true);
    f.poses[2] = {};
    const auto singular = refine_series_direct(f.images, f.edges, f.eligible, f.poses, 1, f.config);
    require(!singular.fit.improved_fit && singular.fit.initial == f.poses && singular.fit.proposed == f.poses,
            "Rejected direct input mixed rebased and original frame coordinates");
    f = Fixture(true);
    f.poses.pop_back();
    rejects([&] { (void)refine_series_direct(f.images, f.edges, f.eligible, f.poses, 0, f.config); });
}
void native_budget() {
    const PatchFixture patch;
    const FloatImage native_target(2829, 2829, .5F);
    rejects([&] {
        (void)detail::linearize_direct_patch(native_target, patch.source, patch.points, patch.h,
                                             patch.derivative);
    });
    const auto native_patch = detail::linearize_direct_patch(
        native_target, patch.source, patch.points, patch.h, patch.derivative, false, .01, 0, 32'000'000);
    require(!native_patch.observed && native_patch.target_stddev == 0,
            "Native direct patch either exceeded memory contract or accepted a flat target");
    const Fixture f(true);
    const auto ordinary = refine_series_direct(f.images, f.edges, f.eligible, f.poses, 0, f.config);
    auto c = f.config;
    require(c.maximum_image_pixels == 8'000'000 && c.maximum_total_pixels == 32'000'000,
            "Default direct working-image memory budget changed");
    c.maximum_image_pixels = 32'000'000;
    c.maximum_total_pixels = 256'000'000;
    const auto native = refine_series_direct(f.images, f.edges, f.eligible, f.poses, 0, c);
    require(native.fit.proposed == ordinary.fit.proposed &&
                native.fit.final_cost == ordinary.fit.final_cost &&
                native.samples.size() == ordinary.samples.size(),
            "Explicit native memory budget changed fitting math or sampling");
    c.maximum_image_pixels = f.images[0].width * f.images[0].height - 1;
    rejects([&] { (void)refine_series_direct(f.images, f.edges, f.eligible, f.poses, 0, c); });
    c.maximum_image_pixels = 32'000'000;
    c.maximum_total_pixels = 3 * f.images[0].width * f.images[0].height - 1;
    rejects([&] { (void)refine_series_direct(f.images, f.edges, f.eligible, f.poses, 0, c); });
    c.maximum_total_pixels = 256'000'001;
    rejects([&] { (void)refine_series_direct(f.images, f.edges, f.eligible, f.poses, 0, c); });
}
void footprint_convergence() {
    Fixture f(true);
    f.config.sampling = DirectSampling::matched_footprint;
    for (std::size_t reference : {0, 1}) {
        const auto r = refine_series_direct(f.images, f.edges, f.eligible, f.poses, reference, f.config);
        require(r.fit.improved_fit && r.fit.final_cost < .005 * r.fit.initial_cost,
                "Matched-footprint fit failed known native translation repair");
        truth(r, .02);
    }
}
void gradient_field_convergence() {
    Fixture f(true);
    f.config.sampling = DirectSampling::gradient_field;
    for (std::size_t reference : {0, 1}) {
        const auto r = refine_series_direct(f.images, f.edges, f.eligible, f.poses, reference, f.config);
        require(r.fit.improved_fit && r.fit.final_cost < .005 * r.fit.initial_cost,
                "Angular-gradient fit failed known geometric translation repair");
        truth(r, .02);
    }
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2 || (argc == 3 && std::string_view(argv[1]) == "pyramid_real"), "Expected direct test name [real photograph]");
        const std::string_view n = argv[1];
        if (n == "patch_oracle")
            patch_oracle();
        else if (n == "patch_invalid")
            patch_invalid();
        else if (n == "exact")
            exact();
        else if (n == "convergence")
            convergence();
        else if (n == "luminance_equivalence")
            luminance_equivalence();
        else if (n == "pyramid_real")
            pyramid_real(argv[2]);
        else if (n == "pyramid_support_graph")
            pyramid_support_graph();
        else if (n == "gradient")
            gradient();
        else if (n == "invalid_budget")
            invalid_budget();
        else if (n == "native_budget")
            native_budget();
        else if (n == "footprint_convergence")
            footprint_convergence();
        else if (n == "gradient_field_convergence")
            gradient_field_convergence();
        else if (n == "gradient_field_gradient")
            gradient(true);
        else
            throw std::invalid_argument("Unknown direct test");
        std::cout << "direct." << n << " passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
