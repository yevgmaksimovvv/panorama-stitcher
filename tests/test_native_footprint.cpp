#include "panorama/native_footprint.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
using namespace panorama;
void require(bool v, const char *m) {
    if (!v)
        throw std::runtime_error(m);
}
template <class F> void rejects(F f) {
    bool bad = false;
    try {
        f();
    } catch (const std::invalid_argument &) {
        bad = true;
    }
    require(bad, "Malformed native footprint accepted");
}
int main() {
    try {
        const auto identity = make_native_footprints({1, 0, 0, 1});
        require(identity.available && identity.source.taps.size() == 9 && identity.source_spacing == 1,
                "Identity pixel-response kernel differs from analytic tensor B-spline");
        long double mass = 0, xmean = 0, ymean = 0, xx = 0, yy = 0;
        for (const auto &t : identity.source.taps) {
            mass += t.weight;
            xmean += t.weight * t.x;
            ymean += t.weight * t.y;
            xx += t.weight * t.x * t.x;
            yy += t.weight * t.y * t.y;
        }
        require(std::abs(mass - 1) < 1e-15L && xmean == 0 && ymean == 0 && xx == .25L && yy == .25L,
                "Pixel response did not preserve independent analytic mass/centroid/variance");
        const auto reduced = make_native_footprints({.25, 0, 0, .5});
        require(reduced.available && reduced.source_spacing == 4 &&
                    reduced.source.taps.size() > identity.source.taps.size(),
                "Minification failed to widen native support from the geometric Jacobian");
        require(reduced.source_basis == std::array<double, 4>{4, 0, 0, 2},
                "Anisotropic support used a worst-axis scalar stride and introduced aliasing along the other "
                "axis");
        const auto affine = make_native_footprints({1.2, .4, -.3, .7});
        require(affine.available, "Finite anisotropic sampling metric refused");
        const auto tilted = make_native_footprints({.2, 0, 0, 1});
        require(tilted.available && tilted.source_basis == std::array<double, 4>{5, 0, 0, 1},
                "Foreshortening along X needlessly undersampled the independently resolved Y axis");
        FloatImage plane(96, 80);
        for (std::size_t y = 0; y < 80; ++y)
            for (std::size_t x = 0; x < 96; ++x)
                plane.at(x, y) = float(.2 + .002 * x + .003 * y);
        const auto filtered = filter_native_region(plane, affine.source, {12.25, 15.5}, {65.75, 62.125});
        require(filtered.region.has_value(), "Complete analytic filter region unavailable");
        double maximum = 0;
        for (std::size_t y = 0; y < filtered.region->image.height(); ++y)
            for (std::size_t x = 0; x < filtered.region->image.width(); ++x) {
                const auto truth =
                    .2L + .002L * (filtered.region->origin.x + x) + .003L * (filtered.region->origin.y + y);
                maximum = std::max(maximum, double(std::abs(filtered.region->image.at(x, y) - truth)));
            }
        require(maximum < 1e-7,
                "Positive symmetric native filter changed independently known affine radiance");
        const auto outside = filter_native_region(plane, reduced.source, {0, 0}, {10, 10});
        require(!outside.region && !outside.work_unproved,
                "Missing source taps were padded or mislabelled as work exhaustion");
        const auto limited = filter_native_region(plane, identity.source, {20, 20}, {30, 30}, 1);
        require(!limited.region && limited.work_unproved,
                "Uncompleted convolution was declared an observed region");
        auto forged = identity.source;
        forged.taps[0].x = std::numeric_limits<int>::min();
        rejects([&] { (void)filter_native_region(plane, forged, {20, 20}, {30, 30}); });
        forged = identity.source;
        forged.min_x = 0;
        rejects([&] { (void)filter_native_region(plane, forged, {20, 20}, {30, 30}); });
        forged = identity.source;
        forged.taps[0].weight = -1;
        rejects([&] { (void)filter_native_region(plane, forged, {20, 20}, {30, 30}); });
        require(!make_native_footprints({0, 0, 0, 0}).available &&
                    !make_native_footprints({1e-8, 0, 0, 1}).available,
                "Singular/excessive footprint silently clipped into a small valid kernel");
        rejects([&] { (void)make_native_footprints({std::numeric_limits<double>::quiet_NaN(), 0, 0, 1}); });
        std::cout << "Native footprint: analytic mass/centroid/variance and affine radiance, maximum "
                  << maximum << "; missing data/work exhaustion/forged bounds refused\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
