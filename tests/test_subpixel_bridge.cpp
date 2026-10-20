#include "panorama/subpixel_bridge.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
namespace {
using namespace panorama;
void require(bool x, const char *s) {
    if (!x)
        throw std::runtime_error(s);
}
template <class F> void rejects(F f) {
    bool caught = false;
    try {
        f();
    } catch (const std::exception &) {
        caught = true;
    }
    require(caught, "Invalid subpixel evidence was accepted");
}
void controls() {
    using C = std::array<float, 3>;
    const auto a = [](Point2d p) -> std::optional<C> {
        if (p.x > .6)
            return {};
        const auto x = float(.2 + .1 * p.x);
        return C{x, x, x};
    };
    const auto b = [](Point2d p) -> std::optional<C> {
        if (p.x < .4)
            return {};
        const auto x = float(.2 + .1 * p.x);
        return C{x, x, x};
    };
    require(!a({1, 0}) && !b({0, 0}), "Bridge control already had full-pixel common evidence");
    const auto good = measure_subpixel_bridge({0, 0}, {1, 0}, a, b);
    require(good.observed && good.fraction == .5 && good.queries == 1 && good.mismatch == 0 &&
                good.excess < 1e-7,
            "Real partial observations did not prove the shared subpixel transition");
    for (auto gradient : good.native_contrast)
        require(std::abs(gradient - .1) < 1e-7, "Bridge invented native edge contrast");
    const auto bad_colour = [](Point2d) -> std::optional<C> { return C{.8F, .8F, .8F}; };
    const auto mismatch = measure_subpixel_bridge({0, 0}, {1, 0}, a, bad_colour);
    require(mismatch.observed && mismatch.mismatch > .5 && mismatch.excess > .5 && mismatch.queries == 1,
            "Photometric contradiction was silently searched away");
    const auto cherry = [](Point2d p) -> std::optional<C> {
        const auto x = p.x == .5 ? .9F : .225F;
        return C{x, x, x};
    };
    const auto first = measure_subpixel_bridge({0, 0}, {1, 0}, a, cherry);
    require(first.fraction == .5 && first.mismatch > .6 && first.queries == 1,
            "Bridge chose a colour-convenient point instead of the first geometrically observed point");
    const auto gap_a = [](Point2d p) -> std::optional<C> {
        return p.x <= .4 ? std::optional{C{.2F, .2F, .2F}} : std::nullopt;
    };
    const auto gap_b = [](Point2d p) -> std::optional<C> {
        return p.x >= .6 ? std::optional{C{.2F, .2F, .2F}} : std::nullopt;
    };
    const auto gap = measure_subpixel_bridge({0, 0}, {1, 0}, gap_a, gap_b);
    require(!gap.observed && gap.queries == 63 && gap.excess == -1 && gap.mismatch == -1 &&
                gap.native_contrast[0] == -1,
            "An unobserved gap was filled or reported as zero-error evidence");
    const auto narrow_a = [](Point2d p) -> std::optional<C> {
        return p.x <= .3 ? std::optional{C{.2F, .2F, .2F}} : std::nullopt;
    };
    const auto narrow_b = [](Point2d p) -> std::optional<C> {
        return p.x >= .2 ? std::optional{C{.2F, .2F, .2F}} : std::nullopt;
    };
    const auto narrow = measure_subpixel_bridge({0, 0}, {1, 0}, narrow_a, narrow_b);
    require(narrow.observed && narrow.fraction == .25 && narrow.queries == 2,
            "Geometry-only dyadic search missed its independently constructed shared interval");
    const auto red = [](Point2d p) -> std::optional<C> { return C{p.x == 0 ? 0.F : .8F, 0, 0}; };
    const auto green = [](Point2d) -> std::optional<C> { return C{.8F, .2F, 0}; };
    const auto channel = measure_subpixel_bridge({0, 0}, {1, 0}, red, green);
    require(channel.excess > .19 && channel.mismatch > .19 && channel.native_contrast[1] == 0,
            "A strong red edge excused an artificial green discontinuity");
    rejects([&] { (void)measure_subpixel_bridge({0, 0}, {2, 0}, a, b); });
    const auto nan = [](Point2d) -> std::optional<C> { return C{NAN, 0, 0}; };
    rejects([&] { (void)measure_subpixel_bridge({0, 0}, {1, 0}, nan, b); });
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
