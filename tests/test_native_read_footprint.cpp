#include "native_read_footprint.hpp"
#include "panorama/local_deformation.hpp"
#include "reference_deformed_geometry.hpp"
#include <iostream>
#include <limits>
#include <set>

namespace {
using namespace panorama;
using verification::NativeReadReservation;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
void controls() {
    const std::array<std::array<std::size_t, 2>, 2> sizes{{{80, 60}, {320, 240}}};
    NativeReadReservation pixels(sizes);
    pixels.reserve(0, {4.25, 3.75}, 0);
    for (std::size_t y = 0; y < 60; ++y)
        for (std::size_t x = 0; x < 80; ++x)
            require(pixels.reserved_pixel(0, x, y) == ((x == 4 || x == 5) && (y == 3 || y == 4)),
                    "A bilinear heldout sample lost a genuinely read corner");
    for (unsigned y = 0; y < 32; ++y)
        for (unsigned x = 0; x < 32; ++x) {
            const Point2d q{x / 4., y / 4.};
            bool expected = false;
            for (unsigned dy = 0; dy < 2; ++dy)
                for (unsigned dx = 0; dx < 2; ++dx)
                    expected |= pixels.reserved_pixel(0, std::size_t(q.x) + dx, std::size_t(q.y) + dy);
            require(pixels.overlaps(0, q, 0) == expected,
                    "Read exclusion disagrees with enumerated bilinear corners");
        }
    pixels.reserve(1, {150.25, 100.5}, 16);
    auto frozen = pixels;
    frozen.freeze();
    frozen.freeze();
    for (std::size_t f = 0; f < sizes.size(); ++f)
        for (int y = -20; y < 280; y += 7)
            for (int x = -20; x < 360; x += 9)
                for (double r : {0., 1., 4., 16.})
                    require(frozen.overlaps(f, {x + .25, y + .75}, r) ==
                                pixels.overlaps(f, {x + .25, y + .75}, r),
                            "Integral read reservation disagrees with independent pixel enumeration");
    bool immutable = false;
    try {
        frozen.reserve(0, {25, 25}, 0);
    } catch (const std::logic_error &) {
        immutable = true;
    }
    require(immutable, "A frozen integral mask accepted a mutation and could leave a stale prefix");
    NativeReadReservation direct(sizes), bulk(sizes, true);
    for (std::size_t f = 0; f < sizes.size(); ++f)
        for (unsigned i = 0; i < 101; ++i) {
            const Point2d p{double((i * 17) % (sizes[f][0] + 30)) - 10.25,
                            double((i * 29) % (sizes[f][1] + 30)) - 10.75};
            direct.reserve(f, p, i % 17);
            bulk.reserve(f, p, i % 17);
        }
    bool unsealed = false;
    try {
        (void)bulk.overlaps(0, {4, 3}, 0);
    } catch (const std::logic_error &) {
        unsealed = true;
    }
    require(unsealed, "A deferred mask leaked an incomplete rectangle union before freezing");
    bulk.freeze();
    bulk.freeze();
    for (std::size_t f = 0; f < sizes.size(); ++f) {
        require(bulk.count(f) == direct.count(f), "Deferred rectangle union changed its pixel count");
        for (std::size_t y = 0; y < sizes[f][1]; ++y)
            for (std::size_t x = 0; x < sizes[f][0]; ++x)
                require(bulk.reserved_pixel(f, x, y) == direct.reserved_pixel(f, x, y),
                        "Difference-array reservation disagrees with explicit original-pixel marking");
    }
    require(pixels.overlaps(1, {165.5, 115.75}, 0) && !pixels.overlaps(1, {180, 100}, 0),
            "Heldout exclusion protected its centre but leaked a searched candidate");
    NativeReadReservation reverse(sizes);
    reverse.reserve(0, {14, 10}, 0);
    const auto offsets = verification::native_square_offsets(1);
    bool overlap = false;
    const auto check = [&](auto frame, auto p, auto radius) {
        overlap |= reverse.overlaps(frame, p, radius);
    };
    const auto forward = [](Point2d p) -> std::optional<Point2d> { return Point2d{4 * p.x, 4 * p.y}; };
    const auto backward = [](Point2d p) -> std::optional<Point2d> { return Point2d{p.x / 4, p.y / 4}; };
    require(verification::visit_native_direction_reads(0, 1, {10, 10}, offsets, 4, forward, check) &&
                !overlap,
            "Reverse-only leakage fixture is already blocked by its forward reads");
    require(verification::visit_native_direction_reads(1, 0, {40, 40}, offsets, 4, backward, check) &&
                overlap,
            "Reverse search leaked heldout source pixels despite disjoint forward patches");
    const auto reverse_only = verification::audit_native_pair_reads(reverse, 0, 1, {10, 10}, {40, 40},
                                                                    offsets, offsets, 4, forward, backward);
    require(reverse_only.forward_known && reverse_only.reverse_known && !reverse_only.forward_overlap &&
                reverse_only.reverse_overlap && !reverse_only.disjoint(),
            "Whole-pair training admission forgot a reverse-only heldout read");
    const auto swapped = verification::audit_native_pair_reads(reverse, 1, 0, {40, 40}, {10, 10}, offsets,
                                                               offsets, 4, backward, forward);
    require(swapped.forward_overlap == reverse_only.reverse_overlap &&
                swapped.reverse_overlap == reverse_only.forward_overlap && !swapped.disjoint(),
            "Read partition depends on which image is called source");
    NativeReadReservation empty(sizes);
    require(verification::audit_native_pair_reads(empty, 0, 1, {10, 10}, {40, 40}, offsets, offsets, 4,
                                                  forward, backward)
                .disjoint(),
            "A known disjoint pair was rejected without a reserved pixel");
    const auto unproved =
        verification::audit_native_pair_reads(empty, 0, 1, {10, 10}, {40, 40}, offsets, offsets, 4, forward,
                                              [](Point2d) -> std::optional<Point2d> { return {}; });
    require(unproved.forward_known && !unproved.reverse_known && !unproved.disjoint(),
            "An exhausted inverse became independent training evidence");
    const std::array<std::array<std::size_t, 2>, 2> big{{{400, 300}, {480, 360}}};
    NativeReadReservation warped(big);
    LocalDeformation a{.4, 0, {}, {{.5, .5}}, {{.02, -.01}}}, b{.4, 0, {}, {{.5, .5}}, {{-.01, .015}}};
    require(certify_local_deformation(a) && certify_local_deformation(b), "Read control fields fold");
    const Homography h{1.1, .08, -12, -.06, 1.15, 8, .0001, -.00012, 1};
    const auto map = [&](Point2d p) { return map_deformed_pair(h, {400, 300, &a}, {480, 360, &b}, p); };
    const auto window = verification::native_square_offsets(5);
    require(
        verification::visit_native_direction_reads(0, 1, {199.25, 141.6}, window, 4, map,
                                                   [&](auto f, auto p, auto r) { warped.reserve(f, p, r); }),
        "Nonlinear read geometry was unproved");
    namespace ref = verification::reference_deformation;
    const std::optional<ref::Field> ra = ref::Field{.4L, .4L, {{.5L, .5L}}, {{.02L, -.01L}}},
                                    rb = ref::Field{.4L, .4L, {{.5L, .5L}}, {{-.01L, .015L}}};
    const auto bilinear = [&](std::size_t f, long double x, long double y) {
        if (x < 0 || y < 0 || x > big[f][0] - 1 || y > big[f][1] - 1)
            return;
        const auto ix = std::size_t(x), iy = std::size_t(y);
        for (unsigned dy = 0; dy < 2; ++dy)
            for (unsigned dx = 0; dx < 2; ++dx)
                require(warped.reserved_pixel(f, std::min(ix + dx, big[f][0] - 1),
                                              std::min(iy + dy, big[f][1] - 1)),
                        "Independent native read enumeration escaped the reserved footprint");
    };
    std::size_t enumerated = 0;
    for (int y = -5; y <= 5; ++y)
        for (int x = -5; x <= 5; ++x) {
            const ref::Point p{199.25L + x, 141.6L + y};
            for (auto delta : {std::array<int, 2>{0, 0}, {-1, 0}, {1, 0}, {0, -1}, {0, 1}})
                bilinear(0, p[0] + delta[0], p[1] + delta[1]);
            const auto q = ref::forward(ra, 400, 300, p);
            const auto z = h[6] * q[0] + h[7] * q[1] + h[8];
            const auto target = ref::inverse(
                rb, 480, 360,
                {(h[0] * q[0] + h[1] * q[1] + h[2]) / z, (h[3] * q[0] + h[4] * q[1] + h[5]) / z});
            for (int dy = -16; dy <= 16; ++dy)
                for (int dx = -16; dx <= 16; ++dx) {
                    bilinear(1, target[0] + dx / 4.L, target[1] + dy / 4.L);
                    ++enumerated;
                }
        }
    require(enumerated > 100000, "Independent footprint enumeration became vacuous");
    bool known = verification::visit_native_direction_reads(
        0, 1, {10, 10}, offsets, 4, [](Point2d) -> std::optional<Point2d> { return {}; },
        [](auto, auto, auto) {});
    require(!known, "Unproved mappings were declared disjoint from heldout data");
    bool invalid = false;
    try {
        pixels.reserve(0, {std::numeric_limits<double>::quiet_NaN(), 0}, 0);
    } catch (const std::invalid_argument &) {
        invalid = true;
    }
    require(invalid, "Nonfinite native read footprint was accepted");
    std::cout << "Independent original-pixel read enumeration " << enumerated
              << " samples; search/gradient/reverse leakage refused\n";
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
