#include "panorama/native_area_fragments.hpp"
#include "panorama/native_coverage_union.hpp"
#include "panorama/native_projective_source.hpp"
#include "reference_coverage_union.hpp"
#include <cmath>
#include <iostream>
#include <map>
#include <stdexcept>
using namespace panorama;
namespace {
void require(bool v, const char *m) {
    if (!v)
        throw std::runtime_error(m);
}
using P = verification::coverage_oracle::P;
using Quad = verification::coverage_oracle::Quad;
P reference(const Homography &h, long double x, long double y) {
    const long double z = h[6] * x + h[7] * y + h[8];
    return {(h[0] * x + h[1] * y + h[2]) / z, (h[3] * x + h[4] * y + h[5]) / z};
}
long double decode(unsigned value) {
    const long double v = value / 255.L;
    return v <= .04045L ? v / 12.92L : std::pow((v + .055L) / 1.055L, 2.4L);
}
RgbImage input() {
    RgbImage image{5, 4, std::vector<std::uint8_t>(60)};
    for (std::size_t y = 0; y < 4; ++y)
        for (std::size_t x = 0; x < 5; ++x)
            for (unsigned c = 0; c < 3; ++c)
                image.pixels[3 * (y * 5 + x) + c] = std::uint8_t(20 + (x * 31 + y * 47 + c * 19) % 210);
    return image;
}
void check(const Homography &h) {
    const auto image = input();
    const NativeProjectiveSource model(5, 4, h);
    const NativeAreaRegion region{-2, -2, 12, 10};
    std::vector<std::uint8_t> selected(120, 1);
    selected[5] = selected[19] = 0;
    const auto captured = collect_native_area_fragments(image, model, region, selected, 0);
    std::map<std::size_t, std::vector<NativeAreaFragment>> groups;
    for (const auto &f : captured) {
        require(selected[f.pixel] && f.native_pixel < 20,
                "Projective capture escaped the geometry-selected source support");
        groups[f.pixel].push_back(f);
    }
    const auto coverage =
        rasterize_native_coverage_union(std::array{model.coverage_only_footprint()}, region);
    const std::array<radiometry::ColourMap, 1> maps{};
    double alpha_error = 0, colour_error = 0, wrong_uv_error = 0;
    const auto fake =
        collect_native_area_fragments(image, model.coverage_only_footprint(), region, selected, 0);
    std::map<std::size_t, std::vector<NativeAreaFragment>> wrong;
    for (const auto &f : fake)
        wrong[f.pixel].push_back(f);
    for (std::size_t py = 0; py < 10; ++py)
        for (std::size_t px = 0; px < 12; ++px) {
            const auto p = py * 12 + px;
            if (!selected[p])
                continue;
            const long double wx = px - 2.L, wy = py - 2.L;
            const Quad box{{{-.5L, -.5L}, {.5L, -.5L}, {.5L, .5L}, {-.5L, .5L}}};
            long double mass = 0;
            std::array<long double, 3> expected{};
            for (std::size_t y = 0; y < 4; ++y)
                for (std::size_t x = 0; x < 5; ++x) {
                    Quad quad{{reference(h, x - .5L, y - .5L), reference(h, x + .5L, y - .5L),
                               reference(h, x + .5L, y + .5L), reference(h, x - .5L, y + .5L)}};
                    for (auto &q : quad) {
                        q.x -= wx;
                        q.y -= wy;
                    }
                    const auto u = verification::coverage_oracle::sub(quad[1], quad[0]),
                               v = verification::coverage_oracle::sub(quad[2], quad[1]);
                    if (verification::coverage_oracle::cross(u, v) < 0)
                        std::reverse(quad.begin(), quad.end());
                    const auto a = verification::coverage_oracle::intersection(std::array{box, quad});
                    mass += a;
                    for (unsigned c = 0; c < 3; ++c)
                        expected[c] += a * decode(image.pixels[3 * (y * 5 + x) + c]);
                }
            const auto actual =
                integrate_native_area_fragments(groups[p], maps, std::array<std::size_t, 1>{0});
            const auto bad = integrate_native_area_fragments(wrong[p], maps, std::array<std::size_t, 1>{0});
            alpha_error = std::max(alpha_error, std::abs(actual.coverage - double(mass)));
            require(std::abs(coverage.coverage[p] - double(mass)) < 3e-12,
                    "Projective coverage carrier lost the exact acquired footprint");
            for (unsigned c = 0; c < 3; ++c) {
                colour_error =
                    std::max(colour_error, std::abs(actual.preferred_integral[c] - double(expected[c])));
                wrong_uv_error = std::max(wrong_uv_error,
                                          std::abs(bad.preferred_integral[c] - actual.preferred_integral[c]));
            }
        }
    require(alpha_error < 3e-12 && colour_error < 3e-12 && wrong_uv_error > 1e-4,
            "Exact projective fragment integration failed independent polygon/colour reference or used "
            "bilinear UV");
    std::cout << "Original projective pixel boxes: alpha error " << alpha_error
              << " / linear RGB energy error " << colour_error << " / wrong bilinear UV error "
              << wrong_uv_error << '\n';
}
// Two pixels translated by (1/4, 1/2) relative to the output origin.
// Each source pixel covers four rectangles, including both rows of the ROI.
void selection_masks(const auto &model) {
    const RgbImage image{2, 1, {0, 10, 255, 11, 128, 237}};
    const NativeAreaRegion region{-1, 2, 3, 2};
    std::array<std::uint8_t, 6> mask{};
    for (unsigned bits = 0; bits < 64; ++bits) {
        for (unsigned p = 0; p < mask.size(); ++p)
            mask[p] = (bits >> p) & 1;
        const auto fragments = collect_native_area_fragments(image, model, region, mask, 14, {6, 2, 12}, 8);
        std::size_t next = 0;
        for (unsigned x = 0; x < 2; ++x)
            for (unsigned p : {x, x + 1, x + 3, x + 4}) {
                if (!mask[p])
                    continue;
                require(next < fragments.size(), "Missing selected border fragment");
                const auto &f = fragments[next++];
                require(f.pixel == p && f.native_pixel == x && f.source == 14 && f.vertices == 4,
                        "Wrong selected fragment order, shape or ownership");
                double twice_area = 0;
                for (unsigned i = 0; i < 4; ++i) {
                    const auto a = f.polygon[i], b = f.polygon[(i + 1) % 4];
                    require(std::abs(a.x) <= .5 && std::abs(a.y) <= .5, "Fragment escaped its pixel");
                    twice_area += a.x * b.y - a.y * b.x;
                }
                require(twice_area == (p % 3 == x ? .75 : .25), "Wrong fractional border coverage");
                for (unsigned c = 0; c < 3; ++c)
                    require(std::abs(f.raw_linear_rgb[c] - decode(image.pixels[3 * x + c])) < 1e-14,
                            "Fragment changed linear source colour");
            }
        require(next == fragments.size(), "Unexpected fragment outside selection");
    }
    mask.fill(1);
    const auto exhausted = [&](NativeAreaBudget budget, std::size_t limit) {
        try {
            (void)collect_native_area_fragments(image, model, region, mask, 14, budget, limit);
        } catch (const std::length_error &) {
            return;
        }
        throw std::runtime_error("Exceeded fragment work limit without error");
    };
    // Each conservative query box spans all six output pixels.
    exhausted({6, 1, 12}, 8);
    exhausted({6, 2, 11}, 8);
    exhausted({6, 2, 12}, 7);
    mask.back() = 2;
    try {
        (void)collect_native_area_fragments(image, model, region, mask, 14);
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("Non-binary fragment mask accepted");
}
void invalid() {
    const auto image = input();
    const NativeProjectiveSource model(5, 4, identity_homography);
    const NativeAreaRegion region{-2, -2, 12, 10};
    std::vector<std::uint8_t> selected(120, 1);
    const auto rejects = [](auto f) {
        bool caught = false;
        try {
            f();
        } catch (const std::exception &) {
            caught = true;
        }
        require(caught, "Invalid projective capture context or work budget accepted");
    };
    rejects([&] { (void)collect_native_area_fragments(image, model, region, selected, 0, {}, 1); });
    auto budget = NativeAreaBudget{};
    budget.maximum_pieces = 1;
    rejects([&] { (void)collect_native_area_fragments(image, model, region, selected, 0, budget); });
    selected[3] = 2;
    rejects([&] { (void)collect_native_area_fragments(image, model, region, selected, 0); });
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Supply projective fragment test");
        const std::string_view name(argv[1]);
        if (name == "perspective") {
            check({1.1, .2, .25, -.1, 1., .35, .04, -.025, 1});
            const NativeProjectiveSource translation(2, 1, {1, 0, -.75, 0, 1, 2.5, 0, 0, 1});
            const std::array<Point2d, 4> corners{{{-1.25, 2}, {.75, 2}, {-1.25, 3}, {.75, 3}}};
            selection_masks(translation);
            selection_masks(ForwardSourceMesh(2, 1, 2, 2, corners));
        } else if (name == "reflection")
            check({-1.1, .2, 4, .13, .9, .3, .04, -.02, 1});
        else if (name == "invalid")
            invalid();
        else
            throw std::invalid_argument("Unknown projective fragment test");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
