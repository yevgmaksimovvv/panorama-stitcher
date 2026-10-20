#include "panorama/regional_canvas.hpp"
#include "panorama/series_canvas.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
namespace {
using namespace panorama;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
    bool caught = false;
    try {
        f();
    } catch (const std::exception &) {
        caught = true;
    }
    require(caught, "Invalid full-canvas input accepted");
}
RgbImage image(std::size_t w = 64, std::size_t h = 64) {
    RgbImage out{w, h, std::vector<std::uint8_t>(3 * w * h)};
    for (std::size_t y = 0; y < h; ++y)
        for (std::size_t x = 0; x < w; ++x)
            for (std::size_t c = 0; c < 3; ++c)
                out.pixels[3 * (y * w + x) + c] = std::uint8_t((17 * x + 31 * y + 53 * c) % 256);
    return out;
}
Homography shift(double x, double y = 0) { return {1, 0, x, 0, 1, y, 0, 0, 1}; }
RegionalMotionMap motion(std::size_t aw, std::size_t ah, std::size_t bw, std::size_t bh,
                         Homography a = identity_homography, Homography b = identity_homography, bool target = false,
                         SpatialOmission kind = SpatialOmission::row, std::size_t partition = 3,
                         std::size_t columns = 4, std::size_t rows = 4) {
    RegionalGeometrySplit s;
    s.full_models = {a, b};
    s.target_partition = target;
    s.omission = kind;
    s.partition = partition;
    const auto m = make_regional_motion(s, aw, ah, bw, bh, columns, rows);
    require(bool(m), "Controlled motion invalid");
    return *m;
}
void translation() {
    const auto a = image(), b = image();
    const auto r = build_regional_canvas(a, b, motion(64, 64, 64, 64, shift(-32), shift(-32)), {8000000, 1});
    require(r.available && r.source_domain_complete && r.origin_x == -32 && r.origin_y == 0 && r.width == 96 &&
                r.height == 64,
            "Full source-only union was cropped to target");
    require(r.covered_pixels == 6144 && r.overlap_pixels == 2048 && r.source_only == 2048 && r.target_only == 2048 &&
                r.ambiguous_inverse_pixels == 0,
            "Full-union availability counters differ from analytic rectangles");
    require(r.layer_pixels[0] == 3072 && r.layer_pixels[1] == 1024 && r.layer_pixels[2] == 4096,
            "Components lost their own observations");
    require(r.source_index[0] == 0 && r.coverage_bits[0] == 1 && r.checkerboard.pixels[0] == 0,
            "Valid observed black was confused with a hole");
    const std::array<RgbImage, 2> images{a, b};
    const std::array<Homography, 2> poses{shift(-32), identity_homography};
    const auto reference = preview_series_canvas(images, poses, 8000000, 1);
    require(reference.checkerboard.pixels == r.checkerboard.pixels,
            "Duplicate model split changed an ordinary full-union raster");
    auto black = a;
    std::fill(black.pixels.begin(), black.pixels.end(), 0);
    const auto observed_black = build_regional_canvas(black, b, motion(64, 64, 64, 64, shift(-32), shift(-32)));
    require(observed_black.layers[0].valid[0] && observed_black.coverage_bits[0] == 1 &&
                observed_black.checkerboard.pixels[0] == 0 && observed_black.checkerboard.pixels[1] == 0 &&
                observed_black.checkerboard.pixels[2] == 0,
            "A fully black observed pixel became transparent/unobserved");
}
void collision() {
    const auto a = image(), b = image();
    const auto r = build_regional_canvas(a, b, motion(64, 64, 64, 64, identity_homography, shift(0, -8)));
    require(r.available && r.source_domain_complete && r.ambiguous_inverse_pixels == 512 && r.width == 64 &&
                r.height == 64,
            "Inverse collision was hidden or treated as missing source domain");
    const auto i = 40 * 64;
    require(r.coverage_bits[i] == 7 && r.source_multiplicity[i] == 2 && r.layers[0].valid[i] && r.layers[1].valid[i],
            "One inverse branch was arbitrarily discarded");
    for (std::size_t c = 0; c < 3; ++c)
        require(r.layers[0].rgb.pixels[3 * i + c] == a.pixels[3 * (40 * 64) + c] &&
                    r.layers[1].rgb.pixels[3 * i + c] == a.pixels[3 * (48 * 64) + c],
                "Inverse collision layers do not contain their independently known source pixels");
}
void gap() {
    const auto a = image(), b = image();
    const auto r = build_regional_canvas(a, b, motion(64, 64, 64, 64, identity_homography, shift(0, 8)));
    require(r.available && r.height == 72 && r.source_only == 512 && r.target_only == 512 &&
                r.ambiguous_inverse_pixels == 0,
            "Vertical source-only extension was cropped or a source hole filled");
    require(r.coverage_bits[48 * 64] == 4 && r.source_multiplicity[48 * 64] == 0 && r.coverage_bits[64 * 64] == 2,
            "Target-only gap and actual source-only observations were conflated");
    const auto separate = build_regional_canvas(a, b, motion(64, 64, 64, 64, shift(100), shift(100)));
    require(separate.available && separate.width == 164 && separate.covered_pixels == 8192 &&
                separate.coverage_bits[80] == 0 && separate.source_index[80] == 255,
            "Empty inter-frame region was synthesized or full-union bounds shrunk");
}
void corner() {
    const auto a = image(2, 2), b = image(2, 2);
    const auto r = build_regional_canvas(
        a, b, motion(2, 2, 2, 2, identity_homography, shift(100), false, SpatialOmission::cell, 10));
    require(r.available && r.width == 102 && r.height == 2 && r.covered_pixels == 5 && r.source_only == 1,
            "A zero-area corner component was cropped out of full source coverage");
    const auto i = 102 + 101;
    require(r.coverage_bits[i] == 2 && r.layers[1].valid[i], "Original corner observation has no candidate layer");
    for (std::size_t c = 0; c < 3; ++c)
        require(r.layers[1].rgb.pixels[3 * i + c] == a.pixels[9 + c],
                "Original source corner RGB changed on an integer transfer");
}
void target_complete() {
    const auto a = image(), b = image(96, 96);
    const auto r = build_regional_canvas(
        a, b, motion(64, 64, 96, 96, shift(12, 12), shift(12, 12), true, SpatialOmission::column, 1, 2, 2));
    require(r.available && r.source_domain_complete && r.width == 96 && r.height == 96 &&
                r.unassigned_source_pixels == 0 && r.ambiguous_source_pixels == 0 &&
                std::abs(r.assigned_source_area - 3969) < 1e-8,
            "A fully covered target-defined pullback domain was refused");
    const std::array<RgbImage, 2> images{a, b};
    const std::array<Homography, 2> poses{shift(12, 12), identity_homography};
    require(r.checkerboard.pixels == preview_series_canvas(images, poses).checkerboard.pixels,
            "Target-partition layers changed an equivalent single-H raster");
}
void target_missing() {
    const auto a = image(), b = image(32, 64);
    const auto r = build_regional_canvas(
        a, b, motion(64, 64, 32, 64, identity_homography, identity_homography, true, SpatialOmission::column, 1, 2, 2));
    require(!r.available && !r.source_domain_complete && r.unassigned_source_pixels == 2048 &&
                std::abs(r.unassigned_source_area - 2016) < 1e-8 && r.checkerboard.pixels.empty(),
            "An undefined source-only target-domain extension was guessed or cropped");
    require(r.source_domain_state[31] == 1 && r.source_domain_state[32] == 0,
            "Source-domain availability mask differs from analytic clipping");
}
void target_ambiguous() {
    const auto a = image(), b = image(96, 64);
    const auto r = build_regional_canvas(
        a, b, motion(64, 64, 96, 64, identity_homography, shift(40), true, SpatialOmission::column, 1, 2, 2));
    require(!r.available && !r.source_domain_complete && r.ambiguous_source_pixels == 2560 &&
                r.unassigned_source_pixels == 512 && std::abs(r.ambiguous_source_area - 2520) < 1e-8 &&
                std::abs(r.unassigned_source_area - 504) < 1e-8,
            "Competing forward branches became a complete source domain");
}
void clipping() {
    const auto a = image(128, 64), b = image(80, 64);
    const Homography h{.5, 0, 4, 0, 1, 0, 0, 0, 1};
    const auto r = build_regional_canvas(a, b, motion(128, 64, 80, 64, h, h, true, SpatialOmission::column, 1, 2, 2));
    require(r.available && r.source_domain_complete && std::abs(r.source_area - 8001) < 1e-8 &&
                std::abs(r.assigned_source_area - 8001) < 1e-8 && r.ambiguous_source_area < 1e-8,
            "Subpixel target clipping area differs from independent rectangular arithmetic");
    double primary = 0, secondary = 0;
    for (const auto &f : r.footprints) {
        long double area = 0;
        for (std::size_t i = 0; i < f.source.size(); ++i) {
            const auto p = f.source[i], q = f.source[(i + 1) % f.source.size()];
            area += static_cast<long double>(p.x) * q.y - static_cast<long double>(p.y) * q.x;
        }
        if (f.component == 0)
            primary += double(std::abs(area) / 2);
        else
            secondary += double(std::abs(area) / 2);
    }
    require(std::abs(primary - 4536) < 1e-8 && std::abs(secondary - 3465) < 1e-8,
            "Clipping changed the analytically known source-side partition");
}
void projective() {
    const auto a = image(5, 5), b = image(3, 3);
    const Homography h0{1, 0, -2, 0, 1, -1, .05, 0, 1}, h1{1, 0, 2, 0, 1, 1, .05, 0, 1};
    const auto r = build_regional_canvas(a, b, motion(5, 5, 3, 3, h0, h1), {8000000, 1});
    require(r.available && r.origin_x == -2 && r.origin_y == -1 && r.width == 8 && r.height == 7,
            "Projective two-component union differs from independently known extrema");
    const auto decode = [](long double v) {
        v /= 255;
        return v <= .04045L ? v / 12.92L : std::pow((v + .055L) / 1.055L, 2.4L);
    };
    for (std::size_t y = 0; y < r.height; ++y)
        for (std::size_t x = 0; x < r.width; ++x) {
            const long double wx = static_cast<long double>(x) - 2, wy = static_cast<long double>(y) - 1;
            std::uint8_t bits = 0;
            std::vector<std::size_t> available;
            for (std::size_t component = 0; component < 3; ++component) {
                long double sx = wx, sy = wy;
                bool observed = wx >= 0 && wx <= 2 && wy >= 0 && wy <= 2;
                if (component < 2) {
                    const auto tx = component ? 2.L : -2.L, ty = component ? 1.L : -1.L;
                    sx = (wx - tx) / (1 - .05L * wx);
                    sy = wy * (1 + .05L * sx) - ty;
                    observed = sx >= 0 && sx <= 4 && sy >= 0 && sy <= 4 && (component ? sy >= 3.75L : sy < 3.75L);
                }
                const auto i = y * r.width + x;
                require(bool(r.layers[component].valid[i]) == observed,
                        "Projective branch coverage differs from independent analytic inverse");
                if (!observed)
                    continue;
                bits |= std::uint8_t(1U << component);
                available.push_back(component);
                const auto &input = component < 2 ? a : b;
                const auto x0 = std::size_t(std::floor(sx)), y0 = std::size_t(std::floor(sy));
                const auto u = sx - x0, v = sy - y0;
                for (std::size_t c = 0; c < 3; ++c) {
                    long double linear = 0;
                    for (std::size_t yy = 0; yy < 2; ++yy)
                        for (std::size_t xx = 0; xx < 2; ++xx)
                            linear += (xx ? u : 1 - u) * (yy ? v : 1 - v) *
                                      decode(input.pixels[3 * (std::min(y0 + yy, input.height - 1) * input.width +
                                                               std::min(x0 + xx, input.width - 1)) +
                                                          c]);
                    const auto encoded =
                        linear <= .0031308L ? 12.92L * linear : 1.055L * std::pow(linear, 1 / 2.4L) - .055L;
                    require(std::abs(int(r.layers[component].rgb.pixels[3 * i + c]) -
                                     int(std::llround(255 * encoded))) <= 1,
                            "Projective layer RGB differs from independent linear-light interpolation");
                }
            }
            const auto i = y * r.width + x;
            require(r.coverage_bits[i] == bits, "Combined availability mask lost an observed branch");
            require(r.source_index[i] == (available.empty() ? 255 : available[(x + y) % available.size()]),
                    "Checkerboard selected an unavailable or inconsistent layer");
        }
}
void invalid() {
    const auto a = image(), b = image();
    auto m = motion(64, 64, 64, 64);
    auto r = build_regional_canvas(a, b, m, {4, 32});
    require(!r.available && r.source_domain_complete && r.status == "rejected_full_canvas_budget" &&
                r.checkerboard.pixels.empty(),
            "Budget was satisfied by cropping or resizing");
    const auto too_wide = build_regional_canvas(a, b, motion(64, 64, 64, 64, shift(65536), shift(65536)));
    require(!too_wide.available && too_wide.width == 65600 && too_wide.height == 64 &&
                too_wide.width * too_wide.height < 8000000 && too_wide.status == "rejected_full_canvas_side_budget" &&
                too_wide.checkerboard.pixels.empty(),
            "A pixel-budget-compliant union exceeded the actual decoder side budget");
    m.inverse[0][2] = 4;
    r = build_regional_canvas(a, b, m);
    require(!r.available && r.status == "rejected_canvas_motion", "A forged inverse was used");
    m = motion(64, 64, 64, 64);
    m.forward[0] = {1, 0, 0, 0, 1, 0, -.1, 0, 1};
    r = build_regional_canvas(a, b, m);
    require(!r.available, "A pole inside the image became a finite union");
    auto broken = a;
    broken.pixels.pop_back();
    rejects([&] { (void)build_regional_canvas(broken, b, motion(64, 64, 64, 64)); });
    rejects([&] { (void)build_regional_canvas(a, b, motion(64, 64, 64, 64), {8000001, 32}); });
    rejects([&] { (void)build_regional_canvas(a, b, motion(64, 64, 64, 64), {8000000, 0}); });
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Expected regional canvas test name");
        const std::string_view n = argv[1];
        if (n == "translation")
            translation();
        else if (n == "collision")
            collision();
        else if (n == "gap")
            gap();
        else if (n == "corner")
            corner();
        else if (n == "target_complete")
            target_complete();
        else if (n == "target_missing")
            target_missing();
        else if (n == "target_ambiguous")
            target_ambiguous();
        else if (n == "clipping")
            clipping();
        else if (n == "projective")
            projective();
        else if (n == "invalid")
            invalid();
        else
            throw std::invalid_argument("Unknown regional canvas test");
        std::cout << "regional_canvas." << n << " passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
