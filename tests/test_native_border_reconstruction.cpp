#include "panorama/native_border_reconstruction.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
using namespace panorama;
namespace {
void require(bool v, const char *m) {
    if (!v)
        throw std::runtime_error(m);
}
template <class F> void rejects(F f) {
    bool rejected = false;
    try {
        f();
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "Invalid half-cell source request accepted");
}
std::array<double, 256> lut() {
    std::array<double, 256> r{};
    for (std::size_t i = 0; i < 256; ++i)
        r[i] = i / 255.;
    return r;
}
void ramp() {
    RgbImage image{17, 13, std::vector<std::uint8_t>(3 * 17 * 13)};
    for (std::size_t y = 0; y < 13; ++y)
        for (std::size_t x = 0; x < 17; ++x)
            for (unsigned c = 0; c < 3; ++c)
                image.pixels[3 * (y * 17 + x) + c] = std::uint8_t(60 + 2 * x + 3 * y + 11 * c);
    const auto table = lut();
    double maximum = 0, constant_error = 0;
    for (double y : {-.5, -.3, 0., 5.25, 12., 12.3, 12.5})
        for (double x : {-.5, -.2, 0., 6.75, 16., 16.25, 16.5}) {
            const auto linear = reconstruct_native_border(image, x, y, table,
                                                          NativeBorderReconstruction::monotone_linear),
                       constant = reconstruct_native_border(image, x, y, table,
                                                            NativeBorderReconstruction::constant_edge);
            for (unsigned c = 0; c < 3; ++c) {
                const auto truth = (60 + 2 * x + 3 * y + 11 * c) / 255.;
                maximum = std::max(maximum, std::abs(linear.linear_rgb[c] - truth));
                constant_error = std::max(constant_error, std::abs(constant.linear_rgb[c] - truth));
            }
        }
    require(maximum < 3e-16 && constant_error > 0.005,
            "Limited native border failed independent affine-radiance reproduction or was not exercised");
    std::cout << "Analytic affine RGB field maximum error limited/constant " << maximum << '/'
              << constant_error << '\n';
}
void bounds() {
    const auto table = lut();
    for (std::size_t width : {1U, 2U, 3U, 7U})
        for (std::size_t height : {1U, 2U, 3U, 5U}) {
            RgbImage image{width, height, std::vector<std::uint8_t>(3 * width * height)};
            for (std::size_t p = 0; p < image.pixels.size(); ++p)
                image.pixels[p] = std::uint8_t((p % 3 == 0) ? 0 : (p % 5 == 0) ? 255 : (p * 71) % 256);
            for (double y : {-.5, 0., double(height) - 1, double(height) - .5})
                for (double x : {-.5, 0., double(width) - 1, double(width) - .5}) {
                    const auto a = reconstruct_native_border(image, x, y, table,
                                                             NativeBorderReconstruction::monotone_linear);
                    for (auto v : a.linear_rgb)
                        require(v >= 0 && v <= 1,
                                "A native edge/corner produced negative radiance or a bright halo");
                }
            for (std::size_t y = 0; y < height; ++y)
                for (std::size_t x = 0; x < width; ++x) {
                    const auto a = reconstruct_native_border(image, x, y, table,
                                                             NativeBorderReconstruction::monotone_linear);
                    for (unsigned c = 0; c < 3; ++c)
                        require(a.linear_rgb[c] == table[image.pixels[3 * (y * width + x) + c]],
                                "Native sample centre changed");
                }
        }
    RgbImage white{2, 2, std::vector<std::uint8_t>(12, 255)};
    for (int y = 1; y < 20; ++y)
        for (int x = 1; x < 20; ++x) {
            const auto sample = reconstruct_native_border(white, x / 20., y / 20., table,
                                                          NativeBorderReconstruction::constant_edge);
            require(sample.native_clipped && std::ranges::all_of(sample.linear_rgb, [](double v) { return v == 1; }),
                    "Bilinear interpolation classified an already white footprint as newly clippable");
        }
}
void symmetry() {
    RgbImage image{7, 5, std::vector<std::uint8_t>(3 * 7 * 5)},
        transpose{5, 7, std::vector<std::uint8_t>(3 * 7 * 5)};
    for (std::size_t y = 0; y < 5; ++y)
        for (std::size_t x = 0; x < 7; ++x)
            for (unsigned c = 0; c < 3; ++c) {
                const auto v = std::uint8_t((x * x * 13 + y * 37 + x * y * 7 + c * 53) % 256);
                image.pixels[3 * (y * 7 + x) + c] = v;
                transpose.pixels[3 * (x * 5 + y) + c] = v;
            }
    const auto table = lut();
    for (double x : {-.49, 0.25, 5.8, 6.49})
        for (double y : {-.42, .7, 3.3, 4.4}) {
            const auto a = reconstruct_native_border(image, x, y, table,
                                                     NativeBorderReconstruction::monotone_linear),
                       b = reconstruct_native_border(transpose, y, x, table,
                                                     NativeBorderReconstruction::monotone_linear);
            for (unsigned c = 0; c < 3; ++c)
                require(std::abs(a.linear_rgb[c] - b.linear_rgb[c]) < 2e-16,
                        "Axis order changed native border colour");
        }
}
void invalid() {
    RgbImage image{3, 3, std::vector<std::uint8_t>(27, 100)};
    auto table = lut();
    rejects([&] {
        (void)reconstruct_native_border(image, -.5000001, 0, table,
                                        NativeBorderReconstruction::monotone_linear);
    });
    rejects([&] {
        (void)reconstruct_native_border(image, 0, std::numeric_limits<double>::infinity(), table,
                                        NativeBorderReconstruction::monotone_linear);
    });
    table[100] = -1;
    rejects([&] {
        (void)reconstruct_native_border(image, 0, 0, table, NativeBorderReconstruction::monotone_linear);
    });
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Supply border reconstruction test group");
        const std::string_view n(argv[1]);
        if (n == "ramp")
            ramp();
        else if (n == "bounds")
            bounds();
        else if (n == "symmetry")
            symmetry();
        else if (n == "invalid")
            invalid();
        else
            throw std::invalid_argument("Unknown reconstruction test");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
