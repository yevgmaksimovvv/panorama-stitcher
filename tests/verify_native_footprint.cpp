#include "panorama/codecs.hpp"
#include "panorama/native_footprint.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace panorama;
using Matrix = std::array<long double, 4>;
void require(bool value, const char *message) { if (!value) throw std::runtime_error(message); }
// Independent response oracle: integrate the piecewise-linear reconstruction
// tent over a unit pixel aperture. No production polynomial/kernel weights,
// matrix inverse, tap bounds or convolution code enters the expected result.
long double response_integral(long double coordinate) {
    std::vector<long double> cuts{-.5L, .5L};
    for (auto v : {coordinate - 1, coordinate, coordinate + 1})
        if (v > -.5L && v < .5L) cuts.push_back(v);
    std::sort(cuts.begin(), cuts.end());
    long double sum = 0;
    for (std::size_t i = 1; i < cuts.size(); ++i) {
        const auto midpoint = (cuts[i - 1] + cuts[i]) / 2;
        sum += (cuts[i] - cuts[i - 1]) * std::max(0.L, 1 - std::abs(coordinate - midpoint));
    }
    return sum;
}
struct Tap { int x, y; long double weight; };
std::vector<Tap> reference_kernel(Matrix m) {
    std::vector<Tap> result;
    long double mass = 0;
    // Fixed generous oracle window, independent of production kernel bounds.
    for (int y = -32; y <= 32; ++y)
        for (int x = -32; x <= 32; ++x) {
            const auto weight = response_integral(m[0] * x + m[1] * y) *
                                response_integral(m[2] * x + m[3] * y);
            if (weight > 0) { result.push_back({x, y, weight}); mass += weight; }
        }
    require(mass > 0, "Independent aperture integral has no mass");
    for (auto &tap : result) tap.weight /= mass;
    return result;
}
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Expected one real photograph");
        const auto photo = read_rgb8(argv[1]);
        require(photo.width > 100 && photo.height > 100, "Real footprint control too small");
        double maximum = 0;
        std::size_t checked = 0;
        for (Matrix forward : {Matrix{.25L, 0, 0, .5L}, Matrix{1.2L, .4L, -.3L, .7L},
                               Matrix{.3L, -.2L, .15L, .7L}, Matrix{-1.3L, .1L, .2L, .8L}}) {
            const long double determinant = forward[0] * forward[3] - forward[1] * forward[2];
            const Matrix backward{forward[3] / determinant, -forward[1] / determinant,
                                  -forward[2] / determinant, forward[0] / determinant};
            const auto pair = make_native_footprints({double(forward[0]), double(forward[1]),
                                                     double(forward[2]), double(forward[3])});
            require(pair.available, "Finite oracle sampling metric refused");
            for (unsigned direction = 0; direction < 2; ++direction) {
                const auto expected_kernel = reference_kernel(direction ? backward : forward);
                const auto &actual_kernel = direction ? pair.target : pair.source;
                require(expected_kernel.size() == actual_kernel.taps.size(),
                        "Native filter omitted positive aperture-integral taps");
                for (unsigned channel = 0; channel < 3; ++channel) {
                    FloatImage raw(photo.width, photo.height);
                    for (std::size_t p = 0; p < raw.pixels().size(); ++p) {
                        const long double value = photo.pixels[3 * p + channel] / 255.L;
                        raw.pixels()[p] = float(value <= .04045L ? value / 12.92L
                            : std::pow((value + .055L) / 1.055L, 2.4L));
                    }
                    const auto ox = photo.width / 2, oy = photo.height / 2;
                    const auto actual = filter_native_region(raw, actual_kernel,
                        {double(ox) + .25, double(oy) + .5}, {double(ox + 16) + .75, double(oy + 12) + .25});
                    require(actual.region && actual.region->origin.x == ox && actual.region->origin.y == oy &&
                                actual.region->image.width() == 18 && actual.region->image.height() == 14,
                            "Native filter ROI lost the independently requested bilinear support");
                    for (std::size_t y = 0; y < 14; ++y)
                        for (std::size_t x = 0; x < 18; ++x) {
                            long double expected = 0;
                            for (const auto &tap : expected_kernel)
                                expected += tap.weight * raw.at(std::size_t(int(ox + x) + tap.x),
                                                                 std::size_t(int(oy + y) + tap.y));
                            maximum = std::max(maximum, double(std::abs(actual.region->image.at(x, y) - expected)));
                            ++checked;
                        }
                }
            }
        }
        require(maximum < 1e-7, "Native real-RGB filter differs from independent aperture integration");
        std::cout << "Independent aperture-integral oracle: " << checked
                  << " real-photo channel samples, max float error " << maximum << '\n';
    } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
