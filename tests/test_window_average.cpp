#include "panorama/detail/window_average.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

int main() {
    try {
        std::mt19937 rng(701238);
        for (std::size_t trial = 0; trial < 300; ++trial) {
            const auto w = std::size_t(1 + rng() % 43), h = std::size_t(1 + rng() % 37);
            const auto radius = trial % 17 ? std::size_t(rng() % 60) : std::numeric_limits<std::size_t>::max();
            std::vector<int> values(w * h);
            for (auto &v : values)
                v = int(rng() % 151) - 75;
            const auto actual = panorama::detail::local_average(w, h, radius, [&](auto p) { return values[p]; });
            for (std::size_t y = 0; y < h; ++y)
                for (std::size_t x = 0; x < w; ++x) {
                    long double sum = 0;
                    std::size_t count = 0;
                    for (std::size_t yy = 0; yy < h; ++yy)
                        for (std::size_t xx = 0; xx < w; ++xx)
                            if ((xx > x ? xx - x : x - xx) <= radius && (yy > y ? yy - y : y - yy) <= radius) {
                                sum += values[yy * w + xx];
                                ++count;
                            }
                    if (std::abs(actual[y * w + x] - sum / count) > 1e-12L)
                        throw std::runtime_error("Window integral differs from independent included-pixel oracle");
                }
        }
        bool refused = false;
        try {
            panorama::detail::local_average(0, 1, 1, [](auto) { return 1.; });
        } catch (const std::invalid_argument &) {
            refused = true;
        }
        if (!refused)
            throw std::runtime_error("Zero window extent accepted");
        std::cout << "PASS independent window average oracle\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
