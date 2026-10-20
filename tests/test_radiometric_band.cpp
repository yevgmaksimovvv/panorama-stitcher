#include "panorama/radiometric_band.hpp"
#include "reference_low_band.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string_view>

namespace {
using namespace panorama;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
template <class F> void rejects(F fn) {
    bool caught = false;
    try {
        fn();
    } catch (const std::invalid_argument &) {
        caught = true;
    }
    require(caught, "Invalid low-band evidence accepted");
}
void oracle() {
    constexpr std::size_t w = 47, h = 39, radius = 4;
    std::mt19937 random(720114);
    std::vector<BandColour> rgb(w * h);
    std::vector<std::uint8_t> observed(w * h, 1);
    observed[18 * w + 22] = 0;
    for (auto &pixel : rgb)
        for (auto &value : pixel)
            value = float(int(random() % 5000) - 2000) / 1700;
    const auto result = observed_box_band(w, h, rgb, observed, radius);
    std::vector<std::size_t> requests(w * h);
    for (std::size_t p = 0; p < requests.size(); ++p)
        requests[p] = p;
    const auto streaming = verification::reference_low_band(
        w, h, radius, requests, [&](std::size_t x, std::size_t y) -> std::optional<verification::BandReferenceColour> {
            if (!observed[y * w + x])
                return {};
            const auto &pixel = rgb[y * w + x];
            return verification::BandReferenceColour{pixel[0], pixel[1], pixel[2]};
        });
    std::size_t tested = 0;
    for (std::size_t y = 0; y < h; ++y)
        for (std::size_t x = 0; x < w; ++x) {
            bool valid = x >= radius && y >= radius && x + radius < w && y + radius < h;
            std::array<long double, 3> expected{};
            if (valid)
                for (std::size_t yy = y - radius; yy <= y + radius; ++yy)
                    for (std::size_t xx = x - radius; xx <= x + radius; ++xx) {
                        valid &= observed[yy * w + xx] != 0;
                        for (std::size_t c = 0; c < 3; ++c)
                            expected[c] += rgb[yy * w + xx][c] / 81.L;
                    }
            const auto p = y * w + x;
            require(result.valid[p] == valid, "Box band reflected an edge or filled an unobserved hole");
            require(streaming.contains(p) == valid, "Streaming reference differs from direct 2D support oracle");
            for (std::size_t c = 0; c < 3; ++c)
                require(valid ? std::abs(result.rgb[p][c] - expected[c]) < 1e-7L : result.rgb[p][c] == 0,
                        "Box band differs from independent direct long-double 2D oracle");
            if (valid)
                for (std::size_t c = 0; c < 3; ++c)
                    require(std::abs(streaming.at(p)[c] - expected[c]) < 1e-14L,
                            "Streaming long-double reference has a phase or normalization error");
            tested += valid;
        }
    require(tested > 1000, "Low-band oracle did not test real interior windows");
}
void detail() {
    constexpr std::size_t w = 80, h = 64, r = 8;
    std::vector<BandColour> primary(w * h), donor(w * h);
    std::vector<std::uint8_t> observed(w * h, 1);
    for (std::size_t y = 0; y < h; ++y)
        for (std::size_t x = 0; x < w; ++x)
            for (std::size_t c = 0; c < 3; ++c) {
                primary[y * w + x][c] = .2F + .015F * c + ((x + y) % 2 ? .04F : -.04F);
                donor[y * w + x][c] = .24F + .015F * c; // Different tone and no fine detail.
            }
    const auto a = observed_box_band(w, h, primary, observed, r), b = observed_box_band(w, h, donor, observed, r);
    std::vector<BandColour> reconstructed(w * h);
    for (std::size_t p = 0; p < primary.size(); ++p)
        if (a.valid[p]) {
            const std::array low{a.rgb[p], b.rgb[p]};
            reconstructed[p] = mix_low_bands(primary[p], a.rgb[p], low, std::array{.5F, .5F});
            const auto same = mix_low_bands(primary[p], a.rgb[p], std::span(&a.rgb[p], 1), std::array{1.F});
            require(same == primary[p], "Same-source band decomposition changed original floating detail");
        }
    for (std::size_t y = r; y + r < h; ++y)
        for (std::size_t x = r + 1; x + r < w; ++x) {
            const auto p = y * w + x;
            const double edge = std::abs(reconstructed[p][0] - reconstructed[p - 1][0]);
            require(edge > .079 && edge < .081, "Low-band blending averaged away the primary high-frequency detail");
            require(std::abs((reconstructed[p][0] + reconstructed[p - 1][0]) / 2 - .22) < .0002,
                    "Low-band blending did not reconcile the broad tone");
        }
    const BandColour negative{-.2F, 1.2F, .3F};
    require(mix_low_bands(negative, negative, std::span(&negative, 1), std::array{1.F}) == negative,
            "Band reconstruction clamped signed/out-of-unit colour");
}
void invalid() {
    std::vector<BandColour> rgb(100);
    std::vector<std::uint8_t> observed(100, 1);
    rejects([&] { observed_box_band(10, 10, rgb, observed, 0); });
    rejects([&] { observed_box_band(10, 10, rgb, observed, 65); });
    observed[0] = 2;
    rejects([&] { observed_box_band(10, 10, rgb, observed, 2); });
    observed[0] = 1;
    rgb[0][0] = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { observed_box_band(10, 10, rgb, observed, 2); });
    const BandColour zero{};
    rejects([&] { mix_low_bands(zero, zero, std::span(&zero, 1), std::array{.5F}); });
    rejects([&] { mix_low_bands(zero, zero, std::span(&zero, 1), std::array{-1.F}); });
    const BandColour huge{std::numeric_limits<float>::max(), 0, 0};
    const BandColour negative{-std::numeric_limits<float>::max(), 0, 0};
    rejects([&] { mix_low_bands(huge, negative, std::span(&huge, 1), std::array{1.F}); });
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Supply low-band test group");
        const std::string_view name(argv[1]);
        if (name == "oracle")
            oracle();
        else if (name == "detail")
            detail();
        else if (name == "invalid")
            invalid();
        else
            throw std::invalid_argument("Unknown low-band test");
        std::cout << "PASS " << name << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
