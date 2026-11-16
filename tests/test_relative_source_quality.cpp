#include "panorama/filters.hpp"
#include "panorama/relative_source_quality.hpp"
#include "reference_quality.hpp"
#include <algorithm>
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
    require(caught, "Malformed registered quality evidence accepted");
}
FloatImage scene() {
    FloatImage result(96, 80);
    for (std::size_t y = 0; y < 80; ++y)
        for (std::size_t x = 0; x < 96; ++x)
            result.at(x, y) =
                float(.4 + .12 * std::sin(.21 * x) + .09 * std::cos(.17 * y) + .04 * std::sin(.1 * (x + y)));
    return result;
}
struct Fixture {
    FloatImage a = scene(), b = gaussian_blur(a, 1.4);
    std::vector<std::uint8_t> observed = std::vector<std::uint8_t>(96 * 80, 1),
                              clipped = std::vector<std::uint8_t>(96 * 80);
    SourceQualityMaps qa = analyze_source_quality(a, observed, clipped),
                      qb = analyze_source_quality(b, observed, clipped);
    std::vector<float> fa, fb;
    Fixture() {
        for (std::size_t p = 0; p < 96 * 80; ++p) {
            fa.push_back(qa.valid.pixels()[p] ? qa.score.pixels()[p] : -1);
            fb.push_back(qb.valid.pixels()[p] ? qb.score.pixels()[p] : -1);
        }
    }
    std::array<RegisteredQualitySource, 2> views() const {
        return {{{0, 0, 96, 80, a.pixels(), qa.noise_sigma.pixels(), fa, observed, 0},
                 {0, 0, 96, 80, b.pixels(), qb.noise_sigma.pixels(), fb, observed, 0}}};
    }
};
void oracle() {
    Fixture f;
    const auto sources = f.views();
    const auto actual = compare_registered_sources(sources);
    const auto plane = [](const FloatImage &image) {
        return reference::Plane{image.width(), image.height(),
                                std::vector<float>(image.pixels().begin(), image.pixels().end())};
    };
    const auto expected = reference::source_pair_quality(plane(f.a), plane(f.b), f.observed, plane(f.qa.noise_sigma),
                                                         plane(f.qb.noise_sigma));
    std::size_t compared = 0;
    double left = 0, right = 0;
    for (std::size_t p = 0; p < 96 * 80; ++p) {
        const bool known = f.fa[p] >= 0 && f.fb[p] >= 0 && expected[0].pixels[p] >= .97 && expected[1].pixels[p] >= -1;
        require((actual.loss[0][p] >= 0) == known && (actual.loss[1][p] >= 0) == known,
                "Pair quality availability differs from independent registered oracle");
        if (!known)
            continue;
        require(actual.comparisons[0][p] == 1 && actual.comparisons[1][p] == 1,
                "Relative quality lost its actual candidate-comparison count");
        const double na = f.qa.noise_sigma.pixels()[p], nb = f.qb.noise_sigma.pixels()[p];
        const auto da = expected[2].pixels[p], db = expected[3].pixels[p];
        const auto preference = (db - da + nb * nb - na * na) / (da + db + na * na + nb * nb + 5e-5);
        require(std::abs(actual.loss[0][p] - std::max(0., -preference)) < 1e-4 &&
                    std::abs(actual.loss[1][p] - std::max(0., preference)) < 1e-4,
                "Registered relative quality differs from independent blur/noise oracle");
        ++compared;
        left += actual.loss[0][p];
        right += actual.loss[1][p];
    }
    require(compared > 1000 && actual.compared_points == compared && actual.examined_pairs == 1 &&
                actual.examined_pixels == 96 * 80 && left < right,
            "Relative quality failed to prefer the sharp registered control");
    auto reversed = sources;
    std::swap(reversed[0], reversed[1]);
    const auto reverse = compare_registered_sources(reversed);
    require(actual.loss[0] == reverse.loss[1] && actual.loss[1] == reverse.loss[0],
            "Source order changed physical relative quality");
    std::cout << "independent compared points=" << compared << " loss sharp/blur=" << left / compared << '/'
              << right / compared << '\n';
}
void unknown() {
    Fixture f;
    auto sources = f.views();
    sources[1].x = 1000;
    auto result = compare_registered_sources(sources);
    require(!result.examined_pairs && !result.compared_points, "Non-overlapping observations were compared");
    for (const auto &loss : result.loss)
        require(std::all_of(loss.begin(), loss.end(), [](float v) { return v == -1; }),
                "Unknown quality was reported as zero loss");
    sources = f.views();
    f.observed[40 * 96 + 48] = 0;
    result = compare_registered_sources(sources);
    for (std::size_t y = 25; y <= 55; ++y)
        for (std::size_t x = 33; x <= 63; ++x)
            require(result.loss[0][y * 96 + x] == -1 && result.loss[1][y * 96 + x] == -1,
                    "Relative quality comparison filled a missing support window");
}
void null_model() {
    constexpr std::size_t width = 96, height = 80, area = width * height;
    auto a = scene();
    for (std::size_t y = 0; y < height; ++y)
        for (std::size_t x = 0; x < width; ++x)
            a.at(x, y) += float(.035 * std::cos(1.2 * x) * std::sin(1.1 * y));
    auto artifact = a;
    for (std::size_t y = 0; y < height; ++y)
        for (std::size_t x = 0; x < width; ++x)
            artifact.at(x, y) += float(.003 * ((x + y) % 2 ? -1 : 1));
    std::vector<float> noise(area, 0), focus(area, 1);
    std::vector<std::uint8_t> observed(area, 1);
    const auto compare = [&](const FloatImage &b) {
        return compare_registered_sources(std::array<RegisteredQualitySource, 2>{{
            {0, 0, width, height, a.pixels(), noise, focus, observed, 0},
            {0, 0, width, height, b.pixels(), noise, focus, observed, 0}}});
    };
    for (const auto &candidate : {a, artifact}) {
        const auto result = compare(candidate);
        require(result.compared_points > 1000, "Null-model control had no comparable source data");
        for (const auto &votes : result.better_than)
            require(std::all_of(votes.begin(), votes.end(), [](auto v) { return v == 0; }),
                    "A proxy difference was promoted to quality without an explanatory degradation model");
    }
    const auto blurred = compare(gaussian_blur(a, 1.4));
    require(std::count_if(blurred.better_than[0].begin(), blurred.better_than[0].end(), [](auto v) { return v != 0; }) > 1000,
            "Null-model guard erased a real explanatory blur improvement");
    std::vector<float> alleged_noise(area, .04F);
    const auto correlated = compare_registered_sources(std::array<RegisteredQualitySource, 2>{{
        {0, 0, width, height, a.pixels(), alleged_noise, focus, observed, 0},
        {0, 0, width, height, artifact.pixels(), noise, focus, observed, 0}}});
    for (const auto &votes : correlated.better_than)
        require(std::all_of(votes.begin(), votes.end(), [](auto v) { return v == 0; }),
                "A low-rank correlated artifact passed the independent-noise admission model");
    auto noisy = a;
    std::mt19937 random(91643);
    std::normal_distribution<float> normal(0, .04F);
    for (auto &v : noisy.pixels()) v += normal(random);
    const auto white = compare_registered_sources(std::array<RegisteredQualitySource, 2>{{
        {0, 0, width, height, a.pixels(), noise, focus, observed, 0},
        {0, 0, width, height, noisy.pixels(), alleged_noise, focus, observed, 0}}});
    require(std::count_if(white.better_than[0].begin(), white.better_than[0].end(), [](auto v) { return v != 0; }) > 500,
            "Whiteness admission erased an explanatory independent-noise improvement");
}
void shared_detail() {
    constexpr std::size_t width = 96, height = 80, area = width * height;
    auto clean = scene();
    for (std::size_t y = 0; y < height; ++y)
        for (std::size_t x = 0; x < width; ++x)
            clean.at(x, y) += float(.035 * std::cos(1.2 * x) * std::sin(1.1 * y));
    auto artifact = clean;
    for (std::size_t y = 0; y < height; ++y)
        for (std::size_t x = 0; x < width; ++x)
            artifact.at(x, y) += float(.01 * ((x + y) % 2 ? -1 : 1));
    const std::array<FloatImage, 3> images{clean, gaussian_blur(clean, 1.4), artifact};
    std::vector<float> noise(area), focus(area, 1);
    std::vector<std::uint8_t> observed(area, 1);
    std::array<RegisteredQualitySource, 3> sources;
    for (std::size_t f = 0; f < images.size(); ++f)
        sources[f] = {0, 0, width, height, images[f].pixels(), noise, focus, observed, 0};
    const auto actual = compare_registered_sources(sources);
    // Independent dense 2-D Gaussian and long-double window covariance. No
    // production convolution, summed-area table, cached means or risk values.
    std::array<long double, 9> kernel{};
    long double sum = 0;
    for (int x = -4; x <= 4; ++x) sum += kernel[x + 4] = std::exp(-x * x / (2.L * 1.2L * 1.2L));
    for (auto &v : kernel) v /= sum;
    std::size_t checked = 0;
    for (std::size_t y = 22; y <= 57; y += 7)
        for (std::size_t x = 22; x <= 71; x += 7) {
            const auto p = y * width + x;
            std::array<std::array<long double, 225>, 3> samples{};
            std::array<long double, 3> mean{}, variance{}, shared{};
            for (std::size_t f = 0; f < 3; ++f)
                for (int dy = -7; dy <= 7; ++dy)
                    for (int dx = -7; dx <= 7; ++dx) {
                        const auto xx = std::size_t(static_cast<int>(x) + dx), yy = std::size_t(static_cast<int>(y) + dy);
                        long double smooth = 0;
                        for (int ky = -4; ky <= 4; ++ky)
                            for (int kx = -4; kx <= 4; ++kx)
                                smooth += kernel[kx + 4] * kernel[ky + 4] * images[f].at(xx + kx, yy + ky);
                        const auto value = images[f].at(xx, yy) - smooth;
                        samples[f][std::size_t((dy + 7) * 15 + dx + 7)] = value;
                        mean[f] += value / 225;
                        variance[f] += value * value / 225;
                    }
            for (std::size_t f = 0; f < 3; ++f) variance[f] -= mean[f] * mean[f];
            for (std::size_t a = 0; a < 3; ++a)
                for (std::size_t b = a + 1; b < 3; ++b) {
                    long double covariance = -mean[a] * mean[b];
                    for (std::size_t k = 0; k < 225; ++k) covariance += samples[a][k] * samples[b][k] / 225;
                    shared[a] = std::max(shared[a], covariance);
                    shared[b] = std::max(shared[b], covariance);
                }
            for (std::size_t a = 0; a < 3; ++a) {
                require(actual.comparisons[a][p] == 2, "Shared-detail oracle point lacks the full observed comparison set");
                for (std::size_t b = 0; b < 3; ++b) if (a != b) {
                    const auto preference = (variance[b] - variance[a] + 2 * (shared[a] - shared[b])) /
                                            (variance[a] + variance[b] + 5e-5L);
                    require(bool(actual.better_than[a][p] & (1U << b)) == (preference > .05L),
                            "Shared-detail ranking differs from independent dense convolution/covariance oracle");
                    ++checked;
                }
            }
        }
    const std::array<std::size_t, 3> permutation{2, 0, 1};
    auto reordered = sources;
    for (std::size_t f = 0; f < 3; ++f) reordered[f] = sources[permutation[f]];
    const auto reverse = compare_registered_sources(reordered);
    for (std::size_t a = 0; a < 3; ++a)
        for (std::size_t b = 0; b < 3; ++b)
            for (std::size_t p = 0; p < area; ++p)
                require(bool(reverse.better_than[a][p] & (1U << b)) ==
                            bool(actual.better_than[permutation[a]][p] & (1U << permutation[b])),
                        "Input order changed physical shared-detail source ranking");
    require(checked > 200, "Shared-detail independent oracle was vacuous");
    std::cout << "Independent dense shared-detail decisions checked " << checked << "; permutation exact\n";
}
void invalid() {
    Fixture f;
    auto sources = f.views();
    sources[0].quantization_floor = -1;
    rejects([&] { compare_registered_sources(sources); });
    sources = f.views();
    sources[0].width = 8000001;
    rejects([&] { compare_registered_sources(sources); });
    sources = f.views();
    f.fa[0] = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { compare_registered_sources(sources); });
    f.fa[0] = -1;
    f.observed[0] = 2;
    rejects([&] { compare_registered_sources(sources); });
    f.observed[0] = 1;
    rejects([&] { compare_registered_sources(sources, SourceQualityWindow{.1, 1}); });
}
void support() {
    constexpr std::size_t width = 12, height = 10;
    std::vector<std::uint8_t> baseline(width * height), candidate = baseline;
    for (std::size_t y = 1; y <= 4; ++y)
        for (std::size_t x = 1; x <= 4; ++x)
            candidate[y * width + x] = 1;
    candidate[8 * width + 10] = 2;
    const auto r = enforce_quality_patch_support(width, height, baseline, candidate, 3);
    require(r.restored_pixels == 1 && r.retained_components == 1 && r.rejected_components == 1 &&
                candidate[8 * width + 10] == 0 && candidate[2 * width + 2] == 1,
            "Patch support removed a genuine coherent update or retained an isolated update");
    candidate[3 * width + 5] = 2; // Attached but lacks its own same-source measurement patch.
    const auto mixed = enforce_quality_patch_support(width, height, baseline, candidate, 3);
    require(mixed.restored_pixels == 1 && candidate[2 * width + 2] == 1 && candidate[3 * width + 5] == 0,
            "An unsupported neighbouring source discarded a supported same-source component");
    candidate.assign(width * height, 0);
    for (std::size_t x = 0; x < width; ++x)
        candidate[4 * width + x] = 1;
    const auto thin = enforce_quality_patch_support(width, height, baseline, candidate, 3);
    require(thin.restored_pixels == width, "Area alone certified a thin update without a full measurement footprint");
    for (std::size_t y = 1; y <= 4; ++y)
        for (std::size_t x = 1; x <= 4; ++x)
            candidate[y * width + x] = 1;
    const auto border = 3 * width + 4, small = 3 * width + 5;
    candidate[small] = 2;
    const QualityTransition safe = [&](auto p, auto q, auto a, auto b) {
        if (p > q) {
            std::swap(p, q);
            std::swap(a, b);
        }
        return !(p == border && q == small && a == 1 && b == 0);
    };
    const auto native = enforce_quality_patch_support(width, height, baseline, candidate, 3, safe);
    require(native.converged && native.restored_pixels == 2 && native.native_restored_pixels == 1 &&
                candidate[border] == 0 && candidate[small] == 0 &&
                std::count(candidate.begin(), candidate.end(), std::uint8_t(1)) == 15,
            "Native-safe rollback erased unrelated supported detail or retained an unsafe mixed boundary");
    candidate[border] = 1;
    rejects([&] { enforce_quality_patch_support(width, height, baseline, candidate, 3, safe); });
    candidate[border] = 0;
    rejects([&] { enforce_quality_patch_support(width, height, baseline, candidate, 2); });
    candidate[0] = 255;
    rejects([&] { enforce_quality_patch_support(width, height, baseline, candidate, 3); });
}
void support_oracle() {
    constexpr std::size_t width = 12, height = 10, area = width * height, side = 3;
    std::mt19937 random(72417);
    for (std::size_t trial = 0; trial < 200; ++trial) {
        std::vector<std::uint8_t> baseline(area), candidate(area);
        for (std::size_t y = 0; y < height; y += 3)
            for (std::size_t x = 0; x < width; x += 3) {
                const auto value = std::uint8_t(random() % 4);
                for (std::size_t yy = y; yy < std::min(height, y + 3); ++yy)
                    for (std::size_t xx = x; xx < std::min(width, x + 3); ++xx)
                        candidate[yy * width + xx] = value;
            }
        const auto original = candidate;
        auto expected = candidate;
        std::vector<std::uint8_t> seen(area);
        for (std::size_t seed = 0; seed < area; ++seed) {
            if (seen[seed] || !original[seed])
                continue;
            std::vector<std::size_t> group{seed};
            seen[seed] = 1;
            for (std::size_t at = 0; at < group.size(); ++at) {
                const auto p = group[at], x = p % width, y = p / width;
                for (std::size_t q = 0; q < area; ++q)
                    if (original[q] == original[p] && !seen[q] &&
                        (std::abs(static_cast<int>(q % width) - static_cast<int>(x)) +
                             std::abs(static_cast<int>(q / width) - static_cast<int>(y)) ==
                         1)) {
                        seen[q] = 1;
                        group.push_back(q);
                    }
            }
            std::uint16_t sources = 0, certified = 0;
            for (const auto p : group) {
                const auto value = original[p];
                sources |= std::uint16_t(1U << value);
                const auto x = p % width, y = p / width;
                if (x + side > width || y + side > height)
                    continue;
                bool full = true;
                for (std::size_t yy = y; yy < y + side; ++yy)
                    for (std::size_t xx = x; xx < x + side; ++xx)
                        full &= original[yy * width + xx] == value;
                if (full)
                    certified |= std::uint16_t(1U << value);
            }
            if (sources & ~certified)
                for (const auto p : group)
                    expected[p] = baseline[p];
        }
        enforce_quality_patch_support(width, height, baseline, candidate, side);
        require(candidate == expected,
                "Native patch-support guard differs from independent brute-force component/window oracle");
    }
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Supply relative source-quality test group");
        const std::string_view name(argv[1]);
        if (name == "oracle")
            oracle();
        else if (name == "unknown")
            unknown();
        else if (name == "null_model")
            null_model();
        else if (name == "shared_detail")
            shared_detail();
        else if (name == "invalid")
            invalid();
        else if (name == "support")
            support();
        else if (name == "support_oracle")
            support_oracle();
        else
            throw std::invalid_argument("Unknown relative quality test");
        std::cout << "PASS " << name << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
