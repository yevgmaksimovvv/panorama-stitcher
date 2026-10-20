#include "panorama/codecs.hpp"
#include "panorama/composition.hpp"
#include "panorama/filters.hpp"
#include "panorama/quality.hpp"
#include "panorama/source_quality_visualization.hpp"
#include "reference_quality.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>

namespace {
using namespace panorama;
void require(bool b, const char *m) {
    if (!b)
        throw std::runtime_error(m);
}
template <class F> void rejects(F f) {
    bool caught = false;
    try {
        f();
    } catch (const std::invalid_argument &) {
        caught = true;
    }
    require(caught, "Invalid source quality input accepted");
}
FloatImage scene(std::size_t w = 192, std::size_t h = 160) {
    FloatImage out(w, h);
    for (std::size_t y = 0; y < h; ++y)
        for (std::size_t x = 0; x < w; ++x)
            out.at(x, y) = static_cast<float>(.4 + .12 * std::sin(x * .21) + .09 * std::cos(y * .17) +
                                              .09 * ((x / 24 + y / 24) % 2));
    return out;
}
SourceQualityMaps quality(const FloatImage &f) {
    return analyze_source_quality(f, std::vector<std::uint8_t>(f.pixels().size(), 1),
                                  std::vector<std::uint8_t>(f.pixels().size()));
}
double mean(const FloatImage &f, std::size_t margin = 24) {
    double sum = 0;
    std::size_t n = 0;
    for (std::size_t y = margin; y + margin < f.height(); ++y)
        for (std::size_t x = margin; x + margin < f.width(); ++x) {
            sum += f.at(x, y);
            ++n;
        }
    return sum / n;
}
RgbImage rgb(const FloatImage &f) {
    RgbImage out{f.width(), f.height(), std::vector<std::uint8_t>(f.pixels().size() * 3)};
    for (std::size_t i = 0; i < f.pixels().size(); ++i)
        for (std::size_t k = 0; k < 3; ++k)
            out.pixels[3 * i + k] = static_cast<std::uint8_t>(std::lround(255 * linear_to_srgb(f.pixels()[i])));
    return out;
}
void noise() {
    FloatImage flat(512, 512, .4F);
    std::mt19937 rng(9271);
    std::normal_distribution<float> gaussian(0, .03F);
    auto noisy = flat;
    for (auto &v : noisy.pixels())
        v += gaussian(rng);
    const auto q = quality(noisy), blank = quality(flat);
    const double sigma = mean(q.noise_sigma);
    std::cout << "known_sigma=.03 estimated=" << sigma << '\n';
    require(std::abs(sigma - .03) < .003, "HH-MAD failed Gaussian sigma control");
    require(mean(blank.noise_sigma) == 0 && mean(blank.structure) < 1e-7 && mean(blank.score) == 0,
            "Constant invented detail or noise");
}
void structure() {
    const auto f = scene();
    auto noisy = f;
    std::mt19937 rng(512);
    std::normal_distribution<float> gaussian(0, .06F);
    for (auto &v : noisy.pixels())
        v = std::clamp(v + gaussian(rng), 0.F, 1.F);
    const auto clean = quality(f), blur = quality(gaussian_blur(f, 2.4)), noise_q = quality(noisy);
    const double a = mean(clean.score), b = mean(blur.score), c = mean(noise_q.score);
    std::cout << "score clean=" << a << " blur=" << b << " noise=" << c << '\n';
    require(a > b * 1.05 && a > c * 1.05, "Quality rewarded blur or random detail");
}
void canonical_window() {
    auto f = scene();
    std::mt19937 random(719204);
    std::normal_distribution<float> noise(0, .01F);
    for (auto &v : f.pixels())
        v += noise(random);
    const std::vector<std::uint8_t> observed(f.pixels().size(), 1), clipped(f.pixels().size());
    const auto original = analyze_source_quality(f, observed, clipped);
    const auto widened = analyze_source_quality_windowed(f, observed, clipped, {-1, 2});
    auto shifted = f;
    for (auto &v : shifted.pixels())
        v -= .8F;
    const auto signed_result = analyze_source_quality_windowed(shifted, observed, clipped, {-1, 1});
    std::size_t checked = 0;
    for (std::size_t i = 0; i < f.pixels().size(); ++i) {
        require(original.valid.pixels()[i] == widened.valid.pixels()[i] &&
                    original.valid.pixels()[i] == signed_result.valid.pixels()[i],
                "Common quality normalization changed measurement availability");
        if (!original.valid.pixels()[i])
            continue;
        ++checked;
        for (const auto *value : {&widened, &signed_result}) {
            require(std::abs(value->score.pixels()[i] - original.score.pixels()[i]) < .0005,
                    "A common affine window changed dimensionless source quality");
            require(std::abs(value->structure.pixels()[i] - original.structure.pixels()[i]) < .00001,
                    "Source structure was not returned in original canonical units");
            require(std::abs(value->noise_sigma.pixels()[i] - original.noise_sigma.pixels()[i]) < .00001,
                    "Source noise was not returned in original canonical units");
        }
    }
    require(checked > 1000, "Windowed quality control did not measure actual image support");
    rejects([&] { analyze_source_quality_windowed(shifted, observed, clipped, {0, 1}); });
    rejects([&] { analyze_source_quality_windowed(f, observed, clipped, {.1, 1}); });
    const auto all_clipped =
        analyze_source_quality_windowed(shifted, observed, std::vector<std::uint8_t>(observed.size(), 1), {-1, 1});
    for (std::size_t i = 0; i < observed.size(); ++i)
        require(all_clipped.valid.pixels()[i] == 0 && all_clipped.noise_sigma.pixels()[i] == -1,
                "Numeric range normalization invented information in natively clipped pixels");
}
void holes() {
    const auto f = scene(96, 80);
    std::vector<std::uint8_t> valid(96 * 80, 1), clipped(valid.size());
    valid[40 * 96 + 48] = 0;
    const auto q = analyze_source_quality(f, valid, clipped);
    for (std::size_t y = 28; y <= 52; ++y)
        for (std::size_t x = 36; x <= 60; ++x)
            require(q.valid.at(x, y) == 0, "Unobserved pixel leaked into quality support");
    std::fill(clipped.begin(), clipped.end(), 1);
    const auto white = analyze_source_quality(f, valid, clipped);
    require(white.clipped_fraction.at(48, 40) == 1 && white.noise_sigma.at(48, 40) == -1 && white.valid.at(48, 40) == 0,
            "Clipped-only block fabricated a noise estimate");
}
void composition() {
    const auto f = scene();
    auto noisy = f;
    std::mt19937 rng(512);
    std::normal_distribution<float> gaussian(0, .06F);
    for (auto &v : noisy.pixels())
        v = std::clamp(v + gaussian(rng), 0.F, 1.F);
    CompositionConfig c;
    c.region_aware = false;
    const auto clean = rgb(f), bad = rgb(noisy);
    const auto selected = compose_pair(clean, bad, identity_homography, c);
    c.quality_aware = false;
    const auto baseline = compose_pair(clean, bad, identity_homography, c);
    require(selected.quality_guidance && !baseline.quality_guidance, "Quality ablation not explicit");
    std::cout << "selected clean pixels=" << selected.source_pixels << " baseline=" << baseline.source_pixels << '\n';
    require(selected.source_pixels > selected.covered_pixels * .9 && selected.source_pixels > baseline.source_pixels,
            "Selection failed to use cleaner observations");
    require(selected.coverage.pixels == baseline.coverage.pixels && selected.covered_pixels == f.pixels().size(),
            "Quality discarded coverage");
}
void invalid() {
    const auto f = scene(32, 32);
    std::vector<std::uint8_t> v(32 * 32, 1), c(v.size());
    rejects([&] { (void)analyze_source_quality(f, {}, c); });
    v[5] = 2;
    rejects([&] { (void)analyze_source_quality(f, v, c); });
    v[5] = 1;
    auto bad = f;
    bad.pixels()[0] = NAN;
    rejects([&] { (void)analyze_source_quality(bad, v, c); });
    for (int mode = 0; mode < 4; ++mode) {
        SourceQualityConfig cfg;
        if (mode == 0)
            cfg.radius = 0;
        if (mode == 1)
            cfg.noise_block = 15;
        if (mode == 2)
            cfg.smoothing_sigma = INFINITY;
        if (mode == 3)
            cfg.minimum_structure = -1;
        rejects([&] { (void)analyze_source_quality(f, v, c, cfg); });
    }
}
void oracle() {
    for (const auto [w, h] : {std::pair{31U, 29U}, std::pair{64U, 48U}}) {
        auto f = scene(w, h);
        for (std::size_t i = 0; i < f.pixels().size(); ++i)
            f.pixels()[i] += static_cast<float>(.012 * std::sin(i * 1.9));
        std::vector<std::uint8_t> observed(w * h, 1), clipped(w * h);
        observed[(h / 2) * w + w / 2] = 0;
        clipped[7 * w + 7] = 1;
        const auto actual = analyze_source_quality(f, observed, clipped);
        const auto expected = reference::source_quality(
            {w, h, std::vector<float>(f.pixels().begin(), f.pixels().end())}, observed, clipped);
        const std::array fields{&actual.score, &actual.structure, &actual.noise_sigma, &actual.valid,
                                &actual.clipped_fraction};
        for (std::size_t k = 0; k < fields.size(); ++k)
            for (std::size_t i = 0; i < w * h; ++i)
                require(std::abs(fields[k]->pixels()[i] - expected[k].pixels[i]) < 5e-6,
                        "Independent source quality oracle differs");
    }
}
void comparison() {
    const auto a = scene(64, 64);
    auto b = gaussian_blur(a, 2.4);
    std::mt19937 random(127);
    std::normal_distribution<float> noise(0, .012F);
    for (auto &v : b.pixels())
        v += noise(random);
    const auto qa = quality(a), qb = quality(b);
    std::vector<std::uint8_t> observed(64 * 64, 1);
    const auto ab = compare_source_quality(a, b, observed, qa, qb), ba = compare_source_quality(b, a, observed, qb, qa),
               same = compare_source_quality(a, a, observed, qa, qa);
    const auto plane = [](const FloatImage &f) {
        return reference::Plane{f.width(), f.height(), std::vector<float>(f.pixels().begin(), f.pixels().end())};
    };
    const auto expected =
        reference::source_pair_quality(plane(a), plane(b), observed, plane(qa.noise_sigma), plane(qb.noise_sigma));
    const auto energies = compare_source_quality(a, b, observed, qa, qb, {}, 0, 0, true);
    require(!ab.residuals && energies.residuals, "Residual evidence allocation was not explicitly requested");
    std::size_t measured = 0;
    double largest = 0;
    for (std::size_t i = 0; i < 64 * 64; ++i) {
        require(ab.shape_correlation.pixels()[i] == ba.shape_correlation.pixels()[i], "Shape correlation asymmetric");
        if (ab.blur_preference.pixels()[i] >= -1) {
            ++measured;
            require(std::abs(ab.blur_preference.pixels()[i] + ba.blur_preference.pixels()[i]) < 1e-7,
                    "Directional blur comparison not antisymmetric");
        }
        if (same.shape_correlation.pixels()[i] >= -1)
            require(std::abs(same.shape_correlation.pixels()[i] - 1) < 1e-6, "Identical structure did not correlate");
        for (const auto [actual, truth] : {std::pair{ab.shape_correlation.pixels()[i], expected[0].pixels[i]},
                                           std::pair{ab.blur_preference.pixels()[i], expected[1].pixels[i]},
                                           std::pair{energies.residuals->reblur_a.pixels()[i], expected[2].pixels[i]},
                                           std::pair{energies.residuals->reblur_b.pixels()[i], expected[3].pixels[i]}})
            largest = std::max(largest, std::abs(double(actual) - truth));
    }
    std::cout << "pair oracle max error=" << largest << '\n';
    require(measured > 500 && largest < 1e-4, "Independent paired-quality oracle differs");
    observed[32 * 64 + 32] = 0;
    const auto hole = compare_source_quality(a, b, observed, qa, qb);
    require(hole.shape_correlation.at(32, 32) == -2 && hole.blur_preference.at(32, 32) == -2,
            "Pair comparison invented missing data");
    rejects([&] { (void)compare_source_quality(a, FloatImage(63, 64), observed, qa, qb); });
}
void displacement() {
    const auto a = scene(96, 80);
    auto shifted = a;
    for (std::size_t y = 0; y < 80; ++y)
        for (std::size_t x = 0; x < 96; ++x)
            shifted.at(x, y) = a.at(std::min(x + 9, std::size_t(95)), y);
    const auto qa = quality(a), qb = quality(shifted);
    const auto pair = compare_source_quality(a, shifted, std::vector<std::uint8_t>(96 * 80, 1), qa, qb);
    std::size_t measured = 0, contradicting = 0;
    for (auto v : pair.shape_correlation.pixels())
        if (v >= -1) {
            ++measured;
            contradicting += v < .9;
        }
    require(measured > 1000 && contradicting > measured / 2,
            "Displaced structure falsely considered consistently aligned");
}
void render() {
    CompositionConfig c;
    c.region_aware = false;
    const auto a = rgb(scene(64, 64));
    auto r = compose_pair(a, a, identity_homography, c);
    const auto view = source_quality_overlay(r);
    require(view.width == 64 && view.height == 64, "Source quality overlay size differs");
    r.quality_guidance->source.valid = FloatImage(63, 64);
    rejects([&] { (void)source_quality_overlay(r); });
}
void mapped_clipping() {
    FloatImage linear(192, 96);
    for (std::size_t y = 0; y < 96; ++y)
        for (std::size_t x = 0; x < 192; ++x)
            linear.at(x, y) = static_cast<float>(.02 + .88 * x / 191.);
    auto curved = linear;
    for (auto &v : curved.pixels())
        v = static_cast<float>(.03 + .8 * std::pow(v, 2.3));
    const auto a = rgb(linear), b = rgb(curved);
    CompositionConfig c;
    c.region_aware = false;
    const auto result = compose_pair(a, b, identity_homography, c);
    require(result.quality_guidance && result.quality_guidance->introduced_source_clipping_pixels > 100,
            "Clipping introduced by tone correction was not diagnosed");
    std::size_t lost = 0;
    for (std::size_t i = 0; i < linear.pixels().size(); ++i) {
        const double raw = srgb_to_linear(a.pixels[3 * i] / 255.), mapped = result.gain[0] * raw + result.bias[0];
        if (raw > 0 && mapped < 0) {
            ++lost;
            require(result.source_weight.pixels()[i] == 0,
                    "Tone-clipped source preferred over observed target shadows");
        }
    }
    require(lost > 100, "Mapped-clipping fixture did not exercise lost shadows");
}
void integration() {
    const auto clean = read_rgb8(std::filesystem::path(PANORAMA_SOURCE_DIR) / "data/real/coffee.png");
    auto blur = clean;
    for (std::size_t k = 0; k < 3; ++k) {
        FloatImage plane(clean.width, clean.height);
        for (std::size_t i = 0; i < plane.pixels().size(); ++i)
            plane.pixels()[i] = static_cast<float>(srgb_to_linear(clean.pixels[3 * i + k] / 255.));
        plane = gaussian_blur(plane, 2.4);
        for (std::size_t i = 0; i < plane.pixels().size(); ++i)
            blur.pixels[3 * i + k] = static_cast<std::uint8_t>(std::lround(255 * linear_to_srgb(plane.pixels()[i])));
    }
    auto a = clean, b = clean;
    for (std::size_t y = 0; y < clean.height; ++y)
        for (std::size_t x = 0; x < clean.width; ++x)
            for (std::size_t k = 0; k < 3; ++k) {
                const auto i = 3 * (y * clean.width + x) + k;
                if (x < clean.width / 2)
                    a.pixels[i] = blur.pixels[i];
                else
                    b.pixels[i] = blur.pixels[i];
            }
    CompositionConfig cfg;
    auto old = cfg;
    old.quality_aware = false;
    const auto baseline = compose_pair(a, b, identity_homography, old),
               current = compose_pair(a, b, identity_homography, cfg);
    require(current.region_guidance && current.quality_guidance, "Default integration omitted a module");
    const auto error = [&](const RgbImage &image) {
        double sum = 0;
        for (std::size_t i = 0; i < clean.pixels.size(); ++i) {
            const double d = (double(image.pixels[i]) - clean.pixels[i]) / 255.;
            sum += d * d;
        }
        return sum / clean.pixels.size();
    };
    const auto before = error(baseline.panorama), after = error(current.panorama);
    std::cout << "integrated regions+quality MSE " << before << " -> " << after
              << " repairs=" << current.quality_guidance->repair_rounds << '\n';
    require(after < before * .98, "Region protection defeated quality improvement in the default pipeline");
    require(current.coverage.pixels == baseline.coverage.pixels, "Integrated pipeline discarded observations");
    const auto &g = *current.region_guidance;
    std::vector<int> chosen(g.allowed.size(), -1);
    std::vector<std::size_t> area(g.allowed.size());
    std::size_t total = 0;
    for (std::size_t i = 0; i < g.groups.size(); ++i) {
        if (current.conflict_map.pixels[3 * i])
            require(current.source_weight.pixels()[i] == 0 || current.source_weight.pixels()[i] == 1,
                    "Integrated pipeline blended a conflict");
        if (const auto id = g.groups[i]) {
            ++total;
            ++area[id];
            const auto alpha = current.source_weight.pixels()[i];
            require(alpha == 0 || alpha == 1, "Protected domain blended");
            const int owner = alpha == 1 ? 1 : 2;
            if (chosen[id] < 0)
                chosen[id] = owner;
            require(chosen[id] == owner && (g.allowed[id] & owner), "Quality repair split a protected domain");
        }
    }
    require(total == g.protected_pixels, "Quality repair region pixel accounting differs");
    std::size_t groups = 0;
    for (const auto &m : g.associations)
        if (m.group) {
            ++groups;
            require(area[m.group] == m.domain_pixels, "Quality repair lost protected region pixels");
        }
    require(groups == g.protected_regions, "Quality repair region count differs");
    require(current.quality_guidance->repair_rounds <= 1 &&
                current.quality_guidance->selected_conflicting_edges == current.conflicting_seam_edges &&
                current.quality_guidance->selected_unexplained_edges <=
                    current.quality_guidance->baseline_unexplained_edges,
            "Integrated repair violated its declared safety/budget");
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc != 2)
            throw std::invalid_argument("Expected source quality test");
        const std::string_view n = argv[1];
        if (n == "noise")
            noise();
        else if (n == "structure")
            structure();
        else if (n == "canonical_window")
            canonical_window();
        else if (n == "holes")
            holes();
        else if (n == "composition")
            composition();
        else if (n == "invalid")
            invalid();
        else if (n == "oracle")
            oracle();
        else if (n == "comparison")
            comparison();
        else if (n == "displacement")
            displacement();
        else if (n == "render")
            render();
        else if (n == "mapped_clipping")
            mapped_clipping();
        else if (n == "integration")
            integration();
        else
            throw std::invalid_argument("Unknown source quality test");
        std::cout << "source_quality." << n << " passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
