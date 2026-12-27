#include "panorama/codecs.hpp"
#include "panorama/composition.hpp"
#include "panorama/filters.hpp"
#include "reference_geometry.hpp"
#include "reference_quality.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace {
using namespace panorama;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
RgbImage fixture() {
    const auto path = std::filesystem::path(PANORAMA_SOURCE_DIR) / "data/real/coffee.png";
    require(verification::file_sha256(path) == PANORAMA_COFFEE_SHA, "Coffee fixture differs from the pinned source");
    return read_rgb8(path);
}
RgbImage crop(const RgbImage &a, std::size_t offset, double contrast) {
    RgbImage b{480, a.height, std::vector<std::uint8_t>(480 * a.height * 3)};
    for (std::size_t y = 0; y < a.height; ++y)
        for (std::size_t x = 0; x < 480; ++x)
            for (std::size_t c = 0; c < 3; ++c) {
                const auto v = srgb_to_linear(a.pixels[3 * (y * a.width + x + offset) + c] / 255.);
                b.pixels[3 * (y * 480 + x) + c] =
                    static_cast<std::uint8_t>(std::lround(255 * linear_to_srgb(.24 + contrast * (v - .24))));
            }
    return b;
}
double mse(const RgbImage &actual, const RgbImage &clean, std::size_t x0, std::size_t x1) {
    require(actual.width == clean.width && actual.height == clean.height, "Controlled canvas differs from clean truth");
    long double sum = 0;
    for (std::size_t y = 0; y < clean.height; ++y)
        for (std::size_t x = x0; x < x1; ++x)
            for (std::size_t c = 0; c < 3; ++c) {
                const auto i = 3 * (y * clean.width + x) + c;
                const long double delta = (int(actual.pixels[i]) - int(clean.pixels[i])) / 255.L;
                sum += delta * delta;
            }
    return double(sum / ((x1 - x0) * clean.height * 3));
}
void oracle(const RgbImage &a, const RgbImage &b, const Homography &h, const PairComposition &r) {
    const reference::Plane alpha{r.source_weight.width(), r.source_weight.height(),
                                 std::vector<float>(r.source_weight.pixels().begin(), r.source_weight.pixels().end())};
    const auto ref =
        reference::composite_oracle(a.pixels, a.width, a.height, b.pixels, b.width, b.height, h, r.gain, r.bias, alpha,
                                    r.highlight_endpoint, r.highlight_samples, r.target_gain, r.target_bias);
    require(ref.width == r.panorama.width && ref.height == r.panorama.height && ref.origin_x == r.origin_x &&
                ref.origin_y == r.origin_y,
            "Both-view provenance has a different projected canvas");
    std::size_t covered = 0;
    int error = 0;
    for (std::size_t i = 0; i < ref.valid.size(); ++i) {
        covered += ref.valid[i] != 0;
        for (std::size_t c = 0; c < 3; ++c) {
            require(r.coverage.pixels[3 * i + c] == (ref.valid[i] ? 255 : 0), "Coverage was invented or cropped");
            error = std::max(error, std::abs(int(ref.rgb[3 * i + c]) - int(r.panorama.pixels[3 * i + c])));
        }
        if (r.conflict_map.pixels[3 * i])
            require(alpha.pixels[i] == 0 || alpha.pixels[i] == 1, "Photometric repair blended a conflict");
    }
    require(error <= 1 && covered == r.covered_pixels, "RGB cannot be reconstructed from BOTH original views and maps");
    if (r.quantization_floor) {
        std::size_t warned = 0;
        for (std::size_t i = 0; i < ref.valid.size(); ++i) {
            const double expected = ref.valid[i] ? alpha.pixels[i] * r.radiometry.source_quantization_floor +
                                                       (1 - alpha.pixels[i]) * r.radiometry.target_quantization_floor
                                                 : -1;
            const auto actual = r.quantization_floor->pixels()[i];
            require(std::abs(actual - expected) < 1e-8, "Quantization map disagrees with explicit source contribution");
            warned += actual > .02F;
        }
        require(warned == r.amplified_quantization_pixels, "Quantization warning count hides observed coverage");
    }
}
void low_contrast(bool reversed) {
    const auto clean = fixture(), good = crop(clean, 0, 1), weak = crop(clean, 120, .03);
    const auto &a = reversed ? weak : good, &b = reversed ? good : weak;
    const Homography h{1, 0, reversed ? 120. : -120., 0, 1, 0, 0, 0, 1};
    const auto result = compose_pair(a, b, h);
    CompositionConfig legacy;
    legacy.adaptive_photometry = false;
    const auto before = compose_pair(a, b, h, legacy);
    require(result.radiometry.allow_render && result.radiometry.examined &&
                result.radiometry.reference == (reversed ? "target" : "source"),
            "The strong RGB observation was not confirmed as reference");
    require(result.covered_pixels == 240000 && result.source_only == 48000 && result.target_only == 48000,
            "Photometry hid weak unique coverage");
    require(result.quantization_floor && result.amplified_quantization_pixels >= 48000,
            "Weak unique observations disappeared from the uncertainty map");
    require(mse(result.panorama, clean, 0, 120) == 0, "Good unique RGB samples were changed");
    const double after_error = mse(result.panorama, clean, 120, 480),
                 before_error = mse(before.panorama, clean, 120, 480);
    require(after_error < .005 && after_error < .1 * before_error,
            "Overlap colour fidelity did not materially improve");
    require((reversed ? result.radiometry.source_quantization_floor : result.radiometry.target_quantization_floor) >
                .02,
            "Amplified weak-view quantization was hidden");
    require(result.introduced_source_clipping == 0 || reversed, "Identity good source introduced clipping");
    require(result.introduced_target_clipping == 0 || !reversed, "Identity good target introduced clipping");
    oracle(a, b, h, result);
    std::cout << (reversed ? "reversed" : "direct") << " overlap MSE " << before_error << " -> " << after_error << '\n';
}
void ordinary() {
    const auto a = crop(fixture(), 0, 1);
    auto b = a;
    for (auto &v : b.pixels)
        v = static_cast<std::uint8_t>(std::lround(255 * linear_to_srgb(.6 * srgb_to_linear(v / 255.) + .04)));
    const auto out = compose_pair(a, b, identity_homography);
    CompositionConfig old;
    old.adaptive_photometry = false;
    const auto before = compose_pair(a, b, identity_homography, old);
    require(!out.radiometry.examined && out.radiometry.allow_render && out.panorama.pixels == before.panorama.pixels,
            "Ordinary bounded exposure path was unnecessarily changed");
    for (std::size_t c = 0; c < 3; ++c)
        require(std::abs(out.gain[c] - .6) < .015 && std::abs(out.bias[c] - .04) < .006 && out.target_gain[c] == 1 &&
                    out.target_bias[c] == 0,
                "Ordinary known exposure fit was not retained");
    oracle(a, b, identity_homography, out);
}
void boundary() {
    const auto a = crop(fixture(), 0, 1);
    auto b = a;
    for (auto &v : b.pixels)
        v = static_cast<std::uint8_t>(std::lround(255 * linear_to_srgb(.25 * srgb_to_linear(v / 255.) + .1)));
    const auto out = compose_pair(a, b, identity_homography);
    CompositionConfig old;
    old.adaptive_photometry = false;
    const auto before = compose_pair(a, b, identity_homography, old);
    require(out.radiometry.examined && out.radiometry.allow_render &&
                out.radiometry.status == "validated_bounded_target" && out.panorama.pixels == before.panorama.pixels &&
                !out.quantization_floor,
            "A valid fit on the old boundary was rejected or treated as a quantified affine-only correction");
    oracle(a, b, identity_homography, out);
}
void offset() {
    const auto a = crop(fixture(), 0, 1);
    auto b = a;
    for (auto &v : b.pixels)
        v = static_cast<std::uint8_t>(std::lround(255 * linear_to_srgb(.3 * srgb_to_linear(v / 255.) + .24)));
    const auto out = compose_pair(a, b, identity_homography);
    require(out.radiometry.examined && out.radiometry.allow_render,
            "A supported offset outside old bounds was refused");
    for (std::size_t c = 0; c < 3; ++c)
        for (const auto value : {.1, .5, .9})
            require(std::abs(out.gain[c] * value + out.bias[c] -
                             (out.target_gain[c] * (.3 * value + .24) + out.target_bias[c])) < .02,
                    "Valid affine offset was clipped instead of mapped consistently");
    oracle(a, b, identity_homography, out);
}
void refusal() {
    const auto a = crop(fixture(), 0, 1);
    auto b = a;
    std::fill(b.pixels.begin(), b.pixels.end(), 137);
    const auto out = compose_pair(a, b, identity_homography);
    require(out.radiometry.examined && !out.radiometry.allow_render && out.radiometry.reference == "none",
            "A constant weak observation became a supported inverse radiometric relation");
    bool publication_refused = false;
    try {
        (void)renderable_panorama(out);
    } catch (const std::logic_error &) {
        publication_refused = true;
    }
    require(publication_refused, "Diagnostic composition escaped through the final-panorama accessor");
    for (std::size_t c = 0; c < 3; ++c)
        require(out.gain[c] == 1 && out.bias[c] == 0 && out.target_gain[c] == 1 && out.target_bias[c] == 0,
                "Unsupported photometry applied a clamped pseudo-fit to the diagnostic view");
    oracle(a, b, identity_homography, out);
}
void channel_eligibility() {
    constexpr std::size_t width = 160, height = 128;
    RgbImage a{width, height, std::vector<std::uint8_t>(3 * width * height)}, b = a;
    for (std::size_t y = 0; y < height; ++y)
        for (std::size_t x = 0; x < width; ++x)
            for (std::size_t c = 0; c < 3; ++c) {
                const auto p = 3 * (y * width + x) + c;
                if (!c) {
                    a.pixels[p] = b.pixels[p] = 255;
                    continue;
                }
                const auto value =
                    c == 1 ? .25 + .15 * std::sin(.13 * x) : .3 + .1 * std::cos(.17 * y) + .03 * std::sin(.11 * x);
                a.pixels[p] = std::uint8_t(std::lround(255 * linear_to_srgb(value)));
                const auto decoded = srgb_to_linear(a.pixels[p] / 255.);
                b.pixels[p] = std::uint8_t(std::lround(255 * linear_to_srgb(.8 * decoded + .04)));
            }
    CompositionMapping mapping;
    mapping.width = width;
    mapping.height = height;
    mapping.world_to_source = [](Point2d p) { return std::optional{p}; };
    mapping.require_photometric_validation = true;
    mapping.photometric_patch_radius = 3;
    CompositionConfig config;
    config.region_aware = config.quality_aware = false;
    const auto result = compose_mapped_pair(a, b, mapping, config);
    const auto &evidence = result.radiometry;
    require(!evidence.allow_render && !evidence.channels[0].supported && evidence.channels[1].supported &&
                evidence.channels[2].supported && evidence.observations.size() > 500,
            "One clipped channel removed unrelated native colour data or manufactured a complete colour calibration");
    std::size_t measured = 0;
    for (const auto &s : evidence.observations) {
        const auto x = s.pixel % width, y = s.pixel / width;
        require(s.validation == ((x / 32 + y / 32) % 4 == 0),
                "Channel policy changed the fixed native validation split");
        std::uint8_t mask = 7;
        for (std::size_t c = 0; c < 3; ++c) {
            long double mean_a = 0, mean_b = 0;
            for (std::size_t yy = y - 3; yy <= y + 3; ++yy)
                for (std::size_t xx = x - 3; xx <= x + 3; ++xx) {
                    const auto decode = [](unsigned code) {
                        const auto v = code / 255.L;
                        return v <= .04045L ? v / 12.92L : std::pow((v + .055L) / 1.055L, 2.4L);
                    };
                    const auto va = decode(a.pixels[3 * (yy * width + xx) + c]),
                               vb = decode(b.pixels[3 * (yy * width + xx) + c]);
                    mean_a += va / 49;
                    mean_b += vb / 49;
                    if (va < .01 || va > .99 || vb < .01 || vb > .99)
                        mask &= std::uint8_t(~(1U << c));
                }
            require(std::abs(mean_a - s.source[c]) < 1e-7L && std::abs(mean_b - s.target[c]) < 1e-7L,
                    "Per-channel means differ from independent direct original-RGB oracle");
        }
        require(s.valid_channels == mask && mask == 6, "Native clipping validity crossed colour-channel boundaries");
        ++measured;
    }
    require(evidence.channels[0].source_residuals.size() == measured &&
                std::all_of(evidence.channels[0].source_residuals.begin(), evidence.channels[0].source_residuals.end(),
                            [](auto v) { return v == -1; }),
            "Unusable native channel was reported as a zero-residual measurement");
    config.joint_rgb_photometry = true;
    const auto joint = compose_mapped_pair(a, b, mapping, config);
    require(joint.radiometry.observations.size() == measured && !joint.radiometry.channels[1].supported &&
                !joint.radiometry.channels[2].supported && joint.radiometry.channels[1].training == 0,
            "Legacy joint-RGB ablation did not retain all measured means or expose lost valid channels");
    mapping.photometric_patch_radius = 0;
    config.joint_rgb_photometry = false;
    const auto raw = compose_mapped_pair(a, b, mapping, config);
    require(!raw.radiometry.allow_render && raw.radiometry.channels[1].supported &&
                raw.radiometry.channels[2].supported && raw.radiometry.observations.size() == width * height / 16,
            "Single-pixel channel eligibility changed retained data or manufactured complete colour support");
    for (const auto &samples : {std::cref(raw.radiometry.observations), std::cref(raw.radiometry.all_raw_observations)})
        for (const auto &s : samples.get())
            require(s.valid_channels == 6 && s.range_channels == 6 && s.source[0] == 1 && s.target[0] == 1,
                    "Single-pixel eligibility marks native-clipped values as usable or discards their actual RGB");
    for (std::size_t c = 0; c < 3; ++c) {
        std::vector<radiometry::Sample> unmasked;
        for (const auto &s : raw.radiometry.observations)
            unmasked.push_back({s.source[c], s.target[c], s.validation});
        const auto before = radiometry::fit_relation(unmasked);
        const auto &after = raw.radiometry.channels[c];
        require(before.training == after.training && before.validation == after.validation &&
                    before.proposed_gain == after.proposed_gain && before.proposed_bias == after.proposed_bias &&
                    before.source_residuals == after.source_residuals &&
                    before.target_residuals == after.target_residuals,
                "Explicit raw eligibility changed the existing range-qualified fit or its retained residual indexing");
    }
    std::cout << "independent native channel windows=" << measured
              << " eligible G/B training=" << evidence.channels[1].training << '/' << evidence.channels[2].training
              << '\n';
}
void local_shape() {
    constexpr std::size_t width = 160, height = 128;
    RgbImage a{width, height, std::vector<std::uint8_t>(3 * width * height)}, b = a;
    for (std::size_t y = 0; y < height; ++y)
        for (std::size_t x = 0; x < width; ++x)
            for (std::size_t c = 0; c < 3; ++c) {
                const auto p = 3 * (y * width + x) + c;
                const auto value =
                    .4 + .14 * std::sin(.31 * x + .19 * y + .4 * c) + .12 * std::cos(.17 * x - .27 * y - .2 * c);
                a.pixels[p] = std::uint8_t(std::lround(255 * linear_to_srgb(value)));
                b.pixels[p] =
                    std::uint8_t(std::lround(255 * linear_to_srgb(.8 * srgb_to_linear(a.pixels[p] / 255.) + .04)));
            }
    CompositionMapping mapping;
    mapping.width = width;
    mapping.height = height;
    mapping.world_to_source = [](Point2d p) { return std::optional{p}; };
    mapping.require_photometric_validation = mapping.require_photometric_shape = true;
    mapping.photometric_patch_radius = 3;
    CompositionConfig config;
    config.region_aware = config.quality_aware = false;
    const auto good = compose_mapped_pair(a, b, mapping, config);
    require(good.radiometry.allow_render && good.radiometry.local_shape_checked,
            "A true registered affine colour relation failed pre-fit local shape qualification");
    std::size_t checked = 0;
    for (const auto &s : good.radiometry.observations) {
        const auto x = s.pixel % width, y = s.pixel / width;
        for (std::size_t c = 0; c < 3; ++c) {
            long double ma = 0, mb = 0, aa = 0, bb = 0, ab = 0;
            for (std::size_t yy = y - 3; yy <= y + 3; ++yy)
                for (std::size_t xx = x - 3; xx <= x + 3; ++xx) {
                    const auto decode = [](unsigned code) {
                        const auto v = code / 255.L;
                        return v <= .04045L ? v / 12.92L : std::pow((v + .055L) / 1.055L, 2.4L);
                    };
                    const auto va = decode(a.pixels[3 * (yy * width + xx) + c]),
                               vb = decode(b.pixels[3 * (yy * width + xx) + c]);
                    ma += va / 49;
                    mb += vb / 49;
                    aa += va * va / 49;
                    bb += vb * vb / 49;
                    ab += va * vb / 49;
                }
            const auto va = aa - ma * ma, vb = bb - mb * mb;
            const auto corr =
                va >= 1e-5L && vb >= 1e-5L ? std::clamp((ab - ma * mb) / std::sqrt(va * vb), -1.L, 1.L) : -2.L;
            require(std::abs(corr - s.shape_correlation[c]) < 1e-5L &&
                        bool(s.valid_channels & (1U << c)) ==
                            (bool(s.range_channels & (1U << c)) && (s.validation || corr >= .97L)),
                    "Pre-fit shape mask differs from independent original-RGB covariance oracle");
            ++checked;
        }
    }
    require(checked > 1000, "Local photometry shape control was vacuous");
    // Corrupt ONLY held-out cells; no training footprint crosses a 32-pixel cell.
    for (std::size_t y = 0; y < height; ++y)
        for (std::size_t x = 0; x < width; ++x)
            for (std::size_t c = 0; c < 3; ++c) {
                const auto p = 3 * (y * width + x) + c;
                auto value = .8 * srgb_to_linear(a.pixels[p] / 255.) + .04;
                if ((x / 32 + y / 32) % 4 == 0 && (x / 32) % 2 == 0)
                    value = 1 - value;
                b.pixels[p] = std::uint8_t(std::lround(255 * linear_to_srgb(value)));
            }
    const auto heldout_corruption = compose_mapped_pair(a, b, mapping, config);
    require(!heldout_corruption.radiometry.allow_render &&
                heldout_corruption.radiometry.observations.size() == good.radiometry.observations.size(),
            "Local shape qualification erased a held-out contradiction or allowed its rendering");
    std::size_t bad_shape_validation = 0;
    for (const auto &s : heldout_corruption.radiometry.observations)
        if (s.validation) {
            require(s.valid_channels == s.range_channels, "Local shape qualification filtered held-out observations");
            for (std::size_t c = 0; c < 3; ++c)
                bad_shape_validation += bool(s.range_channels & (1U << c)) && s.shape_correlation[c] < .97;
        }
    require(bad_shape_validation > 100, "Held-out local shape contradiction control was vacuous");
    for (std::size_t c = 0; c < 3; ++c) {
        const auto &before = good.radiometry.channels[c], &after = heldout_corruption.radiometry.channels[c];
        require(std::abs(before.gain - after.gain) < 1e-12 && std::abs(before.bias - after.bias) < 1e-12,
                "Held-out corruption contaminated response parameter fitting");
    }
    for (std::size_t y = 0; y < height; ++y)
        for (std::size_t x = 0; x < width; ++x)
            for (std::size_t c = 0; c < 3; ++c) {
                const auto p = 3 * (y * width + x) + c;
                const auto gain = x < width / 2 ? .3 : .9;
                b.pixels[p] =
                    std::uint8_t(std::lround(255 * linear_to_srgb(gain * srgb_to_linear(a.pixels[p] / 255.) + .04)));
            }
    const auto contradictory = compose_mapped_pair(a, b, mapping, config);
    require(!contradictory.radiometry.allow_render &&
                contradictory.radiometry.observations.size() == good.radiometry.observations.size(),
            "Shape qualification hid a spatial colour contradiction or erased observed windows");
    config.adaptive_photometry = false;
    const auto disabled = compose_mapped_pair(a, b, mapping, config);
    require(!disabled.radiometry.allow_render, "An ablation bypassed mandatory mapped photometric validation");
    std::cout << "independent local colour-shape channels=" << checked << '\n';
}
void uncertainty() {
    FloatImage a(96, 96);
    for (std::size_t y = 0; y < 96; ++y)
        for (std::size_t x = 0; x < 96; ++x)
            a.at(x, y) = static_cast<float>(.4 + .1 * std::sin(.2 * x + .3 * y));
    const std::vector<std::uint8_t> observed(96 * 96, 1), clipped(96 * 96);
    const auto b = gaussian_blur(a, 1.8);
    auto qa = analyze_source_quality(a, observed, clipped), qb = analyze_source_quality(b, observed, clipped);
    const auto original = std::vector<float>(qa.noise_sigma.pixels().begin(), qa.noise_sigma.pixels().end());
    const auto actual = compare_source_quality(a, b, observed, qa, qb, {}, .002, .004);
    const auto plane = [](const FloatImage &image) {
        return reference::Plane{image.width(), image.height(),
                                std::vector<float>(image.pixels().begin(), image.pixels().end())};
    };
    auto noise_a = plane(qa.noise_sigma), noise_b = plane(qb.noise_sigma);
    for (auto &v : noise_a.pixels)
        if (v >= 0)
            v = std::max(v, .002F);
    for (auto &v : noise_b.pixels)
        if (v >= 0)
            v = std::max(v, .004F);
    const auto expected = reference::source_pair_quality(plane(a), plane(b), observed, noise_a, noise_b);
    for (std::size_t i = 0; i < observed.size(); ++i)
        require(std::abs(actual.shape_correlation.pixels()[i] - expected[0].pixels[i]) < 1e-4 &&
                    std::abs(actual.blur_preference.pixels()[i] - expected[1].pixels[i]) < 1e-4,
                "Propagated variance differs from independent dense-kernel oracle");
    require(std::equal(original.begin(), original.end(), qa.noise_sigma.pixels().begin()),
            "Propagated uncertainty overwrote the measured noise map");
    for (auto &v : qa.noise_sigma.pixels())
        v = -1;
    const auto missing = compare_source_quality(a, a, observed, qa, qb, {}, .1, .1);
    require(std::all_of(missing.blur_preference.pixels().begin(), missing.blur_preference.pixels().end(),
                        [](auto v) { return v == -2; }),
            "A numerical floor manufactured missing noise evidence");
    for (const auto bad :
         {-1., 1.1, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        bool rejected = false;
        try {
            (void)compare_source_quality(a, a, observed, qa, qb, {}, bad, .1);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        require(rejected, "Invalid propagated uncertainty accepted");
    }
}
void quantiles() {
    std::vector<radiometry::Sample> samples;
    for (int i = 0; i < 16; ++i) {
        const int rank = (7 * i) % 16;
        const double x = (rank < 14 ? rank + 1 : rank + 14) / 32.;
        samples.push_back({x, x / 2, false});
    }
    // Binary fractions give an exact fit. The largest held-out error exceeds the p95 limit.
    int i = 0;
    for (int k : {8, 1, 5, 2, 3, 64, 4, 6}) {
        const double x = (++i) / 16.;
        samples.push_back({x, x / 2 + k / 4096., true});
    }
    const auto fit = radiometry::fit_relation(samples, {.minimum_training = 16, .minimum_validation = 8});
    require(fit.supported && fit.gain == .5 && fit.bias == 0 &&
                fit.source_range == 12. / 32 && fit.target_range == 12. / 64,
            "Training order or lower decile ranks changed");
    require(fit.validation_median_target == 4. / 4096 && fit.validation_p95_target == 8. / 4096 &&
                fit.validation_median_source == 4. / 2048 && fit.validation_p95_source == 8. / 2048,
            "Held-out residuals changed lower ranks or units");
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Expected photometry test name");
        const std::string_view name = argv[1];
        if (name == "direct")
            low_contrast(false);
        else if (name == "quantiles")
            quantiles();
        else if (name == "reversed")
            low_contrast(true);
        else if (name == "ordinary")
            ordinary();
        else if (name == "refusal")
            refusal();
        else if (name == "boundary")
            boundary();
        else if (name == "offset")
            offset();
        else if (name == "uncertainty")
            uncertainty();
        else if (name == "channel_eligibility")
            channel_eligibility();
        else if (name == "local_shape")
            local_shape();
        else
            throw std::invalid_argument("Unknown photometry test");
        std::cout << "photometry." << name << " passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
