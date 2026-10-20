#include "panorama/quality.hpp"
#include "panorama/detail/jacobi9.hpp"
#include "panorama/detail/window_average.hpp"
#include "panorama/filters.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace panorama {
namespace {
using detail::local_average;
FloatImage field(std::size_t width, std::size_t height, const std::vector<double> &values) {
    FloatImage result(width, height);
    std::transform(values.begin(), values.end(), result.pixels().begin(),
                   [](double v) { return static_cast<float>(v); });
    return result;
}
template <class Average, class Sample>
std::pair<FloatImage, FloatImage> moments(std::size_t width, std::size_t height, Average average, Sample sample) {
    const auto mean = average(sample);
    auto variance = average([&](std::size_t i) {
        const double v = sample(i);
        return v * v;
    });
    for (std::size_t i = 0; i < mean.size(); ++i)
        variance[i] = std::max(0.0, variance[i] - mean[i] * mean[i]);
    return {field(width, height, mean), field(width, height, variance)};
}
} // namespace

std::array<const FloatImage *, 10> quality_fields(const QualityMaps &m) {
    return {&m.mean_luminance, &m.local_contrast,  &m.gradient_energy, &m.laplacian_variance,    &m.focus_response,
            &m.focus_valid,    &m.shadow_fraction, &m.white_fraction,  &m.channel_clip_fraction, &m.high_frequency_rms};
}

void validate_quality_config(const QualityConfig &c) {
    if (c.radius == 0 || c.radius > 64 || !std::isfinite(c.contrast_floor) || c.contrast_floor <= 0 ||
        c.contrast_floor > 0.5 || !std::isfinite(c.variance_regularizer) || c.variance_regularizer < 1e-12 ||
        c.variance_regularizer > 0.01 || !std::isfinite(c.maximum_clipped_fraction) || c.maximum_clipped_fraction < 0 ||
        c.maximum_clipped_fraction >= 1 || c.shadow_threshold >= c.white_threshold ||
        c.white_threshold > c.channel_clip_threshold) {
        throw std::invalid_argument("Invalid quality window, thresholds or numerical regularizer");
    }
}

QualityMaps analyze_quality(const RgbImage &input, const QualityConfig &config) {
    validate_quality_config(config);
    if (checked_area(input.width, input.height) > quality_pixel_budget)
        throw std::invalid_argument("Quality stage is limited to 8 million pixels; resize explicitly before analysis");
    const auto gray = to_grayscale(input);
    const auto gradient = sobel(gray);
    const auto lap = laplacian(gray);
    const auto smooth = gaussian_blur(gray, 1.0);
    const auto average = [&](auto sample) { return local_average(input.width, input.height, config.radius, sample); };
    const auto values = gray.pixels();
    auto [mean, variance] =
        moments(input.width, input.height, average, [&](std::size_t i) { return static_cast<double>(values[i]); });
    FloatImage contrast(input.width, input.height);
    for (std::size_t i = 0; i < values.size(); ++i) {
        contrast.pixels()[i] = std::sqrt(variance.pixels()[i]);
    }
    auto energy = field(input.width, input.height, average([&](std::size_t i) {
                            const double x = gradient.x.pixels()[i], y = gradient.y.pixels()[i];
                            return x * x + y * y;
                        }));
    auto [lap_mean, lap_variance] = moments(input.width, input.height, average,
                                            [&](std::size_t i) { return static_cast<double>(lap.pixels()[i]); });
    auto shadows = field(input.width, input.height, average([&](std::size_t i) {
                             return std::max({input.pixels[3 * i], input.pixels[3 * i + 1], input.pixels[3 * i + 2]}) <=
                                            config.shadow_threshold
                                        ? 1.0
                                        : 0.0;
                         }));
    auto whites = field(input.width, input.height, average([&](std::size_t i) {
                            return std::min({input.pixels[3 * i], input.pixels[3 * i + 1], input.pixels[3 * i + 2]}) >=
                                           config.white_threshold
                                       ? 1.0
                                       : 0.0;
                        }));
    auto channel_clip = field(input.width, input.height, average([&](std::size_t i) {
                                  return std::max({input.pixels[3 * i], input.pixels[3 * i + 1],
                                                   input.pixels[3 * i + 2]}) >= config.channel_clip_threshold
                                             ? 1.0
                                             : 0.0;
                              }));
    auto residual = field(input.width, input.height, average([&](std::size_t i) {
                              const double v = static_cast<double>(values[i]) - smooth.pixels()[i];
                              return v * v;
                          }));
    for (auto &v : residual.pixels())
        v = static_cast<float>(std::sqrt(std::max(0.0, static_cast<double>(v))));
    FloatImage focus(input.width, input.height), valid(input.width, input.height);
    for (std::size_t i = 0; i < values.size(); ++i) {
        const bool supported = contrast.pixels()[i] >= config.contrast_floor &&
                               shadows.pixels()[i] + whites.pixels()[i] <= config.maximum_clipped_fraction;
        valid.pixels()[i] = supported ? 1.0F : 0.0F;
        if (supported)
            focus.pixels()[i] = static_cast<float>(
                lap_variance.pixels()[i] / (static_cast<double>(variance.pixels()[i]) + config.variance_regularizer));
    }
    QualityMaps result{std::move(mean),         std::move(contrast), std::move(energy),  std::move(lap_variance),
                       std::move(focus),        std::move(valid),    std::move(shadows), std::move(whites),
                       std::move(channel_clip), std::move(residual)};
    for (const auto *field : quality_fields(result))
        validate_finite(*field);
    return result;
}

void validate_source_quality_config(const SourceQualityConfig &c) {
    if (c.radius < 1 || c.radius > 32 || c.noise_block < 8 || c.noise_block > 64 || c.noise_block % 2 ||
        !std::isfinite(c.smoothing_sigma) || c.smoothing_sigma < .5 || c.smoothing_sigma > 3 ||
        !std::isfinite(c.minimum_structure) || c.minimum_structure <= 0 || c.minimum_structure > .1 ||
        !std::isfinite(c.contrast_regularizer) || c.contrast_regularizer <= 0 || c.contrast_regularizer > .1)
        throw std::invalid_argument("Invalid source quality configuration");
}
SourcePairQuality compare_source_quality(const FloatImage &a, const FloatImage &b,
                                         std::span<const std::uint8_t> observed, const SourceQualityMaps &qa,
                                         const SourceQualityMaps &qb, const SourceQualityConfig &c,
                                         double additional_sigma_a, double additional_sigma_b, bool record_residuals) {
    validate_source_quality_config(c);
    if (!std::isfinite(additional_sigma_a) || !std::isfinite(additional_sigma_b) || additional_sigma_a < 0 ||
        additional_sigma_b < 0 || additional_sigma_a > 1 || additional_sigma_b > 1)
        throw std::invalid_argument("Invalid propagated radiometric uncertainty");
    validate_finite(a);
    validate_finite(b);
    const auto w = a.width(), h = a.height();
    if (b.width() != w || b.height() != h || observed.size() != w * h || w * h > quality_pixel_budget)
        throw std::invalid_argument("Invalid source shape dimensions/budget");
    for (auto v : observed)
        if (v > 1)
            throw std::invalid_argument("Source shape mask is not binary");
    if (qa.noise_sigma.width() != w || qa.noise_sigma.height() != h || qb.noise_sigma.width() != w ||
        qb.noise_sigma.height() != h)
        throw std::invalid_argument("Pair noise dimensions differ");
    validate_finite(qa.noise_sigma);
    validate_finite(qb.noise_sigma);
    for (std::size_t i = 0; i < w * h; ++i) {
        if (a.pixels()[i] < 0 || a.pixels()[i] > 1 || b.pixels()[i] < 0 || b.pixels()[i] > 1)
            throw std::invalid_argument("Pair quality requires normalized luminance");
        for (const auto v : {qa.noise_sigma.pixels()[i], qb.noise_sigma.pixels()[i]})
            if (v < 0 && v != -1)
                throw std::invalid_argument("Invalid unknown-noise sentinel");
    }
    const auto radius = static_cast<std::size_t>(std::ceil(6 * c.smoothing_sigma)), margin = c.radius + radius;
    const auto sa = gaussian_blur(a, 2 * c.smoothing_sigma, radius),
               sb = gaussian_blur(b, 2 * c.smoothing_sigma, radius);
    const auto avg = [&](auto sample) { return local_average(w, h, c.radius, sample); };
    const auto ma = avg([&](auto i) { return double(sa.pixels()[i]); });
    const auto mb = avg([&](auto i) { return double(sb.pixels()[i]); });
    const auto aa = avg([&](auto i) { return double(sa.pixels()[i]) * sa.pixels()[i]; });
    const auto bb = avg([&](auto i) { return double(sb.pixels()[i]) * sb.pixels()[i]; });
    const auto product = avg([&](auto i) { return double(sa.pixels()[i]) * sb.pixels()[i]; });
    FloatImage variance_a(w, h), variance_b(w, h);
    std::vector<std::uint8_t> noise_available(w * h);
    for (std::size_t i = 0; i < w * h; ++i) {
        const double raw_a = qa.noise_sigma.pixels()[i], raw_b = qb.noise_sigma.pixels()[i],
                     na = raw_a < 0 ? raw_a : std::max(raw_a, additional_sigma_a),
                     nb = raw_b < 0 ? raw_b : std::max(raw_b, additional_sigma_b);
        noise_available[i] = observed[i] && na >= 0 && nb >= 0 ? 1 : 0;
        variance_a.pixels()[i] = na < 0 ? 0 : static_cast<float>(na * na);
        variance_b.pixels()[i] = nb < 0 ? 0 : static_cast<float>(nb * nb);
    }
    const auto kernel = gaussian_kernel_1d(2 * c.smoothing_sigma, radius);
    double kernel_square_sum = 0;
    for (auto v : kernel)
        kernel_square_sum += v * v;
    const double smoothing_noise_gain = kernel_square_sum * kernel_square_sum;
    const auto smoothed_variance_a = gaussian_blur(variance_a, std::sqrt(2.) * c.smoothing_sigma, radius),
               smoothed_variance_b = gaussian_blur(variance_b, std::sqrt(2.) * c.smoothing_sigma, radius);
    const auto da = avg([&](auto i) {
        const double d = double(sa.pixels()[i]) - b.pixels()[i];
        return d * d - double(smoothed_variance_a.pixels()[i]) * smoothing_noise_gain - variance_b.pixels()[i];
    });
    const auto db = avg([&](auto i) {
        const double d = double(a.pixels()[i]) - sb.pixels()[i];
        return d * d - double(smoothed_variance_b.pixels()[i]) * smoothing_noise_gain - variance_a.pixels()[i];
    });
    const auto coverage = local_average(w, h, margin, [&](auto i) { return double(observed[i]); });
    const auto noise_coverage = local_average(w, h, margin, [&](auto i) { return double(noise_available[i]); });
    SourcePairQuality out{FloatImage(w, h, -2), FloatImage(w, h, -2), std::nullopt};
    if (record_residuals)
        out.residuals.emplace(SourcePairQuality::Residuals{FloatImage(w, h, -1), FloatImage(w, h, -1)});
    for (std::size_t y = margin; y + margin < h; ++y)
        for (std::size_t x = margin; x + margin < w; ++x) {
            const auto i = y * w + x;
            const double va = std::max(0., aa[i] - ma[i] * ma[i]), vb = std::max(0., bb[i] - mb[i] * mb[i]);
            if (coverage[i] < 1 - 1e-12)
                continue;
            if (noise_coverage[i] >= 1 - 1e-12) {
                const double left = std::max(0., da[i]), right = std::max(0., db[i]);
                out.blur_preference.pixels()[i] = static_cast<float>((right - left) / (right + left + 1e-6));
                if (out.residuals) {
                    out.residuals->reblur_a.pixels()[i] = float(left);
                    out.residuals->reblur_b.pixels()[i] = float(right);
                }
            }
            if (va < 1e-5 || vb < 1e-5)
                continue;
            const double covariance = product[i] - ma[i] * mb[i];
            out.shape_correlation.pixels()[i] =
                static_cast<float>(std::clamp(covariance / std::sqrt(va * vb), -1., 1.));
        }
    return out;
}
SourceQualityMaps analyze_source_quality(const FloatImage &gray, std::span<const std::uint8_t> observed,
                                         std::span<const std::uint8_t> clipped, const SourceQualityConfig &c) {
    validate_source_quality_config(c);
    const auto w = gray.width(), h = gray.height(), area = checked_area(w, h);
    if (area > quality_pixel_budget || observed.size() != area || clipped.size() != area)
        throw std::invalid_argument("Invalid source quality dimensions/budget");
    validate_finite(gray);
    for (std::size_t i = 0; i < area; ++i)
        if (gray.pixels()[i] < 0 || gray.pixels()[i] > 1 || observed[i] > 1 || clipped[i] > 1)
            throw std::invalid_argument("Source quality requires normalized luminance and binary masks");
    SourceQualityMaps out{FloatImage(w, h), FloatImage(w, h), FloatImage(w, h, -1), FloatImage(w, h), FloatImage(w, h)};
    const auto g_radius = static_cast<std::size_t>(std::ceil(3 * c.smoothing_sigma));
    // The squared norm of the actual Gaussian+Sobel impulse response gives the
    // expected gradient energy of unit-variance white noise. No fitted constant.
    FloatImage impulse(2 * (g_radius + 3) + 1, 2 * (g_radius + 3) + 1);
    impulse.at(g_radius + 3, g_radius + 3) = 1;
    const auto response = sobel(gaussian_blur(impulse, c.smoothing_sigma, g_radius));
    for (std::size_t i = 0; i < response.x.pixels().size(); ++i)
        out.gradient_noise_gain += double(response.x.pixels()[i]) * response.x.pixels()[i] +
                                   double(response.y.pixels()[i]) * response.y.pixels()[i];
    const auto smooth = gaussian_blur(gray, c.smoothing_sigma, g_radius);
    const auto gradients = sobel(smooth);
    const auto energy = local_average(w, h, c.radius, [&](std::size_t i) {
        return double(gradients.x.pixels()[i]) * gradients.x.pixels()[i] +
               double(gradients.y.pixels()[i]) * gradients.y.pixels()[i];
    });
    const auto [mean, variance] = moments(
        w, h, [&](auto sample) { return local_average(w, h, c.radius, sample); },
        [&](std::size_t i) { return double(smooth.pixels()[i]); });
    const auto exposure = local_average(w, h, c.radius, [&](std::size_t i) { return double(clipped[i]); });
    out.clipped_fraction = field(w, h, exposure);
    const auto margin = c.radius + g_radius + 1;
    const auto coverage = local_average(w, h, margin, [&](std::size_t i) { return double(observed[i]); });
    const auto median = [](std::vector<double> &v) {
        const auto n = v.size() / 2;
        std::nth_element(v.begin(), v.begin() + n, v.end());
        return v[n];
    };
    constexpr double normal_mad = .6744897501960817;
    for (std::size_t by = 0; by < h; by += c.noise_block)
        for (std::size_t bx = 0; bx < w; bx += c.noise_block) {
            std::vector<double> coefficients;
            const auto endx = std::min(w, bx + c.noise_block), endy = std::min(h, by + c.noise_block);
            for (std::size_t y = by; y + 1 < endy; y += 2)
                for (std::size_t x = bx; x + 1 < endx; x += 2) {
                    const auto i = y * w + x;
                    if (observed[i] && observed[i + 1] && observed[i + w] && observed[i + w + 1] && !clipped[i] &&
                        !clipped[i + 1] && !clipped[i + w] && !clipped[i + w + 1])
                        coefficients.push_back((double(gray.pixels()[i]) - gray.pixels()[i + 1] - gray.pixels()[i + w] +
                                                gray.pixels()[i + w + 1]) /
                                               2);
                }
            if (coefficients.size() < 8)
                continue;
            const auto centre = median(coefficients);
            for (auto &v : coefficients)
                v = std::abs(v - centre);
            const double hh_sigma = median(coefficients) / normal_mad;
            std::array<double, 9> means{};
            std::array<std::array<double, 9>, 9> covariance{};
            std::size_t patch_count = 0;
            for (std::size_t y = by + 1; y + 1 < endy; ++y)
                for (std::size_t x = bx + 1; x + 1 < endx; ++x) {
                    std::array<double, 9> patch{};
                    bool available = true;
                    for (std::size_t v = 0; v < 3; ++v)
                        for (std::size_t u = 0; u < 3; ++u) {
                            const auto i = (y + v - 1) * w + x + u - 1;
                            available = available && observed[i] && !clipped[i];
                            patch[3 * v + u] = gray.pixels()[i];
                        }
                    if (!available)
                        continue;
                    ++patch_count;
                    for (std::size_t p = 0; p < 9; ++p) {
                        means[p] += patch[p];
                        for (std::size_t q = 0; q < 9; ++q)
                            covariance[p][q] += patch[p] * patch[q];
                    }
                }
            if (patch_count < 32)
                continue;
            for (std::size_t p = 0; p < 9; ++p)
                for (std::size_t q = 0; q < 9; ++q)
                    covariance[p][q] =
                        covariance[p][q] / patch_count - (means[p] / patch_count) * (means[q] / patch_count);
            const auto eigen = detail::jacobi9(covariance);
            const double smallest = std::max(0., *std::min_element(eigen.values.begin(), eigen.values.end()));
            // A conservative local low-rank cap prevents coherent texture from
            // being labelled noise by HH magnitude alone. Factor 2 is an
            // engineering margin for finite correlated patch samples, NOT a CI.
            const double sigma = std::min(hh_sigma, 2 * std::sqrt(smallest));
            for (std::size_t y = by; y < endy; ++y)
                for (std::size_t x = bx; x < endx; ++x) {
                    const auto i = y * w + x;
                    out.noise_sigma.pixels()[i] = static_cast<float>(sigma);
                    if (x < margin || y < margin || x + margin >= w || y + margin >= h || coverage[i] < 1 - 1e-12)
                        continue;
                    const double structure =
                        std::sqrt(std::max(0., energy[i] - out.gradient_noise_gain * sigma * sigma));
                    out.structure.pixels()[i] = static_cast<float>(structure);
                    if (exposure[i] >= .5)
                        continue;
                    out.valid.pixels()[i] = 1;
                    if (structure < c.minimum_structure)
                        continue;
                    const double contrast = std::sqrt(std::max(0.F, variance.pixels()[i]));
                    out.score.pixels()[i] =
                        static_cast<float>(structure * (1 - exposure[i]) / (contrast + c.contrast_regularizer + sigma));
                }
        }
    return out;
}
SourceQualityMaps analyze_source_quality_windowed(const FloatImage &gray, std::span<const std::uint8_t> observed,
                                                  std::span<const std::uint8_t> clipped,
                                                  const SourceQualityWindow &window,
                                                  const SourceQualityConfig &config) {
    validate_source_quality_config(config);
    validate_finite(gray);
    if (!std::isfinite(window.minimum) || !std::isfinite(window.maximum) || window.minimum > 0 || window.maximum < 1 ||
        window.minimum < -1000000 || window.maximum > 1000000)
        throw std::invalid_argument("Invalid common source-quality window");
    const auto size = gray.pixels().size();
    if (size > 8000000 || observed.size() != size || clipped.size() != size)
        throw std::invalid_argument("Invalid windowed source quality dimensions/budget");
    if (window.minimum == 0 && window.maximum == 1)
        return analyze_source_quality(gray, observed, clipped, config);
    const auto gain = 1 / (window.maximum - window.minimum);
    FloatImage normalized(gray.width(), gray.height());
    for (std::size_t i = 0; i < size; ++i) {
        const auto value = double(gray.pixels()[i]);
        if (value < window.minimum || value > window.maximum)
            throw std::invalid_argument("Source quality window excludes a measured value");
        normalized.pixels()[i] = float((value - window.minimum) * gain);
    }
    auto scaled = config;
    scaled.minimum_structure *= gain;
    scaled.contrast_regularizer *= gain;
    auto out = analyze_source_quality(normalized, observed, clipped, scaled);
    for (std::size_t i = 0; i < size; ++i) {
        out.structure.pixels()[i] = float(out.structure.pixels()[i] / gain);
        if (out.noise_sigma.pixels()[i] >= 0)
            out.noise_sigma.pixels()[i] = float(out.noise_sigma.pixels()[i] / gain);
    }
    return out;
}
} // namespace panorama
