#include "panorama/radiometry.hpp"
#include "panorama/detail/sorted_sample.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace panorama::radiometry {
namespace {
double interdecile_range(const std::vector<double> &values) {
    const detail::SortedSample sample(values);
    return sample.lower(.9, -1) - sample.lower(.1, -1);
}
double linear(double s) { return s <= .04045 ? s / 12.92 : std::pow((s + .055) / 1.055, 2.4); }
double srgb(double v) { return v <= .0031308 ? 12.92 * v : 1.055 * std::pow(v, 1 / 2.4) - .055; }
double quantization_sigma(std::span<const double> values) {
    if (values.empty())
        return 0;
    long double variance = 0;
    for (const auto value : values) {
        const auto code = std::clamp(std::llround(255 * srgb(value)), 1LL, 254LL);
        const double step = (linear((code + 1) / 255.) - linear((code - 1) / 255.)) / 2;
        variance += step * step / 12;
    }
    return std::sqrt(double(variance / values.size()));
}
struct Moments {
    double x = 0, y = 0, xx = 0, yy = 0, xy = 0;
};
Moments moments(std::span<const double> x, std::span<const double> y, std::span<const double> weights = {}) {
    long double sw = 0, sx = 0, sy = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double w = weights.empty() ? 1 : weights[i];
        sw += w;
        sx += w * x[i];
        sy += w * y[i];
    }
    Moments m;
    if (sw == 0)
        return m;
    m.x = double(sx / sw);
    m.y = double(sy / sw);
    long double xx = 0, yy = 0, xy = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double w = weights.empty() ? 1 : weights[i], a = x[i] - m.x, b = y[i] - m.y;
        xx += w * a * a;
        yy += w * b * b;
        xy += w * a * b;
    }
    m.xx = double(xx / sw);
    m.yy = double(yy / sw);
    m.xy = double(xy / sw);
    return m;
}
double correlation(const Moments &m) { return m.xx > 0 && m.yy > 0 ? m.xy / std::sqrt(m.xx * m.yy) : 0; }
} // namespace
AffineRelation fit_relation(std::span<const Sample> samples, const FitConfig &c) {
    if (samples.size() > 500000 || c.minimum_training < 16 || c.minimum_training > 10000 || c.minimum_validation < 8 ||
        c.minimum_validation > 10000 || c.iterations < 1 || c.iterations > 16 || !std::isfinite(c.maximum_gain) ||
        c.maximum_gain < 1 || c.maximum_gain > 128 || !std::isfinite(c.minimum_correlation) ||
        c.minimum_correlation <= 0 || c.minimum_correlation >= 1)
        throw std::invalid_argument("Invalid radiometric fit budget");
    AffineRelation result;
    result.source_residuals.resize(samples.size(), -1);
    result.target_residuals.resize(samples.size(), -1);
    std::vector<double> a, b, va, vb;
    for (const auto &s : samples) {
        if (!std::isfinite(s.source) || !std::isfinite(s.target) || s.source < 0 || s.source > 1 || s.target < 0 ||
            s.target > 1)
            throw std::invalid_argument("Radiometric observation outside linear RGB range");
        if (s.source < .01 || s.source > .99 || s.target < .01 || s.target > .99)
            continue;
        (s.validation ? va : a).push_back(s.source);
        (s.validation ? vb : b).push_back(s.target);
    }
    result.training = a.size();
    result.validation = va.size();
    if (a.size() < c.minimum_training || va.size() < c.minimum_validation) {
        result.reason = "insufficient_observations";
        return result;
    }
    result.source_range = interdecile_range(a);
    result.target_range = interdecile_range(b);
    result.source_quantization_sigma = quantization_sigma(a);
    result.target_quantization_sigma = quantization_sigma(b);
    result.fitted_source_to_target = result.source_range >= result.target_range;
    const auto &x = result.fitted_source_to_target ? a : b, &y = result.fitted_source_to_target ? b : a;
    const double quantization_y =
        result.fitted_source_to_target ? result.target_quantization_sigma : result.source_quantization_sigma;
    auto m = moments(x, y);
    result.correlation = correlation(m);
    result.validation_correlation = correlation(moments(va, vb));
    if (m.xx < 1e-8 || m.yy < 1e-10) {
        result.reason = "insufficient_variation";
        return result;
    }
    double slope = m.xy / m.xx, intercept = m.y - slope * m.x;
    std::vector<double> weights(x.size(), 1), deviations(x.size());
    for (std::size_t iteration = 0; iteration < c.iterations; ++iteration) {
        for (std::size_t i = 0; i < x.size(); ++i)
            deviations[i] = std::abs(slope * x[i] + intercept - y[i]);
        const double median = detail::SortedSample(deviations).lower(.5, -1);
        const double delta = std::max(3 * quantization_y, 2.5 * median / .6744897501960817);
        for (std::size_t i = 0; i < x.size(); ++i)
            weights[i] = deviations[i] > delta && deviations[i] > 0 ? delta / deviations[i] : 1;
        m = moments(x, y, weights);
        if (m.xx < 1e-8)
            break;
        slope = m.xy / m.xx;
        intercept = m.y - slope * m.x;
    }
    if (std::isfinite(slope) && std::isfinite(intercept) && slope != 0) {
        const double gain = result.fitted_source_to_target ? slope : 1 / slope,
                     bias = result.fitted_source_to_target ? intercept : -intercept / slope;
        if (std::isfinite(gain) && std::isfinite(bias)) {
            result.candidate_available = true;
            result.proposed_gain = gain;
            result.proposed_bias = bias;
        }
    }
    if (!result.candidate_available || slope <= 0 || slope < 1 / c.maximum_gain || slope > c.maximum_gain) {
        result.reason = "unsupported_gain";
        return result;
    }
    result.gain = result.proposed_gain;
    result.bias = result.proposed_bias;
    std::vector<double> source_errors, target_errors;
    for (std::size_t i = 0; i < samples.size(); ++i) {
        const auto &s = samples[i];
        if (s.source < .01 || s.source > .99 || s.target < .01 || s.target > .99)
            continue;
        const auto eb = std::abs(result.gain * s.source + result.bias - s.target), ea = eb / result.gain;
        result.source_residuals[i] = ea;
        result.target_residuals[i] = eb;
        if (s.validation) {
            source_errors.push_back(ea);
            target_errors.push_back(eb);
        }
    }
    const detail::SortedSample source(std::move(source_errors)), target(std::move(target_errors));
    result.validation_median_source = source.lower(.5, -1);
    result.validation_p95_source = source.lower(.95, -1);
    result.validation_median_target = target.lower(.5, -1);
    result.validation_p95_target = target.lower(.95, -1);
    for (std::size_t i = 0; i < x.size(); ++i)
        deviations[i] = std::abs(slope * x[i] + intercept - y[i]);
    const double training_median = detail::SortedSample(std::move(deviations)).lower(.5, -1);
    result.training_residual_scale = std::max(quantization_y, training_median / .6744897501960817);
    const double narrower_range = result.fitted_source_to_target ? result.target_range : result.source_range;
    result.validation_median_limit = std::max({.002, .02 * narrower_range, 3 * result.training_residual_scale});
    result.validation_p95_limit = std::max({.005, .05 * narrower_range, 5 * result.training_residual_scale});
    // Correlation is measured on ALL held-out observations, not robustly weighted
    // points; rejected outliers must not disappear from the validation evidence.
    const auto median =
                   result.fitted_source_to_target ? result.validation_median_target : result.validation_median_source,
               p95 = result.fitted_source_to_target ? result.validation_p95_target : result.validation_p95_source;
    result.supported = result.validation_correlation >= c.minimum_correlation &&
                       median <= result.validation_median_limit && p95 <= result.validation_p95_limit;
    result.reason = result.supported                                        ? "supported_affine_relation"
                    : result.validation_correlation < c.minimum_correlation ? "weak_validation_correlation"
                                                                            : "contradictory_validation_residual";
    return result;
}
} // namespace panorama::radiometry
