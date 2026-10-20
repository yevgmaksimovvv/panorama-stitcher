#include "panorama/composition.hpp"
#include "panorama/seam.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace panorama {
namespace {
using Colour = std::array<float, 3>;
constexpr double hard = 1e10;
constexpr std::size_t no_node = std::numeric_limits<std::size_t>::max();
struct Workspace {
    std::size_t w, h;
    std::vector<Colour> a, b;
    std::vector<std::uint8_t> valid, conflict, clipped_a, clipped_b;
    std::vector<std::uint8_t> quality_clip_a, quality_clip_b, introduced_clip_a, introduced_clip_b;
    FloatImage difference;
    const SourceQualityGuidance *quality = nullptr;
    double quality_strength = 0;
    std::vector<double> local_contrast;
    Workspace(std::size_t width, std::size_t height)
        : w(width), h(height), a(w * h), b(w * h), valid(w * h), conflict(w * h), clipped_a(w * h),
          clipped_b(w * h), quality_clip_a(w * h), quality_clip_b(w * h), introduced_clip_a(w * h),
          introduced_clip_b(w * h), difference(w, h) {}
};
std::uint8_t byte(double v) { return static_cast<std::uint8_t>(std::lround(255 * std::clamp(v, 0.0, 1.0))); }
double luminance(const Colour &c) { return .2126 * c[0] + .7152 * c[1] + .0722 * c[2]; }
std::optional<Colour> sample(const RgbImage &image, Point2d p, const std::array<float, 256> &lut) {
    if (p.x < -1e-9 || p.y < -1e-9 || p.x > image.width - 1 + 1e-9 || p.y > image.height - 1 + 1e-9)
        return std::nullopt;
    p.x = std::clamp(p.x, 0.0, double(image.width - 1));
    p.y = std::clamp(p.y, 0.0, double(image.height - 1));
    const auto x = static_cast<std::size_t>(p.x), y = static_cast<std::size_t>(p.y),
               xx = std::min(x + 1, image.width - 1), yy = std::min(y + 1, image.height - 1);
    const double u = p.x - x, v = p.y - y;
    Colour result{};
    for (std::size_t c = 0; c < 3; ++c)
        result[c] = static_cast<float>((1 - u) * (1 - v) * lut[image.pixels[3 * (y * image.width + x) + c]] +
                                       u * (1 - v) * lut[image.pixels[3 * (y * image.width + xx) + c]] +
                                       (1 - u) * v * lut[image.pixels[3 * (yy * image.width + x) + c]] +
                                       u * v * lut[image.pixels[3 * (yy * image.width + xx) + c]]);
    return result;
}
template <class F> void neighbours(std::size_t i, std::size_t w, std::size_t h, F f) {
    const auto x = i % w, y = i / w;
    if (x)
        f(i - 1);
    if (x + 1 < w)
        f(i + 1);
    if (y)
        f(i - w);
    if (y + 1 < h)
        f(i + w);
}
FloatImage local_average(const FloatImage &values, std::span<const std::uint8_t> mask, std::size_t radius) {
    const auto w = values.width(), h = values.height();
    std::vector<double> sum((w + 1) * (h + 1));
    std::vector<std::uint32_t> count(sum.size());
    for (std::size_t y = 0; y < h; ++y)
        for (std::size_t x = 0; x < w; ++x) {
            const auto i = y * w + x, j = (y + 1) * (w + 1) + x + 1;
            const bool valid = mask[i] == 3;
            sum[j] = (valid ? values.pixels()[i] : 0) + sum[j - 1] + sum[j - w - 1] - sum[j - w - 2];
            count[j] = std::uint32_t(valid) + count[j - 1] + count[j - w - 1] - count[j - w - 2];
        }
    FloatImage out(w, h);
    for (std::size_t y = 0; y < h; ++y)
        for (std::size_t x = 0; x < w; ++x)
            if (mask[y * w + x] == 3) {
                const auto x0 = x > radius ? x - radius : 0, y0 = y > radius ? y - radius : 0,
                           x1 = std::min(w, x + radius + 1), y1 = std::min(h, y + radius + 1);
                const auto br = y1 * (w + 1) + x1, bl = y1 * (w + 1) + x0, tr = y0 * (w + 1) + x1,
                           tl = y0 * (w + 1) + x0;
                const auto n = count[br] - count[bl] - count[tr] + count[tl];
                out.at(x, y) = n ? static_cast<float>((sum[br] - sum[bl] - sum[tr] + sum[tl]) / n) : 0;
            }
    return out;
}
void fit_exposure(const Workspace &p, std::array<double, 3> &gain, std::array<double, 3> &bias) {
    for (std::size_t c = 0; c < 3; ++c)
        for (int iteration = 0; iteration < 6; ++iteration) {
            double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
            std::size_t n = 0;
            for (std::size_t y = 0; y < p.h; y += 4)
                for (std::size_t x = 0; x < p.w; x += 4) {
                    const auto i = y * p.w + x;
                    if (p.valid[i] != 3)
                        continue;
                    const double a = p.a[i][c], b = p.b[i][c];
                    if (a < .01 || a > .99 || b < .01 || b > .99)
                        continue;
                    const double error = std::abs(gain[c] * a + bias[c] - b),
                                 weight = error > .035 ? .035 / error : 1;
                    sw += weight;
                    sx += weight * a;
                    sy += weight * b;
                    sxx += weight * a * a;
                    sxy += weight * a * b;
                    ++n;
                }
            const double determinant = sw * sxx - sx * sx;
            if (n < 128 || determinant < 1e-8)
                break;
            gain[c] = std::clamp((sw * sxy - sx * sy) / determinant, .25, 4.0);
            bias[c] = std::clamp((sy - gain[c] * sx) / sw, -.2, .2);
        }
}
double median(std::vector<double> values) {
    if (values.empty())
        return -1;
    std::sort(values.begin(), values.end());
    return values[(values.size() - 1) / 2];
}
radiometry::NativeQualitySummary raw_summary(const Workspace &p, bool source,
                                             const SourceQualityConfig &config,
                                             std::span<const radiometry::ColourSample> observations,
                                             double quantization_floor) {
    FloatImage gray(p.w, p.h);
    std::vector<std::uint8_t> observed(p.valid.size()), clipped(p.valid.size());
    const auto &colours = source ? p.a : p.b;
    const double white = srgb_to_linear(250 / 255.);
    for (std::size_t i = 0; i < p.valid.size(); ++i) {
        observed[i] = (p.valid[i] & (source ? 1 : 2)) ? 1 : 0;
        gray.pixels()[i] = static_cast<float>(luminance(colours[i]));
        clipped[i] = *std::max_element(colours[i].begin(), colours[i].end()) >= white ? 1 : 0;
    }
    const auto q = analyze_source_quality(gray, observed, clipped, config);
    std::vector<double> structure, signal_to_noise, clip;
    for (const auto &sample : observations) {
        const auto i = sample.pixel;
        if (q.valid.pixels()[i]) {
            structure.push_back(q.structure.pixels()[i]);
            signal_to_noise.push_back(
                q.structure.pixels()[i] /
                std::max({1e-6, quantization_floor, double(q.noise_sigma.pixels()[i])}));
            clip.push_back(q.clipped_fraction.pixels()[i]);
        }
    }
    return {structure.size(), median(structure), median(signal_to_noise), median(clip)};
}
// Returns true when the alternative path owns both affine maps; do not apply
// the legacy highlight correction to an identity reference in that case.
struct PhotometrySampling {
    bool required = false;
    std::size_t radius = 0;
    long long origin_x = 0, origin_y = 0;
    std::size_t target_width = 0, target_height = 0;
    bool shape_check = false;
};
radiometry::AffineRelation fit_colour_channel(std::span<const radiometry::ColourSample> observations,
                                              std::size_t channel) {
    std::vector<radiometry::Sample> scalar;
    std::vector<std::size_t> rows;
    for (std::size_t i = 0; i < observations.size(); ++i) {
        const auto &s = observations[i];
        if (s.valid_channels & (1U << channel)) {
            scalar.push_back({s.source[channel], s.target[channel], s.validation});
            rows.push_back(i);
        }
    }
    auto fit = radiometry::fit_relation(scalar);
    std::vector<double> source(observations.size(), -1), target(observations.size(), -1);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        source[rows[i]] = fit.source_residuals[i];
        target[rows[i]] = fit.target_residuals[i];
    }
    fit.source_residuals = std::move(source);
    fit.target_residuals = std::move(target);
    return fit;
}
bool adjust_radiometry(const Workspace &p, PairComposition &out, const CompositionConfig &config,
                       const PhotometrySampling &sampling) {
    auto &r = out.radiometry;
    if (!config.adaptive_photometry) {
        r.status = sampling.required ? "required_photometric_validation_disabled" : "legacy_ablation";
        r.allow_render = !sampling.required;
        return false;
    }
    bool boundary = false;
    for (std::size_t c = 0; c < 3; ++c)
        boundary |=
            out.gain[c] <= .25 + 1e-12 || out.gain[c] >= 4 - 1e-12 || std::abs(out.bias[c]) >= .2 - 1e-12;
    if (!boundary && !sampling.required)
        return false;
    const auto bounded_gain = out.gain, bounded_bias = out.bias;
    r.examined = true;
    r.reference = "none";
    r.observation_radius = sampling.radius;
    r.clipping_policy = sampling.radius && config.joint_rgb_photometry ? "rgb_joint" : "per_channel";
    r.local_shape_checked = sampling.shape_check;
    const bool spatial = sampling.required || sampling.radius > 0;
    const auto sample_width = spatial ? sampling.target_width : p.w;
    const auto sample_height = spatial ? sampling.target_height : p.h;
    while (((sample_width + r.grid_step - 1) / r.grid_step) *
               ((sample_height + r.grid_step - 1) / r.grid_step) >
           64000)
        r.grid_step *= 2;
    for (std::size_t gy = 0; gy < sample_height; gy += r.grid_step)
        for (std::size_t gx = 0; gx < sample_width; gx += r.grid_step) {
            const auto x = spatial ? std::size_t(static_cast<long long>(gx) - sampling.origin_x) : gx;
            const auto y = spatial ? std::size_t(static_cast<long long>(gy) - sampling.origin_y) : gy;
            const auto i = y * p.w + x;
            const bool validation = ((spatial ? gx : x) / 32 + (spatial ? gy : y) / 32) % 4 == 0;
            radiometry::ObservationAttempt attempt{i, validation, "no_common_centre"};
            if (p.valid[i] != 3) {
                if (spatial)
                    r.sampling_attempts.push_back(attempt);
                continue;
            }
            radiometry::ColourSample raw{i, p.a[i], p.b[i], validation};
            for (std::size_t c = 0; c < 3; ++c)
                if (raw.source[c] < .01 || raw.source[c] > .99 || raw.target[c] < .01 || raw.target[c] > .99)
                    raw.valid_channels &= std::uint8_t(~(1U << c));
            raw.range_channels = raw.valid_channels;
            if (spatial)
                r.all_raw_observations.push_back(raw);
            if (!sampling.radius) {
                r.observations.push_back(raw);
                if (spatial) {
                    attempt.status = "measured_raw";
                    r.sampling_attempts.push_back(attempt);
                }
                continue;
            }
            const auto radius = sampling.radius;
            if (gx < radius || gy < radius || gx + radius >= sample_width || gy + radius >= sample_height) {
                attempt.status = "image_border";
                r.sampling_attempts.push_back(attempt);
                continue;
            }
            if ((gx - radius) / 32 != gx / 32 || (gx + radius) / 32 != gx / 32 ||
                (gy - radius) / 32 != gy / 32 || (gy + radius) / 32 != gy / 32) {
                attempt.status = "validation_block_boundary";
                r.sampling_attempts.push_back(attempt);
                continue;
            }
            std::array<double, 3> source{}, target{};
            std::array<double, 3> aa{}, bb{}, ab{};
            bool measured = true;
            std::uint8_t valid_channels = 7;
            for (std::size_t yy = y - radius; yy <= y + radius && measured; ++yy)
                for (std::size_t xx = x - radius; xx <= x + radius; ++xx) {
                    const auto k = yy * p.w + xx;
                    if (p.valid[k] != 3) {
                        measured = false;
                        attempt.status = "incomplete_common_patch";
                        break;
                    }
                    for (std::size_t c = 0; c < 3; ++c) {
                        if (p.a[k][c] < .01 || p.a[k][c] > .99 || p.b[k][c] < .01 || p.b[k][c] > .99) {
                            valid_channels &= std::uint8_t(~(1U << c));
                        }
                        source[c] += p.a[k][c];
                        target[c] += p.b[k][c];
                        if (sampling.shape_check) {
                            aa[c] += double(p.a[k][c]) * p.a[k][c];
                            bb[c] += double(p.b[k][c]) * p.b[k][c];
                            ab[c] += double(p.a[k][c]) * p.b[k][c];
                        }
                    }
                }
            if (!measured) {
                r.sampling_attempts.push_back(attempt);
                continue;
            }
            radiometry::ColourSample mean;
            mean.pixel = i;
            mean.validation = validation;
            mean.valid_channels = config.joint_rgb_photometry && valid_channels != 7 ? 0 : valid_channels;
            mean.range_channels = mean.valid_channels;
            const double area = double(2 * radius + 1) * (2 * radius + 1);
            for (std::size_t c = 0; c < 3; ++c) {
                mean.source[c] = float(source[c] / area);
                mean.target[c] = float(target[c] / area);
                if (sampling.shape_check) {
                    const auto ma = source[c] / area, mb = target[c] / area;
                    const auto va = std::max(0., aa[c] / area - ma * ma),
                               vb = std::max(0., bb[c] / area - mb * mb);
                    if (va >= 1e-5 && vb >= 1e-5)
                        mean.shape_correlation[c] =
                            float(std::clamp((ab[c] / area - ma * mb) / std::sqrt(va * vb), -1., 1.));
                    if (!validation && mean.shape_correlation[c] < .97)
                        mean.valid_channels &= std::uint8_t(~(1U << c));
                }
            }
            r.observations.push_back(mean);
            auto paired_raw = raw;
            paired_raw.valid_channels = mean.valid_channels;
            paired_raw.range_channels = mean.range_channels;
            paired_raw.shape_correlation = mean.shape_correlation;
            r.raw_observations.push_back(paired_raw);
            attempt.status = mean.valid_channels == 7 ? "measured_mean"
                             : mean.valid_channels    ? "measured_mean_partial_channels"
                                                      : "clipped_patch_sample";
            if (sampling.shape_check && mean.valid_channels != mean.range_channels)
                attempt.status =
                    mean.valid_channels ? "measured_mean_partial_shape" : "unconfirmed_local_shape";
            r.sampling_attempts.push_back(attempt);
        }
    out.gain = {1, 1, 1};
    out.bias = {};
    bool supported = true;
    std::array<double, 2> raw_quantization{};
    constexpr std::array weights{.2126, .7152, .0722};
    for (std::size_t c = 0; c < 3; ++c) {
        r.channels[c] = fit_colour_channel(r.observations, c);
        supported &= r.channels[c].supported;
        if (!r.raw_observations.empty()) {
            r.raw_channels[c] = fit_colour_channel(r.raw_observations, c);
        }
        const auto &raw = r.raw_observations.empty() ? r.channels[c] : r.raw_channels[c];
        raw_quantization[0] += weights[c] * raw.source_quantization_sigma;
        raw_quantization[1] += weights[c] * raw.target_quantization_sigma;
    }
    if (!supported) {
        r.allow_render = false;
        r.status = "unsupported_affine_relation";
        return true;
    }
    if (sampling.required) {
        bool ordinary = true;
        for (const auto &fit : r.channels)
            ordinary &= fit.gain >= .25 && fit.gain <= 4 && std::abs(fit.bias) <= .2;
        if (ordinary) {
            for (std::size_t c = 0; c < 3; ++c) {
                out.gain[c] = r.channels[c].gain;
                out.bias[c] = r.channels[c].bias;
            }
            r.reference = "target";
            r.status =
                sampling.radius ? "validated_patch_target_reference" : "validated_pixel_target_reference";
            return false;
        }
    }
    bool bounded_validated = !sampling.required;
    for (std::size_t c = 0; c < 3; ++c) {
        const auto &fit = r.channels[c];
        bounded_validated &= fit.gain >= .25 * .98 && fit.gain <= 4 * 1.02 && std::abs(fit.bias) <= .205;
        std::vector<double> errors;
        for (const auto &s : r.observations)
            if (s.validation && (s.valid_channels & (1U << c)) && s.source[c] >= .01 && s.source[c] <= .99 &&
                s.target[c] >= .01 && s.target[c] <= .99) {
                double error = std::abs(bounded_gain[c] * s.source[c] + bounded_bias[c] - s.target[c]);
                if (!fit.fitted_source_to_target)
                    error /= fit.gain;
                errors.push_back(error);
            }
        std::sort(errors.begin(), errors.end());
        bounded_validated &=
            errors.size() >= 32 && errors[(errors.size() - 1) / 2] <= fit.validation_median_limit &&
            errors[static_cast<std::size_t>(.95 * (errors.size() - 1))] <= fit.validation_p95_limit;
    }
    if (bounded_validated) {
        out.gain = bounded_gain;
        out.bias = bounded_bias;
        r.reference = "target";
        r.status = "validated_bounded_target";
        return false;
    }
    r.raw_quality[0] = raw_summary(p, true, config.quality, r.observations, raw_quantization[0]);
    r.raw_quality[1] = raw_summary(p, false, config.quality, r.observations, raw_quantization[1]);
    const auto adequate = [&](const auto &a) {
        return a.measured >= 32 && a.structure >= config.quality.minimum_structure &&
               a.clipped_fraction < .25 && a.signal_to_noise >= 1;
    };
    const auto better = [&](const auto &a, const auto &b) {
        return adequate(a) &&
               (b.measured < 32 ||
                (a.signal_to_noise >= 1.5 * b.signal_to_noise &&
                 (a.structure >= 2 * b.structure ||
                  (a.signal_to_noise >= 2 * b.signal_to_noise && a.structure >= .8 * b.structure))));
    };
    bool source_reference = better(r.raw_quality[0], r.raw_quality[1]),
         target_reference = better(r.raw_quality[1], r.raw_quality[0]), neutral_choice = false;
    if (!source_reference && !target_reference) {
        // When neither frame dominates but both carry usable signal, retain
        // the ordinary target gauge. Adequate does not mean globally superior.
        target_reference = adequate(r.raw_quality[1]);
        source_reference = !target_reference && adequate(r.raw_quality[0]);
        neutral_choice = source_reference || target_reference;
    }
    if (source_reference == target_reference) {
        r.allow_render = false;
        r.status = "unconfirmed_radiometric_reference";
        return true;
    }
    r.reference = source_reference ? "source" : "target";
    r.status =
        neutral_choice
            ? (source_reference ? "adaptive_adequate_source_reference" : "adaptive_adequate_target_reference")
            : (source_reference ? "adaptive_source_reference" : "adaptive_target_reference");
    r.quantization_propagated = true;
    for (std::size_t c = 0; c < 3; ++c) {
        const auto &fit = r.channels[c];
        if (source_reference) {
            out.target_gain[c] = 1 / fit.gain;
            out.target_bias[c] = -fit.bias / fit.gain;
        } else {
            out.gain[c] = fit.gain;
            out.bias[c] = fit.bias;
        }
        const auto &raw = r.raw_observations.empty() ? fit : r.raw_channels[c];
        r.source_quantization_floor += weights[c] * std::abs(out.gain[c]) * raw.source_quantization_sigma;
        r.target_quantization_floor +=
            weights[c] * std::abs(out.target_gain[c]) * raw.target_quantization_sigma;
    }
    return true;
}
std::vector<int> boundary_distance(const Workspace &p, std::span<const std::uint8_t> labels,
                                   std::size_t radius) {
    std::vector<int> distance(p.valid.size(), -1);
    std::vector<std::size_t> queue;
    for (std::size_t i = 0; i < p.valid.size(); ++i)
        if (p.valid[i])
            neighbours(i, p.w, p.h, [&](auto j) {
                if (p.valid[j] && labels[i] != labels[j] && distance[i] < 0) {
                    distance[i] = 0;
                    queue.push_back(i);
                }
            });
    for (std::size_t at = 0; at < queue.size(); ++at) {
        const auto i = queue[at];
        if (distance[i] >= static_cast<int>(radius))
            continue;
        neighbours(i, p.w, p.h, [&](auto j) {
            if (p.valid[j] && distance[j] < 0) {
                distance[j] = distance[i] + 1;
                queue.push_back(j);
            }
        });
    }
    return distance;
}
void fit_highlights(const Workspace &p, PairComposition &out) {
    for (std::size_t c = 0; c < 3; ++c) {
        std::vector<double> observed;
        for (std::size_t y = 0; y < p.h; y += 4)
            for (std::size_t x = 0; x < p.w; x += 4) {
                const auto i = y * p.w + x;
                if (p.valid[i] == 3 && p.a[i][c] >= .995)
                    observed.push_back(p.b[i][c]);
            }
        out.highlight_samples[c] = observed.size();
        out.highlight_endpoint[c] = std::clamp(out.gain[c] + out.bias[c], 0.0, 1.0);
        if (observed.size() >= 32) {
            std::sort(observed.begin(), observed.end());
            out.highlight_endpoint[c] = observed[observed.size() / 2];
        }
    }
}
void conflict_mask(Workspace &p, double threshold) {
    const auto size = p.valid.size();
    std::vector<std::uint8_t> seen(size), seed(size);
    for (std::size_t i = 0; i < size; ++i)
        if (p.valid[i] == 3 && p.difference.pixels()[i] > threshold)
            seed[i] = 1;
    for (std::size_t i = 0; i < size; ++i)
        if (seed[i] && !seen[i]) {
            std::vector<std::size_t> component{i};
            seen[i] = 1;
            for (std::size_t at = 0; at < component.size(); ++at)
                neighbours(component[at], p.w, p.h, [&](auto j) {
                    if (seed[j] && !seen[j]) {
                        seen[j] = 1;
                        component.push_back(j);
                    }
                });
            if (component.size() >= 64)
                for (const auto j : component)
                    p.conflict[j] = 1;
        }
    std::vector<int> distance(size, -1);
    std::vector<std::size_t> queue;
    for (std::size_t i = 0; i < size; ++i)
        if (p.conflict[i]) {
            distance[i] = 0;
            queue.push_back(i);
        }
    for (std::size_t at = 0; at < queue.size(); ++at) {
        const auto i = queue[at];
        if (distance[i] >= 6)
            continue;
        neighbours(i, p.w, p.h, [&](auto j) {
            if (p.valid[j] == 3 && distance[j] < 0) {
                distance[j] = distance[i] + 1;
                p.conflict[j] = 1;
                queue.push_back(j);
            }
        });
    }
}
double detail(const Workspace &p, std::size_t i, bool source) {
    const auto &image = source ? p.a : p.b;
    const auto bit = source ? 1 : 2;
    const auto centre = luminance(image[i]);
    double energy = 0;
    neighbours(i, p.w, p.h, [&](auto j) {
        if (p.valid[j] & bit)
            energy += std::abs(centre - luminance(image[j]));
    });
    return energy;
}
std::pair<double, double> unary(const Workspace &p, std::size_t i) {
    if (p.valid[i] == 1)
        return {0, hard};
    if (p.valid[i] == 2)
        return {hard, 0};
    if (p.quality) {
        const double preference = p.quality->advantage.pixels()[i];
        return {1e-7 + p.quality_strength * std::max(0., -preference) + .01 * p.quality_clip_a[i],
                p.quality_strength * std::max(0., preference) + .01 * p.quality_clip_b[i]};
    }
    const double a = detail(p, i, true), b = detail(p, i, false), sum = a + b + .01;
    return {.0005 + .0005 * std::max(0.0, b - a) / sum + .01 * p.clipped_a[i],
            .0005 * std::max(0.0, a - b) / sum + .01 * p.clipped_b[i]};
}
double edge_cost(const Workspace &p, std::size_t i, std::size_t j) {
    return .02 + 4 * (p.difference.pixels()[i] + p.difference.pixels()[j]);
}
double energy(const Workspace &p, std::span<const std::uint8_t> labels) {
    double e = 0;
    for (std::size_t i = 0; i < labels.size(); ++i)
        if (p.valid[i]) {
            const auto [a, b] = unary(p, i);
            e += labels[i] == 1 ? a : b;
            if (i % p.w + 1 < p.w && p.valid[i + 1] && labels[i] != labels[i + 1])
                e += edge_cost(p, i, i + 1);
            if (i / p.w + 1 < p.h && p.valid[i + p.w] && labels[i] != labels[i + p.w])
                e += edge_cost(p, i, i + p.w);
        }
    return e;
}
struct SeamDomains {
    std::vector<std::uint32_t> groups;
    std::vector<std::uint8_t> allowed{0}, frozen;
};
double colour_jump(const Colour &a, const Colour &b) {
    double sum = 0;
    for (std::size_t c = 0; c < 3; ++c)
        sum += std::abs(double(a[c]) - b[c]) / 3;
    return sum;
}
double native_edge_jump(const Workspace &p, std::size_t i, std::size_t j) {
    double value = 0;
    if ((p.valid[i] & 1) && (p.valid[j] & 1))
        value = colour_jump(p.a[i], p.a[j]);
    if ((p.valid[i] & 2) && (p.valid[j] & 2))
        value = std::max(value, colour_jump(p.b[i], p.b[j]));
    if (!p.local_contrast.empty())
        value = std::max({value, p.local_contrast[i], p.local_contrast[j]});
    return value;
}
DirectedSeamEdge directed_edge(const Workspace &p, std::size_t i, std::size_t j, double threshold) {
    const double native = native_edge_jump(p, i, j);
    const bool ab = (p.valid[i] & 1) && (p.valid[j] & 2);
    const bool ba = (p.valid[i] & 2) && (p.valid[j] & 1);
    const double jump_ab = ab ? colour_jump(p.a[i], p.b[j]) : 0;
    const double jump_ba = ba ? colour_jump(p.b[i], p.a[j]) : 0;
    return {i,
            j,
            edge_cost(p, i, j) + 4 * jump_ab,
            edge_cost(p, i, j) + 4 * jump_ba,
            !ab || jump_ab <= native + threshold,
            !ba || jump_ba <= native + threshold};
}
std::size_t directed_violations(const Workspace &p, std::span<const std::uint8_t> labels, double threshold) {
    std::size_t count = 0;
    for (std::size_t i = 0; i < labels.size(); ++i)
        if (p.valid[i])
            for (const auto j : {i % p.w + 1 < p.w ? i + 1 : no_node, i / p.w + 1 < p.h ? i + p.w : no_node})
                if (j != no_node && p.valid[j] && labels[i] != labels[j]) {
                    const auto e = directed_edge(p, i, j, threshold);
                    count += labels[i] == 1 ? !e.allow_ab : !e.allow_ba;
                }
    return count;
}
double directed_energy(const Workspace &p, std::span<const std::uint8_t> labels, double threshold) {
    double sum = 0;
    for (std::size_t i = 0; i < labels.size(); ++i)
        if (p.valid[i]) {
            const auto costs = unary(p, i);
            sum += labels[i] == 1 ? costs.first : costs.second;
            for (const auto j : {i % p.w + 1 < p.w ? i + 1 : no_node, i / p.w + 1 < p.h ? i + p.w : no_node})
                if (j != no_node && p.valid[j] && labels[i] != labels[j]) {
                    const auto e = directed_edge(p, i, j, threshold);
                    sum += labels[i] == 1 ? e.cost_ab : e.cost_ba;
                }
        }
    return sum;
}
std::optional<std::vector<std::uint8_t>> directed_seam_labels(const Workspace &p, const CompositionConfig &c,
                                                              PairComposition &out, bool use_regions,
                                                              std::size_t maximum_radius,
                                                              std::size_t maximum_rounds) {
    const auto *guidance = use_regions && out.region_guidance ? &*out.region_guidance : nullptr;
    const auto group_at = [&](std::size_t i) { return guidance ? guidance->groups[i] : 0U; };
    const auto allowed_at = [&](std::size_t i) {
        const auto g = group_at(i);
        return std::uint8_t(g ? p.valid[i] & guidance->allowed[g] : p.valid[i]);
    };
    std::size_t step = c.coarse_step;
    while (((p.w + step - 1) / step) * ((p.h + step - 1) / step) > 150000)
        step *= 2;
    out.coarse_step_used = step;
    const auto cw = (p.w + step - 1) / step;
    const auto ch = (p.h + step - 1) / step;
    std::vector<std::size_t> ids(cw * ch, no_node), pixels;
    std::vector<double> a, b;
    std::vector<std::uint32_t> groups;
    std::vector<std::uint8_t> allowed;
    std::vector<DirectedSeamEdge> edges;
    for (std::size_t y = 0; y < ch; ++y)
        for (std::size_t x = 0; x < cw; ++x) {
            const auto i =
                std::min(p.h - 1, y * step + step / 2) * p.w + std::min(p.w - 1, x * step + step / 2);
            if (!p.valid[i])
                continue;
            ids[y * cw + x] = pixels.size();
            pixels.push_back(i);
            const auto costs = unary(p, i);
            const double area = std::min(step, p.w - x * step) * std::min(step, p.h - y * step);
            a.push_back(p.valid[i] & 1 ? costs.first * area : 0);
            b.push_back(p.valid[i] & 2 ? costs.second * area : 0);
            groups.push_back(group_at(i));
            allowed.push_back(allowed_at(i));
        }
    for (std::size_t y = 0; y < ch; ++y)
        for (std::size_t x = 0; x < cw; ++x) {
            const auto i = y * cw + x;
            if (ids[i] == no_node)
                continue;
            for (const auto j : {x + 1 < cw ? i + 1 : no_node, y + 1 < ch ? i + cw : no_node})
                if (j != no_node && ids[j] != no_node) {
                    auto e = directed_edge(p, pixels[ids[i]], pixels[ids[j]], c.conflict_threshold);
                    e.a = ids[i];
                    e.b = ids[j];
                    e.cost_ab *= step;
                    e.cost_ba *= step;
                    e.allow_ab = e.allow_ba = true;
                    edges.push_back(e);
                }
        }
    const auto coarse = grouped_directed_binary_cut(a, b, edges, groups, allowed);
    if (!coarse.constraints_satisfied)
        return std::nullopt;
    out.coarse_nodes = a.size();
    std::vector<std::uint8_t> labels(p.valid.size());
    for (std::size_t y = 0; y < p.h; ++y)
        for (std::size_t x = 0; x < p.w; ++x) {
            const auto i = y * p.w + x;
            if (p.valid[i] == 1)
                labels[i] = 1;
            else if (p.valid[i] == 2)
                labels[i] = 2;
            else if (p.valid[i] == 3) {
                const auto id = ids[(y / step) * cw + x / step];
                labels[i] = id == no_node ? 2 : coarse.labels[id];
            }
        }
    if (guidance) {
        std::vector<std::uint8_t> chosen(guidance->allowed.size());
        for (std::size_t i = 0; i < pixels.size(); ++i)
            if (groups[i])
                chosen[groups[i]] = coarse.labels[i];
        for (std::size_t i = 0; i < labels.size(); ++i)
            if (const auto g = group_at(i))
                labels[i] = chosen[g] ? chosen[g] : (guidance->allowed[g] & 2 ? 2 : 1);
    }
    out.coarse_energy = directed_energy(p, labels, c.conflict_threshold);
    const bool initially_safe = directed_violations(p, labels, c.conflict_threshold) == 0;
    const auto initial_labels = labels;
    const auto start_radius = std::min(c.refine_radius, maximum_radius);
    for (std::size_t round = 0; round < maximum_rounds; ++round) {
        labels = initial_labels;
        auto radius = std::min(maximum_radius,
                               round ? std::max<std::size_t>(1, start_radius) * (std::size_t(1) << round)
                                     : start_radius);
        const auto distance = boundary_distance(p, labels, radius);
        std::size_t count = 0;
        for (auto d : distance)
            count += d >= 0;
        while (count > c.maximum_refine_nodes && radius > 0 && round == 0) {
            --radius;
            count = 0;
            for (auto d : distance)
                count += d >= 0 && d <= int(radius);
        }
        if (count > c.maximum_refine_nodes) {
            out.seam_attempts.push_back({radius, count, use_regions, "band_node_budget"});
            break;
        }
        if (count) {
            std::vector<std::size_t> indices(p.valid.size(), no_node);
            pixels.clear();
            a.clear();
            b.clear();
            groups.clear();
            allowed.clear();
            edges.clear();
            std::vector<std::uint8_t> fixed(guidance ? guidance->allowed.size() : 1);
            if (guidance)
                for (std::size_t i = 0; i < labels.size(); ++i)
                    if (group_at(i) && !(distance[i] >= 0 && distance[i] <= int(radius)))
                        fixed[group_at(i)] |= labels[i];
            bool fixed_conflict = false;
            for (auto value : fixed)
                fixed_conflict |= value == 3;
            if (fixed_conflict) {
                out.seam_attempts.push_back({radius, count, use_regions, "incompatible_fixed_region_labels"});
                continue;
            }
            for (std::size_t i = 0; i < labels.size(); ++i)
                if (distance[i] >= 0 && distance[i] <= int(radius)) {
                    indices[i] = pixels.size();
                    pixels.push_back(i);
                    const auto costs = unary(p, i);
                    a.push_back(p.valid[i] & 1 ? costs.first : 0);
                    b.push_back(p.valid[i] & 2 ? costs.second : 0);
                    const auto g = group_at(i);
                    groups.push_back(g);
                    allowed.push_back(g && fixed[g] ? std::uint8_t(allowed_at(i) & fixed[g]) : allowed_at(i));
                }
            for (std::size_t node = 0; node < pixels.size(); ++node) {
                const auto i = pixels[node];
                neighbours(i, p.w, p.h, [&](std::size_t j) {
                    if (!p.valid[j])
                        return;
                    auto e = directed_edge(p, i, j, c.conflict_threshold);
                    if (indices[j] != no_node) {
                        if (node < indices[j]) {
                            e.a = node;
                            e.b = indices[j];
                            edges.push_back(e);
                        }
                    } else if (labels[j] == 1) {
                        b[node] += e.cost_ba;
                        if (!e.allow_ba)
                            allowed[node] &= 1;
                    } else {
                        a[node] += e.cost_ab;
                        if (!e.allow_ab)
                            allowed[node] &= 2;
                    }
                });
            }
            const auto fine = grouped_directed_binary_cut(a, b, edges, groups, allowed);
            out.refine_nodes = a.size();
            if (!fine.constraints_satisfied) {
                out.seam_attempts.push_back({radius, count, use_regions, "infeasible_band_constraints"});
                continue;
            }
            for (std::size_t node = 0; node < pixels.size(); ++node)
                labels[pixels[node]] = fine.labels[node];
        }
        out.final_energy = directed_energy(p, labels, c.conflict_threshold);
        if (directed_violations(p, labels, c.conflict_threshold)) {
            out.seam_attempts.push_back({radius, count, use_regions, "full_pixel_audit_failed"});
            continue;
        }
        if (initially_safe && out.final_energy > out.coarse_energy + 1e-5 * std::max(1., out.coarse_energy))
            throw std::runtime_error("Directed fine seam increased feasible full-resolution energy");
        out.seam_attempts.push_back({radius, count, use_regions, "safe"});
        return labels;
    }
    if (initially_safe) {
        out.final_energy = out.coarse_energy;
        return initial_labels;
    }
    return std::nullopt;
}
bool quality_shape_agrees(const SourceQualityGuidance &q, std::size_t i, std::size_t j) {
    return q.source.valid.pixels()[i] && q.target.valid.pixels()[i] && q.source.valid.pixels()[j] &&
           q.target.valid.pixels()[j] && q.shape_correlation.pixels()[i] >= .97 &&
           q.shape_correlation.pixels()[j] >= .97;
}
std::pair<std::size_t, std::size_t> seam_conflicts(const Workspace &p, std::span<const std::uint8_t> labels) {
    std::size_t raw = 0, unexplained = 0;
    for (std::size_t i = 0; i < labels.size(); ++i)
        if (p.valid[i] == 3)
            for (const auto j : {i % p.w + 1 < p.w ? i + 1 : no_node, i / p.w + 1 < p.h ? i + p.w : no_node})
                if (j != no_node && p.valid[j] == 3 && labels[i] != labels[j] &&
                    (p.conflict[i] || p.conflict[j])) {
                    ++raw;
                    unexplained += !p.quality || !quality_shape_agrees(*p.quality, i, j);
                }
    return {raw, unexplained};
}
std::optional<SeamDomains> repair_domains(const Workspace &p, PairComposition &out,
                                          std::span<const std::uint8_t> baseline) {
    const auto n = p.valid.size();
    std::vector<std::uint32_t> parent(n), size(n, 1);
    std::iota(parent.begin(), parent.end(), 0);
    const auto find = [&](std::uint32_t v) {
        while (parent[v] != v) {
            parent[v] = parent[parent[v]];
            v = parent[v];
        }
        return v;
    };
    const auto unite = [&](std::size_t aa, std::size_t bb) {
        auto a = find(static_cast<std::uint32_t>(aa)), b = find(static_cast<std::uint32_t>(bb));
        if (a == b)
            return;
        if (size[a] < size[b] || (size[a] == size[b] && a > b))
            std::swap(a, b);
        parent[b] = a;
        size[a] += size[b];
    };
    SeamDomains domains;
    domains.groups.resize(n);
    domains.frozen.resize(n);
    for (std::size_t i = 0; i < n; ++i)
        if (p.valid[i] == 3)
            for (const auto j : {i % p.w + 1 < p.w ? i + 1 : no_node, i / p.w + 1 < p.h ? i + p.w : no_node})
                if (j != no_node && p.valid[j] == 3 && (p.conflict[i] || p.conflict[j]) &&
                    !quality_shape_agrees(*p.quality, i, j)) {
                    if (baseline[i] == baseline[j])
                        unite(i, j);
                    else {
                        domains.frozen[i] = baseline[i];
                        domains.frozen[j] = baseline[j];
                    }
                }
    if (out.region_guidance) {
        auto &g = *out.region_guidance;
        std::vector<std::uint8_t> base(g.allowed.size()), reject(g.allowed.size());
        for (std::size_t i = 0; i < n; ++i)
            if (g.groups[i])
                base[g.groups[i]] |= baseline[i];
        for (auto &m : g.associations)
            if (m.group && (base[m.group] == 3 || !(g.allowed[m.group] & base[m.group]))) {
                reject[m.group] = 1;
                m.seam_safety_rejected = true;
                ++g.safety_rejected_regions;
                --g.protected_regions;
                g.protected_pixels -= m.domain_pixels;
                m.group = 0;
            }
        for (auto &id : g.groups)
            if (reject[id])
                id = 0;
        std::vector<std::size_t> first(g.allowed.size(), no_node);
        for (std::size_t i = 0; i < n; ++i)
            if (const auto id = g.groups[i]) {
                if (first[id] == no_node)
                    first[id] = i;
                else
                    unite(first[id], i);
            }
    }
    std::vector<std::uint32_t> id(n);
    for (std::size_t i = 0; i < n; ++i)
        if (p.valid[i]) {
            const auto root = find(static_cast<std::uint32_t>(i));
            if (size[root] > 1) {
                if (!id[root]) {
                    id[root] = static_cast<std::uint32_t>(domains.allowed.size());
                    domains.allowed.push_back(3);
                }
                const auto g = id[root];
                domains.groups[i] = g;
                domains.allowed[g] &= p.valid[i];
                if (out.region_guidance && out.region_guidance->groups[i])
                    domains.allowed[g] &= out.region_guidance->allowed[out.region_guidance->groups[i]];
                if (domains.frozen[i])
                    domains.allowed[g] &= domains.frozen[i];
            }
        }
    for (std::size_t g = 1; g < domains.allowed.size(); ++g)
        if (!domains.allowed[g])
            return std::nullopt;
    return domains;
}
std::vector<std::uint8_t> seam_labels(const Workspace &p, const CompositionConfig &c, PairComposition &out,
                                      std::span<const std::uint8_t> frozen = {},
                                      const SeamDomains *domains = nullptr) {
    const auto *guidance = out.region_guidance ? &*out.region_guidance : nullptr;
    const std::span<const std::uint32_t> domain_groups =
        domains ? std::span<const std::uint32_t>(domains->groups)
                : (guidance ? std::span<const std::uint32_t>(guidance->groups)
                            : std::span<const std::uint32_t>{});
    const std::span<const std::uint8_t> domain_allowed =
        domains
            ? std::span<const std::uint8_t>(domains->allowed)
            : (guidance ? std::span<const std::uint8_t>(guidance->allowed) : std::span<const std::uint8_t>{});
    const auto group_at = [&](std::size_t i) { return domain_groups.empty() ? 0 : domain_groups[i]; };
    const auto allowed_at = [&](std::size_t i) {
        const auto g = group_at(i);
        auto allowed = std::uint8_t(g ? (p.valid[i] & domain_allowed[g]) : p.valid[i]);
        if (!frozen.empty() && frozen[i])
            allowed &= frozen[i];
        return allowed;
    };
    auto step = c.coarse_step;
    while (((p.w + step - 1) / step) * ((p.h + step - 1) / step) > 150'000)
        step *= 2;
    out.coarse_step_used = step;
    const auto cw = (p.w + step - 1) / step, ch = (p.h + step - 1) / step;
    std::vector<std::size_t> ids(cw * ch, no_node), pixels;
    std::vector<double> a, b;
    std::vector<SeamEdge> edges;
    std::vector<std::uint32_t> groups;
    std::vector<std::uint8_t> allowed;
    for (std::size_t y = 0; y < ch; ++y)
        for (std::size_t x = 0; x < cw; ++x) {
            const auto px = std::min(p.w - 1, x * step + step / 2),
                       py = std::min(p.h - 1, y * step + step / 2), i = py * p.w + px;
            if (!p.valid[i])
                continue;
            ids[y * cw + x] = pixels.size();
            pixels.push_back(i);
            const auto costs = unary(p, i);
            const double area = std::min(step, p.w - x * step) * std::min(step, p.h - y * step);
            a.push_back(p.valid[i] & 1 ? costs.first * area : 0);
            b.push_back(p.valid[i] & 2 ? costs.second * area : 0);
            groups.push_back(group_at(i));
            allowed.push_back(allowed_at(i));
        }
    for (std::size_t y = 0; y < ch; ++y)
        for (std::size_t x = 0; x < cw; ++x) {
            const auto i = y * cw + x;
            if (ids[i] == no_node)
                continue;
            for (const auto j : {x + 1 < cw ? i + 1 : no_node, y + 1 < ch ? i + cw : no_node})
                if (j != no_node && ids[j] != no_node)
                    edges.push_back({ids[i], ids[j], step * edge_cost(p, pixels[ids[i]], pixels[ids[j]])});
        }
    const auto cut = grouped_binary_cut(a, b, edges, groups, allowed);
    out.coarse_nodes = a.size();
    std::vector<std::uint8_t> labels(p.valid.size());
    for (std::size_t y = 0; y < p.h; ++y)
        for (std::size_t x = 0; x < p.w; ++x) {
            const auto i = y * p.w + x;
            if (p.valid[i] == 1)
                labels[i] = 1;
            else if (p.valid[i] == 2)
                labels[i] = 2;
            else if (p.valid[i] == 3) {
                const auto id = ids[(y / step) * cw + x / step];
                labels[i] = id == no_node ? 2 : cut.labels[id];
            }
        }
    if (!domain_groups.empty()) {
        std::vector<std::uint8_t> chosen(domain_allowed.size());
        for (std::size_t node = 0; node < pixels.size(); ++node)
            if (groups[node])
                chosen[groups[node]] = cut.labels[node];
        for (std::size_t i = 0; i < labels.size(); ++i)
            if (const auto g = group_at(i)) {
                if (!chosen[g])
                    chosen[g] = domain_allowed[g] & 2 ? 2 : 1;
                labels[i] = chosen[g];
            }
    }
    if (!frozen.empty())
        for (std::size_t i = 0; i < labels.size(); ++i)
            if (frozen[i])
                labels[i] = frozen[i];
    out.coarse_energy = energy(p, labels);
    auto radius = c.refine_radius;
    auto distance = boundary_distance(p, labels, radius);
    std::size_t count = 0;
    for (auto d : distance)
        if (d >= 0)
            ++count;
    while (count > c.maximum_refine_nodes && radius > 0) {
        --radius;
        count = 0;
        for (auto d : distance)
            if (d >= 0 && d <= static_cast<int>(radius))
                ++count;
    }
    if (count > 0 && count <= c.maximum_refine_nodes) {
        std::vector<std::size_t> indices(p.valid.size(), no_node);
        pixels.clear();
        a.clear();
        b.clear();
        edges.clear();
        groups.clear();
        allowed.clear();
        std::vector<std::uint8_t> fixed(domain_groups.empty() ? 1 : domain_allowed.size());
        if (!domain_groups.empty())
            for (std::size_t i = 0; i < labels.size(); ++i)
                if (group_at(i) && !(distance[i] >= 0 && distance[i] <= static_cast<int>(radius)))
                    fixed[group_at(i)] = labels[i];
        for (std::size_t i = 0; i < p.valid.size(); ++i)
            if (distance[i] >= 0 && distance[i] <= static_cast<int>(radius)) {
                indices[i] = pixels.size();
                pixels.push_back(i);
                const auto costs = unary(p, i);
                a.push_back(p.valid[i] & 1 ? costs.first : 0);
                b.push_back(p.valid[i] & 2 ? costs.second : 0);
                const auto g = group_at(i);
                groups.push_back(g);
                allowed.push_back(g && fixed[g] ? fixed[g] : allowed_at(i));
            }
        for (std::size_t node = 0; node < pixels.size(); ++node) {
            const auto i = pixels[node];
            neighbours(i, p.w, p.h, [&](auto j) {
                if (!p.valid[j])
                    return;
                const auto value = edge_cost(p, i, j);
                if (indices[j] != no_node) {
                    if (node < indices[j])
                        edges.push_back({node, indices[j], value});
                } else if (labels[j] == 1)
                    b[node] += value;
                else
                    a[node] += value;
            });
        }
        const auto refined = grouped_binary_cut(a, b, edges, groups, allowed);
        out.refine_nodes = a.size();
        for (std::size_t node = 0; node < pixels.size(); ++node)
            labels[pixels[node]] = refined.labels[node];
    }
    out.final_energy = energy(p, labels);
    if (out.final_energy > out.coarse_energy + 1e-5 * std::max(1.0, out.coarse_energy))
        throw std::runtime_error("Fine seam refinement increased full-resolution energy");
    return labels;
}
} // namespace
void validate_composition_config(const CompositionConfig &c) {
    validate_source_quality_config(c.quality);
    if (c.coarse_step < 1 || c.coarse_step > 16 || c.refine_radius > 32 || c.feather_radius > 8 ||
        c.maximum_canvas_pixels < 1 || c.maximum_canvas_pixels > 8'000'000 || c.maximum_refine_nodes < 1 ||
        c.maximum_refine_nodes > 250'000 || !std::isfinite(c.conflict_threshold) ||
        c.conflict_threshold <= 0 || c.conflict_threshold > .5 || !std::isfinite(c.quality_strength) ||
        c.quality_strength < 0 || c.quality_strength > .1)
        throw std::invalid_argument("Invalid composition input/configuration budget");
}
PairComposition compose_mapped_pair(const RgbImage &a, const RgbImage &b, const CompositionMapping &geometry,
                                    const CompositionConfig &c) {
    validate_composition_config(c);
    const auto aa = checked_area(a.width, a.height);
    const auto ba = checked_area(b.width, b.height);
    if (aa > 8000000 || ba > 8000000 || a.pixels.size() != 3 * aa || b.pixels.size() != 3 * ba)
        throw std::invalid_argument("Invalid mapped composition image buffer");
    const auto ox = geometry.origin_x;
    const auto oy = geometry.origin_y;
    const auto w = geometry.width;
    const auto height = geometry.height;
    if (!geometry.world_to_source || ox > 0 || oy > 0 || ox < -200000 || oy < -200000 || !w || !height ||
        geometry.photometric_patch_radius > 8 ||
        (geometry.require_photometric_shape &&
         (!geometry.require_photometric_validation || !geometry.photometric_patch_radius)) ||
        (geometry.protect_conflict_seams &&
         (geometry.maximum_seam_band_radius > 32 || geometry.maximum_seam_repair_rounds < 1 ||
          geometry.maximum_seam_repair_rounds > 3)))
        throw std::invalid_argument("Invalid mapped composition geometry");
    if (w > 16384 || height > 16384 || checked_area(w, height) > c.maximum_canvas_pixels)
        throw std::invalid_argument("Composition canvas budget exceeded");
    if (ox + static_cast<long long>(w) - 1 < static_cast<long long>(b.width) - 1 ||
        oy + static_cast<long long>(height) - 1 < static_cast<long long>(b.height) - 1)
        throw std::invalid_argument("Mapped composition would crop the target frame");
    if (!geometry.source_allowed.empty() && geometry.source_allowed.size() != w * height)
        throw std::invalid_argument("Mapped source eligibility shape differs");
    for (auto value : geometry.source_allowed)
        if (value > 1)
            throw std::invalid_argument("Invalid mapped source eligibility bit");
    const auto blank = [&] { return RgbImage{w, height, std::vector<std::uint8_t>(3 * w * height)}; };
    PairComposition out{
        blank(), blank(), blank(), blank(), blank(), blank(), FloatImage(w, height), FloatImage(w, height)};
    out.origin_x = ox;
    out.origin_y = oy;
    Workspace p(w, height);
    std::array<float, 256> lut{};
    for (std::size_t i = 0; i < 256; ++i)
        lut[i] = static_cast<float>(srgb_to_linear(i / 255.0));
    for (std::size_t y = 0; y < height; ++y)
        for (std::size_t x = 0; x < w; ++x) {
            const auto i = y * w + x;
            const Point2d q{double(ox) + x, double(oy) + y};
            if (geometry.source_allowed.empty() || geometry.source_allowed[i])
                if (const auto v = geometry.world_to_source(q)) {
                    if (!std::isfinite(v->x) || !std::isfinite(v->y))
                        throw std::invalid_argument("Nonfinite mapped source coordinate");
                    if (const auto colour = sample(a, *v, lut)) {
                        p.a[i] = *colour;
                        p.valid[i] |= 1;
                    }
                }
            if (q.x >= 0 && q.y >= 0 && q.x <= b.width - 1 && q.y <= b.height - 1) {
                const auto pixel = static_cast<std::size_t>(q.y) * b.width + static_cast<std::size_t>(q.x);
                for (std::size_t k = 0; k < 3; ++k)
                    p.b[i][k] = lut[b.pixels[3 * pixel + k]];
                p.valid[i] |= 2;
            }
            if (p.valid[i]) {
                ++out.covered_pixels;
                if (p.valid[i] == 3)
                    ++out.overlap_pixels;
                else if (p.valid[i] == 1)
                    ++out.source_only;
                else
                    ++out.target_only;
                for (std::size_t k = 0; k < 3; ++k) {
                    const bool source = p.valid[i] == 1 || (p.valid[i] == 3 && (x / 32 + y / 32) % 2);
                    out.naive_checkerboard.pixels[3 * i + k] =
                        byte(linear_to_srgb(source ? p.a[i][k] : p.b[i][k]));
                    out.coverage.pixels[3 * i + k] = 255;
                }
            }
        }
    fit_exposure(p, out.gain, out.bias);
    const PhotometrySampling photo_sampling{
        geometry.require_photometric_validation, geometry.photometric_patch_radius, ox, oy, b.width, b.height,
        geometry.require_photometric_shape};
    if (!adjust_radiometry(p, out, c, photo_sampling))
        fit_highlights(p, out);
    for (std::size_t i = 0; i < p.valid.size(); ++i) {
        if (p.valid[i] & 1)
            for (std::size_t k = 0; k < 3; ++k) {
                const double raw = p.a[i][k];
                if (raw >= .995)
                    p.clipped_a[i] = 1;
                if (raw >= lut[250])
                    p.quality_clip_a[i] = 1;
                double value = out.gain[k] * raw + out.bias[k];
                if (out.highlight_samples[k] >= 32 && raw > .98) {
                    const double t = std::clamp((raw - .98) / .02, 0.0, 1.0);
                    value += t * t * (3 - 2 * t) * (out.highlight_endpoint[k] - (out.gain[k] + out.bias[k]));
                }
                if ((value < 0 && raw > 0) || (value > 1 && raw < .995)) {
                    p.quality_clip_a[i] = 1;
                    p.introduced_clip_a[i] = 1;
                }
                p.a[i][k] = static_cast<float>(std::clamp(value, 0.0, 1.0));
            }
        if (p.valid[i] & 2)
            for (std::size_t k = 0; k < 3; ++k) {
                const double raw = p.b[i][k], value = out.target_gain[k] * raw + out.target_bias[k];
                if (raw >= .995)
                    p.clipped_b[i] = 1;
                if (raw >= lut[250])
                    p.quality_clip_b[i] = 1;
                if ((value < 0 && raw > 0) || (value > 1 && raw < .995)) {
                    p.quality_clip_b[i] = 1;
                    p.introduced_clip_b[i] = 1;
                }
                p.b[i][k] = static_cast<float>(std::clamp(value, 0.0, 1.0));
            }
        if (p.valid[i] == 3) {
            double difference = 0;
            for (std::size_t k = 0; k < 3; ++k)
                difference += std::abs(p.a[i][k] - p.b[i][k]) / 3;
            out.disagreement.pixels()[i] = static_cast<float>(difference);
        }
    }
    out.introduced_source_clipping = std::count(p.introduced_clip_a.begin(), p.introduced_clip_a.end(), 1);
    out.introduced_target_clipping = std::count(p.introduced_clip_b.begin(), p.introduced_clip_b.end(), 1);
    p.difference = local_average(out.disagreement, p.valid, 3);
    conflict_mask(p, c.conflict_threshold);
    if (c.quality_aware) {
        std::array<FloatImage, 2> luminances{FloatImage(w, height), FloatImage(w, height)};
        for (std::size_t i = 0; i < p.valid.size(); ++i) {
            luminances[0].pixels()[i] = static_cast<float>(luminance(p.a[i]));
            luminances[1].pixels()[i] = static_cast<float>(luminance(p.b[i]));
        }
        const auto analyze = [&](bool source) {
            std::vector<std::uint8_t> observed(w * height);
            for (std::size_t i = 0; i < observed.size(); ++i) {
                observed[i] = (p.valid[i] & (source ? 1 : 2)) ? 1 : 0;
            }
            return analyze_source_quality(luminances[source ? 0 : 1], observed,
                                          source ? p.quality_clip_a : p.quality_clip_b, c.quality);
        };
        std::vector<std::uint8_t> common(p.valid.size());
        for (std::size_t i = 0; i < common.size(); ++i)
            common[i] = p.valid[i] == 3 ? 1 : 0;
        auto qa = analyze(true), qb = analyze(false);
        auto comparison = compare_source_quality(luminances[0], luminances[1], common, qa, qb, c.quality,
                                                 out.radiometry.source_quantization_floor,
                                                 out.radiometry.target_quantization_floor);
        out.quality_guidance = SourceQualityGuidance{std::move(qa), std::move(qb), FloatImage(w, height),
                                                     std::move(comparison.shape_correlation),
                                                     std::move(comparison.blur_preference)};
        auto &q = *out.quality_guidance;
        q.introduced_source_clipping_pixels = out.introduced_source_clipping;
        q.introduced_target_clipping_pixels = out.introduced_target_clipping;
        q.source_quantization_floor = out.radiometry.source_quantization_floor;
        q.target_quantization_floor = out.radiometry.target_quantization_floor;
        for (std::size_t i = 0; i < p.valid.size(); ++i)
            if (p.valid[i] == 3 && q.source.valid.pixels()[i] && q.target.valid.pixels()[i] &&
                q.blur_preference.pixels()[i] >= -1) {
                const double na = std::max(double(q.source.noise_sigma.pixels()[i]),
                                           q.source_quantization_floor),
                             nb = std::max(double(q.target.noise_sigma.pixels()[i]),
                                           q.target_quantization_floor);
                const double preference = .7 * q.blur_preference.pixels()[i] +
                                          .3 * (nb * nb - na * na) / (na * na + nb * nb + 5e-5);
                q.advantage.pixels()[i] = static_cast<float>(preference);
                ++q.comparable_pixels;
                q.preferred_source += preference > .05;
                q.preferred_target += preference < -.05;
            }
        p.quality = &q;
        p.quality_strength = c.quality_strength;
    }
    if (c.region_aware)
        out.region_guidance =
            associate_mapped_regions(analyze_regions(a, c.regions), analyze_regions(b, c.regions),
                                     geometry.world_to_source, ox, oy, w, height, p.valid);
    std::vector<std::uint8_t> labels;
    std::vector<std::uint8_t> strict_no_feather;
    if (geometry.protect_conflict_seams) {
        p.local_contrast.resize(p.valid.size());
        for (std::size_t i = 0; i < p.valid.size(); ++i)
            if (p.valid[i])
                neighbours(i, p.w, p.h, [&](std::size_t j) {
                    if ((p.valid[i] & 1) && (p.valid[j] & 1))
                        p.local_contrast[i] = std::max(p.local_contrast[i], colour_jump(p.a[i], p.a[j]));
                    if ((p.valid[i] & 2) && (p.valid[j] & 2))
                        p.local_contrast[i] = std::max(p.local_contrast[i], colour_jump(p.b[i], p.b[j]));
                });
        for (std::size_t i = 0; i < p.valid.size(); ++i)
            if (p.valid[i])
                for (const auto j :
                     {i % p.w + 1 < p.w ? i + 1 : no_node, i / p.w + 1 < p.h ? i + p.w : no_node})
                    if (j != no_node && p.valid[j]) {
                        const auto e = directed_edge(p, i, j, c.conflict_threshold);
                        out.protected_conflict_edges += !e.allow_ab || !e.allow_ba;
                    }
        auto selected = directed_seam_labels(p, c, out, true, geometry.maximum_seam_band_radius,
                                             geometry.maximum_seam_repair_rounds);
        if (!selected && out.region_guidance) {
            auto &g = *out.region_guidance;
            g.seam_fallback = true;
            for (auto &m : g.associations)
                if (m.group) {
                    m.seam_safety_rejected = true;
                    m.group = 0;
                }
            g.safety_rejected_regions += g.protected_regions;
            g.protected_regions = 0;
            g.protected_pixels = 0;
            std::fill(g.groups.begin(), g.groups.end(), 0);
            selected = directed_seam_labels(p, c, out, false, geometry.maximum_seam_band_radius,
                                            geometry.maximum_seam_repair_rounds);
        }
        if (!selected) {
            out.seam_constraints_satisfied = false;
            out.seam_constraint_status = "incompatible_directed_seam_or_band_budget";
            out.panorama = out.naive_checkerboard;
            for (std::size_t i = 0; i < p.valid.size(); ++i)
                if (p.conflict[i]) {
                    ++out.conflict_pixels;
                    out.conflict_map.pixels[3 * i] = 255;
                    out.conflict_map.pixels[3 * i + 1] = 70;
                }
            return out;
        }
        labels = std::move(*selected);
        strict_no_feather.resize(p.valid.size());
        for (std::size_t i = 0; i < p.valid.size(); ++i)
            strict_no_feather[i] = p.conflict[i] != 0;
        const auto conflicts = seam_conflicts(p, labels);
        out.protected_seam_groups = out.region_guidance ? out.region_guidance->protected_regions : 0;
        out.unexplained_protected_seam_edges = directed_violations(p, labels, c.conflict_threshold);
        out.seam_constraints_satisfied = out.unexplained_protected_seam_edges == 0;
        out.seam_constraint_status =
            out.seam_constraints_satisfied ? "directed_observed_contrast_safe" : "directed_seam_audit_failed";
        if (out.quality_guidance) {
            auto &q = *out.quality_guidance;
            q.seam_safety_checked = true;
            q.selected_conflicting_edges = conflicts.first;
            q.selected_unexplained_edges = out.unexplained_protected_seam_edges;
        }
    } else if (out.region_guidance) {
        auto guidance = std::move(out.region_guidance);
        out.region_guidance.reset();
        auto baseline = seam_labels(p, c, out);
        const auto baseline_coarse = out.coarse_energy, baseline_final = out.final_energy;
        const auto baseline_nodes = out.coarse_nodes, baseline_refine = out.refine_nodes;
        out.region_guidance = std::move(guidance);
        auto &g = *out.region_guidance;
        // Keep both endpoints of every previously diagnosed conflict edge fixed.
        // Region constraints may improve ordinary seams, never reopen a conflict.
        std::vector<std::uint8_t> frozen(p.valid.size()), group_fixed(g.allowed.size());
        for (std::size_t i = 0; i < p.valid.size(); ++i)
            if (p.conflict[i]) {
                if (p.valid[i])
                    frozen[i] = baseline[i];
                neighbours(i, w, height, [&](auto j) {
                    if (p.valid[j])
                        frozen[j] = baseline[j];
                });
            }
        for (std::size_t i = 0; i < g.groups.size(); ++i)
            if (g.groups[i])
                group_fixed[g.groups[i]] |= frozen[i];
        std::vector<std::uint8_t> reject(g.allowed.size());
        for (auto &m : g.associations)
            if (m.group) {
                const auto mask = group_fixed[m.group];
                if (mask == 3 || (mask && !(g.allowed[m.group] & mask))) {
                    reject[m.group] = 1;
                    m.seam_safety_rejected = true;
                    ++g.safety_rejected_regions;
                    --g.protected_regions;
                    g.protected_pixels -= m.domain_pixels;
                    m.group = 0;
                } else if (mask)
                    g.allowed[m.group] &= mask;
            }
        for (auto &id : g.groups)
            if (reject[id])
                id = 0;
        labels = seam_labels(p, c, out, frozen);
        const auto conflicts = [&](const auto &selection) {
            std::size_t count = 0;
            for (std::size_t i = 0; i < p.valid.size(); ++i)
                if (p.valid[i] == 3)
                    for (auto j : {i % w + 1 < w ? i + 1 : no_node, i / w + 1 < height ? i + w : no_node})
                        if (j != no_node && p.valid[j] == 3 && selection[i] != selection[j] &&
                            (p.conflict[i] || p.conflict[j]))
                            ++count;
            return count;
        };
        g.baseline_conflicting_edges = conflicts(baseline);
        g.proposed_conflicting_edges = conflicts(labels);
        if (g.proposed_conflicting_edges > g.baseline_conflicting_edges) {
            // A colour region is not an object oracle. Preserve the known-safe seam
            // and retain only must-links already satisfied by that seam.
            g.seam_fallback = true;
            std::vector<std::uint8_t> seen(g.allowed.size());
            for (std::size_t i = 0; i < g.groups.size(); ++i)
                if (g.groups[i])
                    seen[g.groups[i]] |= baseline[i];
            for (auto &m : g.associations)
                if (m.group && seen[m.group] == 3) {
                    m.seam_safety_rejected = true;
                    ++g.safety_rejected_regions;
                    --g.protected_regions;
                    g.protected_pixels -= m.domain_pixels;
                    m.group = 0;
                }
            for (auto &id : g.groups)
                if (id && seen[id] == 3)
                    id = 0;
            labels = std::move(baseline);
            out.coarse_energy = baseline_coarse;
            out.final_energy = baseline_final;
            out.coarse_nodes = baseline_nodes;
            out.refine_nodes = baseline_refine;
        }
    } else
        labels = seam_labels(p, c, out);
    if (out.quality_guidance && !geometry.protect_conflict_seams) {
        auto &q = *out.quality_guidance;
        const auto proposed = seam_conflicts(p, labels);
        q.proposed_conflicting_edges = proposed.first;
        q.proposed_unexplained_edges = proposed.second;
        q.repaired_conflicting_edges = proposed.first;
        q.repaired_unexplained_edges = proposed.second;
        if (proposed.first) {
            auto previous = c;
            previous.quality_aware = false; // exactly one legacy comparison; no recursive retry
            auto baseline = compose_mapped_pair(a, b, geometry, previous);
            if (baseline.gain != out.gain || baseline.bias != out.bias ||
                baseline.target_gain != out.target_gain || baseline.target_bias != out.target_bias ||
                baseline.radiometry.reference != out.radiometry.reference ||
                baseline.radiometry.source_quantization_floor != out.radiometry.source_quantization_floor ||
                baseline.radiometry.target_quantization_floor != out.radiometry.target_quantization_floor)
                throw std::runtime_error("Quality safety comparison changed its radiometric input");
            if (baseline.panorama.width != w || baseline.panorama.height != height ||
                baseline.coverage.pixels != out.coverage.pixels)
                throw std::runtime_error("Quality safety comparison changed canvas coverage");
            std::vector<std::uint8_t> base_labels(p.valid.size());
            for (std::size_t i = 0; i < base_labels.size(); ++i)
                if (p.valid[i])
                    base_labels[i] = baseline.source_weight.pixels()[i] > .5 ? 1 : 2;
            const auto before = seam_conflicts(p, base_labels);
            q.seam_safety_checked = true;
            q.baseline_conflicting_edges = before.first;
            q.baseline_unexplained_edges = before.second;
            if (proposed.second > before.second) {
                if (const auto domains = repair_domains(p, out, base_labels)) {
                    ++q.repair_rounds;
                    q.repair_groups = domains->allowed.size() - 1;
                    labels = seam_labels(p, c, out, domains->frozen, &*domains);
                    const auto repaired = seam_conflicts(p, labels);
                    q.repaired_conflicting_edges = repaired.first;
                    q.repaired_unexplained_edges = repaired.second;
                }
                if (q.repaired_unexplained_edges > before.second) {
                    q.seam_safety_fallback = true;
                    q.selected_conflicting_edges = before.first;
                    q.selected_unexplained_edges = before.second;
                    baseline.quality_guidance = std::move(out.quality_guidance);
                    return baseline;
                }
            }
        }
        q.selected_conflicting_edges = q.repaired_conflicting_edges;
        q.selected_unexplained_edges = q.repaired_unexplained_edges;
    }
    const auto distance = boundary_distance(p, labels, c.feather_radius);
    std::vector<float> strict_alpha;
    if (geometry.protect_conflict_seams) {
        strict_alpha.resize(p.valid.size());
        for (std::size_t i = 0; i < p.valid.size(); ++i)
            if (p.valid[i]) {
                double alpha = labels[i] == 1 ? 1 : 0;
                if (p.valid[i] == 3 && !p.conflict[i] &&
                    (!out.region_guidance || !out.region_guidance->groups[i]) && c.feather_radius &&
                    distance[i] >= 0 && distance[i] < int(c.feather_radius)) {
                    const double factor = .5 * (distance[i] + .5) / (c.feather_radius + .5);
                    alpha = labels[i] == 1 ? .5 + factor : .5 - factor;
                }
                if (p.valid[i] == 1)
                    alpha = 1;
                else if (p.valid[i] == 2)
                    alpha = 0;
                strict_alpha[i] = float(alpha);
            }
        const auto violations = [&]() {
            std::size_t count = 0;
            for (std::size_t i = 0; i < p.valid.size(); ++i)
                if (p.valid[i])
                    for (const auto j :
                         {i % p.w + 1 < p.w ? i + 1 : no_node, i / p.w + 1 < p.h ? i + p.w : no_node})
                        if (j != no_node && p.valid[j] && strict_alpha[i] != strict_alpha[j]) {
                            double jump = 0;
                            for (std::size_t channel = 0; channel < 3; ++channel) {
                                const double left = double(strict_alpha[i]) * p.a[i][channel] +
                                                    (1 - double(strict_alpha[i])) * p.b[i][channel];
                                const double right = double(strict_alpha[j]) * p.a[j][channel] +
                                                     (1 - double(strict_alpha[j])) * p.b[j][channel];
                                jump += std::abs(left - right) / 3;
                            }
                            count += jump > native_edge_jump(p, i, j) + c.conflict_threshold + 1e-12;
                        }
            return count;
        };
        if (violations()) {
            out.feather_safety_fallback = true;
            for (std::size_t i = 0; i < p.valid.size(); ++i)
                if (p.valid[i])
                    strict_alpha[i] = labels[i] == 1 ? 1 : 0;
        }
        out.unexplained_protected_seam_edges = violations();
        out.seam_constraints_satisfied = out.unexplained_protected_seam_edges == 0;
        if (!out.seam_constraints_satisfied)
            out.seam_constraint_status = "final_linear_contrast_gate_failed";
    }
    out.linear_rgb.resize(p.valid.size());
    for (std::size_t i = 0; i < p.valid.size(); ++i)
        if (p.valid[i]) {
            double alpha = labels[i] == 1 ? 1 : 0;
            if (p.valid[i] == 3 && !p.conflict[i] && (strict_no_feather.empty() || !strict_no_feather[i]) &&
                (!out.region_guidance || !out.region_guidance->groups[i]) && c.feather_radius > 0 &&
                distance[i] >= 0 && distance[i] < static_cast<int>(c.feather_radius)) {
                const double factor = .5 * (distance[i] + .5) / (c.feather_radius + .5);
                alpha = labels[i] == 1 ? .5 + factor : .5 - factor;
            }
            if (p.valid[i] == 1)
                alpha = 1;
            else if (p.valid[i] == 2)
                alpha = 0;
            if (!strict_alpha.empty())
                alpha = strict_alpha[i];
            out.source_weight.pixels()[i] = static_cast<float>(alpha);
            if (alpha == 1)
                ++out.source_pixels;
            else if (alpha == 0)
                ++out.target_pixels;
            else
                ++out.blended_pixels;
            const std::array<std::uint8_t, 3> colour =
                alpha == 1 ? std::array<std::uint8_t, 3>{30, 170, 240}
                           : (alpha == 0 ? std::array<std::uint8_t, 3>{250, 165, 35}
                                         : std::array<std::uint8_t, 3>{180, 80, 220});
            for (std::size_t k = 0; k < 3; ++k) {
                const double value = alpha * p.a[i][k] + (1 - alpha) * p.b[i][k];
                out.linear_rgb[i][k] = float(value);
                out.panorama.pixels[3 * i + k] = byte(linear_to_srgb(value));
                out.source_map.pixels[3 * i + k] = colour[k];
            }
            if (p.conflict[i]) {
                ++out.conflict_pixels;
                out.conflict_map.pixels[3 * i] = 255;
                out.conflict_map.pixels[3 * i + 1] = 70;
            }
        }
    out.seam_overlay = out.panorama;
    for (std::size_t i = 0; i < p.valid.size(); ++i)
        if (p.valid[i]) {
            for (const auto j : {i % w + 1 < w ? i + 1 : no_node, i / w + 1 < height ? i + w : no_node})
                if (j != no_node && p.valid[j] && labels[i] != labels[j]) {
                    ++out.seam_edges;
                    const bool conflict =
                        p.valid[i] == 3 && p.valid[j] == 3 && (p.conflict[i] || p.conflict[j]);
                    if (conflict)
                        ++out.conflicting_seam_edges;
                    for (const auto at : {i, j}) {
                        out.seam_overlay.pixels[3 * at] = conflict ? 255 : 0;
                        out.seam_overlay.pixels[3 * at + 1] = conflict ? 0 : 255;
                        out.seam_overlay.pixels[3 * at + 2] = conflict ? 255 : 0;
                    }
                }
        }
    if (out.radiometry.quantization_propagated && out.radiometry.allow_render) {
        out.quantization_floor.emplace(w, height, -1);
        for (std::size_t i = 0; i < p.valid.size(); ++i)
            if (p.valid[i]) {
                const double weight = out.source_weight.pixels()[i];
                const auto value =
                    static_cast<float>(weight * out.radiometry.source_quantization_floor +
                                       (1 - weight) * out.radiometry.target_quantization_floor);
                out.quantization_floor->pixels()[i] = value;
                out.amplified_quantization_pixels += value > .02F;
            }
    }
    return out;
}
PairComposition compose_pair(const RgbImage &a, const RgbImage &b, const Homography &h,
                             const CompositionConfig &c) {
    const auto aa = checked_area(a.width, a.height);
    const auto ba = checked_area(b.width, b.height);
    if (aa > 8000000 || ba > 8000000 || a.pixels.size() != 3 * aa || b.pixels.size() != 3 * ba)
        throw std::invalid_argument("Invalid composition image buffer/budget");
    const auto inverse = invert_homography(h);
    if (!inverse)
        throw std::invalid_argument("Cannot compose singular geometry");
    double minx = 0, miny = 0, maxx = b.width - 1, maxy = b.height - 1, sign = 0;
    for (const Point2d corner :
         {Point2d{0, 0}, Point2d{double(a.width - 1), 0}, Point2d{double(a.width - 1), double(a.height - 1)},
          Point2d{0, double(a.height - 1)}}) {
        const double z = h[6] * corner.x + h[7] * corner.y + h[8];
        if (sign == 0)
            sign = z;
        else if (z * sign <= 0)
            throw std::invalid_argument("Projected image crosses the horizon");
        const auto p = project(h, corner);
        if (!p || std::abs(p->x) > 200000 || std::abs(p->y) > 200000)
            throw std::invalid_argument("Projected canvas is unbounded");
        minx = std::min(minx, p->x);
        miny = std::min(miny, p->y);
        maxx = std::max(maxx, p->x);
        maxy = std::max(maxy, p->y);
    }
    CompositionMapping mapping;
    mapping.origin_x = static_cast<long long>(std::floor(minx));
    mapping.origin_y = static_cast<long long>(std::floor(miny));
    mapping.width = static_cast<std::size_t>(std::ceil(maxx) - mapping.origin_x + 1);
    mapping.height = static_cast<std::size_t>(std::ceil(maxy) - mapping.origin_y + 1);
    mapping.world_to_source = [inverse](Point2d q) { return project(*inverse, q); };
    return compose_mapped_pair(a, b, mapping, c);
}
const RgbImage &renderable_panorama(const PairComposition &result) {
    if (!result.seam_constraints_satisfied)
        throw std::logic_error("Cannot publish a composition with incompatible seam constraints");
    if (!result.radiometry.allow_render)
        throw std::logic_error("Cannot publish a photometrically refused composition");
    return result.panorama;
}
} // namespace panorama
