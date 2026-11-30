#include "planar_exposure_review.hpp"

#include "panorama/codecs.hpp"
#include "panorama/detail/dense_normal.hpp"
#include "panorama/detail/native_descriptor_filter.hpp"
#include "panorama/series_photometry.hpp"

#include <algorithm>
#include <limits>
#include <fstream>
#include <iomanip>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>

namespace panorama::detail {
namespace {
const auto linear = [] {
    std::array<double, 256> values{};
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = srgb_to_linear(double(i) / 255);
    return values;
}();

double luma(double r, double g, double b) {
    return .2126 * r + .7152 * g + .0722 * b;
}

std::optional<double> acquired_luma(const RgbImage &image, Point2d p) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || p.x < 0 || p.y < 0 ||
        p.x > image.width - 1 || p.y > image.height - 1)
        return {};
    const auto x = std::size_t(p.x), y = std::size_t(p.y);
    const auto xx = std::min(x + 1, image.width - 1), yy = std::min(y + 1, image.height - 1);
    const auto u = p.x - x, v = p.y - y;
    const std::array weights{(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v};
    const std::array pixels{y * image.width + x, y * image.width + xx,
                            yy * image.width + x, yy * image.width + xx};
    std::array<double, 3> rgb{};
    for (std::size_t i = 0; i < weights.size(); ++i) {
        if (weights[i] == 0)
            continue;
        for (std::size_t channel = 0; channel < 3; ++channel) {
            const auto code = image.pixels[3 * pixels[i] + channel];
            if (code <= 8 || code >= 247)
                return {};
            rgb[channel] += weights[i] * linear[code];
        }
    }
    return luma(rgb[0], rgb[1], rgb[2]);
}

struct Sample {
    std::size_t first, second;
    Point2d left, right;
    std::size_t fold;
    double log_ratio;
};

std::optional<double> patch_log_ratio(const RgbImage &a, const RgbImage &b, const ForwardSourceMesh &ma,
                                      const ForwardSourceMesh &mb, Point2d p, Point2d q, int radius,
                                      double reservation, std::size_t iterations) {
    const auto world = ma.original_to_reference(p);
    const auto predicted = world ? mb.reference_to_original(*world, iterations) : std::nullopt;
    if (!predicted || radius + 1 > reservation)
        return {};
    const Point2d offset{q.x - predicted->x, q.y - predicted->y};
    double left = 0, right = 0;
    for (int y = -radius; y <= radius; ++y)
        for (int x = -radius; x <= radius; ++x) {
            const Point2d position{p.x + x, p.y + y};
            const auto mapped = ma.original_to_reference(position);
            const auto target = mapped ? mb.reference_to_original(*mapped, iterations) : std::nullopt;
            if (!target)
                return {};
            const Point2d shifted{target->x + offset.x, target->y + offset.y};
            // All contributing original bilinear taps fit in the reserved square.
            if (std::max(std::abs(shifted.x - q.x), std::abs(shifted.y - q.y)) + 1 > reservation)
                return {};
            const auto u = acquired_luma(a, position), v = acquired_luma(b, shifted);
            if (!u || !v)
                return {};
            left += *u;
            right += *v;
        }
    return std::log(right / left);
}

std::vector<Sample> measure_patches(std::span<const RgbImage> images, const NativeImageGeometryAudit &audit,
                                   int radius, double reservation) {
    const auto &config = audit.configuration;
    const auto &meshes = audit.source_meshes;
    std::vector<Sample> samples;
    std::set<std::array<long, 6>> seen;
    // Equal-area blocks in the fixed reference chart. Patches from separate
    // roles are also checked on the two acquired image grids before fitting.
    const auto block = 8 * reservation;
    for (const auto &row : audit.observations) {
        if (!row.match_valid || row.symmetric_drift > config.maximum_p95_drift ||
            row.predicted_distance < 0 || row.predicted_distance > config.maximum_patch_distance)
            continue;
        auto a = row.source, b = row.target;
        auto p = row.source_point, q = row.matched;
        if (a > b) {
            std::swap(a, b);
            std::swap(p, q);
        }
        if (!seen.insert({long(a), long(b), std::lround(p.x), std::lround(p.y),
                          std::lround(q.x), std::lround(q.y)}).second)
            continue;
        const auto world = meshes[a].original_to_reference(p);
        if (!world)
            continue;
        const auto ratio = patch_log_ratio(images[a], images[b], meshes[a], meshes[b], p, q, radius,
                                           reservation, config.maximum_inverse_iterations);
        if (ratio) {
            const auto diagonal = std::floor(world->x / block) + std::floor(world->y / block);
            samples.push_back({a, b, p, q, std::size_t(std::fmod(std::abs(diagonal), 2)), *ratio});
        }
    }
    return samples;
}

struct Error {
    double median = -1, p95 = -1;
    bool improves_on(const Error &before) const {
        return median >= 0 && p95 >= 0 && median < before.median && p95 < before.p95;
    }
};
double percentile(std::span<double> values, std::size_t percent) {
    const auto position = values.begin() + (values.size() - 1) * percent / 100;
    std::nth_element(values.begin(), position, values.end());
    return *position;
}
Error errors(std::vector<double> &values) {
    if (values.empty())
        return {};
    return {percentile(values, 50), percentile(values, 95)};
}

struct Fold {
    std::size_t training = 0, validation = 0, seam_edges = 0;
    Error before, after, seam_before, seam_after;
    std::vector<double> gains;
    double display_curve = 0;
    bool supported() const {
        return after.improves_on(before) && seam_after.improves_on(seam_before);
    }
};

std::vector<double> fit_log_gains(std::span<const Sample *const> training, std::size_t frames,
                                  std::size_t reference, const radiometry::FitConfig &config) {
    const auto size = frames - 1;
    const auto slot = [reference](std::size_t frame) { return frame - std::size_t(frame > reference); };
    std::vector<double> logs(frames), residuals(training.size());
    for (std::size_t iteration = 0; iteration < config.iterations; ++iteration) {
        const auto error = [&](const Sample &s) {
            return std::abs(logs[s.first] - logs[s.second] - s.log_ratio);
        };
        std::ranges::transform(training, residuals.begin(), [&](const Sample *s) { return error(*s); });
        const auto cutoff = iteration ? std::max(1e-6, 1.345 * 1.4826 * percentile(residuals, 50))
                                      : std::numeric_limits<double>::infinity();
        std::vector<double> normal(size * size), rhs(size);
        for (const auto *s : training) {
            const auto a = slot(s->first), b = slot(s->second);
            const auto e = error(*s);
            const auto weight = e > cutoff ? cutoff / e : 1.;
            if (s->first != reference) {
                normal[a * size + a] += weight;
                rhs[a] -= weight * s->log_ratio;
            }
            if (s->second != reference) {
                normal[b * size + b] += weight;
                rhs[b] += weight * s->log_ratio;
            }
            if (s->first != reference && s->second != reference) {
                normal[a * size + b] -= weight;
                normal[b * size + a] -= weight;
            }
        }
        std::vector<double> x;
        if (!solve_positive_normal(std::move(normal), rhs, x))
            return {};
        for (std::size_t frame = 0; frame < frames; ++frame)
            if (frame != reference)
                logs[frame] = x[slot(frame)];
    }
    const auto maximum = std::log(config.maximum_gain);
    if (std::ranges::any_of(logs, [maximum](double x) { return std::abs(x) > maximum; }))
        return {};
    return logs;
}

bool connected(std::span<const Sample *const> rows, std::size_t frames) {
    std::vector<std::size_t> component(frames);
    std::iota(component.begin(), component.end(), 0);
    const auto root = [&](std::size_t frame) {
        while (component[frame] != frame)
            frame = component[frame];
        return frame;
    };
    for (const auto *row : rows)
        component[root(row->first)] = root(row->second);
    for (std::size_t frame = 1; frame < frames; ++frame)
        if (root(frame) != root(0))
            return false;
    return true;
}

Fold validate_exposure(std::span<const Sample> samples, std::size_t heldout, std::size_t frames,
                       std::size_t reference, double reservation, const radiometry::FitConfig &config) {
    const auto spacing = 2 * reservation;
    using Bin = std::pair<long, long>;
    const auto bin = [spacing](Point2d p) {
        return Bin{long(std::floor(p.x / spacing)), long(std::floor(p.y / spacing))};
    };
    std::vector<std::map<Bin, std::vector<Point2d>>> occupied(frames);
    std::vector<const Sample *> training, validation;
    for (const auto &s : samples)
        if (s.fold == heldout) {
            validation.push_back(&s);
            occupied[s.first][bin(s.left)].push_back(s.left);
            occupied[s.second][bin(s.right)].push_back(s.right);
        }
    const auto disjoint = [&](std::size_t frame, Point2d p) {
        const auto [x, y] = bin(p);
        for (long j = y - 1; j <= y + 1; ++j)
            for (long i = x - 1; i <= x + 1; ++i)
                if (const auto found = occupied[frame].find({i, j}); found != occupied[frame].end())
                    for (const auto q : found->second)
                        if (std::max(std::abs(p.x - q.x), std::abs(p.y - q.y)) <= spacing)
                            return false;
        return true;
    };
    for (const auto &s : samples)
        if (s.fold != heldout && disjoint(s.first, s.left) && disjoint(s.second, s.right))
            training.push_back(&s);
    Fold out;
    out.training = training.size();
    out.validation = validation.size();
    if (out.training < config.minimum_training || out.validation < config.minimum_validation ||
        !connected(training, frames) || !connected(validation, frames))
        return out;
    const auto logs = fit_log_gains(training, frames, reference, config);
    if (logs.empty())
        return out;
    std::vector<double> before, after;
    for (const auto *s : validation) {
        before.push_back(std::abs(s->log_ratio));
        after.push_back(std::abs(s->log_ratio - logs[s->first] + logs[s->second]));
    }
    out.before = errors(before);
    out.after = errors(after);
    for (const auto value : logs)
        out.gains.push_back(std::exp(value));
    return out;
}

double display_tone(double x, double curve) {
    return curve > 0 ? std::log1p(curve * x) / curve : x;
}

RgbImage render_exposure(const RgbImage &preview, const RgbImage &owner, Fold &fit) {
    double peak = 0;
    const auto area = preview.width * preview.height;
    for (std::size_t p = 0; p < area; ++p)
        if (const auto source = owner.pixels[3 * p])
            for (std::size_t c = 0; c < 3; ++c)
                peak = std::max(peak, fit.gains.at(source - 1) * linear[preview.pixels[3 * p + c]]);
    // Use one monotone display curve for the entire mosaic, preserving
    // low-light slope and RGB ratios while reserving the saturation code.
    const auto white = linear[254];
    if (peak > white) {
        double lo = 0, hi = 1;
        while (display_tone(peak, hi) > white)
            hi *= 2;
        for (unsigned i = 0; i < 64; ++i) {
            const auto mid = (lo + hi) * .5;
            if (display_tone(peak, mid) > white)
                lo = mid;
            else
                hi = mid;
        }
        fit.display_curve = hi;
    }
    auto corrected = preview;
    for (std::size_t p = 0; p < area; ++p)
        if (const auto source = owner.pixels[3 * p]) {
            std::array<double, 3> rgb{};
            for (std::size_t c = 0; c < 3; ++c)
                rgb[c] = fit.gains[source - 1] * linear[preview.pixels[3 * p + c]];
            const auto high = *std::ranges::max_element(rgb);
            const auto factor = high > 0 ? display_tone(high, fit.display_curve) / high : 1.;
            for (std::size_t c = 0; c < 3; ++c)
                corrected.pixels[3 * p + c] = std::uint8_t(std::lround(255 * linear_to_srgb(factor * rgb[c])));
        }
    return corrected;
}

void compare_seams(const RgbImage &before, const RgbImage &after, const RgbImage &owner, Fold &fit) {
    const auto intensity = [](const RgbImage &image, std::size_t p) {
        return luma(linear[image.pixels[3 * p]], linear[image.pixels[3 * p + 1]], linear[image.pixels[3 * p + 2]]);
    };
    std::vector<double> a, b;
    for (std::size_t y = 0; y < before.height; ++y)
        for (std::size_t x = 0; x < before.width; ++x) {
            const auto p = y * before.width + x;
            const auto label = owner.pixels[3 * p];
            if (!label)
                continue;
            for (const auto q : {x + 1 < before.width ? p + 1 : p,
                                  y + 1 < before.height ? p + before.width : p}) {
                if (!owner.pixels[3 * q] || owner.pixels[3 * q] == label)
                    continue;
                a.push_back(std::abs(intensity(before, p) - intensity(before, q)));
                b.push_back(std::abs(intensity(after, p) - intensity(after, q)));
            }
        }
    fit.seam_edges = a.size();
    fit.seam_before = errors(a);
    fit.seam_after = errors(b);
}
} // namespace

void write_planar_exposure_review(const std::filesystem::path &output, std::span<const RgbImage> images,
                                  const NativeImageGeometryAudit &audit, std::size_t reference,
                                  const RgbImage &preview, const RgbImage &ownership) {
    const SeriesPhotometryConfig policy;
    const auto &gates = audit.configuration;
    const auto reservation = double(gates.patch_radius + gates.search_radius + native_descriptor_filter_radius);
    const auto samples = measure_patches(images, audit, int(policy.patch_radius), reservation);
    std::array<Fold, 2> folds;
    RgbImage display{};
    for (std::size_t i = 0; i < folds.size(); ++i) {
        auto &fold = folds[i];
        fold = validate_exposure(samples, i, images.size(), reference, reservation, policy.fit);
        if (fold.gains.empty())
            continue;
        auto corrected = render_exposure(preview, ownership, fold);
        compare_seams(preview, corrected, ownership, fold);
        // The displayed fold is fixed before any results are read.
        if (i == 0 && fold.supported())
            display = std::move(corrected);
    }
    const bool supported = folds[0].supported() && folds[1].supported();
    if (supported)
        write_rgb_png(output / "planar-exposure-review.png", display);

    std::ofstream report(output / "exposure-review.json");
    report << std::boolalpha << std::setprecision(17)
           << "{\"status\":\"" << (supported ? "exposure_review_written" : "exposure_review_refused")
           << "\",\"image\":" << (supported ? "\"planar-exposure-review.png\"" : "null")
           << ",\"reference\":" << reference
           << ",\"published_panorama\":false,\"folds\":[";
    for (std::size_t i = 0; i < folds.size(); ++i) {
        const auto &f = folds[i];
        if (i)
            report << ',';
        report << "{\"training\":" << f.training << ",\"validation\":" << f.validation
               << ",\"supported\":" << f.supported() << ",\"log_median_before\":" << f.before.median
               << ",\"log_median_after\":" << f.after.median << ",\"log_p95_before\":" << f.before.p95
               << ",\"log_p95_after\":" << f.after.p95 << ",\"seam_edges\":" << f.seam_edges
               << ",\"seam_median_before\":" << f.seam_before.median << ",\"seam_median_after\":" << f.seam_after.median
               << ",\"seam_p95_before\":" << f.seam_before.p95 << ",\"seam_p95_after\":" << f.seam_after.p95
               << ",\"display_curve\":" << f.display_curve << ",\"gains\":[";
        for (std::size_t k = 0; k < f.gains.size(); ++k) {
            if (k)
                report << ',';
            report << f.gains[k];
        }
        report << "]}";
    }
    report << "]}\n";
    report.close();
    if (!report)
        throw std::runtime_error("Cannot write planar exposure evidence");
}
} // namespace panorama::detail
