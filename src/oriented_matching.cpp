#include "panorama/oriented_matching.hpp"
#include "panorama/adaptive_nonmaxima.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace panorama {
namespace {
constexpr double tau = 2 * std::numbers::pi;
double wrap(double angle) {
    angle = std::fmod(angle, tau);
    return angle < 0 ? angle + tau : angle;
}
double bilinear(const FloatImage &image, double x, double y) {
    if (!std::isfinite(x) || !std::isfinite(y) || x < 0 || y < 0 || x > image.width() - 1 || y > image.height() - 1)
        throw std::invalid_argument("Oriented sample outside image");
    const auto ix = static_cast<std::size_t>(x), iy = static_cast<std::size_t>(y);
    const auto jx = std::min(ix + 1, image.width() - 1), jy = std::min(iy + 1, image.height() - 1);
    const double fx = x - ix, fy = y - iy;
    const double v = (1 - fy) * ((1 - fx) * image.at(ix, iy) + fx * image.at(jx, iy)) +
                     fy * ((1 - fx) * image.at(ix, jy) + fx * image.at(jx, jy));
    if (!std::isfinite(v) || v < 0 || v > 1)
        throw std::invalid_argument("Invalid sampled linear luminance");
    return v;
}
void validate_image(const FloatImage &image) {
    if (image.pixels().size() > harris_pixel_budget)
        throw std::invalid_argument("Oriented image exceeds 8 million pixels");
    validate_finite(image);
    for (auto v : image.pixels())
        if (v < 0 || v > 1)
            throw std::invalid_argument("Oriented input must be linear luminance in [0,1]");
}
} // namespace
void validate_oriented_config(const OrientedConfig &c) {
    if (c.selection != OrientedSelection::strongest_response && c.selection != OrientedSelection::adaptive_spatial)
        throw std::invalid_argument("Invalid oriented source selection policy");
    if (c.descriptor != OrientedDescriptor::intensity_patch &&
        c.descriptor != OrientedDescriptor::gradient_histogram)
        throw std::invalid_argument("Invalid oriented descriptor kind");
    if (c.scales.empty() || c.scales.size() > 4 || c.scales.front() != 1 || c.maximum_detections < 4 ||
        c.maximum_detections > 1000 || c.patch_radius < 4 || c.patch_radius > 32 ||
        !std::isfinite(c.minimum_stddev) || c.minimum_stddev <= 0 || c.minimum_stddev > 0.5 ||
        !std::isfinite(c.grouping_radius) || c.grouping_radius < 0.5 || c.grouping_radius > 8 ||
        c.maximum_orientations < 1 || c.maximum_orientations > 2)
        throw std::invalid_argument("Invalid oriented feature configuration");
    double previous = 0;
    for (auto s : c.scales) {
        if (!std::isfinite(s) || s < 1 || s > 4 || s <= previous)
            throw std::invalid_argument("Pyramid scales must increase from 1 and not exceed 4");
        previous = s;
    }
}
FloatImage oriented_pyramid_level(const FloatImage &input, double scale) {
    validate_image(input);
    if (!std::isfinite(scale) || scale < 1 || scale > 4)
        throw std::invalid_argument("Invalid pyramid scale");
    const auto w = static_cast<std::size_t>(input.width() / scale),
               h = static_cast<std::size_t>(input.height() / scale);
    if (w == 0 || h == 0)
        throw std::invalid_argument("Pyramid level has no pixels");
    if (scale == 1)
        return input;
    const double sigma = 0.7 * std::sqrt(scale * scale - 1);
    const auto filtered = gaussian_blur(input, sigma);
    FloatImage result(w, h);
    for (std::size_t y = 0; y < h; ++y)
        for (std::size_t x = 0; x < w; ++x)
            result.at(x, y) = static_cast<float>(bilinear(filtered, (x + 0.5) * scale - 0.5, (y + 0.5) * scale - 0.5));
    return result;
}
std::vector<double> dominant_patch_orientations(const SobelResult &g, std::size_t x, std::size_t y, std::size_t r,
                                                std::size_t maximum) {
    if (r < 2 || r > 32 || maximum < 1 || maximum > 2 || g.x.width() != g.y.width() || g.x.height() != g.y.height() ||
        x < r || y < r || x + r >= g.x.width() || y + r >= g.x.height())
        throw std::invalid_argument("Invalid orientation neighbourhood");
    std::array<double, 36> histogram{};
    const double sigma = 0.5 * r;
    for (int dy = -static_cast<int>(r); dy <= static_cast<int>(r); ++dy)
        for (int dx = -static_cast<int>(r); dx <= static_cast<int>(r); ++dx) {
            if (dx * dx + dy * dy > static_cast<int>(r * r))
                continue;
            const auto px = static_cast<std::size_t>(static_cast<long long>(x) + dx),
                       py = static_cast<std::size_t>(static_cast<long long>(y) + dy);
            const double gx = g.x.at(px, py), gy = g.y.at(px, py);
            if (!std::isfinite(gx) || !std::isfinite(gy))
                throw std::invalid_argument("Non-finite orientation gradient");
            const double magnitude = std::hypot(gx, gy) * std::exp(-(dx * dx + dy * dy) / (2 * sigma * sigma));
            const double bin = wrap(std::atan2(gy, gx)) * 36 / tau;
            const auto index = static_cast<std::size_t>(bin) % 36;
            const double fraction = bin - std::floor(bin);
            histogram[index] += magnitude * (1 - fraction);
            histogram[(index + 1) % 36] += magnitude * fraction;
        }
    for (int pass = 0; pass < 2; ++pass) {
        auto smooth = histogram;
        for (std::size_t i = 0; i < 36; ++i)
            smooth[i] = (histogram[(i + 34) % 36] + 4 * histogram[(i + 35) % 36] + 6 * histogram[i] +
                         4 * histogram[(i + 1) % 36] + histogram[(i + 2) % 36]) /
                        16;
        histogram = smooth;
    }
    const auto peak = *std::max_element(histogram.begin(), histogram.end());
    if (peak <= 1e-12)
        return {};
    std::vector<std::size_t> peaks;
    for (std::size_t i = 0; i < 36; ++i)
        if (histogram[i] >= 0.8 * peak && histogram[i] >= histogram[(i + 35) % 36] &&
            histogram[i] > histogram[(i + 1) % 36])
            peaks.push_back(i);
    std::sort(peaks.begin(), peaks.end(),
              [&](auto a, auto b) { return histogram[a] != histogram[b] ? histogram[a] > histogram[b] : a < b; });
    if (peaks.size() > maximum)
        peaks.resize(maximum);
    std::vector<double> angles;
    for (auto i : peaks) {
        const double left = histogram[(i + 35) % 36], right = histogram[(i + 1) % 36],
                     denominator = left - 2 * histogram[i] + right;
        const double offset = denominator != 0 ? std::clamp(0.5 * (left - right) / denominator, -0.5, 0.5) : 0;
        angles.push_back(wrap((static_cast<double>(i) + offset) * tau / 36));
    }
    return angles;
}
std::optional<CanonicalPatch> sample_canonical_patch(const FloatImage &image, double x, double y, double angle,
                                                     std::size_t r, double floor) {
    if (r < 2 || r > 64 || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(angle) || !std::isfinite(floor) ||
        floor <= 0 || floor > 0.5)
        throw std::invalid_argument("Invalid canonical patch request");
    const double cosine = std::cos(angle), sine = std::sin(angle), extent = r * (std::abs(cosine) + std::abs(sine));
    if (x - extent < 0 || y - extent < 0 || x + extent > image.width() - 1 || y + extent > image.height() - 1)
        return std::nullopt;
    std::array<double, 81> values{};
    double mean = 0;
    for (std::size_t iy = 0; iy < 9; ++iy)
        for (std::size_t ix = 0; ix < 9; ++ix) {
            const double u = (static_cast<double>(ix) - 4) * r / 4, v = (static_cast<double>(iy) - 4) * r / 4;
            const auto value = bilinear(image, x + cosine * u - sine * v, y + sine * u + cosine * v);
            values[iy * 9 + ix] = value;
            mean += value;
        }
    mean /= 81;
    double squares = 0;
    for (auto v : values)
        squares += (v - mean) * (v - mean);
    const double deviation = std::sqrt(squares / 81);
    if (deviation < floor)
        return std::nullopt;
    CanonicalPatch patch;
    patch.mean = mean;
    patch.stddev = deviation;
    for (std::size_t i = 0; i < 81; ++i)
        patch.values[i] = static_cast<float>((values[i] - mean) / std::sqrt(squares));
    return patch;
}
OrientedFeatures extract_oriented_features(const FloatImage &input, const OrientedConfig &c) {
    validate_oriented_config(c);
    validate_image(input);
    OrientedFeatures result;
    result.descriptor = c.descriptor;
    result.selection = c.selection;
    const auto margin = static_cast<std::size_t>(std::ceil(std::sqrt(2.0) * c.patch_radius)) + 3;
    std::size_t total_pixels = 0;
    for (auto s : c.scales) {
        const auto w = static_cast<std::size_t>(input.width() / s), h = static_cast<std::size_t>(input.height() / s);
        total_pixels += w * h;
    }
    if (total_pixels > 16'000'000)
        throw std::invalid_argument("Pyramid exceeds 16 million pixels");
    for (std::size_t level = 0; level < c.scales.size(); ++level) {
        const double scale = c.scales[level];
        const auto w = static_cast<std::size_t>(input.width() / scale),
                   h = static_cast<std::size_t>(input.height() / scale);
        result.pyramid.push_back({scale, w, h});
        if (w <= 2 * margin || h <= 2 * margin)
            continue;
        auto [response, smooth, gradients] = detail::oriented_harris_level(oriented_pyramid_level(input, scale));
        // Release the response with the NMS masks before sampling descriptors.
        const auto points = [&](FloatImage scores) {
            NmsConfig nc;
            nc.border = margin;
            nc.maximum_points = c.maximum_detections / c.scales.size() +
                                (level < c.maximum_detections % c.scales.size() ? 1 : 0);
            const auto wanted = nc.maximum_points;
            if (c.selection == OrientedSelection::adaptive_spatial) {
                // Enumerate positive local maxima BEFORE spatial budget
                // allocation. The old absolute floor is retained; no camera,
                // matching outcome or per-image relative peak fraction enters.
                nc.relative_threshold = 0;
                nc.maximum_points = 1; // Full local-maxima mask is not truncated.
            }
            const auto nms = suppress_nonmaxima(scores, nc);
            auto &stats = result.pyramid.back();
            stats.candidates = nms.candidate_count;
            stats.local_maxima = nms.local_maximum_count;
            stats.positive_peak = nms.positive_peak;
            stats.selection_threshold = nms.threshold;
            if (c.selection == OrientedSelection::strongest_response)
                return nms.points;
            AdaptiveNonmaxConfig selection;
            selection.maximum_points = wanted;
            if (nms.local_maximum_count > selection.maximum_candidates)
                throw std::length_error("Spatial feature candidate work budget exhausted");
            std::vector<Keypoint> candidates;
            candidates.reserve(nms.local_maximum_count);
            for (std::size_t y = 0; y < scores.height(); ++y)
                for (std::size_t x = 0; x < scores.width(); ++x)
                    if (nms.local_maxima.at(x, y) > 0)
                        candidates.push_back({x, y, scores.at(x, y)});
            auto selected = select_adaptive_nonmaxima(candidates, selection);
            stats.selection_node_visits = selected.node_visits;
            if (!selected.completed)
                throw std::length_error("Spatial feature radius work budget exhausted");
            return selected.points;
        }(std::move(response));
        for (const auto &p : points) {
            const double x = (p.x + 0.5) * scale - 0.5, y = (p.y + 0.5) * scale - 0.5;
            std::size_t group = result.groups.size();
            double distance = c.grouping_radius * c.grouping_radius;
            for (std::size_t i = 0; i < result.groups.size(); ++i) {
                const auto &g = result.groups[i];
                const double d = (g.x - x) * (g.x - x) + (g.y - y) * (g.y - y);
                if (d < distance || (d == distance && i < group)) {
                    distance = d;
                    group = i;
                }
            }
            if (group == result.groups.size())
                result.groups.push_back({x, y, scale, p.response});
            const auto detection = result.detections.size();
            result.detections.push_back({group, level, p.x, p.y, x, y, scale, p.response});
            auto angles = c.normalize_orientation
                              ? dominant_patch_orientations(gradients, p.x, p.y, c.patch_radius, c.maximum_orientations)
                              : std::vector<double>{0};
            if (angles.empty())
                result.rejected.push_back({detection, 0, "no_orientation"});
            for (auto angle : angles) {
                const auto patch = sample_canonical_patch(smooth, p.x, p.y, angle, c.patch_radius, c.minimum_stddev);
                if (patch) {
                    OrientedPatch descriptor{group, detection, x, y, scale, angle, *patch};
                    if (c.descriptor == OrientedDescriptor::gradient_histogram) {
                        const auto gradient = sample_gradient_descriptor(gradients, p.x, p.y, angle, c.patch_radius);
                        if (!gradient) {
                            result.rejected.push_back({detection, angle, "unobservable_gradient_descriptor"});
                            continue;
                        }
                        descriptor.gradient = *gradient;
                    }
                    result.descriptors.push_back(descriptor);
                } else
                    result.rejected.push_back({detection, angle, "low_contrast_or_boundary"});
            }
        }
        result.pyramid.back().detections = points.size();
        for (const auto &d : result.descriptors)
            if (result.detections[d.detection].level == level)
                ++result.pyramid.back().descriptors;
    }
    return result;
}
OrientedMatches match_oriented_features(const OrientedFeatures &a, const OrientedFeatures &b,
                                        const MatchConfig &config) {
    validate_match_config(config);
    if (a.descriptor != b.descriptor ||
        (a.descriptor != OrientedDescriptor::intensity_patch && a.descriptor != OrientedDescriptor::gradient_histogram))
        throw std::invalid_argument("Oriented descriptor kinds differ or are invalid");
    const bool gradient = a.descriptor == OrientedDescriptor::gradient_histogram;
    const auto n = a.groups.size(), m = b.groups.size();
    if (n > 1000 || m > 1000 || a.descriptors.size() > 2000 || b.descriptors.size() > 2000 ||
        (!a.descriptors.empty() && b.descriptors.size() > matching_pair_budget / a.descriptors.size()))
        throw std::invalid_argument("Oriented matcher budget exceeded");
    for (const auto *features : {&a, &b})
        for (const auto &d : features->descriptors) {
            if (d.group >= features->groups.size())
                throw std::invalid_argument("Oriented descriptor group outside set");
            double norm = 0;
            const auto vector = gradient ? std::span<const float>(d.gradient.values) : std::span<const float>(d.patch.values);
            for (auto v : vector) {
                if (!std::isfinite(v) || (gradient && v < 0))
                    throw std::invalid_argument("Non-finite oriented vector");
                norm += static_cast<double>(v) * v;
            }
            if (std::abs(norm - 1) > 1e-3)
                throw std::invalid_argument("Oriented descriptor is not unit normalized");
        }
    constexpr auto none = std::numeric_limits<std::size_t>::max();
    struct Cell {
        double square = std::numeric_limits<double>::infinity();
        std::size_t a = none, b = none;
    };
    struct Near {
        std::size_t first = none, second = none;
        double d1 = std::numeric_limits<double>::infinity(), d2 = std::numeric_limits<double>::infinity();
        void add(std::size_t group, double d) {
            if (!std::isfinite(d))
                return;
            if (d < d1 || (d == d1 && group < first)) {
                second = first;
                d2 = d1;
                first = group;
                d1 = d;
            } else if (d < d2 || (d == d2 && group < second)) {
                second = group;
                d2 = d;
            }
        }
        bool good(double r) const { return second != none && d2 > 1e-24 && d1 < r * r * d2; }
    };
    // Variants of one physical point can be interleaved across pyramid levels.
    std::vector<std::size_t> head(n, none), next(a.descriptors.size());
    for (std::size_t i = 0; i < a.descriptors.size(); ++i) {
        auto &first = head[a.descriptors[i].group];
        next[i] = first;
        first = i;
    }
    std::vector<Cell> row(m), winners(n);
    std::vector<Near> forward(n), reverse(m);
    for (std::size_t group = 0; group < n; ++group) {
        if (head[group] == none)
            continue;
        std::fill(row.begin(), row.end(), Cell{});
        for (auto i = head[group]; i != none; i = next[i]) {
            const auto &x = a.descriptors[i];
            const auto av = gradient ? std::span<const float>(x.gradient.values) : std::span<const float>(x.patch.values);
            for (std::size_t j = 0; j < b.descriptors.size(); ++j) {
                const auto &y = b.descriptors[j];
                const auto bv = gradient ? std::span<const float>(y.gradient.values) : std::span<const float>(y.patch.values);
                double square = 0;
                for (std::size_t k = 0; k < av.size(); ++k) {
                    const double d = static_cast<double>(av[k]) - bv[k];
                    square += d * d;
                }
                auto &best = row[y.group];
                if (square < best.square || (square == best.square && std::pair{i, j} < std::pair{best.a, best.b}))
                    best = {square, i, j};
            }
        }
        // Offer each physical pair once, after all its variants have competed.
        for (std::size_t j = 0; j < m; ++j) {
            forward[group].add(j, row[j].square);
            reverse[j].add(group, row[j].square);
        }
        if (forward[group].first != none)
            winners[group] = row[forward[group].first];
    }
    OrientedMatches result;
    for (std::size_t i = 0; i < n; ++i) {
        const auto &near = forward[i];
        OrientedProposal p;
        p.query_group = i;
        if (near.first != none) {
            const auto &cell = winners[i];
            p.train_group = near.first;
            p.left_descriptor = cell.a;
            p.right_descriptor = cell.b;
            p.distance = std::sqrt(near.d1);
            p.second_distance = near.second != none ? std::sqrt(near.d2) : 0;
            p.ratio = near.second != none && near.d2 > 0 ? std::sqrt(near.d1 / near.d2) : 1;
            if (near.second == none)
                p.decision = MatchDecision::NoSecondNeighbour;
            else if (!near.good(config.ratio))
                p.decision = MatchDecision::ForwardRatio;
            else if (near.d1 > config.maximum_distance * config.maximum_distance)
                p.decision = MatchDecision::Distance;
            else if (reverse[near.first].first != i)
                p.decision = MatchDecision::NotMutual;
            else if (!reverse[near.first].good(config.ratio))
                p.decision = MatchDecision::ReverseRatio;
            else {
                p.decision = MatchDecision::Accepted;
                result.matches.push_back(p);
            }
        }
        result.proposals.push_back(p);
    }
    return result;
}
} // namespace panorama
