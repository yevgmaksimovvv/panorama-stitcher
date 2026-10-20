#include "panorama/guided_matching.hpp"
#include "panorama/detail/direct_patch.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace panorama {
namespace {
std::optional<double> interpolate(const FloatImage &image, Point2d p) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || p.x < 0 || p.y < 0 || p.x > image.width() - 1 ||
        p.y > image.height() - 1)
        return std::nullopt;
    const auto x = static_cast<std::size_t>(p.x), y = static_cast<std::size_t>(p.y);
    const auto xx = std::min(x + 1, image.width() - 1), yy = std::min(y + 1, image.height() - 1);
    const double u = p.x - x, v = p.y - y;
    const double value = (1 - u) * (1 - v) * image.at(x, y) + u * (1 - v) * image.at(xx, y) +
                         (1 - u) * v * image.at(x, yy) + u * v * image.at(xx, yy);
    if (!std::isfinite(value) || value < 0 || value > 1)
        throw std::invalid_argument("Invalid guided patch luminance");
    return value;
}
std::optional<Point2d> translation_step(const FloatImage &target, const CanonicalPatch &source_patch,
                                        const Homography &h, Point2d source, Point2d target_centre,
                                        const GuidedConfig &c) {
    const auto predicted = project(h, source);
    if (!predicted)
        return {};
    std::array<Point2d, 81> locations;
    for (std::size_t k = 0; k < locations.size(); ++k) {
        const auto p = project(h, {source.x + (double(k % 9) - 4) * c.patch_radius / 4,
                                   source.y + (double(k / 9) - 4) * c.patch_radius / 4});
        if (!p)
            return {};
        locations[k] = {2 * p->x / (target.width() - 1) - 1, 2 * p->y / (target.height() - 1) - 1};
    }
    auto shift = identity_homography;
    shift[2] = 2 * (target_centre.x - predicted->x) / (target.width() - 1);
    shift[5] = 2 * (target_centre.y - predicted->y) / (target.height() - 1);
    std::array<Homography, 8> d{};
    d[0][2] = 2. / (target.width() - 1);
    d[1][5] = 2. / (target.height() - 1);
    const auto lin =
        detail::linearize_direct_patch(target, source_patch, locations, shift, d, true, c.minimum_stddev);
    if (!lin.observed)
        return {};
    double xx = 0, xy = 0, yy = 0, rx = 0, ry = 0;
    for (std::size_t k = 0; k < 81; ++k) {
        const auto gx = lin.jacobian[k][0], gy = lin.jacobian[k][1], r = lin.residuals[k];
        xx += gx * gx;
        xy += gx * gy;
        yy += gy * gy;
        rx += gx * r;
        ry += gy * r;
    }
    const auto determinant = xx * yy - xy * xy, trace = xx + yy;
    if (trace <= 1e-20 || determinant <= 1e-8 * trace * trace)
        return {}; // aperture-ambiguous: retain the measured discrete result
    Point2d step{(-yy * rx + xy * ry) / determinant, (xy * rx - xx * ry) / determinant};
    const auto scale = std::max({1., std::abs(step.x), std::abs(step.y)});
    step.x /= scale;
    step.y /= scale;
    return step;
}
template <class Cost, class Step>
std::pair<Point2d, double> search_centre(Point2d observed, std::span<const double> offsets, double limit,
                                         Cost cost, Step step_proposal) {
    auto refined = observed;
    double distance = cost(observed);
    for (double dy : offsets)
        for (double dx : offsets) {
            if (dx == 0 && dy == 0)
                continue;
            const Point2d candidate{observed.x + dx, observed.y + dy};
            const double value = cost(candidate);
            if (value < distance) {
                distance = value;
                refined = candidate;
            }
        }
    for (double step : {.5, .25, .125})
        for (std::size_t pass = 0; pass < 16; ++pass) {
            auto best = refined;
            double best_distance = distance;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const Point2d candidate{refined.x + dx * step, refined.y + dy * step};
                    if (std::abs(candidate.x - observed.x) > limit ||
                        std::abs(candidate.y - observed.y) > limit)
                        continue;
                    const double value = cost(candidate);
                    if (value < best_distance) {
                        best_distance = value;
                        best = candidate;
                    }
                }
            if (best_distance >= distance)
                break;
            refined = best;
            distance = best_distance;
        }
    // A finite eight-neighbour lattice cannot reach arbitrary subpixel
    // centres and can stick in a narrow oblique valley. Refine continuously
    // with the full mean/norm derivative; every accepted step must lower the
    // SAME image cost and stay inside the original observed-feature box.
    for (std::size_t iteration = 0;
         limit > 0 && iteration < 32 && std::isfinite(distance) && distance > 1e-24; ++iteration) {
        const auto step = step_proposal(refined);
        if (!step || std::hypot(step->x, step->y) < 1e-9)
            break;
        bool moved = false;
        for (double scale = 1; scale >= 1. / 1024; scale *= .5) {
            const Point2d candidate{
                std::clamp(refined.x + scale * step->x, observed.x - limit, observed.x + limit),
                std::clamp(refined.y + scale * step->y, observed.y - limit, observed.y + limit)};
            const auto value = cost(candidate);
            if (value < distance) {
                refined = candidate;
                distance = value;
                moved = true;
                break;
            }
        }
        if (!moved)
            break;
    }
    return {refined, distance};
}
} // namespace
std::optional<CanonicalPatch> sample_projective_patch(const FloatImage &image, const Homography &estimated,
                                                      Point2d source, Point2d target, std::size_t radius,
                                                      double floor) {
    return sample_mapped_patch(
        image, [&](Point2d p) { return project(estimated, p); }, source, target, radius, floor);
}
std::optional<CanonicalPatch>
sample_mapped_patch(const FloatImage &image, const std::function<std::optional<Point2d>(Point2d)> &mapping,
                    Point2d source, Point2d target, std::size_t radius, double floor) {
    if (radius < 4 || radius > 32 || !std::isfinite(floor) || floor <= 0 || floor > .5 ||
        !std::isfinite(target.x) || !std::isfinite(target.y) || !mapping)
        throw std::invalid_argument("Invalid projective patch request");
    const auto centre = mapping(source);
    if (!centre)
        return std::nullopt;
    std::array<double, 81> values{};
    double mean = 0;
    for (std::size_t iy = 0; iy < 9; ++iy)
        for (std::size_t ix = 0; ix < 9; ++ix) {
            const auto p =
                mapping({source.x + (double(ix) - 4) * radius / 4, source.y + (double(iy) - 4) * radius / 4});
            if (!p)
                return std::nullopt;
            const auto value = interpolate(image, {p->x + target.x - centre->x, p->y + target.y - centre->y});
            if (!value)
                return std::nullopt;
            values[iy * 9 + ix] = *value;
            mean += *value;
        }
    mean /= 81;
    double squared = 0;
    for (const auto value : values)
        squared += (value - mean) * (value - mean);
    const double deviation = std::sqrt(squared / 81);
    if (deviation < floor)
        return std::nullopt;
    CanonicalPatch patch;
    patch.mean = mean;
    patch.stddev = deviation;
    for (std::size_t i = 0; i < 81; ++i)
        patch.values[i] = static_cast<float>((values[i] - mean) / std::sqrt(squared));
    return patch;
}
void validate_guided_config(const GuidedConfig &c) {
    if (!std::isfinite(c.search_radius) || c.search_radius <= 0 || c.search_radius > 64 ||
        !std::isfinite(c.ratio) || c.ratio <= 0 || c.ratio >= 1 || !std::isfinite(c.maximum_distance) ||
        c.maximum_distance <= 0 || c.maximum_distance > 1 || !std::isfinite(c.singleton_distance) ||
        c.singleton_distance <= 0 || c.singleton_distance > c.maximum_distance || c.patch_radius < 4 ||
        c.patch_radius > 32 || !std::isfinite(c.minimum_stddev) || c.minimum_stddev <= 0 ||
        c.minimum_stddev > .5 || !std::isfinite(c.maximum_refinement) || c.maximum_refinement < 0 ||
        c.maximum_refinement > 4 || !std::isfinite(c.maximum_roundtrip) || c.maximum_roundtrip < 0 ||
        c.maximum_roundtrip > 2)
        throw std::invalid_argument("Invalid guided matching configuration");
}
std::vector<GuidedMatch> guided_patch_matches(const FloatImage &a, const FloatImage &b,
                                              std::span<const PhysicalFeature> left,
                                              std::span<const PhysicalFeature> right, const Homography &h,
                                              const GuidedConfig &c) {
    validate_guided_config(c);
    if (left.size() > 1000 || right.size() > 1000 || a.pixels().size() > 8'000'000 ||
        b.pixels().size() > 8'000'000)
        throw std::invalid_argument("Guided matching budget exceeded");
    validate_finite(a);
    validate_finite(b);
    const auto inverse = invert_homography(h);
    if (!inverse)
        throw std::invalid_argument("Invalid guiding homography");
    for (const auto set : {left, right})
        for (const auto &p : set)
            if (!std::isfinite(p.x) || !std::isfinite(p.y))
                throw std::invalid_argument("Invalid guiding feature coordinates");
    const auto smooth_a = gaussian_blur(a, 1), smooth_b = gaussian_blur(b, 1);
    std::vector<double> offsets{0, -c.maximum_refinement, c.maximum_refinement};
    for (int offset = -int(std::floor(c.maximum_refinement)); offset <= int(std::floor(c.maximum_refinement));
         ++offset)
        offsets.push_back(offset);
    std::sort(offsets.begin(), offsets.end());
    offsets.erase(std::unique(offsets.begin(), offsets.end()), offsets.end());
    constexpr auto none = std::numeric_limits<std::size_t>::max();
    struct Nearest {
        std::size_t first = none, second = none;
        double d1 = std::numeric_limits<double>::infinity(), d2 = std::numeric_limits<double>::infinity();
        void add(std::size_t i, double d) {
            if (d < d1 || (d == d1 && i < first)) {
                second = first;
                d2 = d1;
                first = i;
                d1 = d;
            } else if (d < d2 || (d == d2 && i < second)) {
                second = i;
                d2 = d;
            }
        }
        bool passes(const GuidedConfig &c) const {
            return first != none && d1 <= c.maximum_distance * c.maximum_distance &&
                   (second == none ? d1 <= c.singleton_distance * c.singleton_distance
                                   : (d2 > 1e-24 && d1 < c.ratio * c.ratio * d2));
        }
    };
    std::vector<Nearest> forward(left.size()), backward(right.size());
    std::vector<Point2d> targets(left.size());
    std::vector<Point2d> returned_centres(left.size());
    std::vector<double> back_distances(left.size(), -1), roundtrips(left.size(), -1);
    for (std::size_t i = 0; i < left.size(); ++i) {
        const Point2d p{left[i].x, left[i].y};
        const auto predicted = project(h, p);
        if (!predicted)
            continue;
        const auto patch = sample_canonical_patch(smooth_a, p.x, p.y, 0, c.patch_radius, c.minimum_stddev);
        if (!patch)
            continue;
        for (std::size_t j = 0; j < right.size(); ++j) {
            const Point2d q{right[j].x, right[j].y};
            if (std::hypot(q.x - predicted->x, q.y - predicted->y) > c.search_radius)
                continue;
            const auto photometric = [&](Point2d centre) {
                const auto warped =
                    sample_projective_patch(smooth_b, h, p, centre, c.patch_radius, c.minimum_stddev);
                if (!warped)
                    return std::numeric_limits<double>::infinity();
                double value = 0;
                for (std::size_t k = 0; k < 81; ++k) {
                    const double d = double(patch->values[k]) - warped->values[k];
                    value += d * d;
                }
                return value;
            };
            // Cover the advertised observed-centre box before local subpixel
            // descent. One move at each scale can only reach 1.875 px/axis,
            // regardless of a larger maximum_refinement setting.
            const auto [refined, distance] =
                search_centre(q, offsets, c.maximum_refinement, photometric, [&](Point2d centre) {
                    return c.continuous_refinement ? translation_step(smooth_b, *patch, h, p, centre, c)
                                                   : std::optional<Point2d>{};
                });
            if (!std::isfinite(distance) || distance > c.maximum_distance * c.maximum_distance)
                continue;
            // Mutual feature indices alone are not a geometric roundtrip.
            // Independently sample the other view and return by image content.
            const auto reverse_patch =
                sample_canonical_patch(smooth_b, refined.x, refined.y, 0, c.patch_radius, c.minimum_stddev);
            if (!reverse_patch)
                continue;
            const auto reverse_cost = [&](Point2d centre) {
                const auto warped = sample_projective_patch(smooth_a, *inverse, refined, centre,
                                                            c.patch_radius, c.minimum_stddev);
                if (!warped)
                    return std::numeric_limits<double>::infinity();
                double squared = 0;
                for (std::size_t k = 0; k < 81; ++k) {
                    const double d = double(reverse_patch->values[k]) - warped->values[k];
                    squared += d * d;
                }
                return squared;
            };
            const auto [returned, back_distance] =
                search_centre(p, offsets, c.maximum_refinement, reverse_cost, [&](Point2d centre) {
                    return c.continuous_refinement
                               ? translation_step(smooth_a, *reverse_patch, *inverse, refined, centre, c)
                               : std::optional<Point2d>{};
                });
            const double roundtrip = std::hypot(returned.x - p.x, returned.y - p.y);
            if (!std::isfinite(back_distance) || back_distance > c.maximum_distance * c.maximum_distance ||
                roundtrip > c.maximum_roundtrip)
                continue;
            if (distance < forward[i].d1 || (distance == forward[i].d1 && j < forward[i].first)) {
                targets[i] = refined;
                back_distances[i] = std::sqrt(back_distance);
                roundtrips[i] = roundtrip;
                returned_centres[i] = returned;
            }
            forward[i].add(j, distance);
            backward[j].add(i, distance);
        }
    }
    std::vector<GuidedMatch> matches;
    for (std::size_t i = 0; i < left.size(); ++i) {
        const auto &near = forward[i];
        if (!near.passes(c) || backward[near.first].first != i || !backward[near.first].passes(c))
            continue;
        const auto &p = left[i];
        matches.push_back({i,
                           near.first,
                           {{p.x, p.y}, targets[i]},
                           std::sqrt(near.d1),
                           back_distances[i],
                           roundtrips[i],
                           returned_centres[i]});
    }
    return matches;
}
} // namespace panorama
