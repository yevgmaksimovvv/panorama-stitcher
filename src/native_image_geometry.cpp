#include "panorama/native_image_geometry.hpp"
#include "panorama/detail/native_local_minima.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace panorama {
namespace {
constexpr auto infinity = std::numeric_limits<double>::infinity();
struct Patch {
    std::vector<double> values;
    double deviation = 0, corner = 0;
};
struct Search {
    bool available = false, unique = false, boundary = false;
    Point2d shift{};
    double predicted = infinity, best = infinity, second = infinity;
};
double interpolate(const FloatImage &im, Point2d p) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || p.x < 0 || p.y < 0 || p.x > im.width() - 1 ||
        p.y > im.height() - 1)
        return std::numeric_limits<double>::quiet_NaN();
    const auto x = std::size_t(p.x), y = std::size_t(p.y), xx = std::min(x + 1, im.width() - 1),
               yy = std::min(y + 1, im.height() - 1);
    const auto u = p.x - x, v = p.y - y;
    const auto pixels = im.pixels();
    return (1 - u) * (1 - v) * pixels[y * im.width() + x] + u * (1 - v) * pixels[y * im.width() + xx] +
           (1 - u) * v * pixels[yy * im.width() + x] + u * v * pixels[yy * im.width() + xx];
}
std::optional<Point2d> normalized_patch_step(const Patch &patch, const FloatImage &target,
                                             std::span<const Point2d> points, Point2d shift) {
    std::vector<std::array<double, 3>> samples;
    std::array<double, 3> mean{};
    const auto pixels = target.pixels();
    for (auto p : points) {
        p.x += shift.x;
        p.y += shift.y;
        if (p.x < 0 || p.y < 0 || p.x >= target.width() - 1 || p.y >= target.height() - 1)
            return {};
        const auto x = std::size_t(p.x), y = std::size_t(p.y);
        const auto u = p.x - x, v = p.y - y;
        const double a = pixels[y * target.width() + x], b = pixels[y * target.width() + x + 1],
                     c = pixels[(y + 1) * target.width() + x], d = pixels[(y + 1) * target.width() + x + 1];
        const std::array<double, 3> sample{(1 - u) * (1 - v) * a + u * (1 - v) * b + (1 - u) * v * c +
                                               u * v * d,
                                           (1 - v) * (b - a) + v * (d - c), (1 - u) * (c - a) + u * (d - b)};
        samples.push_back(sample);
        for (std::size_t k = 0; k < 3; ++k)
            mean[k] += sample[k] / points.size();
    }
    double squared = 0, sx = 0, sy = 0;
    for (const auto &s : samples) {
        const auto v = s[0] - mean[0];
        squared += v * v;
        sx += v * (s[1] - mean[1]);
        sy += v * (s[2] - mean[2]);
    }
    if (squared <= 1e-20)
        return {};
    const auto norm = std::sqrt(squared);
    double xx = 0, xy = 0, yy = 0, rx = 0, ry = 0;
    for (std::size_t i = 0; i < samples.size(); ++i) {
        const auto v = samples[i][0] - mean[0], residual = v / norm - patch.values[i],
                   gx = ((samples[i][1] - mean[1]) - v * sx / squared) / norm,
                   gy = ((samples[i][2] - mean[2]) - v * sy / squared) / norm;
        xx += gx * gx;
        xy += gx * gy;
        yy += gy * gy;
        rx += residual * gx;
        ry += residual * gy;
    }
    const auto determinant = xx * yy - xy * xy, trace = xx + yy;
    if (determinant <= 1e-8 * trace * trace || trace <= 1e-20)
        return {};
    Point2d step{(-yy * rx + xy * ry) / determinant, (xy * rx - xx * ry) / determinant};
    const auto scale = std::max({1., std::abs(step.x), std::abs(step.y)});
    step.x /= scale;
    step.y /= scale;
    return step;
}
using Offset = std::array<int, 2>;
std::optional<Patch> source_patch_offsets(const FloatImage &im, Point2d centre,
                                          std::span<const Offset> offsets) {
    if (offsets.empty())
        return {};
    Patch patch;
    patch.values.reserve(offsets.size());
    double mean = 0, gxx = 0, gxy = 0, gyy = 0;
    for (auto offset : offsets) {
        const Point2d p{centre.x + offset[0], centre.y + offset[1]};
        const auto value = interpolate(im, p), left = interpolate(im, {p.x - 1, p.y}),
                   right = interpolate(im, {p.x + 1, p.y}), up = interpolate(im, {p.x, p.y - 1}),
                   down = interpolate(im, {p.x, p.y + 1});
        if (!std::isfinite(value) || !std::isfinite(left) || !std::isfinite(right) || !std::isfinite(up) ||
            !std::isfinite(down))
            return {};
        patch.values.push_back(value);
        mean += value;
        const auto gx = .5 * (right - left), gy = .5 * (down - up);
        gxx += gx * gx;
        gxy += gx * gy;
        gyy += gy * gy;
    }
    mean /= patch.values.size();
    double squared = 0;
    for (auto value : patch.values)
        squared += (value - mean) * (value - mean);
    patch.deviation = std::sqrt(squared / patch.values.size());
    const auto trace = gxx + gyy;
    patch.corner = trace > 0 ? std::max(0., .5 * (trace - std::hypot(gxx - gyy, 2 * gxy)) / trace) : 0;
    if (squared > 0)
        for (auto &value : patch.values)
            value = (value - mean) / std::sqrt(squared);
    return patch;
}
std::optional<Patch> source_patch(const FloatImage &im, Point2d centre, const NativeImageGeometryConfig &c) {
    std::array<Offset, 625> offsets;
    std::size_t count = 0;
    const auto r = int(c.patch_radius);
    for (int dy = -r; dy <= r; ++dy)
        for (int dx = -r; dx <= r; ++dx)
            offsets[count++] = {dx, dy};
    return source_patch_offsets(im, centre, std::span(offsets).first(count));
}
bool inside_centres(const FloatImage &im, Point2d p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && p.x >= 0 && p.y >= 0 && p.x <= im.width() - 1 &&
           p.y <= im.height() - 1;
}
struct BorderSupport {
    std::vector<Offset> offsets;
    std::vector<Point2d> warped;
};
BorderSupport border_support(const FloatImage &source, const FloatImage &target, Point2d centre,
                             const Homography &h, std::size_t radius, std::size_t search_radius) {
    BorderSupport out;
    if (!inside_centres(source, centre) || source.width() < 3 || source.height() < 3)
        return out;
    const auto left = std::max(1., centre.x - radius),
               right = std::min(double(source.width() - 2), centre.x + radius),
               top = std::max(1., centre.y - radius),
               bottom = std::min(double(source.height() - 2), centre.y + radius);
    double previous = 0;
    for (const auto p : {Point2d{left, top}, {right, top}, {right, bottom}, {left, bottom}}) {
        const auto d = h[6] * p.x + h[7] * p.y + h[8];
        if (!std::isfinite(d) || !d || (previous && d * previous <= 0))
            return out;
        previous = d;
    }
    const auto r = int(radius);
    const double margin = search_radius;
    for (int dy = -r; dy <= r; ++dy)
        for (int dx = -r; dx <= r; ++dx) {
            const Point2d p{centre.x + dx, centre.y + dy};
            if (p.x < 1 || p.y < 1 || p.x > source.width() - 2 || p.y > source.height() - 2)
                continue;
            const auto q = project(h, p);
            if (!q || q->x < margin || q->y < margin || q->x > target.width() - 1 - margin ||
                q->y > target.height() - 1 - margin)
                continue;
            out.offsets.push_back({dx, dy});
            out.warped.push_back(*q);
        }
    return out;
}
std::optional<std::vector<Point2d>> warped_points(Point2d centre, const Homography &h,
                                                  const NativeImageGeometryConfig &c,
                                                  const FloatImage &target) {
    std::vector<Point2d> points;
    const auto r = int(c.patch_radius);
    const auto margin = double(c.search_radius);
    for (int dy = -r; dy <= r; ++dy)
        for (int dx = -r; dx <= r; ++dx) {
            const auto p = project(h, {centre.x + dx, centre.y + dy});
            if (!p || p->x < margin || p->y < margin || p->x > target.width() - 1 - margin ||
                p->y > target.height() - 1 - margin)
                return {};
            points.push_back(*p);
        }
    return points;
}
Search search(const Patch &patch, const FloatImage &target, std::span<const Point2d> points,
              const NativeImageGeometryConfig &c, std::size_t maximum_radius = 8) {
    Search out;
    std::vector<double> values(points.size());
    const auto cost = [&](Point2d shift) {
        double mean = 0;
        for (std::size_t i = 0; i < points.size(); ++i) {
            const auto value = interpolate(target, {points[i].x + shift.x, points[i].y + shift.y});
            if (!std::isfinite(value))
                return infinity;
            values[i] = value;
            mean += value;
        }
        mean /= points.size();
        double squared = 0;
        for (auto v : values)
            squared += (v - mean) * (v - mean);
        if (squared < c.minimum_stddev * c.minimum_stddev * points.size())
            return infinity;
        const auto norm = std::sqrt(squared);
        double error = 0;
        for (std::size_t i = 0; i < points.size(); ++i) {
            const auto d = (values[i] - mean) / norm - patch.values[i];
            error += d * d;
        }
        return error;
    };
    out.predicted = out.best = cost({0, 0});
    std::vector<std::pair<Point2d, double>> coarse;
    const auto radius = int(c.search_radius);
    // Native bilinear sampling can form a subpixel basin which is NOT a
    // local minimum on the integer lattice. Search the entire bounded window
    // at quarter-pixel spacing before choosing any basin for refinement.
    constexpr std::size_t subdivisions = 4;
    for (int dy = -radius * int(subdivisions); dy <= radius * int(subdivisions); ++dy)
        for (int dx = -radius * int(subdivisions); dx <= radius * int(subdivisions); ++dx) {
            const Point2d shift{double(dx) / subdivisions, double(dy) / subdivisions};
            const auto value = (dx || dy) ? cost(shift) : out.predicted;
            coarse.push_back({shift, value});
            if (value < out.best) {
                out.best = value;
                out.shift = shift;
            }
        }
    if (!std::isfinite(out.best))
        return out;
    std::vector<double> coarse_costs;
    coarse_costs.reserve(coarse.size());
    for (const auto &candidate : coarse)
        coarse_costs.push_back(candidate.second);
    std::vector<std::pair<Point2d, double>> refined;
    // Refine EVERY discrete basin. The best integer sample need not lead to
    // the best subpixel minimum (notably on native aliased photograph edges).
    for (auto index : detail::native_coarse_minimum_indices_bounded(coarse_costs, c.search_radius,
                                                                    subdivisions, maximum_radius)) {
        auto candidate = coarse[index];
        for (auto step : {.5, .25, .125})
            for (std::size_t pass = 0; pass < 8; ++pass) {
                auto chosen = candidate.first;
                auto best = candidate.second;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (!dx && !dy)
                            continue;
                        const Point2d p{candidate.first.x + dx * step, candidate.first.y + dy * step};
                        if (std::abs(p.x) > radius || std::abs(p.y) > radius)
                            continue;
                        const auto value = cost(p);
                        if (value < best) {
                            best = value;
                            chosen = p;
                        }
                    }
                if (best >= candidate.second - 1e-15)
                    break;
                candidate = {chosen, best};
            }
        // Analytic bilinear Jacobian INCLUDING mean and norm derivatives.
        // A discrete 8-neighbour descent can stick in an oblique narrow valley
        // even on exact copied photo pixels; do not count that as scene drift.
        for (std::size_t iteration = 0; iteration < 32 && candidate.second > 1e-24; ++iteration) {
            const auto step = normalized_patch_step(patch, target, points, candidate.first);
            if (!step)
                break;
            bool improved = false;
            for (double scale = 1; scale >= 1. / 1024; scale *= .5) {
                const Point2d p{candidate.first.x + scale * step->x, candidate.first.y + scale * step->y};
                if (std::abs(p.x) > radius || std::abs(p.y) > radius)
                    continue;
                const auto score = cost(p);
                if (score < candidate.second) {
                    candidate = {p, score};
                    improved = true;
                    break;
                }
            }
            if (!improved)
                break;
        }
        refined.push_back(candidate);
        if (candidate.second < out.best) {
            out.best = candidate.second;
            out.shift = candidate.first;
        }
    }
    const auto minima = detail::native_refined_minima_bounded(refined, c.search_radius, out.shift, out.best,
                                                              c.uniqueness_ratio, maximum_radius);
    out.second = minima.second;
    out.available = true;
    out.boundary = std::abs(out.shift.x) >= radius - .01 || std::abs(out.shift.y) >= radius - .01;
    out.unique = minima.unique;
    return out;
}
double quantile(std::vector<double> values, double q) {
    if (values.empty())
        return -1;
    std::sort(values.begin(), values.end());
    return values[std::size_t(q * (values.size() - 1))];
}
double hull_fraction(std::vector<Point2d> points, std::size_t width, std::size_t height) {
    if (points.size() < 3)
        return 0;
    std::sort(points.begin(), points.end(),
              [](auto a, auto b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
    const auto cross = [](auto a, auto b, auto c) {
        return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    };
    std::vector<Point2d> hull;
    for (auto p : points) {
        while (hull.size() >= 2 && cross(hull[hull.size() - 2], hull.back(), p) <= 0)
            hull.pop_back();
        hull.push_back(p);
    }
    const auto lower = hull.size();
    for (std::size_t i = points.size() - 1; i-- > 0;) {
        const auto p = points[i];
        while (hull.size() > lower && cross(hull[hull.size() - 2], hull.back(), p) <= 0)
            hull.pop_back();
        hull.push_back(p);
    }
    if (hull.size() < 4)
        return 0;
    double area = 0;
    for (std::size_t i = 0; i + 1 < hull.size(); ++i)
        area += hull[i].x * hull[i + 1].y - hull[i].y * hull[i + 1].x;
    return std::abs(area) / (2 * double(width - 1) * (height - 1));
}
std::size_t cluster(std::span<const std::uint8_t> bad, std::size_t width, std::size_t height) {
    std::vector<std::uint8_t> visited(bad.size());
    std::size_t largest = 0;
    std::vector<std::size_t> queue;
    for (std::size_t p = 0; p < bad.size(); ++p)
        if (bad[p] && !visited[p]) {
            queue.clear();
            queue.push_back(p);
            visited[p] = 1;
            for (std::size_t i = 0; i < queue.size(); ++i) {
                const auto q = queue[i];
                for (auto next :
                     {q % width ? q - 1 : bad.size(), q % width + 1 < width ? q + 1 : bad.size(),
                      q >= width ? q - width : bad.size(), q / width + 1 < height ? q + width : bad.size()})
                    if (next < bad.size() && bad[next] && !visited[next]) {
                        visited[next] = 1;
                        queue.push_back(next);
                    }
            }
            largest = std::max(largest, queue.size());
        }
    return largest;
}
void validate_config(const NativeImageGeometryConfig &c) {
    if (c.columns < 4 || c.columns > 32 || c.rows < 4 || c.rows > 32 || c.patch_radius < 3 ||
        c.patch_radius > 12 || c.search_radius < 2 || c.search_radius > 8 || c.minimum_matches < 16 ||
        c.minimum_matches > 2 * c.columns * c.rows || !c.maximum_failure_cluster ||
        c.maximum_failure_cluster > 16 || !std::isfinite(c.minimum_stddev) || c.minimum_stddev <= 0 ||
        c.minimum_stddev > .1 || !std::isfinite(c.minimum_corner_fraction) ||
        c.minimum_corner_fraction <= 0 || c.minimum_corner_fraction > .25 ||
        !std::isfinite(c.maximum_patch_distance) || c.maximum_patch_distance <= 0 ||
        c.maximum_patch_distance > .5 || !std::isfinite(c.uniqueness_ratio) || c.uniqueness_ratio <= 0 ||
        c.uniqueness_ratio >= 1 || !std::isfinite(c.maximum_roundtrip) || c.maximum_roundtrip <= 0 ||
        c.maximum_roundtrip > .5 || !std::isfinite(c.maximum_median_drift) || c.maximum_median_drift <= 0 ||
        c.maximum_median_drift > 1 || !std::isfinite(c.maximum_p95_drift) ||
        c.maximum_p95_drift < c.maximum_median_drift || c.maximum_p95_drift > 2 ||
        !std::isfinite(c.minimum_match_fraction) || c.minimum_match_fraction < .8 ||
        c.minimum_match_fraction > 1 || !std::isfinite(c.minimum_hull_fraction) ||
        c.minimum_hull_fraction < .01 || c.minimum_hull_fraction > .5)
        throw std::invalid_argument("Invalid native image-geometry audit configuration");
}
} // namespace
std::vector<NativeGeometryObservation> measure_native_pair_points(const RgbImage &source,
                                                                  const RgbImage &target, const Homography &h,
                                                                  std::span<const Point2d> locations,
                                                                  const NativeImageGeometryConfig &c) {
    validate_config(c);
    if (locations.empty() || locations.size() > 4096)
        throw std::invalid_argument("Native point-query work budget exceeded");
    for (const auto *image : {&source, &target}) {
        const auto area = checked_area(image->width, image->height);
        if (image->width < 2 || image->height < 2 || area > 32'000'000 || image->pixels.size() != 3 * area)
            throw std::invalid_argument("Native point-query RGB input is invalid");
    }
    const auto inverse = invert_homography(h);
    if (!inverse)
        throw std::invalid_argument("Singular native point-query geometry");
    const auto a = to_grayscale(source), b = to_grayscale(target);
    std::vector<NativeGeometryObservation> result;
    result.reserve(locations.size());
    for (std::size_t i = 0; i < locations.size(); ++i) {
        NativeGeometryObservation o;
        o.cell = i;
        o.target = 1;
        o.source_point = locations[i];
        if (!std::isfinite(o.source_point.x) || !std::isfinite(o.source_point.y) ||
            std::abs(o.source_point.x) > 1e9 || std::abs(o.source_point.y) > 1e9)
            throw std::invalid_argument("Nonfinite or unbounded native source query");
        const auto measure = [&]() {
            const auto predicted = project(h, o.source_point);
            const auto patch = source_patch(a, o.source_point, c);
            if (!patch) {
                o.status = "source_patch_outside";
                return;
            }
            o.source_stddev = patch->deviation;
            if (o.source_stddev < c.minimum_stddev) {
                o.status = "source_low_texture";
                return;
            }
            o.corner_fraction = patch->corner;
            if (o.corner_fraction < c.minimum_corner_fraction) {
                o.status = "source_aperture";
                return;
            }
            if (!predicted) {
                o.status = "model_pole";
                return;
            }
            o.predicted = *predicted;
            const auto points = warped_points(o.source_point, h, c, b);
            if (!points) {
                o.status = "target_search_footprint_outside";
                return;
            }
            o.eligible = true;
            const auto found = search(*patch, b, *points, c);
            if (std::isfinite(found.predicted))
                o.predicted_distance = std::sqrt(found.predicted);
            if (found.available) {
                o.best_distance = std::sqrt(found.best);
                if (std::isfinite(found.second))
                    o.second_distance = std::sqrt(found.second);
                o.matched = {o.predicted.x + found.shift.x, o.predicted.y + found.shift.y};
                o.forward_drift = std::hypot(found.shift.x, found.shift.y);
            }
            if (!found.available || o.best_distance > c.maximum_patch_distance) {
                o.status = "patch_mismatch_or_low_target_texture";
                return;
            }
            if (!found.unique) {
                o.status = "ambiguous_local_match";
                return;
            }
            if (found.boundary) {
                o.status = "native_search_exhausted";
                return;
            }
            const auto target_patch = source_patch(b, o.matched, c);
            const auto returned_prediction = project(*inverse, o.matched);
            const auto reverse_points = warped_points(o.matched, *inverse, c, a);
            if (!target_patch || target_patch->deviation < c.minimum_stddev ||
                target_patch->corner < c.minimum_corner_fraction || !returned_prediction || !reverse_points) {
                o.status = "reverse_patch_unobservable";
                return;
            }
            const auto reverse = search(*target_patch, a, *reverse_points, c);
            if (reverse.available) {
                o.backward_distance = std::sqrt(reverse.best);
                o.returned = {returned_prediction->x + reverse.shift.x,
                              returned_prediction->y + reverse.shift.y};
                o.roundtrip = std::hypot(o.returned.x - o.source_point.x, o.returned.y - o.source_point.y);
                o.backward_drift = std::hypot(reverse.shift.x, reverse.shift.y);
                o.symmetric_drift = std::max(o.forward_drift, o.backward_drift);
            }
            if (!reverse.available || o.backward_distance > c.maximum_patch_distance || !reverse.unique ||
                reverse.boundary) {
                o.status = "reverse_match_failed_or_ambiguous";
                return;
            }
            if (o.roundtrip > c.maximum_roundtrip) {
                o.status = "native_roundtrip_failed";
                return;
            }
            o.match_valid = true;
            o.status =
                o.symmetric_drift > c.maximum_p95_drift ? "native_drift_exceeded" : "native_match_measured";
        };
        measure();
        result.push_back(o);
    }
    return result;
}
std::vector<NativeBorderObservation>
measure_native_border_points(const RgbImage &source, const RgbImage &target, const Homography &h,
                             std::span<const Point2d> locations, const NativeImageGeometryConfig &c,
                             std::size_t window_radius, const NativeBorderSearch &search_options) {
    validate_config(c);
    auto fitting = c;
    fitting.search_radius = search_options.radius ? search_options.radius : c.search_radius;
    if (fitting.search_radius < 2 || fitting.search_radius > 24)
        throw std::invalid_argument("Invalid extended native fitting search budget");
    const auto margin = search_options.complete_window_support ? fitting.search_radius : 0;
    if (locations.empty() || locations.size() > 1024 || window_radius < c.patch_radius || window_radius > 12)
        throw std::invalid_argument("Invalid native border-query work budget");
    for (const auto *image : {&source, &target}) {
        const auto area = checked_area(image->width, image->height);
        if (image->width < 2 || image->height < 2 || area > 32'000'000 || image->pixels.size() != 3 * area)
            throw std::invalid_argument("Invalid native border-query RGB input");
    }
    const auto inverse = invert_homography(h);
    if (!inverse)
        throw std::invalid_argument("Singular native border-query geometry");
    const auto a = to_grayscale(source), b = to_grayscale(target);
    const auto minimum_samples = (2 * c.patch_radius + 1) * (2 * c.patch_radius + 1);
    std::vector<NativeBorderObservation> result;
    result.reserve(locations.size());
    for (std::size_t i = 0; i < locations.size(); ++i) {
        NativeBorderObservation row;
        row.window_radius = window_radius;
        row.fitting_search_radius = fitting.search_radius;
        row.complete_search_support = search_options.complete_window_support;
        auto &o = row.point;
        o.cell = i;
        o.target = 1;
        o.source_point = locations[i];
        if (!std::isfinite(o.source_point.x) || !std::isfinite(o.source_point.y) ||
            std::abs(o.source_point.x) > 1e9 || std::abs(o.source_point.y) > 1e9)
            throw std::invalid_argument("Nonfinite native border source query");
        const auto measure = [&] {
            if (!inside_centres(a, o.source_point)) {
                o.status = "source_centre_unobserved";
                return;
            }
            const auto predicted = project(h, o.source_point);
            if (!predicted) {
                o.status = "model_pole";
                return;
            }
            o.predicted = *predicted;
            auto support = border_support(a, b, o.source_point, h, window_radius, margin);
            row.forward_offsets = support.offsets;
            if (support.offsets.size() < minimum_samples) {
                o.status = "insufficient_common_border_support";
                return;
            }
            const auto patch = source_patch_offsets(a, o.source_point, support.offsets);
            if (!patch)
                throw std::logic_error("Frozen source border support contains missing pixels");
            o.source_stddev = patch->deviation;
            o.corner_fraction = patch->corner;
            if (o.source_stddev < c.minimum_stddev) {
                o.status = "source_low_texture";
                return;
            }
            if (o.corner_fraction < c.minimum_corner_fraction) {
                o.status = "source_aperture";
                return;
            }
            o.eligible = true;
            const auto found = search(*patch, b, support.warped, fitting, 24);
            if (std::isfinite(found.predicted))
                o.predicted_distance = std::sqrt(found.predicted);
            if (found.available) {
                o.best_distance = std::sqrt(found.best);
                if (std::isfinite(found.second))
                    o.second_distance = std::sqrt(found.second);
                o.matched = {o.predicted.x + found.shift.x, o.predicted.y + found.shift.y};
                o.forward_drift = std::hypot(found.shift.x, found.shift.y);
            }
            if (!found.available || o.best_distance > c.maximum_patch_distance) {
                o.status = "patch_mismatch_or_low_target_texture";
                return;
            }
            if (!found.unique) {
                o.status = "ambiguous_local_match";
                return;
            }
            if (found.boundary) {
                o.status = "native_search_exhausted";
                return;
            }
            if (!inside_centres(b, o.matched)) {
                o.status = "matched_centre_unobserved";
                return;
            }
            auto backwards = border_support(b, a, o.matched, *inverse, window_radius, margin);
            row.reverse_offsets = backwards.offsets;
            const auto returned_prediction = project(*inverse, o.matched);
            if (!returned_prediction || backwards.offsets.size() < minimum_samples) {
                o.status = "insufficient_reverse_border_support";
                return;
            }
            const auto target_patch = source_patch_offsets(b, o.matched, backwards.offsets);
            if (!target_patch || target_patch->deviation < c.minimum_stddev ||
                target_patch->corner < c.minimum_corner_fraction) {
                o.status = "reverse_patch_unobservable";
                return;
            }
            const auto reverse = search(*target_patch, a, backwards.warped, fitting, 24);
            if (reverse.available) {
                o.backward_distance = std::sqrt(reverse.best);
                o.returned = {returned_prediction->x + reverse.shift.x,
                              returned_prediction->y + reverse.shift.y};
                o.roundtrip = std::hypot(o.returned.x - o.source_point.x, o.returned.y - o.source_point.y);
                o.backward_drift = std::hypot(reverse.shift.x, reverse.shift.y);
                o.symmetric_drift = std::max(o.forward_drift, o.backward_drift);
            }
            if (!reverse.available || o.backward_distance > c.maximum_patch_distance || !reverse.unique ||
                reverse.boundary) {
                o.status = "reverse_match_failed_or_ambiguous";
                return;
            }
            if (!inside_centres(a, o.returned)) {
                o.status = "returned_centre_unobserved";
                return;
            }
            if (o.roundtrip > c.maximum_roundtrip) {
                o.status = "native_roundtrip_failed";
                return;
            }
            o.match_valid = true;
            o.status = o.symmetric_drift > c.maximum_p95_drift ? "native_drift_exceeded"
                                                               : "native_border_match_measured";
        };
        measure();
        result.push_back(std::move(row));
    }
    return result;
}
NativeImageGeometryAudit
audit_native_image_geometry(std::span<const RgbImage> images, std::span<const Homography> poses,
                            std::span<const NativeGeometryPair> pairs, const NativeImageGeometryConfig &c,
                            const std::function<void(std::size_t, std::size_t)> &progress) {
    validate_config(c);
    if (images.size() < 2 || images.size() > 15 || poses.size() != images.size() || pairs.empty() ||
        pairs.size() > images.size() * (images.size() - 1) / 2 ||
        pairs.size() * 2 * c.columns * c.rows > 200'000)
        throw std::invalid_argument("Invalid native image-geometry input budget");
    NativeImageGeometryAudit out;
    out.columns = c.columns;
    out.rows = c.rows;
    out.configuration = c;
    out.original_poses.assign(poses.begin(), poses.end());
    std::vector<Homography> snapshot(poses.begin(), poses.end()), inverse;
    for (const auto &h : snapshot) {
        const auto inv = invert_homography(h);
        if (!inv)
            throw std::invalid_argument("Invalid native image-geometry pose");
        inverse.push_back(*inv);
    }
    std::array<double, 256> linear{};
    for (std::size_t k = 0; k < 256; ++k)
        linear[k] = srgb_to_linear(k / 255.);
    std::vector<FloatImage> gray;
    for (const auto &image : images) {
        const auto area = checked_area(image.width, image.height);
        if (image.width < 2 || image.height < 2 || area > 32'000'000 || image.pixels.size() != 3 * area ||
            out.original_pixels + area > 256'000'000)
            throw std::invalid_argument("Native image-geometry RGB memory budget exceeded");
        out.original_pixels += area;
        out.original_fingerprints.push_back(rgb8_fingerprint(image));
        gray.emplace_back(image.width, image.height);
        for (std::size_t p = 0; p < area; ++p)
            gray.back().pixels()[p] =
                float(.2126 * linear[image.pixels[3 * p]] + .7152 * linear[image.pixels[3 * p + 1]] +
                      .0722 * linear[image.pixels[3 * p + 2]]);
    }
    std::vector<std::uint8_t> seen(images.size() * images.size());
    out.image_alignment_supported = true;
    std::vector<std::size_t> parent(images.size());
    std::iota(parent.begin(), parent.end(), 0);
    const auto root = [&](std::size_t p) {
        while (parent[p] != p)
            p = parent[p];
        return p;
    };
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        const auto pair = pairs[i];
        if (pair.first >= pair.second || pair.second >= images.size() ||
            seen[pair.first * images.size() + pair.second]++)
            throw std::invalid_argument("Invalid/duplicate native geometry pair");
        if (pair.required)
            parent[root(pair.first)] = root(pair.second);
        NativeGeometryPairAudit audit;
        audit.first = pair.first;
        audit.second = pair.second;
        audit.required = pair.required;
        const auto first_model = multiply_homographies(inverse[pair.second], snapshot[pair.first]);
        const auto second_model = first_model ? invert_homography(*first_model) : std::nullopt;
        if (!first_model || !second_model)
            throw std::invalid_argument("Native relative image pose is singular");
        std::vector<double> drifts;
        std::array<std::vector<Point2d>, 2> hulls;
        for (std::size_t direction = 0; direction < 2; ++direction) {
            const auto from = direction ? pair.second : pair.first, to = direction ? pair.first : pair.second;
            const auto &h = direction ? *second_model : *first_model;
            const auto &back = direction ? *first_model : *second_model;
            std::vector<std::uint8_t> bad(c.columns * c.rows);
            for (std::size_t y = 0; y < c.rows; ++y)
                for (std::size_t x = 0; x < c.columns; ++x) {
                    NativeGeometryObservation o;
                    o.pair = i;
                    o.cell = y * c.columns + x;
                    o.source = from;
                    o.target = to;
                    o.reverse = direction != 0;
                    o.source_point = {double(x + 1) * (images[from].width - 1) / (c.columns + 1),
                                      double(y + 1) * (images[from].height - 1) / (c.rows + 1)};
                    const auto predicted = project(h, o.source_point);
                    const auto patch = source_patch(gray[from], o.source_point, c);
                    if (!patch)
                        o.status = "source_patch_outside";
                    else if ((o.source_stddev = patch->deviation) < c.minimum_stddev)
                        o.status = "source_low_texture";
                    else if ((o.corner_fraction = patch->corner) < c.minimum_corner_fraction)
                        o.status = "source_aperture";
                    else if (!predicted)
                        o.status = "model_pole";
                    else {
                        o.predicted = *predicted;
                        const auto points = warped_points(o.source_point, h, c, gray[to]);
                        if (!points)
                            o.status = "target_search_footprint_outside";
                        else {
                            o.eligible = true;
                            ++audit.eligible;
                            ++audit.eligible_direction[direction];
                            const auto found = search(*patch, gray[to], *points, c);
                            if (std::isfinite(found.predicted))
                                o.predicted_distance = std::sqrt(found.predicted);
                            if (found.available) {
                                o.best_distance = std::sqrt(found.best);
                                if (std::isfinite(found.second))
                                    o.second_distance = std::sqrt(found.second);
                                o.matched = {o.predicted.x + found.shift.x, o.predicted.y + found.shift.y};
                                o.forward_drift = std::hypot(found.shift.x, found.shift.y);
                            }
                            if (!found.available || o.best_distance > c.maximum_patch_distance)
                                o.status = "patch_mismatch_or_low_target_texture";
                            else if (!found.unique)
                                o.status = "ambiguous_local_match";
                            else if (found.boundary)
                                o.status = "native_search_exhausted";
                            else {
                                const auto target_patch = source_patch(gray[to], o.matched, c);
                                const auto returned_prediction = project(back, o.matched);
                                const auto reverse_points = warped_points(o.matched, back, c, gray[from]);
                                if (!target_patch || target_patch->deviation < c.minimum_stddev ||
                                    target_patch->corner < c.minimum_corner_fraction ||
                                    !returned_prediction || !reverse_points)
                                    o.status = "reverse_patch_unobservable";
                                else {
                                    const auto reverse =
                                        search(*target_patch, gray[from], *reverse_points, c);
                                    if (reverse.available) {
                                        o.backward_distance = std::sqrt(reverse.best);
                                        o.returned = {returned_prediction->x + reverse.shift.x,
                                                      returned_prediction->y + reverse.shift.y};
                                        o.roundtrip = std::hypot(o.returned.x - o.source_point.x,
                                                                 o.returned.y - o.source_point.y);
                                        o.backward_drift = std::hypot(reverse.shift.x, reverse.shift.y);
                                        o.symmetric_drift = std::max(o.forward_drift, o.backward_drift);
                                    }
                                    if (!reverse.available ||
                                        o.backward_distance > c.maximum_patch_distance || !reverse.unique ||
                                        reverse.boundary)
                                        o.status = "reverse_match_failed_or_ambiguous";
                                    else if (o.roundtrip > c.maximum_roundtrip)
                                        o.status = "native_roundtrip_failed";
                                    else {
                                        o.match_valid = true;
                                        ++audit.matched;
                                        ++audit.matched_direction[direction];
                                        drifts.push_back(o.symmetric_drift);
                                        hulls[direction].push_back(o.source_point);
                                        o.status = o.symmetric_drift > c.maximum_p95_drift
                                                       ? "native_drift_exceeded"
                                                       : "native_match_measured";
                                        audit.drift_exceeded += o.symmetric_drift > c.maximum_p95_drift;
                                    }
                                }
                            }
                            bad[o.cell] = !o.match_valid || o.symmetric_drift > c.maximum_p95_drift;
                        }
                    }
                    ++audit.planned;
                    out.observations.push_back(o);
                }
            audit.largest_failure_cluster =
                std::max(audit.largest_failure_cluster, cluster(bad, c.columns, c.rows));
        }
        audit.assessable = audit.eligible >= c.minimum_matches;
        audit.match_fraction = audit.eligible ? double(audit.matched) / audit.eligible : 0;
        audit.median_drift = quantile(drifts, .5);
        audit.p95_drift = quantile(drifts, .95);
        for (std::size_t d = 0; d < 2; ++d) {
            const auto s = d ? pair.second : pair.first;
            audit.hull_fraction[d] = hull_fraction(hulls[d], images[s].width, images[s].height);
        }
        if (audit.matched < c.minimum_matches ||
            std::min(audit.matched_direction[0], audit.matched_direction[1]) < c.minimum_matches / 4)
            audit.reasons.push_back("insufficient_native_two_way_matches");
        if (audit.match_fraction < c.minimum_match_fraction)
            audit.reasons.push_back("unexplained_native_texture");
        if (audit.median_drift < 0 || audit.median_drift > c.maximum_median_drift)
            audit.reasons.push_back("native_median_drift");
        if (audit.p95_drift < 0 || audit.p95_drift > c.maximum_p95_drift)
            audit.reasons.push_back("native_tail_drift");
        if (std::min(audit.hull_fraction[0], audit.hull_fraction[1]) < c.minimum_hull_fraction)
            audit.reasons.push_back("native_support_not_spread");
        if (audit.largest_failure_cluster > c.maximum_failure_cluster)
            audit.reasons.push_back("native_failure_cluster");
        audit.supported = audit.reasons.empty();
        if ((pair.required || audit.assessable) && !audit.supported)
            out.image_alignment_supported = false;
        out.pairs.push_back(std::move(audit));
        if (progress)
            progress(i + 1, pairs.size());
    }
    out.required_graph_connected = true;
    for (std::size_t i = 1; i < images.size(); ++i)
        out.required_graph_connected &= root(i) == root(0);
    if (!out.required_graph_connected)
        out.reasons.push_back("missing_required_connected_graph");
    if (!out.image_alignment_supported)
        out.reasons.push_back("required_or_assessable_native_pair_failed");
    out.image_alignment_supported &= out.required_graph_connected;
    for (std::size_t i = 0; i < images.size(); ++i)
        if (rgb8_fingerprint(images[i]) != out.original_fingerprints[i])
            throw std::runtime_error("Original RGB changed during native geometry audit");
    if (!std::equal(poses.begin(), poses.end(), snapshot.begin()))
        throw std::runtime_error("Native poses changed during image audit");
    out.processing_completed = true;
    return out;
}
} // namespace panorama
