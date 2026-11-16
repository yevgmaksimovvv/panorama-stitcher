#include "panorama/series_direct_refinement.hpp"
#include "panorama/detail/direct_patch.hpp"
#include "panorama/detail/gradient_patch.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
namespace panorama {
namespace {
Homography product(const Homography &a, const Homography &b) {
    Homography out{};
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            for (std::size_t k = 0; k < 3; ++k)
                out[3 * i + j] += a[3 * i + k] * b[3 * k + j];
    return out;
}
std::optional<Homography> scaled(Homography h) {
    double scale = 0;
    for (auto v : h) {
        if (!std::isfinite(v))
            throw std::invalid_argument("Nonfinite direct pose");
        scale = std::max(scale, std::abs(v));
    }
    if (scale == 0)
        return std::nullopt;
    for (auto &v : h)
        v /= scale;
    return h;
}
Homography coordinates(SeriesFrame f) {
    return {2. / (f.width - 1), 0, -1, 0, 2. / (f.height - 1), -1, 0, 0, 1};
}
std::array<Homography, 8> generators() {
    std::array<Homography, 8> e{};
    for (std::size_t k = 0; k < 8; ++k)
        e[k][k] = 1;
    e[0][8] = -1;
    e[4][8] = -1;
    return e;
}
bool cholesky(std::vector<double> a, std::span<const double> gradient, std::vector<double> &step) {
    const auto n = gradient.size();
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j <= i; ++j) {
            double v = a[i * n + j];
            for (std::size_t k = 0; k < j; ++k)
                v -= a[i * n + k] * a[j * n + k];
            if (i == j) {
                if (!std::isfinite(v) || v <= 0)
                    return false;
                a[i * n + j] = std::sqrt(v);
            } else
                a[i * n + j] = v / a[j * n + j];
        }
    step.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        double v = -gradient[i];
        for (std::size_t j = 0; j < i; ++j)
            v -= a[i * n + j] * step[j];
        step[i] = v / a[i * n + i];
    }
    for (std::size_t i = n; i-- > 0;) {
        double v = step[i];
        for (std::size_t j = i + 1; j < n; ++j)
            v -= a[j * n + i] * step[j];
        step[i] = v / a[i * n + i];
        if (!std::isfinite(step[i]))
            return false;
    }
    return true;
}
bool footprint(std::span<const Homography> g, std::span<const Homography> to_normalized,
               const Homography &from_reference, std::span<const SeriesFrame> frames) {
    for (std::size_t i = 0; i < g.size(); ++i) {
        const auto h = product(from_reference, product(g[i], to_normalized[i]));
        if (!invert_homography(h))
            return false;
        double sign = 0;
        for (auto p : {Point2d{0, 0}, Point2d{double(frames[i].width - 1), 0},
                       Point2d{double(frames[i].width - 1), double(frames[i].height - 1)},
                       Point2d{0, double(frames[i].height - 1)}}) {
            const auto q = project(h, p);
            const double w = h[6] * p.x + h[7] * p.y + h[8];
            if (!q || (sign && sign * w <= 0) || std::abs(q->x) > 200000 || std::abs(q->y) > 200000)
                return false;
            sign = w;
        }
    }
    return true;
}
double tensor(std::span<const double, 81> values) {
    double xx = 0, xy = 0, yy = 0;
    for (std::size_t y = 1; y < 8; ++y)
        for (std::size_t x = 1; x < 8; ++x) {
            const double gx = values[9 * y + x + 1] - values[9 * y + x - 1],
                         gy = values[9 * (y + 1) + x] - values[9 * (y - 1) + x];
            xx += gx * gx;
            xy += gx * gy;
            yy += gy * gy;
        }
    const double spread = std::hypot(xx - yy, 2 * xy), maximum = xx + yy + spread;
    return maximum > 1e-15 ? std::max(0., (xx + yy - spread) / maximum) : 0;
}
struct Patch {
    CanonicalPatch source;
    std::array<Point2d, 81> locations;
    std::size_t audit;
    std::unique_ptr<std::array<Point2d, 81>> source_gradients{};
};
struct Group {
    std::size_t edge, from, to;
    double weight = 1;
    std::vector<Patch> patches;
    Point2d footprint_step{};
    // Non-owning; all gradient planes are built once before groups and outlive them.
    const detail::GradientPlanes *target_gradients = nullptr;
    std::array<std::size_t, 2> source_dimensions{};
};
detail::DirectPatchLinearization linearize(const FloatImage &target, const Patch &patch, const Group &group,
                                           const Homography &model,
                                           const std::array<Homography, 8> &derivatives, bool jacobian,
                                           double stddev, double margin, const SeriesDirectConfig &c) {
    if (c.sampling == DirectSampling::gradient_field) {
        if (!group.target_gradients || !patch.source_gradients)
            throw std::logic_error("Missing frozen direct gradient samples");
        return detail::linearize_gradient_direct_patch(
            target, *group.target_gradients, *patch.source_gradients, patch.locations,
            group.source_dimensions, model, derivatives, jacobian, .005, c.maximum_image_pixels);
    }
    if (c.sampling == DirectSampling::matched_footprint)
        return detail::linearize_footprint_direct_patch(target, patch.source, patch.locations,
                                                        group.footprint_step, model, derivatives, jacobian,
                                                        stddev, std::max(3., margin), c.maximum_image_pixels);
    return detail::linearize_direct_patch(target, patch.source, patch.locations, model, derivatives, jacobian,
                                          stddev, margin, c.maximum_image_pixels);
}
double evaluate(std::span<const Homography> g, std::span<const FloatImage> gray,
                std::span<const Group> groups, std::size_t reference, const SeriesDirectConfig &c,
                std::vector<double> *normal = nullptr, std::vector<double> *gradient = nullptr,
                unsigned *invalid_patch = nullptr) {
    const auto n = (g.size() - 1) * 8;
    if (normal) {
        normal->assign(n * n, 0);
        gradient->assign(n, 0);
    }
    std::vector<Homography> inverse;
    for (const auto &h : g) {
        const auto inv = invert_homography(h);
        if (!inv)
            return std::numeric_limits<double>::infinity();
        inverse.push_back(*inv);
    }
    const auto basis = generators();
    double cost = 0;
    for (const auto &group : groups) {
        const auto model = product(inverse[group.to], g[group.from]);
        std::array<Homography, 8> derivatives{};
        if (normal)
            for (std::size_t k = 0; k < 8; ++k)
                derivatives[k] = product(inverse[group.to], product(basis[k], g[group.from]));
        for (const auto &patch : group.patches) {
            const auto lin = linearize(gray[group.to], patch, group, model, derivatives, bool(normal),
                                       c.normalization_stddev_floor, 0, c);
            // Frozen observations: an invalid patch invalidates the WHOLE step.
            if (!lin.observed) {
                if (invalid_patch)
                    *invalid_patch = lin.target_stddev >= 0 ? 1 : 2;
                return std::numeric_limits<double>::infinity();
            }
            const double length = std::sqrt(lin.squared_distance);
            const double robust = length <= c.huber_distance ? 1 : c.huber_distance / length,
                         weight = group.weight * robust;
            cost += group.weight * (length <= c.huber_distance
                                        ? .5 * length * length
                                        : c.huber_distance * (length - .5 * c.huber_distance));
            if (!normal)
                continue;
            std::array<double, 8> local_gradient{};
            std::array<std::array<double, 8>, 8> local_normal{};
            for (std::size_t i = 0; i < 81; ++i)
                for (std::size_t k = 0; k < 8; ++k) {
                    local_gradient[k] += lin.jacobian[i][k] * lin.residuals[i];
                    for (std::size_t j = 0; j <= k; ++j)
                        local_normal[k][j] += lin.jacobian[i][k] * lin.jacobian[i][j];
                }
            for (const auto [frame, sign] : {std::pair{group.from, 1.}, std::pair{group.to, -1.}}) {
                if (frame == reference)
                    continue;
                const auto offset = (frame < reference ? frame : frame - 1) * 8;
                for (std::size_t k = 0; k < 8; ++k)
                    (*gradient)[offset + k] += weight * sign * local_gradient[k];
                for (const auto [other, other_sign] : {std::pair{group.from, 1.}, std::pair{group.to, -1.}}) {
                    if (other == reference)
                        continue;
                    const auto second = (other < reference ? other : other - 1) * 8;
                    for (std::size_t k = 0; k < 8; ++k)
                        for (std::size_t j = 0; j < 8; ++j)
                            (*normal)[(offset + k) * n + second + j] +=
                                weight * sign * other_sign * local_normal[std::max(k, j)][std::min(k, j)];
                }
            }
        }
    }
    return cost;
}
void validate(const SeriesDirectConfig &c) {
    validate_guided_config(c.patches);
    const auto within = [](double v, double a, double b) { return std::isfinite(v) && v >= a && v <= b; };
    if (c.columns < 2 || c.columns > 24 || c.rows < 2 || c.rows > 18 || c.maximum_samples < 16 ||
        c.maximum_samples > 100000 || c.minimum_per_direction < 8 || c.minimum_per_direction > 512 ||
        !c.maximum_image_pixels || c.maximum_image_pixels > 32'000'000 || !c.maximum_total_pixels ||
        c.maximum_total_pixels > 256'000'000 || c.maximum_iterations > 50 || c.maximum_damping_trials < 1 ||
        c.maximum_damping_trials > 12 || !within(c.huber_distance, .01, 1) ||
        !within(c.initial_damping, 1e-12, 1) || !within(c.maximum_increment, 1e-6, .1) ||
        !within(c.sampling_margin, 0, 32) || !within(c.minimum_tensor_ratio, 0, 1) ||
        !within(c.normalization_stddev_floor, 1e-9, c.patches.minimum_stddev) ||
        (c.sampling != DirectSampling::point && c.sampling != DirectSampling::matched_footprint &&
         c.sampling != DirectSampling::gradient_field))
        throw std::invalid_argument("Invalid direct series fitting configuration");
}
} // namespace
void validate_series_direct_config(const SeriesDirectConfig &config) { validate(config); }
SeriesDirectRefinement refine_series_direct(std::span<const RgbImage> images,
                                            std::span<const SeriesEdge> edges,
                                            std::span<const std::uint8_t> eligible,
                                            std::span<const Homography> initial, std::size_t reference,
                                            const SeriesDirectConfig &c) {
    validate(c);
    std::vector<FloatImage> luminance;
    std::size_t total = 0;
    if (images.size() < 2 || images.size() > 15) throw std::invalid_argument("Invalid direct RGB source count");
    for (const auto &image : images) {
        const auto area = checked_area(image.width, image.height);
        if (image.width < 2 || image.height < 2 || area > c.maximum_image_pixels ||
            image.pixels.size() != 3 * area || total + area > c.maximum_total_pixels)
            throw std::invalid_argument("Direct series image budget exceeded");
        total += area;
        luminance.push_back(to_grayscale(image));
    }
    return refine_series_direct_luminance(luminance, edges, eligible, initial, reference, c);
}
SeriesDirectRefinement refine_series_direct_luminance(std::span<const FloatImage> images,
                                            std::span<const SeriesEdge> edges,
                                            std::span<const std::uint8_t> eligible,
                                            std::span<const Homography> initial, std::size_t reference,
                                            const SeriesDirectConfig &c) {
    validate(c);
    if (images.size() < 2 || images.size() > 15 || initial.size() != images.size() ||
        reference >= images.size() || eligible.size() != edges.size() ||
        edges.size() > images.size() * (images.size() - 1) / 2 ||
        2 * c.columns * c.rows * edges.size() > c.maximum_samples)
        throw std::invalid_argument("Invalid direct series dimensions/budget");
    SeriesDirectRefinement out;
    auto &fit = out.fit;
    fit.reference = reference;
    fit.parameters = (images.size() - 1) * 8;
    fit.initial.assign(initial.begin(), initial.end());
    fit.proposed = fit.initial;
    std::vector<SeriesFrame> frames;
    std::size_t total = 0;
    std::vector<Homography> coordinates_to, g;
    for (const auto &image : images) {
        const auto area = checked_area(image.width(), image.height());
        if (image.width() < 2 || image.height() < 2 || area > c.maximum_image_pixels || total + area > c.maximum_total_pixels)
            throw std::invalid_argument("Direct series image budget exceeded");
        validate_finite(image);
        if (std::any_of(image.pixels().begin(), image.pixels().end(), [](auto v) { return v < 0 || v > 1; }))
            throw std::invalid_argument("Direct luminance must be linear and normalized");
        total += area;
        frames.push_back({image.width(), image.height()});
        coordinates_to.push_back(coordinates(frames.back()));
    }
    const auto reference_pose = scaled(initial[reference]);
    const auto inverse_reference = reference_pose ? invert_homography(*reference_pose) : std::nullopt;
    const auto from_reference = invert_homography(coordinates_to[reference]);
    if (!inverse_reference) {
        fit.status = "rejected_direct_initial_reference";
        return out;
    }
    std::vector<Homography> rebased;
    for (std::size_t i = 0; i < images.size(); ++i) {
        const auto pose = scaled(initial[i]);
        if (!pose) {
            fit.status = "rejected_direct_initial_pose";
            return out;
        }
        const auto physical = scaled(product(*inverse_reference, *pose));
        if (!physical) {
            fit.status = "rejected_direct_initial_pose";
            return out;
        }
        rebased.push_back(*physical);
        g.push_back(*scaled(
            product(coordinates_to[reference], product(*physical, *invert_homography(coordinates_to[i])))));
    }
    fit.initial = std::move(rebased);
    g[reference] = identity_homography;
    fit.initial[reference] = identity_homography;
    fit.proposed = fit.initial;
    if (!footprint(g, coordinates_to, *from_reference, frames)) {
        fit.status = "rejected_direct_initial_footprint";
        return out;
    }
    std::vector<FloatImage> gray;
    gray.reserve(images.size());
    for (const auto &image : images)
        gray.push_back(gaussian_blur(image, 1));
    std::vector<detail::GradientPlanes> gradients;
    if (c.sampling == DirectSampling::gradient_field) {
        gradients.reserve(images.size());
        for (const auto &im : gray) {
            auto g = sobel(im);
            gradients.push_back({std::move(g.x), std::move(g.y)});
        }
    }
    std::vector<Group> groups;
    std::vector<std::pair<std::size_t, std::size_t>> pairs;
    std::vector<std::uint8_t> seen(images.size());
    seen[reference] = 1;
    out.selected_per_direction.resize(2 * edges.size());
    for (std::size_t edge = 0; edge < edges.size(); ++edge) {
        const auto &e = edges[edge];
        if (e.source >= images.size() || e.target >= images.size() || e.source == e.target ||
            eligible[edge] > 1 || (eligible[edge] && !e.mandatory_pair_gates_passed))
            throw std::invalid_argument("Invalid direct series edge or eligibility");
        const std::pair<std::size_t, std::size_t> pair = std::minmax(e.source, e.target);
        if (std::find(pairs.begin(), pairs.end(), pair) != pairs.end())
            throw std::invalid_argument("Duplicate direct series edge");
        pairs.push_back(pair);
        if (!eligible[edge])
            continue;
        for (bool reverse : {false, true}) {
            const auto from = reverse ? e.target : e.source, to = reverse ? e.source : e.target;
            Group group{edge, from, to, 1, {}};
            group.source_dimensions = {frames[from].width, frames[from].height};
            if (c.sampling == DirectSampling::gradient_field)
                group.target_gradients = &gradients[to];
            const auto model = product(*invert_homography(g[to]), g[from]);
            auto pixel_model = identity_homography;
            if (c.sampling == DirectSampling::matched_footprint) {
                group.footprint_step = detail::direct_footprint_step(frames[from].width, frames[from].height);
                pixel_model =
                    product(*invert_homography(coordinates_to[to]), product(model, coordinates_to[from]));
            }
            for (std::size_t y = 0; y < c.rows; ++y)
                for (std::size_t x = 0; x < c.columns; ++x) {
                    SeriesDirectSample audit;
                    audit.edge = edge;
                    audit.source = from;
                    audit.target = to;
                    audit.centre = {(x + .5) * (frames[from].width - 1) / c.columns,
                                    (y + .5) * (frames[from].height - 1) / c.rows};
                    audit.decision = "source_border_margin";
                    const auto centre = audit.centre;
                    const double radius = c.patches.patch_radius;
                    if (centre.x >= radius + c.sampling_margin && centre.y >= radius + c.sampling_margin &&
                        centre.x + radius + c.sampling_margin <= frames[from].width - 1 &&
                        centre.y + radius + c.sampling_margin <= frames[from].height - 1) {
                        const auto source =
                            c.sampling != DirectSampling::matched_footprint
                                ? sample_canonical_patch(gray[from], centre.x, centre.y, 0,
                                                         c.patches.patch_radius, c.patches.minimum_stddev)
                                : detail::sample_footprint_direct_source(gray[from], centre, pixel_model,
                                                                         c.patches.patch_radius,
                                                                         c.patches.minimum_stddev);
                        audit.decision = "source_patch_unavailable";
                        if (source) {
                            audit.source_stddev = source->stddev;
                            Patch patch{*source, {}, out.samples.size()};
                            std::array<double, 81> values;
                            for (std::size_t k = 0; k < 81; ++k) {
                                values[k] = source->values[k];
                                const double px = centre.x + (double(k % 9) - 4) * radius / 4,
                                             py = centre.y + (double(k / 9) - 4) * radius / 4;
                                patch.locations[k] = {2 * px / (frames[from].width - 1) - 1,
                                                      2 * py / (frames[from].height - 1) - 1};
                            }
                            audit.decision = "source_aperture_ambiguous";
                            if (tensor(values) >= c.minimum_tensor_ratio) {
                                // SAME intensity-based selection as point sampling. Gradient
                                // fitting changes the objective, not the preselected support.
                                const auto lin =
                                    c.sampling == DirectSampling::gradient_field
                                        ? detail::linearize_direct_patch(
                                              gray[to], *source, patch.locations, model, {}, false,
                                              c.patches.minimum_stddev, c.sampling_margin,
                                              c.maximum_image_pixels)
                                        : linearize(gray[to], patch, group, model, {}, false,
                                                    c.patches.minimum_stddev, c.sampling_margin, c);
                                audit.decision = "initial_target_unavailable";
                                audit.target_stddev_before = lin.target_stddev;
                                if (lin.observed) {
                                    for (std::size_t k = 0; k < 81; ++k)
                                        values[k] = lin.residuals[k] + source->values[k];
                                    audit.decision = "target_aperture_ambiguous";
                                    if (tensor(values) >= c.minimum_tensor_ratio) {
                                        auto objective = lin;
                                        if (c.sampling == DirectSampling::gradient_field) {
                                            const auto samples = detail::sample_direct_source_gradients(
                                                gradients[from], patch.locations);
                                            audit.decision = "source_gradient_unavailable";
                                            if (samples) {
                                                patch.source_gradients =
                                                    std::make_unique<std::array<Point2d, 81>>(*samples);
                                                objective =
                                                    linearize(gray[to], patch, group, model, {}, false,
                                                              c.patches.minimum_stddev, c.sampling_margin, c);
                                            } else
                                                objective.observed = false;
                                        }
                                        if (objective.observed) {
                                            audit.selected = true;
                                            audit.distance_before = audit.distance_after =
                                                std::sqrt(objective.squared_distance);
                                            audit.target_stddev_after = objective.target_stddev;
                                            audit.decision = "frozen_fitting_patch";
                                            group.patches.push_back(std::move(patch));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    out.samples.push_back(audit);
                }
            out.selected_per_direction[2 * edge + std::size_t(reverse)] = group.patches.size();
            fit.matches += group.patches.size();
            groups.push_back(std::move(group));
        }
    }
    for (std::size_t pass = 0; pass < images.size(); ++pass)
        for (std::size_t i = 0; i < edges.size(); ++i)
            if (eligible[i] && (seen[edges[i].source] || seen[edges[i].target]))
                seen[edges[i].source] = seen[edges[i].target] = 1;
    if (std::find(seen.begin(), seen.end(), 0) != seen.end()) {
        fit.status = "rejected_direct_disconnected_graph";
        return out;
    }
    // Coarse levels can lose the patch-sized overlap on a long-range edge,
    // while adjacent views still constrain every camera. Require a connected
    // graph of sufficiently observed bidirectional pairs, not sufficient
    // support on EVERY input edge. Keep every available weak-edge patch in
    // the objective and every unavailable attempt in the diagnostics. Final
    // native validation still checks the original complete required-pair set.
    std::fill(seen.begin(), seen.end(), 0);
    seen[reference] = 1;
    for (std::size_t pass = 0; pass < images.size(); ++pass)
        for (std::size_t e = 0; e < edges.size(); ++e)
            if (eligible[e] && out.selected_per_direction[2*e] >= c.minimum_per_direction &&
                out.selected_per_direction[2*e+1] >= c.minimum_per_direction &&
                (seen[edges[e].source] || seen[edges[e].target]))
                seen[edges[e].source] = seen[edges[e].target] = 1;
    if (std::find(seen.begin(), seen.end(), 0) != seen.end()) {
        fit.status = "rejected_insufficient_direct_support";
        return out;
    }
    for (auto &group : groups) {
        // One sparse patch cannot gain the total weight of a fully observed
        // pair. The existing minimum support supplies the same normalization
        // floor for every scene; no residual or validation selects a weight.
        const auto count = out.selected_per_direction[2*group.edge] + out.selected_per_direction[2*group.edge+1];
        group.weight = 1 / std::sqrt(double(std::max(count, 2*c.minimum_per_direction)));
    }
    std::vector<double> normal, gradient, step;
    double cost = evaluate(g, gray, groups, reference, c, &normal, &gradient), damping = c.initial_damping;
    fit.initial_cost = fit.final_cost = cost;
    out.initial_gradient = gradient;
    out.initial_normal = normal;
    if (!std::isfinite(cost)) {
        fit.status = "rejected_direct_initial_observations";
        return out;
    }
    const auto basis = generators();
    fit.converged = cost < 1e-12;
    for (std::size_t iteration = 0; iteration < c.maximum_iterations && !fit.converged; ++iteration) {
        if (iteration)
            (void)evaluate(g, gray, groups, reference, c, &normal, &gradient);
        double largest_gradient = 0;
        for (auto v : gradient)
            largest_gradient = std::max(largest_gradient, std::abs(v));
        if (largest_gradient < 1e-10) {
            fit.converged = true;
            break;
        }
        bool moved = false;
        for (std::size_t trial = 0; trial < c.maximum_damping_trials; ++trial) {
            auto damped = normal;
            for (std::size_t i = 0; i < fit.parameters; ++i)
                damped[i * fit.parameters + i] += damping * std::max(1., normal[i * fit.parameters + i]);
            if (!cholesky(std::move(damped), gradient, step)) {
                fit.steps.push_back({iteration, trial, damping, cost, 0, false});
                damping = std::min(1e15, 10 * damping);
                continue;
            }
            double increment = 0;
            for (auto v : step)
                increment = std::max(increment, std::abs(v));
            const double scale = increment > c.maximum_increment ? c.maximum_increment / increment : 1;
            auto candidate = g;
            for (std::size_t i = 0; i < g.size(); ++i) {
                if (i == reference)
                    continue;
                const auto offset = (i < reference ? i : i - 1) * 8;
                auto update = identity_homography;
                for (std::size_t k = 0; k < 8; ++k)
                    for (std::size_t j = 0; j < 9; ++j)
                        update[j] += scale * step[offset + k] * basis[k][j];
                const auto next = scaled(product(update, g[i]));
                if (!next)
                    throw std::logic_error("Invalid bounded direct retraction");
                candidate[i] = *next;
            }
            unsigned invalid_patch = 0;
            const bool valid_footprint = footprint(candidate, coordinates_to, *from_reference, frames);
            const double next = valid_footprint ? evaluate(candidate, gray, groups, reference, c, nullptr,
                                                           nullptr, &invalid_patch)
                                                : std::numeric_limits<double>::infinity();
            out.rejected_footprint_steps += !valid_footprint;
            out.rejected_low_contrast_steps += invalid_patch == 1;
            out.rejected_patch_bounds_steps += invalid_patch == 2;
            const bool accepted = std::isfinite(next) && next < cost;
            fit.steps.push_back({iteration, trial, damping, next, increment * scale, accepted});
            if (accepted) {
                const double reduction = cost - next;
                cost = next;
                g = std::move(candidate);
                ++fit.accepted_steps;
                moved = true;
                damping = std::max(1e-12, damping / 3);
                fit.converged = reduction < 1e-9 * std::max(1., cost) || increment * scale < 1e-9;
                break;
            }
            damping = std::min(1e15, 10 * damping);
        }
        if (!moved)
            break;
    }
    for (std::size_t i = 0; i < g.size(); ++i)
        fit.proposed[i] = *scaled(product(*from_reference, product(g[i], coordinates_to[i])));
    fit.proposed[reference] = identity_homography;
    fit.final_cost = cost;
    fit.improved_fit = cost < fit.initial_cost - 1e-8 * std::max(1., fit.initial_cost);
    fit.status = c.maximum_iterations == 0 ? "evaluated_fixed_direct_objective"
                 : fit.improved_fit        ? "improved_direct_fit_proposal"
                                           : "no_material_direct_fit_improvement";
    for (const auto &group : groups) {
        const auto model = product(*invert_homography(g[group.to]), g[group.from]);
        for (const auto &patch : group.patches) {
            const auto lin =
                linearize(gray[group.to], patch, group, model, {}, false, c.normalization_stddev_floor, 0, c);
            if (!lin.observed)
                throw std::logic_error("Accepted direct fit lost a frozen observation");
            out.samples[patch.audit].distance_after = std::sqrt(lin.squared_distance);
            out.samples[patch.audit].target_stddev_after = lin.target_stddev;
        }
    }
    return out;
}
} // namespace panorama
