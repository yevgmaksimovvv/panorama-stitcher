#include "panorama/series_refinement.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace panorama {
namespace {
Homography raw_product(const Homography &a, const Homography &b) {
    Homography c{};
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            for (std::size_t k = 0; k < 3; ++k)
                c[3 * i + j] += a[3 * i + k] * b[3 * k + j];
    return c;
}
Homography normalize(const Homography &h) {
    double scale = 0;
    for (const auto v : h) {
        if (!std::isfinite(v))
            throw std::invalid_argument("Nonfinite refinement matrix");
        scale = std::max(scale, std::abs(v));
    }
    if (scale == 0)
        throw std::invalid_argument("Zero refinement matrix");
    auto result = h;
    for (auto &v : result)
        v /= scale;
    return result;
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
struct FitPoint {
    Point2d a, b;
    double weight;
};
struct FitGroup {
    std::size_t a, b;
    std::vector<FitPoint> points;
};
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
double evaluate(std::span<const Homography> g, std::span<const SeriesFrame> frames,
                std::span<const FitGroup> groups, std::size_t reference, double huber,
                std::vector<double> *normal = nullptr, std::vector<double> *gradient = nullptr) {
    const auto n = (g.size() - 1) * 8;
    if (normal) {
        normal->assign(n * n, 0);
        gradient->assign(n, 0);
    }
    std::vector<Homography> inverses;
    for (const auto &h : g) {
        const auto inverse = invert_homography(h);
        if (!inverse)
            return std::numeric_limits<double>::infinity();
        inverses.push_back(*inverse);
    }
    const auto basis = generators();
    double cost = 0;
    for (const auto &group : groups)
        for (bool reverse : {false, true}) {
            const auto from = reverse ? group.b : group.a, to = reverse ? group.a : group.b;
            const auto model = raw_product(inverses[to], g[from]);
            std::array<Homography, 8> derivative;
            if (normal)
                for (std::size_t k = 0; k < 8; ++k)
                    derivative[k] = raw_product(inverses[to], raw_product(basis[k], g[from]));
            const double sx = (frames[to].width - 1) / 2., sy = (frames[to].height - 1) / 2.;
            for (const auto &point : group.points) {
                const auto p = reverse ? point.b : point.a, expected = reverse ? point.a : point.b;
                const double w = model[6] * p.x + model[7] * p.y + model[8];
                const auto predicted = project(model, p);
                if (!predicted || !std::isfinite(w) || std::abs(w) < 1e-14)
                    return std::numeric_limits<double>::infinity();
                const double rx = (predicted->x - expected.x) * sx, ry = (predicted->y - expected.y) * sy,
                             length = std::hypot(rx, ry), robust = length <= huber ? 1 : huber / length,
                             weight = point.weight * robust;
                cost +=
                    point.weight * (length <= huber ? .5 * length * length : huber * (length - .5 * huber));
                if (!normal)
                    continue;
                std::array<double, 16> jx{}, jy{};
                std::array<std::size_t, 16> index{};
                std::size_t used = 0;
                for (const auto [frame, sign] : {std::pair{from, 1.}, std::pair{to, -1.}}) {
                    if (frame == reference)
                        continue;
                    const auto offset = (frame < reference ? frame : frame - 1) * 8;
                    for (std::size_t k = 0; k < 8; ++k) {
                        const auto &d = derivative[k];
                        const double dx = d[0] * p.x + d[1] * p.y + d[2], dy = d[3] * p.x + d[4] * p.y + d[5],
                                     dw = d[6] * p.x + d[7] * p.y + d[8];
                        index[used] = offset + k;
                        jx[used] = sign * sx * (dx - predicted->x * dw) / w;
                        jy[used] = sign * sy * (dy - predicted->y * dw) / w;
                        ++used;
                    }
                }
                for (std::size_t i = 0; i < used; ++i) {
                    (*gradient)[index[i]] += weight * (jx[i] * rx + jy[i] * ry);
                    for (std::size_t j = 0; j < used; ++j)
                        (*normal)[index[i] * n + index[j]] += weight * (jx[i] * jx[j] + jy[i] * jy[j]);
                }
            }
        }
    return cost;
}
bool valid_footprints(std::span<const Homography> normalized, std::span<const SeriesFrame> frames,
                      const Homography &from_reference, std::span<const Homography> to_normalized) {
    for (std::size_t i = 0; i < frames.size(); ++i) {
        const auto h = raw_product(from_reference, raw_product(normalized[i], to_normalized[i]));
        if (!invert_homography(h))
            return false;
        double sign = 0;
        for (const Point2d p : {Point2d{0, 0}, Point2d{double(frames[i].width - 1), 0},
                                Point2d{double(frames[i].width - 1), double(frames[i].height - 1)},
                                Point2d{0, double(frames[i].height - 1)}}) {
            const double w = h[6] * p.x + h[7] * p.y + h[8];
            const auto q = project(h, p);
            if (!q || (sign && w * sign <= 0) || std::abs(q->x) > 200000 || std::abs(q->y) > 200000)
                return false;
            sign = w;
        }
    }
    return true;
}
} // namespace
std::vector<SeriesFitMatch> collect_series_fit_matches(const SeriesAlignment &alignment) {
    if (alignment.edges.size() != alignment.pairs.size())
        throw std::invalid_argument("Series fitting evidence dimensions differ");
    std::vector<SeriesFitMatch> result;
    for (std::size_t i = 0; i < alignment.edges.size(); ++i) {
        const auto &e = alignment.edges[i];
        const auto &pair = alignment.pairs[i];
        if (!e.mandatory_pair_gates_passed || !pair.accepted)
            continue;
        const auto &a = pair.attempts.at(pair.selected_attempt).alignment;
        const auto &s = a.stages.at(a.final_stage);
        const auto count = std::count(s.geometry.inliers.begin(), s.geometry.inliers.end(), std::uint8_t(1));
        if (!count)
            continue;
        const double weight = 1 / std::sqrt(double(count));
        for (std::size_t j = 0; j < s.matches.size(); ++j)
            if (s.geometry.inliers.at(j))
                result.push_back({e.source, e.target, s.matches[j].points, weight});
    }
    return result;
}
SeriesRefinement refine_series_projective(std::span<const SeriesFrame> frames,
                                          std::span<const SeriesFitMatch> matches,
                                          std::span<const Homography> initial, std::size_t reference,
                                          const SeriesRefinementConfig &c) {
    if (frames.size() < 2 || frames.size() > 15 || initial.size() != frames.size() ||
        reference >= frames.size() || c.maximum_iterations < 1 || c.maximum_iterations > 100 ||
        c.maximum_damping_trials < 1 || c.maximum_damping_trials > 16 || c.maximum_matches < 16 ||
        c.maximum_matches > 200000 || matches.size() > c.maximum_matches || !c.maximum_image_pixels ||
        c.maximum_image_pixels > 32'000'000 || !c.maximum_total_pixels ||
        c.maximum_total_pixels > 256'000'000 || !std::isfinite(c.huber_pixels) || c.huber_pixels <= 0 ||
        c.huber_pixels > 10 || !std::isfinite(c.initial_damping) || c.initial_damping <= 0 ||
        c.initial_damping > 1 || !std::isfinite(c.maximum_increment) || c.maximum_increment <= 0 ||
        c.maximum_increment > .25)
        throw std::invalid_argument("Invalid joint refinement budget/configuration");
    SeriesRefinement out;
    out.reference = reference;
    out.parameters = (frames.size() - 1) * 8;
    out.matches = matches.size();
    std::vector<Homography> transforms, g;
    std::size_t total_pixels = 0;
    for (const auto &f : frames) {
        const auto area = checked_area(f.width, f.height);
        if (f.width < 2 || f.height < 2 || area > c.maximum_image_pixels ||
            total_pixels + area > c.maximum_total_pixels)
            throw std::invalid_argument("Invalid joint refinement frame");
        total_pixels += area;
        transforms.push_back(coordinates(f));
    }
    const auto initial_reference_inverse = invert_homography(normalize(initial[reference]));
    const auto reference_inverse = invert_homography(transforms[reference]);
    if (!initial_reference_inverse || !reference_inverse) {
        out.status = "rejected_initial_reference";
        return out;
    }
    for (std::size_t i = 0; i < frames.size(); ++i) {
        const auto source_inverse = invert_homography(transforms[i]);
        const auto physical = normalize(raw_product(*initial_reference_inverse, normalize(initial[i])));
        out.initial.push_back(physical);
        g.push_back(normalize(raw_product(transforms[reference], raw_product(physical, *source_inverse))));
    }
    g[reference] = identity_homography;
    out.initial[reference] = identity_homography;
    out.proposed = out.initial;
    std::vector<FitGroup> groups;
    std::vector<std::size_t> group_id(frames.size() * frames.size(), std::size_t(-1)),
        component(frames.size());
    std::iota(component.begin(), component.end(), 0);
    const auto root = [&](std::size_t a) {
        while (component[a] != a)
            a = component[a];
        return a;
    };
    for (const auto &m : matches) {
        if (m.source >= frames.size() || m.target >= frames.size() || m.source == m.target ||
            !std::isfinite(m.weight) || m.weight <= 0 || m.weight > 1)
            throw std::invalid_argument("Invalid joint fitting match");
        for (const auto [p, f] :
             {std::pair{m.points.left, frames[m.source]}, std::pair{m.points.right, frames[m.target]}})
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || p.x < 0 || p.y < 0 || p.x > f.width - 1 ||
                p.y > f.height - 1)
                throw std::invalid_argument("Joint fitting point outside its image");
        component[root(m.source)] = root(m.target);
        const auto slot = m.source * frames.size() + m.target;
        if (group_id[slot] == std::size_t(-1)) {
            group_id[slot] = groups.size();
            groups.push_back({m.source, m.target, {}});
        }
        groups[group_id[slot]].points.push_back({*project(transforms[m.source], m.points.left),
                                                 *project(transforms[m.target], m.points.right), m.weight});
    }
    for (std::size_t i = 0; i < frames.size(); ++i)
        if (root(i) != root(reference)) {
            out.status = "rejected_disconnected_fitting_graph";
            return out;
        }
    if (!valid_footprints(g, frames, *reference_inverse, transforms)) {
        out.status = "rejected_initial_footprint";
        return out;
    }
    double damping = c.initial_damping;
    std::vector<double> normal, gradient, step;
    double cost = evaluate(g, frames, groups, reference, c.huber_pixels);
    out.initial_cost = out.final_cost = cost;
    if (!std::isfinite(cost)) {
        out.status = "rejected_initial_projection";
        return out;
    }
    const auto basis = generators();
    for (std::size_t iteration = 0; iteration < c.maximum_iterations; ++iteration) {
        (void)evaluate(g, frames, groups, reference, c.huber_pixels, &normal, &gradient);
        if (*std::max_element(gradient.begin(), gradient.end(),
                              [](auto a, auto b) { return std::abs(a) < std::abs(b); }) == 0) {
            out.converged = true;
            break;
        }
        bool moved = false;
        for (std::size_t trial = 0; trial < c.maximum_damping_trials; ++trial) {
            auto damped = normal;
            for (std::size_t i = 0; i < out.parameters; ++i)
                damped[i * out.parameters + i] += damping * std::max(1., normal[i * out.parameters + i]);
            if (!cholesky(std::move(damped), gradient, step)) {
                damping *= 10;
                out.steps.push_back({iteration, trial, damping, cost, 0, false});
                continue;
            }
            double increment = 0;
            for (auto v : step)
                increment = std::max(increment, std::abs(v));
            const double scale = increment > c.maximum_increment ? c.maximum_increment / increment : 1;
            auto candidate = g;
            for (std::size_t i = 0; i < frames.size(); ++i) {
                if (i == reference)
                    continue;
                const auto offset = (i < reference ? i : i - 1) * 8;
                auto delta = identity_homography;
                for (std::size_t k = 0; k < 8; ++k)
                    for (std::size_t j = 0; j < 9; ++j)
                        delta[j] += scale * step[offset + k] * basis[k][j];
                candidate[i] = normalize(raw_product(delta, g[i]));
            }
            const double candidate_cost = valid_footprints(candidate, frames, *reference_inverse, transforms)
                                              ? evaluate(candidate, frames, groups, reference, c.huber_pixels)
                                              : std::numeric_limits<double>::infinity();
            const bool accepted = std::isfinite(candidate_cost) && candidate_cost < cost;
            out.steps.push_back({iteration, trial, damping, candidate_cost, increment * scale, accepted});
            if (accepted) {
                const double reduction = cost - candidate_cost;
                g = std::move(candidate);
                cost = candidate_cost;
                ++out.accepted_steps;
                damping = std::max(1e-12, damping / 3);
                moved = true;
                out.converged = reduction < 1e-8 * std::max(1., cost) || increment * scale < 1e-9;
                break;
            }
            damping = std::min(1e15, damping * 10);
        }
        if (!moved || out.converged)
            break;
    }
    for (std::size_t i = 0; i < frames.size(); ++i)
        out.proposed[i] = normalize(raw_product(*reference_inverse, raw_product(g[i], transforms[i])));
    out.proposed[reference] = identity_homography;
    out.final_cost = cost;
    out.improved_fit = cost < out.initial_cost - 1e-8 * std::max(1., out.initial_cost);
    out.status = out.improved_fit ? "improved_fit_proposal" : "no_material_fit_improvement";
    return out;
}
} // namespace panorama
