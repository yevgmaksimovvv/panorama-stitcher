#include "panorama/projective_lens_bundle.hpp"
#include "panorama/detail/dense_normal.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <tuple>
namespace panorama {
namespace {
using V = std::array<double, 3>;
Homography product(const Homography &a, const Homography &b) {
    Homography h{};
    for (unsigned i = 0; i < 3; ++i)
        for (unsigned j = 0; j < 3; ++j)
            for (unsigned k = 0; k < 3; ++k)
                h[3 * i + j] += a[3 * i + k] * b[3 * k + j];
    return h;
}
V multiply_point(const Homography &h, V p) {
    V v{};
    for (unsigned i = 0; i < 3; ++i)
        for (unsigned j = 0; j < 3; ++j)
            v[i] += h[3 * i + j] * p[j];
    return v;
}
Homography coordinates(SeriesFrame f, bool inverse = false) {
    if (f.width < 2 || f.height < 2 || checked_area(f.width, f.height) > 32'000'000)
        throw std::invalid_argument("Invalid projective-lens coordinate frame");
    const double x = (f.width - 1) / 2., y = (f.height - 1) / 2.;
    return inverse ? Homography{x, 0, x, 0, y, y, 0, 0, 1} : Homography{1 / x, 0, -1, 0, 1 / y, -1, 0, 0, 1};
}
std::array<Homography, 8> generators() {
    std::array<Homography, 8> out{};
    for (unsigned k = 0; k < 8; ++k)
        out[k][k] = 1;
    out[0][8] = -1;
    out[4][8] = -1;
    return out;
}
Homography chart_transform(const ProjectiveLensChart &chart) {
    const auto inverse = invert_homography(chart.reference_pose);
    if (!inverse)
        throw std::invalid_argument("Singular projective reference chart");
    return product(coordinates(chart.frame), *inverse);
}
bool inside(const ProjectiveLensSource &s, Point2d p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && p.x >= -.5 && p.y >= -.5 && p.x <= s.width() - .5 &&
           p.y <= s.height() - .5;
}
struct Layout {
    std::size_t frames, reference;
    bool lens;
    std::size_t pose(std::size_t f) const { return 8 * (f < reference ? f : f - 1); }
    std::size_t division(std::size_t f) const { return 8 * (frames - 1) + f; }
    std::size_t parameters() const { return 8 * (frames - 1) + (lens ? frames : 0); }
};
double evaluate(std::span<const ProjectiveLensSource> sources, std::span<const SeriesFitMatch> matches,
                const ProjectiveLensChart &chart, const Layout &layout, double huber,
                std::vector<double> *normal = nullptr, std::vector<double> *gradient = nullptr) {
    const auto n = layout.parameters();
    std::vector<double> nc, gc;
    if (normal) {
        normal->assign(n * n, 0);
        gradient->assign(n, 0);
        nc.resize(n * n);
        gc.resize(n);
    }
    const auto add = [](std::vector<double> &sum, std::vector<double> &correction, std::size_t i,
                        double value) {
        const auto y = value - correction[i], next = sum[i] + y;
        correction[i] = (next - sum[i]) - y;
        sum[i] = next;
    };
    double cost = 0, cc = 0;
    for (const auto &m : matches) {
        const auto r = projective_lens_residual(sources[m.source], sources[m.target], m.points, chart);
        if (!r.valid)
            return INFINITY;
        std::array<std::size_t, 18> index{};
        std::array<bool, 18> active{};
        for (unsigned k = 0; k < 8; ++k) {
            if (m.source != layout.reference) {
                index[k] = layout.pose(m.source) + k;
                active[k] = true;
            }
            if (m.target != layout.reference) {
                index[k + 8] = layout.pose(m.target) + k;
                active[k + 8] = true;
            }
        }
        if (layout.lens) {
            index[16] = layout.division(m.source);
            index[17] = layout.division(m.target);
            active[16] = active[17] = true;
        }
        for (unsigned d = 0; d < 2; ++d) {
            const auto row = 2 * d;
            const auto length = std::hypot(r.residual[row], r.residual[row + 1]);
            const auto contribution =
                m.weight * (length <= huber ? .5 * length * length : huber * (length - .5 * huber));
            const auto y = contribution - cc, next = cost + y;
            cc = (next - cost) - y;
            cost = next;
            if (!normal)
                continue;
            const auto weight = m.weight * (length <= huber ? 1 : huber / length);
            for (unsigned a = 0; a < 18; ++a)
                if (active[a]) {
                    add(*gradient, gc, index[a],
                        weight * (r.jacobian[row][a] * r.residual[row] +
                                  r.jacobian[row + 1][a] * r.residual[row + 1]));
                    for (unsigned b = 0; b < 18; ++b)
                        if (active[b])
                            add(*normal, nc, index[a] * n + index[b],
                                weight * (r.jacobian[row][a] * r.jacobian[row][b] +
                                          r.jacobian[row + 1][a] * r.jacobian[row + 1][b]));
                }
        }
    }
    if (normal)
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < i; ++j)
                (*normal)[i * n + j] = (*normal)[j * n + i] =
                    .5 * ((*normal)[i * n + j] + (*normal)[j * n + i]);
    return cost;
}
} // namespace
ProjectiveLensResidual projective_lens_residual(const ProjectiveLensSource &a, const ProjectiveLensSource &b,
                                                const PointPair &points, const ProjectiveLensChart &chart) {
    if (!inside(a, points.left) || !inside(b, points.right))
        throw std::invalid_argument("Projective-lens observation outside acquired source");
    const auto common = chart_transform(chart);
    const auto basis = generators();
    ProjectiveLensResidual out;
    for (unsigned reverse = 0; reverse < 2; ++reverse) {
        const auto &from = reverse ? b : a, &to = reverse ? a : b;
        const auto p = reverse ? points.right : points.left, expected = reverse ? points.left : points.right;
        const SeriesFrame fa{from.width(), from.height()}, fb{to.width(), to.height()};
        const auto ga = product(product(common, from.homography()), coordinates(fa, true));
        const auto gb = product(product(common, to.homography()), coordinates(fb, true));
        const auto inverse = invert_homography(gb);
        if (!inverse)
            return out;
        const auto model = product(*inverse, ga);
        const auto centre = from.centre();
        const double dx = p.x - centre.x, dy = p.y - centre.y;
        const auto rho = (dx * dx + dy * dy) / from.radius_squared(),
                   denominator = 1 + from.division_coefficient() * rho;
        const V native{dx / centre.x / denominator, dy / centre.y / denominator, 1};
        const auto q = multiply_point(model, native);
        const auto scale =
            std::abs(model[6] * native[0]) + std::abs(model[7] * native[1]) + std::abs(model[8]);
        if (!std::isfinite(q[2]) || q[2] == 0 ||
            std::abs(q[2]) <= projective_relative_projection_limit * scale)
            return out;
        const auto x = q[0] / q[2], y = q[1] / q[2];
        const auto target_centre = to.centre();
        const auto projected = division_native_offset({x * target_centre.x, y * target_centre.y},
                                                      to.radius_squared(), to.division_coefficient());
        if (!projected)
            return out;
        const unsigned row = 2 * reverse;
        out.residual[row] = projected->offset.x + target_centre.x - expected.x;
        out.residual[row + 1] = projected->offset.y + target_centre.y - expected.y;
        const auto derivative = [&](V d) {
            const Point2d v{target_centre.x * (d[0] - x * d[2]) / q[2],
                            target_centre.y * (d[1] - y * d[2]) / q[2]};
            const auto &j = projected->jacobian;
            return Point2d{j[0][0] * v.x + j[0][1] * v.y, j[1][0] * v.x + j[1][1] * v.y};
        };
        for (unsigned k = 0; k < 8; ++k) {
            const auto value = derivative(multiply_point(product(*inverse, product(basis[k], ga)), native));
            const auto source = (reverse ? 8 : 0) + k, target = (reverse ? 0 : 8) + k;
            out.jacobian[row][source] = value.x;
            out.jacobian[row + 1][source] = value.y;
            out.jacobian[row][target] = -value.x;
            out.jacobian[row + 1][target] = -value.y;
        }
        const auto lens = derivative(
            multiply_point(model, {-native[0] * rho / denominator, -native[1] * rho / denominator, 0}));
        out.jacobian[row][reverse ? 17 : 16] = lens.x;
        out.jacobian[row + 1][reverse ? 17 : 16] = lens.y;
        out.jacobian[row][reverse ? 16 : 17] = projected->coefficient_derivative.x;
        out.jacobian[row + 1][reverse ? 16 : 17] = projected->coefficient_derivative.y;
    }
    for (unsigned r = 0; r < 4; ++r) {
        if (!std::isfinite(out.residual[r]))
            return out;
        for (auto j : out.jacobian[r])
            if (!std::isfinite(j))
                return out;
    }
    out.valid = true;
    return out;
}
ProjectiveLensSource increment_projective_lens_source(const ProjectiveLensSource &source,
                                                      const ProjectiveLensChart &chart,
                                                      const std::array<double, 8> &step, double division) {
    const auto basis = generators();
    auto update = identity_homography;
    for (unsigned k = 0; k < 8; ++k) {
        if (!std::isfinite(step[k]) || std::abs(step[k]) > 1)
            throw std::invalid_argument("Invalid projective-lens pose increment");
        for (unsigned j = 0; j < 9; ++j)
            update[j] += step[k] * basis[k][j];
    }
    if (!std::isfinite(division) || std::abs(division) > 1)
        throw std::invalid_argument("Invalid projective-lens radial increment");
    const auto common = chart_transform(chart);
    const auto inverse = invert_homography(common);
    if (!inverse)
        throw std::invalid_argument("Unresolved projective reference chart");
    const auto pose = product(*inverse, product(update, product(common, source.homography())));
    return {{source.width(), source.height()}, pose, source.division_coefficient() + division};
}
void validate_projective_lens_bundle_config(const ProjectiveLensBundleConfig &c) {
    if (c.maximum_iterations < 1 || c.maximum_iterations > 100 || c.maximum_damping_trials < 1 ||
        c.maximum_damping_trials > 16 || c.maximum_matches < 16 || c.maximum_matches > 200000 ||
        !std::isfinite(c.huber_pixels) || c.huber_pixels <= 0 || c.huber_pixels > 10 ||
        !std::isfinite(c.initial_damping) || c.initial_damping <= 0 || c.initial_damping > 1 ||
        !std::isfinite(c.maximum_pose_increment) || c.maximum_pose_increment <= 0 ||
        c.maximum_pose_increment > .25 || !std::isfinite(c.maximum_division_increment) ||
        c.maximum_division_increment <= 0 || c.maximum_division_increment > .25)
        throw std::invalid_argument("Invalid projective-lens fitting work budget/configuration");
}
ProjectiveLensBundle refine_projective_lens_sources(std::span<const ProjectiveLensSource> initial,
                                                    std::span<const SeriesFitMatch> input,
                                                    std::size_t reference,
                                                    const ProjectiveLensBundleConfig &c) {
    validate_projective_lens_bundle_config(c);
    if (initial.size() < 2 || initial.size() > 15 || reference >= initial.size() ||
        input.size() > c.maximum_matches)
        throw std::invalid_argument("Invalid projective-lens fitting context");
    ProjectiveLensBundle out;
    out.reference = reference;
    out.configuration = c;
    out.initial.assign(initial.begin(), initial.end());
    out.proposed = out.initial;
    out.matches.assign(input.begin(), input.end());
    const Layout layout{initial.size(), reference, c.refine_division_lenses};
    out.parameters = layout.parameters();
    const ProjectiveLensChart chart{{initial[reference].width(), initial[reference].height()},
                                    initial[reference].homography()};
    std::vector<SeriesFitMatch> matches;
    std::vector<std::size_t> parent(initial.size());
    std::iota(parent.begin(), parent.end(), 0);
    const auto root = [&](std::size_t p) {
        while (parent[p] != p)
            p = parent[p];
        return p;
    };
    for (auto m : input) {
        if (m.source >= initial.size() || m.target >= initial.size() || m.source == m.target ||
            !std::isfinite(m.weight) || m.weight <= 0 || m.weight > 1 ||
            !inside(initial[m.source], m.points.left) || !inside(initial[m.target], m.points.right))
            throw std::invalid_argument("Invalid projective-lens fitting observation");
        if (m.source > m.target) {
            std::swap(m.source, m.target);
            std::swap(m.points.left, m.points.right);
        }
        matches.push_back(m);
        parent[root(m.source)] = root(m.target);
    }
    const auto key = [](const auto &m) {
        return std::tuple{m.source,         m.target,         m.points.left.x, m.points.left.y,
                          m.points.right.x, m.points.right.y, m.weight};
    };
    std::sort(matches.begin(), matches.end(), [&](const auto &a, const auto &b) { return key(a) < key(b); });
    if (matches.size() < 8) {
        out.status = "refused_insufficient_projective_lens_support";
        return out;
    }
    for (std::size_t f = 0; f < initial.size(); ++f)
        if (root(f) != root(reference)) {
            out.status = "refused_disconnected_projective_lens_fit";
            return out;
        }
    for (const auto &s : initial)
        if (!s.certificate().injective) {
            out.status = "refused_initial_projective_source_domain";
            return out;
        }
    auto sources = out.initial;
    double damping = c.initial_damping;
    auto cost = evaluate(sources, matches, chart, layout, c.huber_pixels);
    out.initial_cost = out.final_cost = std::isfinite(cost) ? cost : -1;
    if (!std::isfinite(cost)) {
        out.status = "refused_initial_projective_lens_projection";
        return out;
    }
    std::vector<double> normal, gradient;
    for (std::size_t iteration = 0; iteration < c.maximum_iterations; ++iteration) {
        if (!std::isfinite(evaluate(sources, matches, chart, layout, c.huber_pixels, &normal, &gradient))) {
            out.status = "refused_projective_lens_normal_system";
            return out;
        }
        const auto n = out.parameters;
        std::vector<double> scale(n), scaled(n * n), g(n);
        for (std::size_t i = 0; i < n; ++i) {
            if (!(normal[i * n + i] > 0) || !std::isfinite(normal[i * n + i])) {
                out.status = "refused_unobservable_projective_lens_fit";
                return out;
            }
            scale[i] = std::sqrt(normal[i * n + i]);
        }
        for (std::size_t i = 0; i < n; ++i) {
            g[i] = gradient[i] / scale[i];
            for (std::size_t j = 0; j < n; ++j)
                scaled[i * n + j] = normal[i * n + j] / scale[i] / scale[j];
        }
        const auto [rank, pivot] = detail::scaled_normal_rank(scaled, n);
        out.numerical_rank = rank;
        out.minimum_scaled_pivot = pivot;
        if (rank != n) {
            out.status = "refused_rank_deficient_projective_lens_fit";
            return out;
        }
        double largest = 0;
        for (auto v : g)
            largest = std::max(largest, std::abs(v));
        if (largest < 1e-9) {
            out.converged = true;
            break;
        }
        bool moved = false, domain_blocked = false;
        for (std::size_t trial = 0; trial < c.maximum_damping_trials; ++trial) {
            auto system = scaled;
            for (std::size_t i = 0; i < n; ++i)
                system[i * n + i] += damping;
            std::vector<double> step;
            if (!detail::solve_positive_normal(std::move(system), g, step)) {
                damping *= 10;
                out.steps.push_back(
                    {iteration, trial, -1, 0, damping, false, "unresolved_projective_normal_step"});
                continue;
            }
            double reduction = 1;
            for (std::size_t i = 0; i < n; ++i) {
                step[i] /= scale[i];
                const auto maximum =
                    i < 8 * (initial.size() - 1) ? c.maximum_pose_increment : c.maximum_division_increment;
                reduction = std::max(reduction, std::abs(step[i]) / maximum);
            }
            double increment = 0;
            for (auto &v : step) {
                v /= reduction;
                increment = std::max(increment, std::abs(v));
            }
            std::vector<ProjectiveLensSource> candidate;
            bool bounded = true;
            try {
                for (std::size_t f = 0; f < sources.size(); ++f) {
                    std::array<double, 8> pose{};
                    if (f != reference)
                        for (unsigned k = 0; k < 8; ++k)
                            pose[k] = step[layout.pose(f) + k];
                    const auto delta = c.refine_division_lenses ? step[layout.division(f)] : 0;
                    if (f == reference)
                        candidate.emplace_back(SeriesFrame{sources[f].width(), sources[f].height()},
                                               sources[f].homography(),
                                               sources[f].division_coefficient() + delta);
                    else
                        candidate.push_back(increment_projective_lens_source(sources[f], chart, pose, delta));
                    if (!candidate.back().certificate().injective ||
                        candidate.back().certificate().reverses_orientation !=
                            initial[f].certificate().reverses_orientation) {
                        bounded = false;
                        break;
                    }
                }
            } catch (const std::invalid_argument &) {
                bounded = false;
            }
            const auto next =
                bounded ? evaluate(candidate, matches, chart, layout, c.huber_pixels) : INFINITY;
            if (!bounded) {
                domain_blocked = true;
                ++out.source_domain_rejections;
            }
            const bool accepted = std::isfinite(next) && next < cost;
            out.steps.push_back({iteration, trial, std::isfinite(next) ? next : -1, increment, damping,
                                 accepted,
                                 !bounded               ? "unproved_complete_source_domain"
                                 : !std::isfinite(next) ? "unresolved_trial_projection"
                                 : accepted             ? "accepted"
                                                        : "no_cost_decrease"});
            if (accepted) {
                const auto decrease = cost - next;
                cost = next;
                sources = std::move(candidate);
                ++out.accepted_steps;
                moved = true;
                out.final_cost = cost;
                out.proposed = sources;
                out.improved_fit = cost < out.initial_cost;
                if (increment < 1e-9 || decrease < 1e-10 * (1 + cost)) {
                    out.source_domain_limited =
                        domain_blocked || (out.source_domain_rejections && damping > c.initial_damping);
                    out.numerically_stalled = !out.source_domain_limited && damping > c.initial_damping;
                    out.converged = !out.source_domain_limited && !out.numerically_stalled;
                }
                damping = std::max(1e-12, damping * .3);
                break;
            }
            if (increment < 1e-10) {
                out.source_domain_limited =
                    domain_blocked || (out.source_domain_rejections && damping > c.initial_damping);
                out.numerically_stalled = !out.source_domain_limited;
                break;
            }
            damping *= 10;
        }
        if (out.converged || out.source_domain_limited || out.numerically_stalled || !moved)
            break;
    }
    out.final_cost = cost;
    out.improved_fit = out.accepted_steps && cost < out.initial_cost;
    out.proposed = std::move(sources);
    out.status = out.source_domain_limited ? "projective_lens_source_domain_limited"
                 : out.numerically_stalled ? "projective_lens_numerically_stalled"
                 : out.converged           ? "projective_lens_converged_proposal"
                                           : "projective_lens_iteration_budget";
    return out;
}
} // namespace panorama
