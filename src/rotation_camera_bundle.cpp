#include "panorama/rotation_camera_bundle.hpp"
#include "panorama/division_lens.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace panorama {
namespace {
using V = std::array<double, 3>;
Homography multiply(const Homography &a, const Homography &b) {
    Homography m{};
    for (unsigned r = 0; r < 3; ++r)
        for (unsigned c = 0; c < 3; ++c)
            for (unsigned k = 0; k < 3; ++k)
                m[3 * r + c] += a[3 * r + k] * b[3 * k + c];
    return m;
}
V transform(const Homography &m, V p, bool transpose = false) {
    V out{};
    for (unsigned r = 0; r < 3; ++r)
        for (unsigned c = 0; c < 3; ++c)
            out[r] += m[transpose ? 3 * c + r : 3 * r + c] * p[c];
    return out;
}
Homography orthogonal_roundoff(const Homography &m) {
    // Matrix -> unit quaternion -> matrix removes accumulated PRODUCT roundoff,
    // not geometric residuals. The input is a product of proper rotations.
    std::array<double, 4> q{};
    const auto trace = m[0] + m[4] + m[8];
    if (trace > 0) {
        const auto s = 2 * std::sqrt(1 + trace);
        q = {s / 4, (m[7] - m[5]) / s, (m[2] - m[6]) / s, (m[3] - m[1]) / s};
    } else {
        unsigned i = 0;
        if (m[4] > m[0])
            i = 1;
        if (m[8] > m[4 * i])
            i = 2;
        const auto j = (i + 1) % 3, k = (i + 2) % 3;
        const auto s = 2 * std::sqrt(1 + m[4 * i] - m[4 * j] - m[4 * k]);
        q[0] = (m[3 * k + j] - m[3 * j + k]) / s;
        q[i + 1] = s / 4;
        q[j + 1] = (m[3 * j + i] + m[3 * i + j]) / s;
        q[k + 1] = (m[3 * k + i] + m[3 * i + k]) / s;
    }
    double norm = 0;
    for (auto v : q)
        norm += v * v;
    norm = std::sqrt(norm);
    for (auto &v : q)
        v /= norm;
    const auto w = q[0], x = q[1], y = q[2], z = q[3];
    return {1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y),
            2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)};
}
Homography intrinsic(PinholeIntrinsics k, bool inverse = false) {
    return inverse ? Homography{1 / k.fx, 0, -k.cx / k.fx, 0, 1 / k.fy, -k.cy / k.fy, 0, 0, 1}
                   : Homography{k.fx, 0, k.cx, 0, k.fy, k.cy, 0, 0, 1};
}
bool inside(Point2d p, const PinholeIntrinsics &k) {
    return std::isfinite(p.x) && std::isfinite(p.y) && p.x >= -.5 && p.y >= -.5 && p.x <= k.width - .5 &&
           p.y <= k.height - .5;
}
bool solve(std::vector<double> a, std::span<const double> g, std::vector<double> &step) {
    const auto n = g.size();
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j <= i; ++j) {
            double v = a[i * n + j];
            for (std::size_t k = 0; k < j; ++k)
                v -= a[i * n + k] * a[j * n + k];
            if (i == j) {
                if (!(v > 0) || !std::isfinite(v))
                    return false;
                a[i * n + j] = std::sqrt(v);
            } else
                a[i * n + j] = v / a[j * n + j];
        }
    step.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        double v = -g[i];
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
std::pair<std::size_t, double> rank(std::vector<double> a, std::size_t n) {
    double minimum = 1;
    const auto tolerance = 64 * std::numeric_limits<double>::epsilon() * n;
    for (std::size_t k = 0; k < n; ++k) {
        auto best = k;
        for (std::size_t j = k + 1; j < n; ++j)
            if (a[j * n + j] > a[best * n + best])
                best = j;
        const auto pivot = a[best * n + best];
        if (!std::isfinite(pivot) || pivot <= tolerance)
            return {k, minimum};
        minimum = std::min(minimum, pivot);
        if (best != k) {
            for (std::size_t j = 0; j < n; ++j)
                std::swap(a[k * n + j], a[best * n + j]);
            for (std::size_t i = 0; i < n; ++i)
                std::swap(a[i * n + k], a[i * n + best]);
        }
        for (std::size_t i = k + 1; i < n; ++i)
            for (std::size_t j = k + 1; j < n; ++j)
                a[i * n + j] -= a[i * n + k] * a[k * n + j] / pivot;
    }
    return {n, minimum};
}
struct Layout {
    std::size_t frames, reference;
    bool shared;
    std::size_t rotations() const { return 3 * (frames - 1); }
    bool division = false;
    bool shared_division = false;
    std::size_t parameters() const {
        return rotations() + (shared ? 1 : frames) + (division ? (shared_division ? 1 : frames) : 0);
    }
    std::size_t rotation(std::size_t f, unsigned axis) const {
        return 3 * (f < reference ? f : f - 1) + axis;
    }
    std::size_t focal(std::size_t f) const { return rotations() + (shared ? 0 : f); }
    std::size_t lens(std::size_t f) const { return rotations() + (shared ? 1 : frames) + (shared_division ? 0 : f); }
};
double evaluate(std::span<const RotationCamera> cameras, std::span<const SeriesFitMatch> matches,
                const Layout &layout, double huber, std::vector<double> *normal = nullptr,
                std::vector<double> *gradient = nullptr) {
    const auto n = layout.parameters();
    std::vector<double> normal_compensation, gradient_compensation;
    if (normal) {
        normal->assign(n * n, 0);
        gradient->assign(n, 0);
        normal_compensation.resize(n * n);
        gradient_compensation.resize(n);
    }
    const auto accumulate = [](std::vector<double> &sum, std::vector<double> &correction, std::size_t i,
                               double value) {
        const auto y = value - correction[i], next = sum[i] + y;
        correction[i] = (next - sum[i]) - y;
        sum[i] = next;
    };
    double cost = 0;
    for (const auto &m : matches) {
        const auto e = rotation_camera_residual(cameras[m.source], cameras[m.target], m.points);
        if (!e.valid)
            return std::numeric_limits<double>::infinity();
        std::array<std::size_t, 10> index{};
        std::array<bool, 10> active{};
        for (unsigned j = 0; j < 3; ++j) {
            if (m.source != layout.reference) {
                index[j] = layout.rotation(m.source, j);
                active[j] = true;
            }
            if (m.target != layout.reference) {
                index[j + 3] = layout.rotation(m.target, j);
                active[j + 3] = true;
            }
        }
        index[6] = layout.focal(m.source);
        index[7] = layout.focal(m.target);
        active[6] = active[7] = true;
        if (layout.division) {
            // With shared optics both derivatives map to one parameter.
            // The normal matrix retains both cross terms as well as the
            // two individual contributions.
            index[8] = layout.lens(m.source);
            index[9] = layout.lens(m.target);
            active[8] = active[9] = true;
        }
        for (unsigned direction = 0; direction < 2; ++direction) {
            const auto r = 2 * direction;
            const auto length = std::hypot(e.residual[r], e.residual[r + 1]);
            cost += m.weight * (length <= huber ? .5 * length * length : huber * (length - .5 * huber));
            if (!normal)
                continue;
            const auto weight = m.weight * (length <= huber ? 1 : huber / length);
            for (unsigned a = 0; a < 10; ++a)
                if (active[a]) {
                    accumulate(*gradient, gradient_compensation, index[a],
                               weight * (e.jacobian[r][a] * e.residual[r] +
                                         e.jacobian[r + 1][a] * e.residual[r + 1]));
                    for (unsigned b = 0; b < 10; ++b)
                        if (active[b])
                            accumulate(*normal, normal_compensation, index[a] * n + index[b],
                                       weight * (e.jacobian[r][a] * e.jacobian[r][b] +
                                                 e.jacobian[r + 1][a] * e.jacobian[r + 1][b]));
                }
        }
    }
    if (normal)
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < i; ++j) {
                const auto v = .5 * ((*normal)[i * n + j] + (*normal)[j * n + i]);
                (*normal)[i * n + j] = (*normal)[j * n + i] = v;
            }
    return cost;
}
} // namespace
RotationCameraResidual rotation_camera_residual(const RotationCamera &a, const RotationCamera &b,
                                                const PointPair &points) {
    RotationCameraResidual out;
    if (!inside(points.left, a.intrinsics()) || !inside(points.right, b.intrinsics()))
        throw std::invalid_argument("Camera fit point outside original sensor");
    for (unsigned reverse = 0; reverse < 2; ++reverse) {
        const auto &from = reverse ? b : a, &to = reverse ? a : b;
        const auto p = reverse ? points.right : points.left, expected = reverse ? points.left : points.right;
        const auto &ka = from.intrinsics(), &kb = to.intrinsics();
        const auto &ra = from.camera_to_world(), &rb = to.camera_to_world();
        const Point2d offset{p.x - ka.cx, p.y - ka.cy};
        const auto source_rho = (offset.x * offset.x + offset.y * offset.y) / from.aperture_radius_squared();
        const auto source_denominator = 1 + from.division_coefficient() * source_rho;
        const V native{(p.x - ka.cx) / ka.fx / source_denominator, (p.y - ka.cy) / ka.fy / source_denominator,
                       1};
        const auto world = transform(ra, native), q = transform(rb, world, true);
        if (!(q[2] > 0) || !std::isfinite(q[2]))
            return out;
        const auto x = q[0] / q[2], y = q[1] / q[2];
        const auto projection = division_native_offset({kb.fx * x, kb.fy * y}, to.aperture_radius_squared(),
                                                       to.division_coefficient());
        if (!projection)
            return out;
        const unsigned row = 2 * reverse;
        out.residual[row] = projection->offset.x + kb.cx - expected.x;
        out.residual[row + 1] = projection->offset.y + kb.cy - expected.y;
        const auto distort_derivative = [&](Point2d d) {
            if (to.division_coefficient() == 0)
                return d;
            const auto &j = projection->jacobian;
            return Point2d{j[0][0] * d.x + j[0][1] * d.y, j[1][0] * d.x + j[1][1] * d.y};
        };
        const auto derivative = [&](V d) {
            return distort_derivative({kb.fx * (d[0] - x * d[2]) / q[2], kb.fy * (d[1] - y * d[2]) / q[2]});
        };
        const std::array<V, 3> cross{
            {{0, -world[2], world[1]}, {world[2], 0, -world[0]}, {-world[1], world[0], 0}}};
        for (unsigned axis = 0; axis < 3; ++axis) {
            const auto d = derivative(transform(rb, cross[axis], true));
            const auto fc = (reverse ? 3 : 0) + axis, tc = (reverse ? 0 : 3) + axis;
            out.jacobian[row][fc] = d.x;
            out.jacobian[row + 1][fc] = d.y;
            out.jacobian[row][tc] = -d.x;
            out.jacobian[row + 1][tc] = -d.y;
        }
        const auto d = derivative(transform(rb, transform(ra, {-native[0], -native[1], 0}), true));
        out.jacobian[row][reverse ? 7 : 6] = d.x;
        out.jacobian[row + 1][reverse ? 7 : 6] = d.y;
        const auto focal = distort_derivative({kb.fx * x, kb.fy * y});
        out.jacobian[row][reverse ? 6 : 7] = focal.x;
        out.jacobian[row + 1][reverse ? 6 : 7] = focal.y;
        const auto source_lens =
            derivative(transform(rb,
                                 transform(ra, {-native[0] * source_rho / source_denominator,
                                                -native[1] * source_rho / source_denominator, 0}),
                                 true));
        out.jacobian[row][reverse ? 9 : 8] = source_lens.x;
        out.jacobian[row + 1][reverse ? 9 : 8] = source_lens.y;
        out.jacobian[row][reverse ? 8 : 9] = projection->coefficient_derivative.x;
        out.jacobian[row + 1][reverse ? 8 : 9] = projection->coefficient_derivative.y;
    }
    for (unsigned r = 0; r < 4; ++r) {
        if (!std::isfinite(out.residual[r]))
            return out;
        for (auto v : out.jacobian[r])
            if (!std::isfinite(v))
                return out;
    }
    out.valid = true;
    return out;
}
RotationCamera increment_rotation_camera(const RotationCamera &camera, Direction3d delta, double log_focal,
                                         double division_increment) {
    if (!std::isfinite(delta.x) || !std::isfinite(delta.y) || !std::isfinite(delta.z) ||
        !std::isfinite(log_focal) || !std::isfinite(division_increment) ||
        std::hypot(delta.x, delta.y, delta.z) > 1 || std::abs(log_focal) > 1 ||
        std::abs(division_increment) > 1)
        throw std::invalid_argument("Invalid local camera increment");
    const auto t = delta.x * delta.x + delta.y * delta.y + delta.z * delta.z;
    const auto a = t < 1e-8 ? 1 - t / 6 + t * t / 120 - t * t * t / 5040
                            : std::sin(std::sqrt(t)) / std::sqrt(t),
               b = t < 1e-8 ? .5 - t / 24 + t * t / 720 - t * t * t / 40320
                            : (1 - std::cos(std::sqrt(t))) / t;
    const Homography w{0, -delta.z, delta.y, delta.z, 0, -delta.x, -delta.y, delta.x, 0};
    const auto square = multiply(w, w);
    auto exp = identity_homography;
    for (unsigned i = 0; i < 9; ++i)
        exp[i] += a * w[i] + b * square[i];
    auto k = camera.intrinsics();
    k.fx *= std::exp(log_focal);
    k.fy *= std::exp(log_focal);
    return RotationCamera(k, orthogonal_roundoff(multiply(exp, camera.camera_to_world())),
                          camera.division_coefficient() + division_increment);
}
std::vector<Homography> rotation_camera_pose_matrices(std::span<const RotationCamera> cameras,
                                                      std::size_t reference) {
    if (cameras.empty() || cameras.size() > 15 || reference >= cameras.size())
        throw std::invalid_argument("Invalid camera pose chart");
    std::vector<Homography> out;
    const auto k = intrinsic(cameras[reference].intrinsics());
    for (const auto &c : cameras)
        out.push_back(multiply(multiply(k, c.camera_to_world()), intrinsic(c.intrinsics(), true)));
    return out;
}
void validate_rotation_camera_bundle_config(const RotationCameraBundleConfig &c) {
    if (c.maximum_iterations < 1 || c.maximum_iterations > 100 || c.maximum_damping_trials < 1 ||
        c.maximum_damping_trials > 16 || c.maximum_matches < 16 || c.maximum_matches > 200000 ||
        !std::isfinite(c.huber_pixels) || c.huber_pixels <= 0 || c.huber_pixels > 10 ||
        !std::isfinite(c.initial_damping) || c.initial_damping <= 0 || c.initial_damping > 1 ||
        !std::isfinite(c.maximum_rotation_increment) || c.maximum_rotation_increment <= 0 ||
        c.maximum_rotation_increment > .25 || !std::isfinite(c.maximum_log_focal_increment) ||
        c.maximum_log_focal_increment <= 0 || c.maximum_log_focal_increment > .25 ||
        !std::isfinite(c.minimum_focal_ratio) || !std::isfinite(c.maximum_division_increment) ||
        c.maximum_division_increment <= 0 || c.maximum_division_increment > .25 ||
        !std::isfinite(c.maximum_focal_ratio) || c.minimum_focal_ratio < .01 || c.maximum_focal_ratio > 100 ||
        c.minimum_focal_ratio >= c.maximum_focal_ratio ||
        (c.shared_division_coefficient && !c.refine_division_lenses))
        throw std::invalid_argument("Invalid rotation-camera bundle context/configuration");
}
RotationCameraBundle refine_rotation_cameras(std::span<const RotationCamera> initial,
                                             std::span<const SeriesFitMatch> matches, std::size_t reference,
                                             const RotationCameraBundleConfig &c) {
    validate_rotation_camera_bundle_config(c);
    if (initial.size() < 2 || initial.size() > 15 || reference >= initial.size() ||
        matches.size() > c.maximum_matches)
        throw std::invalid_argument("Invalid rotation-camera bundle context/configuration");
    RotationCameraBundle out;
    out.configuration = c;
    out.reference = reference;
    out.initial.assign(initial.begin(), initial.end());
    out.proposed = out.initial;
    out.matches.assign(matches.begin(), matches.end());
    if (c.shared_normalized_focal) {
        const auto &base = initial[reference].intrinsics();
        const auto size = double(std::max(base.width, base.height));
        const auto fx = base.fx / size, fy = base.fy / size;
        for (const auto &camera : initial) {
            const auto &k = camera.intrinsics();
            const auto dim = double(std::max(k.width, k.height));
            const auto roundoff =
                128 * std::numeric_limits<double>::epsilon() * std::max({1., std::abs(fx), std::abs(fy)});
            if (std::abs(k.fx / dim - fx) > roundoff || std::abs(k.fy / dim - fy) > roundoff)
                throw std::invalid_argument(
                    "Shared-normalized-focal bundle needs shared initial normalized intrinsics");
        }
    }
    if (c.shared_division_coefficient &&
        std::ranges::any_of(initial, [&](const RotationCamera &camera) {
            return camera.division_coefficient() != initial[reference].division_coefficient();
        }))
        throw std::invalid_argument("Shared division bundle needs identical initial coefficients");
    const Layout layout{initial.size(), reference, c.shared_normalized_focal,
                        c.refine_division_lenses, c.shared_division_coefficient};
    out.parameters = layout.parameters();
    std::vector<std::size_t> parent(initial.size());
    std::iota(parent.begin(), parent.end(), 0);
    std::vector<std::optional<Point2d>> first_bearing(initial.size());
    std::vector<bool> distinct_bearings(initial.size());
    const auto root = [&](std::size_t p) {
        while (parent[p] != p)
            p = parent[p];
        return p;
    };
    for (const auto &m : matches) {
        if (m.source >= initial.size() || m.target >= initial.size() || m.source == m.target ||
            !std::isfinite(m.weight) || m.weight <= 0 || m.weight > 1)
            throw std::invalid_argument("Invalid camera bundle match");
        if (!inside(m.points.left, initial[m.source].intrinsics()) ||
            !inside(m.points.right, initial[m.target].intrinsics()))
            throw std::invalid_argument("Camera bundle observation is outside its native sensor");
        for (const auto [f, p] : {std::pair{m.source, m.points.left}, std::pair{m.target, m.points.right}}) {
            if (!first_bearing[f])
                first_bearing[f] = p;
            else {
                const auto &k = initial[f].intrinsics();
                const auto roundoff =
                    64 * std::numeric_limits<double>::epsilon() * std::max(k.width, k.height);
                distinct_bearings[f] =
                    distinct_bearings[f] ||
                    std::hypot(p.x - first_bearing[f]->x, p.y - first_bearing[f]->y) > roundoff;
            }
        }
        parent[root(m.source)] = root(m.target);
    }
    for (std::size_t f = 0; f < initial.size(); ++f)
        if (root(f) != root(reference)) {
            out.status = "refused_disconnected_camera_fit_graph";
            return out;
        }
    // One observed bearing cannot determine a camera's roll/focal, regardless
    // of the INITIAL residual. A damped J^T J away from the solution can have
    // misleading rank because rotating a nonzero residual changes its components.
    for (bool spread : distinct_bearings)
        if (!spread) {
            out.status = "refused_single_bearing_camera_fit";
            return out;
        }
    auto cameras = out.initial;
    double damping = c.initial_damping;
    std::vector<double> normal, gradient;
    auto cost = evaluate(cameras, matches, layout, c.huber_pixels);
    out.initial_cost = out.final_cost = std::isfinite(cost) ? cost : -1;
    if (!std::isfinite(cost)) {
        out.status = "refused_initial_camera_fit_cheirality_or_numerics";
        return out;
    }
    for (std::size_t iteration = 0; iteration < c.maximum_iterations; ++iteration) {
        const auto current = evaluate(cameras, matches, layout, c.huber_pixels, &normal, &gradient);
        if (!std::isfinite(current)) {
            out.status = "refused_camera_normal_system";
            return out;
        }
        const auto n = out.parameters;
        std::vector<double> scale(n), scaled(n * n), g(n);
        for (std::size_t i = 0; i < n; ++i) {
            if (!(normal[i * n + i] > 0) || !std::isfinite(normal[i * n + i])) {
                out.status = "refused_unobservable_camera_fit";
                return out;
            }
            scale[i] = std::sqrt(normal[i * n + i]);
        }
        for (std::size_t i = 0; i < n; ++i) {
            g[i] = gradient[i] / scale[i];
            for (std::size_t j = 0; j < n; ++j)
                scaled[i * n + j] = normal[i * n + j] / scale[i] / scale[j];
        }
        const auto [r, pivot] = rank(scaled, n);
        out.numerical_rank = r;
        out.minimum_scaled_pivot = pivot;
        if (r != n) {
            out.status = "refused_rank_deficient_camera_fit";
            return out;
        }
        double largest_gradient = 0;
        for (auto v : g)
            largest_gradient = std::max(largest_gradient, std::abs(v));
        if (largest_gradient < 1e-9) {
            out.converged = true;
            break;
        }
        bool moved = false, focal_blocked = false, lens_blocked = false;
        for (std::size_t trial = 0; trial < c.maximum_damping_trials; ++trial) {
            auto a = scaled;
            for (std::size_t i = 0; i < n; ++i)
                a[i * n + i] += damping;
            std::vector<double> step;
            if (!solve(std::move(a), g, step)) {
                damping *= 10;
                out.steps.push_back({iteration, trial, damping, -1, 0, false, "unresolved_damped_system"});
                continue;
            }
            for (std::size_t i = 0; i < n; ++i)
                step[i] /= scale[i];
            double reduction = 1;
            for (std::size_t f = 0; f < initial.size(); ++f) {
                if (f != reference) {
                    const auto i = layout.rotation(f, 0);
                    reduction = std::max(reduction, std::hypot(step[i], step[i + 1], step[i + 2]) /
                                                        c.maximum_rotation_increment);
                }
                reduction =
                    std::max(reduction, std::abs(step[layout.focal(f)]) / c.maximum_log_focal_increment);
                if (layout.division)
                    reduction =
                        std::max(reduction, std::abs(step[layout.lens(f)]) / c.maximum_division_increment);
            }
            for (auto &v : step)
                v /= reduction;
            double increment = 0;
            for (auto v : step)
                increment = std::max(increment, std::abs(v));
            std::vector<RotationCamera> candidate;
            bool bounds = true;
            bool trial_lens_bound = false;
            for (std::size_t f = 0; f < initial.size(); ++f) {
                Direction3d rot{0, 0, 0};
                if (f != reference) {
                    const auto i = layout.rotation(f, 0);
                    rot = {step[i], step[i + 1], step[i + 2]};
                }
                auto k = cameras[f].intrinsics();
                const auto factor = std::exp(step[layout.focal(f)]),
                           dim = double(std::max(k.width, k.height));
                if (k.fx * factor / dim < c.minimum_focal_ratio ||
                    k.fx * factor / dim > c.maximum_focal_ratio ||
                    k.fy * factor / dim < c.minimum_focal_ratio ||
                    k.fy * factor / dim > c.maximum_focal_ratio) {
                    bounds = false;
                    focal_blocked = true;
                    ++out.focal_domain_rejections;
                    break;
                }
                const auto lens_increment = layout.division ? step[layout.lens(f)] : 0;
                const auto beta = cameras[f].division_coefficient() + lens_increment;
                if (!division_lens_domain_supported(cameras[f].aperture_radius_squared(), beta)) {
                    bounds = false;
                    lens_blocked = trial_lens_bound = true;
                    ++out.lens_domain_rejections;
                    break;
                }
                if (f == reference) {
                    k.fx *= factor;
                    k.fy *= factor;
                    candidate.emplace_back(k, cameras[f].camera_to_world(), beta);
                } else
                    candidate.push_back(
                        increment_rotation_camera(cameras[f], rot, step[layout.focal(f)], lens_increment));
            }
            const auto next = bounds ? evaluate(candidate, matches, layout, c.huber_pixels)
                                     : std::numeric_limits<double>::infinity();
            const bool accepted = std::isfinite(next) && next < cost;
            out.steps.push_back({iteration, trial, damping, std::isfinite(next) ? next : -1, increment,
                                 accepted,
                                 !bounds ? (trial_lens_bound ? "lens_domain_bound" : "focal_domain_bound")
                                 : !std::isfinite(next) ? "unresolved_trial_projection"
                                 : accepted             ? "accepted"
                                                        : "no_cost_decrease"});
            if (accepted) {
                const auto decrease = cost - next;
                cameras = std::move(candidate);
                cost = next;
                ++out.accepted_steps;
                moved = true;
                if (increment < 1e-9 || decrease < 1e-10 * (1 + cost)) {
                    out.focal_domain_limited =
                        focal_blocked || (out.focal_domain_rejections && damping > c.initial_damping);
                    out.lens_domain_limited =
                        lens_blocked || (out.lens_domain_rejections && damping > c.initial_damping);
                    out.numerically_stalled =
                        !out.focal_domain_limited && !out.lens_domain_limited && damping > c.initial_damping;
                    out.converged =
                        !out.focal_domain_limited && !out.lens_domain_limited && !out.numerically_stalled;
                }
                damping = std::max(1e-12, damping * .3);
                break;
            }
            if (increment < 1e-10) {
                out.focal_domain_limited =
                    focal_blocked || (out.focal_domain_rejections && damping > c.initial_damping);
                out.lens_domain_limited =
                    lens_blocked || (out.lens_domain_rejections && damping > c.initial_damping);
                out.numerically_stalled = !out.focal_domain_limited && !out.lens_domain_limited;
                break;
            }
            damping *= 10;
        }
        if (out.converged || out.focal_domain_limited || out.lens_domain_limited || out.numerically_stalled ||
            !moved)
            break;
    }
    out.final_cost = cost;
    out.improved_fit = out.accepted_steps && cost < out.initial_cost;
    out.proposed = std::move(cameras);
    out.proposed_poses = rotation_camera_pose_matrices(out.proposed, reference);
    out.status = out.lens_domain_limited    ? "camera_bundle_lens_domain_limited_proposal"
                 : out.focal_domain_limited ? "camera_bundle_focal_domain_limited_proposal"
                 : out.numerically_stalled  ? "camera_bundle_numerically_stalled_proposal"
                 : out.improved_fit         ? (out.converged ? "camera_bundle_converged_proposal"
                                                             : "camera_bundle_finite_improving_proposal")
                 : out.converged            ? "camera_bundle_stationary_unchanged"
                                            : "camera_bundle_no_improving_step";
    return out;
}
} // namespace panorama
