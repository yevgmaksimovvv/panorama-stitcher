#include "panorama/local_deformation.hpp"
#include "panorama/local_regularity.hpp"
#include "panorama/detail/local_kernel_prior.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace panorama {
namespace {
double kernel(double r) {
    if (r >= 1)
        return 0;
    const auto t = 1 - r;
    return t * t * t * t * (4 * r + 1);
}
bool finite(Point2d p) { return std::isfinite(p.x) && std::isfinite(p.y); }
struct Bounds {
    double derivative = 0;
    Point2d displacement{};
};
Bounds parameter_bounds(const LocalDeformation &d) {
    if (!std::isfinite(d.radius) || d.radius < 1e-4 || d.radius > 2 || d.centres.empty() ||
        d.centres.size() > 128 || d.centres.size() != d.coefficients.size())
        throw std::invalid_argument("Invalid compact deformation dimensions/radius");
    Bounds out;
    for (std::size_t i = 0; i < d.centres.size(); ++i) {
        if (!finite(d.centres[i]) || !finite(d.coefficients[i]))
            throw std::invalid_argument("Nonfinite compact deformation parameters");
        out.derivative += std::hypot(d.coefficients[i].x, d.coefficients[i].y) * (2.109375 / d.radius);
        out.displacement.x += std::abs(d.coefficients[i].x);
        out.displacement.y += std::abs(d.coefficients[i].y);
    }
    return out;
}
double upper(double x) { return std::nextafter(x, std::numeric_limits<double>::infinity()); }
double norm_upper(Point2d c) {
    // Positive operations rounded outwards; scaled norm avoids squaring huge
    // coefficients. 2.109375 is the exact maximum of 20*t*(1-t)^3 on [0,1].
    const auto a = std::max(std::abs(c.x), std::abs(c.y));
    if (a == 0)
        return 0;
    const auto b = std::min(std::abs(c.x), std::abs(c.y)), ratio = upper(b / a);
    return upper(a * upper(std::sqrt(upper(1 + upper(ratio * ratio)))));
}
double coefficient_bound(Point2d c, double radius) {
    const auto norm = norm_upper(c);
    return norm == 0 ? 0 : upper(norm * upper(2.109375 / radius));
}
double signed_pair_bound(const LocalDeformation &d) {
    // phi'(r)=-20*r*(1-r)^3. Both radial and tangential Hessian
    // eigenvalues have magnitude <=20/R^2, including the support boundary.
    // c*g_a + q*g_b = (c+q)*g_a + q*(g_b-g_a), and symmetrically.
    // Nearby opposing kernels therefore admit a GLOBAL cancellation bound.
    // No sampled Jacobian, image, fitted residual or acceptance slack is used.
    struct Pair {
        std::size_t a, b;
        double bound, saving;
    };
    const auto n = d.centres.size();
    std::vector<double> norms(n), old(n);
    for (std::size_t i = 0; i < n; ++i) {
        norms[i] = norm_upper(d.coefficients[i]);
        old[i] = coefficient_bound(d.coefficients[i], d.radius);
    }
    const auto hessian = upper(upper(20 / d.radius) / d.radius);
    constexpr auto epsilon = std::numeric_limits<double>::epsilon();
    std::vector<Pair> candidates;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = i + 1; j < n; ++j) {
            if (!norms[i] || !norms[j])
                continue;
            const auto a = d.coefficients[i], b = d.coefficients[j];
            const Point2d sum{a.x + b.x, a.y + b.y};
            const Point2d sum_error{upper(epsilon * upper(std::abs(a.x) + std::abs(b.x))),
                                    upper(epsilon * upper(std::abs(a.y) + std::abs(b.y)))};
            const auto pa = d.centres[i], pb = d.centres[j];
            const Point2d delta{pa.x - pb.x, pa.y - pb.y};
            const Point2d delta_error{upper(epsilon * upper(std::abs(pa.x) + std::abs(pb.x))),
                                      upper(epsilon * upper(std::abs(pa.y) + std::abs(pb.y)))};
            const auto separation = upper(norm_upper(delta) + norm_upper(delta_error));
            const auto remainder =
                upper(upper(norm_upper(sum) + norm_upper(sum_error)) * upper(2.109375 / d.radius));
            const auto bound =
                upper(remainder + upper(std::min(norms[i], norms[j]) * upper(hessian * separation)));
            const auto saving = old[i] + old[j] - bound;
            if (saving > 0)
                candidates.push_back({i, j, bound, saving});
        }
    std::sort(candidates.begin(), candidates.end(), [](const Pair &a, const Pair &b) {
        if (a.saving != b.saving)
            return a.saving > b.saving;
        return std::pair{a.a, a.b} < std::pair{b.a, b.b};
    });
    std::array<bool, 128> used{};
    double result = 0;
    for (const auto &p : candidates)
        if (!used[p.a] && !used[p.b]) {
            used[p.a] = used[p.b] = true;
            result = upper(result + p.bound);
        }
    for (std::size_t i = 0; i < n; ++i)
        if (!used[i] && old[i])
            result = upper(result + old[i]);
    return result;
}
double support_component_bound(const LocalDeformation &d) {
    // At any point, all active support boxes intersect at that point, so their
    // kernels belong to ONE connected component. Hence ||D displacement|| is
    // bounded by the maximum component sum on the entire plane, not a sampled
    // Jacobian. With L<1, ||F(x)-F(y)|| >= (1-L)||x-y||. The inverse iteration
    // y-displacement(x) is a global contraction. Neither claim uses image RGB.
    struct Box {
        double left, right, top, bottom;
    };
    std::array<Box, 128> boxes{};
    std::array<std::size_t, 128> parent{};
    std::array<double, 128> terms{}, sums{};
    const auto n = d.centres.size();
    std::iota(parent.begin(), parent.end(), std::size_t(0));
    const auto find = [&](std::size_t i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    };
    for (std::size_t i = 0; i < n; ++i) {
        const auto p = d.centres[i];
        // An outward AABB encloses the entire support disk, including its
        // floating-point boundary. Extra overlaps can only weaken acceptance.
        boxes[i] = {-upper(-(p.x - d.radius)), upper(p.x + d.radius), -upper(-(p.y - d.radius)),
                    upper(p.y + d.radius)};
        terms[i] = coefficient_bound(d.coefficients[i], d.radius);
        if (terms[i] == 0)
            continue;
        for (std::size_t j = 0; j < i; ++j) {
            if (terms[j] == 0)
                continue;
            const auto &a = boxes[i];
            const auto &b = boxes[j];
            if (a.left <= b.right && b.left <= a.right && a.top <= b.bottom && b.top <= a.bottom)
                parent[find(i)] = find(j);
        }
    }
    for (std::size_t i = 0; i < n; ++i)
        if (terms[i] != 0) {
            const auto group = find(i);
            sums[group] = upper(sums[group] + terms[i]);
        }
    return *std::max_element(sums.begin(), sums.begin() + n);
}
double spatial_derivative_bound(const LocalDeformation &d, double crude) {
    // Every support lies inside this outward box. Outside it D displacement=0.
    // On EACH cell, ||J(x)|| <= ||J(mid)|| + M*cell_radius, where
    // M=sum ||coefficient|| * 20/R^2 is a GLOBAL Hessian bound. This controls
    // the unsampled interior too; sampling alone would not be a certificate.
    using Real = long double;
    Real left = d.centres[0].x - Real(d.radius), right = d.centres[0].x + Real(d.radius);
    Real top = d.centres[0].y - Real(d.radius), bottom = d.centres[0].y + Real(d.radius);
    Real hessian = 0;
    for (std::size_t i = 0; i < d.centres.size(); ++i) {
        left = std::min(left, d.centres[i].x - Real(d.radius));
        right = std::max(right, d.centres[i].x + Real(d.radius));
        top = std::min(top, d.centres[i].y - Real(d.radius));
        bottom = std::max(bottom, d.centres[i].y + Real(d.radius));
        hessian += norm_upper(d.coefficients[i]) * (20.L / (Real(d.radius) * d.radius));
    }
    const auto rounding = 1024 * std::numeric_limits<Real>::epsilon();
    const auto coordinate_error =
        rounding * (1 + std::max({std::abs(left), std::abs(right), std::abs(top), std::abs(bottom)}));
    left -= coordinate_error;
    right += coordinate_error;
    top -= coordinate_error;
    bottom += coordinate_error;
    hessian *= 1 + rounding;
    // |phi'''|<=120 and |(phi''-phi'/r)/r|<=60 give
    // ||D^3 phi||<=480/R^3, hence a quadratic Taylor remainder.
    const auto third = 24 * hessian / d.radius * (1 + rounding);
    Real best = crude;
    for (unsigned side = 4; side <= 128; side *= 2) {
        const auto dx = (right - left) / side, dy = (bottom - top) / side;
        const auto rho = std::hypot(dx, dy) / 2 + coordinate_error;
        const auto remainder = hessian * rho;
        Real maximum = 0;
        for (unsigned y = 0; y < side; ++y)
            for (unsigned x = 0; x < side; ++x) {
                const auto u = left + (x + .5L) * dx, v = top + (y + .5L) * dy;
                Real a = 0, b = 0, c = 0, e = 0;
                std::array<Real,6> second{};
                for (std::size_t i = 0; i < d.centres.size(); ++i) {
                    const auto px = u - d.centres[i].x, py = v - d.centres[i].y;
                    const auto r = std::hypot(px, py) / d.radius;
                    if (r >= 1)
                        continue;
                    const auto g = -20 * std::pow(1 - r, 3) / (Real(d.radius) * d.radius);
                    a += d.coefficients[i].x * g * px;
                    b += d.coefficients[i].x * g * py;
                    c += d.coefficients[i].y * g * px;
                    e += d.coefficients[i].y * g * py;
                    const auto length=std::hypot(px,py),nx=length>0?px/length:0,ny=length>0?py/length:0;
                    const auto extra=60*r*(1-r)*(1-r)/(Real(d.radius)*d.radius);
                    const auto xx=g+extra*nx*nx,xy=extra*nx*ny,yy=g+extra*ny*ny;
                    second[0]+=d.coefficients[i].x*xx;second[1]+=d.coefficients[i].x*xy;second[2]+=d.coefficients[i].x*yy;
                    second[3]+=d.coefficients[i].y*xx;second[4]+=d.coefficients[i].y*xy;second[5]+=d.coefficients[i].y*yy;
                }
                const auto norm = (std::hypot(a + e, c - b) + std::hypot(a - e, c + b)) / 2;
                if (norm >= 1)
                    return crude;
                const auto second_norm=std::hypot(std::hypot(second[0],std::sqrt(2.L)*second[1],second[2]),
                                                   std::hypot(second[3],std::sqrt(2.L)*second[4],second[5]));
                const auto quadratic=second_norm*rho+third*rho*rho/2+hessian*coordinate_error;
                maximum = std::max(maximum, norm+std::min(remainder,quadratic));
            }
        const auto bound = maximum + rounding * (1 + crude + remainder);
        best = std::min(best, bound);
        if (bound < 1)
            break;
    }
    return upper(double(best));
}
double certified_bound(const LocalDeformation &d, double crude) {
    // Preserve the historical certificate bit-for-bit whenever it is already
    // sufficient. No extra per-pixel work for ordinary certified fields.
    if (std::isfinite(crude) && crude < 1)
        return crude;
    struct Memo {
        double radius = 0, bound = 0;
        std::vector<Point2d> centres, coefficients;
    };
    // Bounded, thread-local value cache: every radius/coordinate/coefficient
    // must match exactly. Pointer reuse, mutation and a forged stored bound
    // cannot reuse a certificate for different geometry.
    static thread_local std::array<Memo, 4> memo;
    static thread_local std::size_t replacement = 0;
    for (const auto &m : memo) {
        if (m.radius != d.radius || m.centres.size() != d.centres.size())
            continue;
        bool same = true;
        for (std::size_t i = 0; i < d.centres.size() && same; ++i)
            same = m.centres[i].x == d.centres[i].x && m.centres[i].y == d.centres[i].y &&
                   m.coefficients[i].x == d.coefficients[i].x && m.coefficients[i].y == d.coefficients[i].y;
        if (same)
            return m.bound;
    }
    auto bound = support_component_bound(d);
    if (bound >= 1)
        bound = std::min(bound, signed_pair_bound(d));
    if (bound >= 1)
        bound = std::min(bound, spatial_derivative_bound(d, crude));
    auto &m = memo[replacement++ % memo.size()];
    m = {d.radius, bound, d.centres, d.coefficients};
    return bound;
}
double validate(const LocalDeformation &d) {
    const auto parameters = parameter_bounds(d);
    const auto bound = certified_bound(d, parameters.derivative);
    const auto displacement = parameters.displacement;
    if (!std::isfinite(bound) || d.lipschitz_bound < bound ||
        !std::isfinite(d.lipschitz_bound) || !finite(d.displacement_bound) ||
        d.displacement_bound.x < displacement.x || d.displacement_bound.y < displacement.y)
        throw std::invalid_argument("Compact deformation lacks its analytic no-fold/extent certificate");
    if(d.lipschitz_bound<1)return 1/(1-d.lipschitz_bound);
    if(bound<1)return 1/(1-bound);
    const auto proof=certify_local_regularity(d);
    if(!proof.certified)throw std::invalid_argument("Compact deformation has no global regularity certificate");
    return proof.inverse_lipschitz_bound;
}
Point2d evaluate(const LocalDeformation &d, Point2d p) {
    Point2d out{};
    for (std::size_t i = 0; i < d.centres.size(); ++i) {
        const auto w = kernel(std::hypot(p.x - d.centres[i].x, p.y - d.centres[i].y) / d.radius);
        out.x += w * d.coefficients[i].x;
        out.y += w * d.coefficients[i].y;
    }
    return out;
}
} // namespace
bool certify_local_deformation(LocalDeformation &d) {
    const auto parameters = parameter_bounds(d);
    d.lipschitz_bound = certified_bound(d, parameters.derivative);
    d.displacement_bound = parameters.displacement;
    return std::isfinite(d.lipschitz_bound) && finite(d.displacement_bound) &&
           (d.lipschitz_bound<1 || certify_local_regularity(d).certified);
}
LocalDeformationFit fit_local_deformation(std::span<const LocalDisplacement> points, double radius,
                                          double regularization) {
    if (points.empty() || points.size() > 128 || !std::isfinite(radius) || radius < 1e-4 || radius > 2 ||
        !std::isfinite(regularization) || regularization <= 0 || regularization > 1)
        throw std::invalid_argument("Invalid compact deformation fitting budget");
    const auto n = points.size();
    std::vector<double> l(n * n);
    for (std::size_t i = 0; i < n; ++i) {
        const auto &p = points[i];
        if (!finite(p.point) || !finite(p.displacement) || p.point.x < 0 || p.point.x > 1 || p.point.y < 0 ||
            p.point.y > 1 || std::hypot(p.displacement.x, p.displacement.y) > 1)
            throw std::invalid_argument("Invalid observed local displacement");
        for (std::size_t j = 0; j <= i; ++j) {
            auto value =
                kernel(std::hypot(p.point.x - points[j].point.x, p.point.y - points[j].point.y) / radius) +
                (i == j ? regularization : 0);
            for (std::size_t k = 0; k < j; ++k)
                value -= l[i * n + k] * l[j * n + k];
            if (i == j) {
                if (!std::isfinite(value) || value <= 0)
                    throw std::runtime_error("Compact interpolation matrix is not positive definite");
                l[i * n + j] = std::sqrt(value);
            } else
                l[i * n + j] = value / l[j * n + j];
        }
    }
    LocalDeformationFit out;
    auto &d = out.proposed;
    d.radius = radius;
    d.coefficients.resize(n);
    for (const auto &p : points)
        d.centres.push_back(p.point);
    for (std::size_t coordinate = 0; coordinate < 2; ++coordinate) {
        std::vector<double> x(n);
        for (std::size_t i = 0; i < n; ++i) {
            auto v = coordinate ? points[i].displacement.y : points[i].displacement.x;
            for (std::size_t k = 0; k < i; ++k)
                v -= l[i * n + k] * x[k];
            x[i] = v / l[i * n + i];
        }
        for (std::size_t i = n; i-- > 0;) {
            auto v = x[i];
            for (std::size_t k = i + 1; k < n; ++k)
                v -= l[k * n + i] * x[k];
            x[i] = v / l[i * n + i];
            if (coordinate)
                d.coefficients[i].y = x[i];
            else
                d.coefficients[i].x = x[i];
        }
    }
    for (auto coefficient : d.coefficients) {
        if (!finite(coefficient))
            throw std::overflow_error("Nonfinite compact fitting coefficient");
        d.lipschitz_bound += std::hypot(coefficient.x, coefficient.y) * (2.109375 / radius);
        d.displacement_bound.x += std::abs(coefficient.x);
        d.displacement_bound.y += std::abs(coefficient.y);
    }
    // max |phi'(r)| = 20*(1/4)*(3/4)^3 = 2.109375. The sum of
    // coefficient norms therefore bounds the Jacobian on the ENTIRE plane.
    // I + displacement is injective when that bound is strictly below one.
    for (const auto &point : points) {
        const auto value = evaluate(d, point.point);
        const auto error = std::hypot(value.x - point.displacement.x, value.y - point.displacement.y);
        if (!std::isfinite(error))
            throw std::overflow_error("Unbounded compact fitting residual");
        out.fitting_residuals.push_back(error);
    }
    out.available = certify_local_deformation(d);
    out.status =
        out.available ? "injective_local_deformation_proposal" : "refused_missing_no_fold_certificate";
    if (out.available)
        validate(d);
    return out;
}
LocalDeformationFit fit_local_deformation_basis(std::span<const LocalDisplacement> points,
                                                std::span<const Point2d> centres, double radius,
                                                double regularization) {
    if (points.empty() || points.size() > 4096 || centres.empty() || centres.size() > 128 ||
        !std::isfinite(radius) || radius < 1e-4 || radius > 2 || !std::isfinite(regularization) ||
        regularization <= 0 || regularization > 1)
        throw std::invalid_argument("Invalid smooth compact fitting dimensions/budget");
    for (auto p : centres)
        // Basis parameters may be outside the acquired image, as in an
        // already-certified boundary field. Observations below remain INSIDE
        // the image. This does not invent/extrapolate RGB measurements.
        if (!finite(p))
            throw std::invalid_argument("Invalid fixed compact basis centre");
    const auto n = centres.size();
    const auto prior=detail::local_kernel_prior(centres,radius);
    if(!prior.available) {LocalDeformationFit out;out.status=prior.status;return out;}
    std::vector<double> r(n * n);
    std::vector<Point2d> right(n);
    for (std::size_t i = 0; i < n; ++i)for(std::size_t j=i;j<n;++j)
        r[i * n + j] = std::sqrt(regularization)*prior.upper[i*n+j];
    for (const auto &p : points) {
        if (!finite(p.point) || !finite(p.displacement) || p.point.x < 0 || p.point.x > 1 || p.point.y < 0 ||
            p.point.y > 1 || std::hypot(p.displacement.x, p.displacement.y) > 1)
            throw std::invalid_argument("Invalid smooth observed displacement");
        std::vector<double> row(n);
        for (std::size_t i = 0; i < n; ++i)
            row[i] = kernel(std::hypot(p.point.x - centres[i].x, p.point.y - centres[i].y) / radius);
        auto y = p.displacement;
        for (std::size_t k = 0; k < n; ++k) {
            const auto norm = std::hypot(r[k * n + k], row[k]), c = r[k * n + k] / norm, s = row[k] / norm;
            for (std::size_t j = k; j < n; ++j) {
                const auto a = r[k * n + j], b = row[j];
                r[k * n + j] = c * a + s * b;
                row[j] = -s * a + c * b;
            }
            const auto a = right[k];
            right[k] = {c * a.x + s * y.x, c * a.y + s * y.y};
            y = {-s * a.x + c * y.x, -s * a.y + c * y.y};
        }
    }
    LocalDeformationFit out;
    auto &d = out.proposed;
    d.radius = radius;
    d.centres.assign(centres.begin(), centres.end());
    d.coefficients.resize(n);
    for (std::size_t i = n; i-- > 0;) {
        auto value = right[i];
        for (std::size_t j = i + 1; j < n; ++j) {
            value.x -= r[i * n + j] * d.coefficients[j].x;
            value.y -= r[i * n + j] * d.coefficients[j].y;
        }
        d.coefficients[i] = {value.x / r[i * n + i], value.y / r[i * n + i]};
    }
    for (auto c : d.coefficients) {
        if (!finite(c))
            throw std::overflow_error("Nonfinite smooth compact coefficient");
        d.lipschitz_bound += std::hypot(c.x, c.y) * (2.109375 / radius);
        d.displacement_bound.x += std::abs(c.x);
        d.displacement_bound.y += std::abs(c.y);
    }
    for (const auto &p : points) {
        const auto value = evaluate(d, p.point);
        out.fitting_residuals.push_back(std::hypot(value.x - p.displacement.x, value.y - p.displacement.y));
    }
    out.available = certify_local_deformation(d);
    out.status = out.available ? "injective_smooth_local_proposal" : "refused_missing_no_fold_certificate";
    if (out.available)
        validate(d);
    return out;
}
LocalDeformationRefinement refine_local_deformation_observed_grid(const LocalDeformation &baseline,
                                                                  std::span<const LocalDisplacement> points,
                                                                  double regularization) {
    validate(baseline);
    if (points.empty() || points.size() > 4096)
        throw std::invalid_argument("Invalid observed-grid refinement observation budget");
    constexpr std::size_t columns = 32, rows = 24;
    std::array<bool, columns * rows> observed{};
    const auto cell = [](Point2d p) {
        return std::min(rows - 1, std::size_t(p.y * rows)) * columns +
               std::min(columns - 1, std::size_t(p.x * columns));
    };
    for (const auto &p : points) {
        if (!finite(p.point) || !finite(p.displacement) || p.point.x < 0 || p.point.x > 1 || p.point.y < 0 ||
            p.point.y > 1 || std::hypot(p.displacement.x, p.displacement.y) > 1)
            throw std::invalid_argument("Invalid observed-grid fitting point");
        observed[cell(p.point)] = true;
    }
    auto expanded = baseline;
    for (std::size_t i = 0; i < observed.size(); ++i)
        if (observed[i]) {
            const Point2d canonical{(i % columns + .5) / columns, (i / columns + .5) / rows};
            // Sharing a cell does not make two radial functions identical.
            // Keep every prior function and deduplicate only the EXACT grid
            // centre. No observation value/residual chooses the dictionary.
            if (std::any_of(baseline.centres.begin(), baseline.centres.end(), [&](auto p) {
                    return p.x == canonical.x && p.y == canonical.y;
                }))
                continue;
            if (expanded.centres.size() == 128) {
                LocalDeformationRefinement out;
                out.proposed = baseline;
                out.status = "refused_observed_basis_budget";
                return out;
            }
            expanded.centres.push_back(canonical);
            expanded.coefficients.push_back({0, 0});
        }
    // Zero kernels leave the previous map exactly intact before the increment.
    auto result = refine_local_deformation_basis(expanded, points, regularization);
    result.added_centres = expanded.centres.size() - baseline.centres.size();
    return result;
}
LocalDeformationRefinement refine_local_deformation_basis(const LocalDeformation &baseline,
                                                          std::span<const LocalDisplacement> points,
                                                          double regularization) {
    validate(baseline);
    if (points.empty() || points.size() > 4096)
        throw std::invalid_argument("Invalid fixed-basis refinement observation budget");
    std::vector<LocalDisplacement> residuals;
    double scale = 1;
    LocalDeformationRefinement out;
    for (const auto &p : points) {
        if (!finite(p.point) || !finite(p.displacement) || p.point.x < 0 || p.point.x > 1 || p.point.y < 0 ||
            p.point.y > 1 || std::hypot(p.displacement.x, p.displacement.y) > 1)
            throw std::invalid_argument("Invalid absolute refinement observation");
        const auto old = evaluate(baseline, p.point);
        const Point2d delta{p.displacement.x - old.x, p.displacement.y - old.y};
        const auto norm = std::hypot(delta.x, delta.y);
        out.initial_squared_error += norm * norm;
        scale = std::max(scale, norm);
        residuals.push_back({p.point, delta});
    }
    // Uniform RHS scaling is algebraically neutral for regularized linear QR.
    // It keeps the correction inside the solver's bounded numeric interface,
    // even if two legal absolute fields have a residual larger than one.
    for (unsigned i = 0; i < 4; ++i)
        scale = std::nextafter(scale, std::numeric_limits<double>::infinity());
    for (auto &p : residuals) {
        p.displacement.x /= scale;
        p.displacement.y /= scale;
    }
    const auto correction =
        fit_local_deformation_basis(residuals, baseline.centres, baseline.radius, regularization);
    if(correction.proposed.coefficients.size()!=baseline.centres.size()) {
        out.proposed=baseline;out.status=correction.status;out.final_squared_error=out.initial_squared_error;
        return out;
    }
    // The increment is a vector field, not a separately applied image map.
    // Only the combined baseline + increment must carry a no-fold certificate.
    for (unsigned trial = 0; trial <= 10; ++trial) {
        const auto amount = std::ldexp(1., -int(trial));
        auto candidate = baseline;
        for (std::size_t i = 0; i < candidate.coefficients.size(); ++i) {
            candidate.coefficients[i].x += amount * scale * correction.proposed.coefficients[i].x;
            candidate.coefficients[i].y += amount * scale * correction.proposed.coefficients[i].y;
        }
        const bool certified = certify_local_deformation(candidate);
        if (trial == 0) {
            out.full_step_coefficients = candidate.coefficients;
            out.full_step_derivative_bound = candidate.lipschitz_bound;
        }
        if (!certified)
            continue;
        out.proposed = std::move(candidate);
        out.amount = amount;
        out.available = true;
        out.status = "certified_fixed_basis_increment";
        for (const auto &p : points) {
            const auto value = evaluate(out.proposed, p.point);
            const auto error = std::hypot(value.x - p.displacement.x, value.y - p.displacement.y);
            out.fitting_residuals.push_back(error);
            out.final_squared_error += error * error;
        }
        return out;
    }
    out.status = "refused_no_certificate_for_fixed_basis_increment";
    out.proposed = baseline;
    out.final_squared_error = out.initial_squared_error;
    for (const auto &p : points) {
        const auto value = evaluate(baseline, p.point);
        out.fitting_residuals.push_back(std::hypot(value.x - p.displacement.x, value.y - p.displacement.y));
    }
    return out;
}
Point2d local_displacement(const LocalDeformation &d, Point2d p) {
    validate(d);
    if (!finite(p))
        throw std::invalid_argument("Nonfinite local source point");
    return evaluate(d, p);
}
LocalDeformation interpolate_local_deformations(const LocalDeformation &baseline,
                                                const LocalDeformation &proposal, double amount) {
    validate(baseline);
    validate(proposal);
    if (!std::isfinite(amount) || amount < 0 || amount > 1 || baseline.radius != proposal.radius)
        throw std::invalid_argument("Invalid compact deformation trust-region interpolation");
    if (amount == 0)
        return baseline;
    if (amount == 1)
        return proposal;
    LocalDeformation out;
    out.radius = baseline.radius;
    const auto append = [&](const LocalDeformation &d, double weight) {
        for (std::size_t i = 0; i < d.centres.size(); ++i) {
            const auto p = d.centres[i];
            auto found = std::find_if(out.centres.begin(), out.centres.end(),
                                      [&](auto q) { return p.x == q.x && p.y == q.y; });
            std::size_t index = std::size_t(found - out.centres.begin());
            if (found == out.centres.end()) {
                if (out.centres.size() >= 128)
                    throw std::invalid_argument("Mixed compact control budget exceeded");
                out.centres.push_back(p);
                out.coefficients.push_back({});
            }
            out.coefficients[index].x += weight * d.coefficients[i].x;
            out.coefficients[index].y += weight * d.coefficients[i].y;
        }
    };
    append(baseline, 1 - amount);
    append(proposal, amount);
    for (auto coefficient : out.coefficients) {
        out.lipschitz_bound += std::hypot(coefficient.x, coefficient.y) * (2.109375 / out.radius);
        out.displacement_bound.x += std::abs(coefficient.x);
        out.displacement_bound.y += std::abs(coefficient.y);
    }
    (void)certify_local_deformation(out);
    validate(out);
    return out;
}
Point2d deform_local_point(const LocalDeformation &d, Point2d p) {
    const auto delta = local_displacement(d, p);
    return {p.x + delta.x, p.y + delta.y};
}
std::optional<Point2d> invert_local_point(const LocalDeformation &d, Point2d target, double tolerance,
                                          std::size_t maximum_iterations) {
    validate(d);
    if (!finite(target) || !std::isfinite(tolerance) || tolerance <= 0 || tolerance > .01 ||
        !maximum_iterations || maximum_iterations > 256)
        throw std::invalid_argument("Invalid compact deformation inverse budget");
    if(d.lipschitz_bound>=1)return invert_regular_local_point(d,target,tolerance,maximum_iterations);
    auto p = target;
    for (std::size_t step = 0; step < maximum_iterations; ++step) {
        const auto value = evaluate(d, p);
        const Point2d residual{p.x + value.x - target.x, p.y + value.y - target.y};
        if (std::hypot(residual.x, residual.y) / (1 - d.lipschitz_bound) <= tolerance)
            return p;
        if(step==0 && d.lipschitz_bound>0) {
            const auto error=std::hypot(residual.x,residual.y)/(1-d.lipschitz_bound);
            const auto required=std::log(tolerance/error)/std::log(d.lipschitz_bound);
            if(required>maximum_iterations-1)return invert_regular_local_point(d,target,tolerance,maximum_iterations);
        }
        // Global contraction, not an unconstrained Newton step that can jump
        // to another surface/solution. Exhaustion remains explicit unknown.
        p = {target.x - value.x, target.y - value.y};
    }
    return std::nullopt;
}
double local_inverse_lipschitz_bound(const LocalDeformation &d) {return validate(d);}
Point2d deform_image_coordinate(const LocalDeformation *d, std::size_t width, std::size_t height, Point2d p) {
    if (!d)
        return p;
    if (width < 2 || height < 2)
        throw std::invalid_argument("Invalid deformed source image dimensions");
    const auto delta = local_displacement(*d, {(p.x + .5) / width, (p.y + .5) / height});
    // Add displacement to the ORIGINAL pixel coordinate. A normalize/denormalize
    // round trip can turn a zero displacement at the border into -1 ulp and
    // incorrectly erase an entire unique source column from the union.
    return {p.x + delta.x * width, p.y + delta.y * height};
}
std::optional<Point2d> undeform_image_coordinate(const LocalDeformation *d, std::size_t width,
                                                 std::size_t height, Point2d p, std::size_t maximum_iterations) {
    if (!d)
        return p;
    if (width < 2 || height < 2)
        throw std::invalid_argument("Invalid deformed source image dimensions");
    const auto tolerance = std::min(1e-12, 1e-9 / double(std::max(width, height)));
    const Point2d target{(p.x + .5) / width, (p.y + .5) / height};
    const auto q = invert_local_point(*d, target, tolerance, maximum_iterations);
    if (!q)
        return std::nullopt;
    return Point2d{p.x + (q->x - target.x) * width, p.y + (q->y - target.y) * height};
}
std::optional<Point2d> map_deformed_pair(const Homography &relative, DeformedImageMap source,
                                         DeformedImageMap target, Point2d point) {
    const auto at = deform_image_coordinate(source.deformation, source.width, source.height, point);
    const auto mapped = project(relative, at);
    return mapped ? undeform_image_coordinate(target.deformation, target.width, target.height, *mapped,
                                              target.maximum_inverse_iterations)
                  : std::nullopt;
}
} // namespace panorama
