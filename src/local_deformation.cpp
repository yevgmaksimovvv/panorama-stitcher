#include "panorama/local_deformation.hpp"
#include <algorithm>
#include <cmath>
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
void validate(const LocalDeformation &d) {
    if (!std::isfinite(d.radius) || d.radius < 1e-4 || d.radius > 2 || d.centres.empty() ||
        d.centres.size() > 128 || d.centres.size() != d.coefficients.size())
        throw std::invalid_argument("Invalid compact deformation dimensions/radius");
    double bound = 0;
    Point2d displacement{};
    for (std::size_t i = 0; i < d.centres.size(); ++i) {
        if (!finite(d.centres[i]) || !finite(d.coefficients[i]))
            throw std::invalid_argument("Nonfinite compact deformation parameters");
        bound += std::hypot(d.coefficients[i].x, d.coefficients[i].y) * (2.109375 / d.radius);
        displacement.x += std::abs(d.coefficients[i].x);
        displacement.y += std::abs(d.coefficients[i].y);
    }
    if (!std::isfinite(bound) || bound >= 1 || d.lipschitz_bound < bound || d.lipschitz_bound >= 1 ||
        !std::isfinite(d.lipschitz_bound) || !finite(d.displacement_bound) ||
        d.displacement_bound.x < displacement.x || d.displacement_bound.y < displacement.y)
        throw std::invalid_argument("Compact deformation lacks its analytic no-fold/extent certificate");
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
    out.available = std::isfinite(d.lipschitz_bound) && d.lipschitz_bound < 1;
    out.status =
        out.available ? "injective_local_deformation_proposal" : "refused_missing_no_fold_certificate";
    if (out.available)
        validate(d);
    return out;
}
LocalDeformationFit fit_local_deformation_basis(std::span<const LocalDisplacement> points,
                                                std::span<const Point2d> centres, double radius,
                                                double regularization) {
    if (points.empty() || points.size() > 4096 || centres.empty() || centres.size() > 32 ||
        !std::isfinite(radius) || radius < 1e-4 || radius > 2 || !std::isfinite(regularization) ||
        regularization <= 0 || regularization > 1)
        throw std::invalid_argument("Invalid smooth compact fitting dimensions/budget");
    for (auto p : centres)
        if (!finite(p) || p.x < 0 || p.x > 1 || p.y < 0 || p.y > 1)
            throw std::invalid_argument("Invalid fixed compact basis centre");
    const auto n = centres.size();
    std::vector<double> r(n * n);
    std::vector<Point2d> right(n);
    for (std::size_t i = 0; i < n; ++i)
        r[i * n + i] = std::sqrt(regularization);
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
    out.available = std::isfinite(d.lipschitz_bound) && d.lipschitz_bound < 1;
    out.status = out.available ? "injective_smooth_local_proposal" : "refused_missing_no_fold_certificate";
    if (out.available)
        validate(d);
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
    auto p = target;
    for (std::size_t step = 0; step < maximum_iterations; ++step) {
        const auto value = evaluate(d, p);
        const Point2d residual{p.x + value.x - target.x, p.y + value.y - target.y};
        if (std::hypot(residual.x, residual.y) / (1 - d.lipschitz_bound) <= tolerance)
            return p;
        // Global contraction, not an unconstrained Newton step that can jump
        // to another surface/solution. Exhaustion remains explicit unknown.
        p = {target.x - value.x, target.y - value.y};
    }
    return std::nullopt;
}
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
                                                 std::size_t height, Point2d p) {
    if (!d)
        return p;
    if (width < 2 || height < 2)
        throw std::invalid_argument("Invalid deformed source image dimensions");
    const auto tolerance = std::min(1e-12, 1e-9 / double(std::max(width, height)));
    const Point2d target{(p.x + .5) / width, (p.y + .5) / height};
    const auto q = invert_local_point(*d, target, tolerance);
    if (!q)
        return std::nullopt;
    return Point2d{p.x + (q->x - target.x) * width, p.y + (q->y - target.y) * height};
}
std::optional<Point2d> map_deformed_pair(const Homography &relative, DeformedImageMap source,
                                         DeformedImageMap target, Point2d point) {
    const auto at = deform_image_coordinate(source.deformation, source.width, source.height, point);
    const auto mapped = project(relative, at);
    return mapped ? undeform_image_coordinate(target.deformation, target.width, target.height, *mapped)
                  : std::nullopt;
}
} // namespace panorama
