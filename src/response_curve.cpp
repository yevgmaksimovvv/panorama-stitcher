#include "panorama/response_curve.hpp"
#include "panorama/detail/bounded_curve_qp.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace panorama::response {
namespace {
double dot(std::span<const double> a, std::span<const double> b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.);
}
std::optional<std::vector<double>> linear_solve(std::vector<double> a, std::vector<double> b) {
    const auto n = b.size();
    for (std::size_t c = 0; c < n; ++c) {
        auto pivot = c;
        for (std::size_t r = c + 1; r < n; ++r)
            if (std::abs(a[r * n + c]) > std::abs(a[pivot * n + c]))
                pivot = r;
        if (!(std::abs(a[pivot * n + c]) > 1e-13))
            return {};
        for (std::size_t j = c; j < n; ++j)
            std::swap(a[c * n + j], a[pivot * n + j]);
        std::swap(b[c], b[pivot]);
        for (std::size_t r = c + 1; r < n; ++r) {
            const auto scale = a[r * n + c] / a[c * n + c];
            for (std::size_t j = c; j < n; ++j)
                a[r * n + j] -= scale * a[c * n + j];
            b[r] -= scale * b[c];
        }
    }
    std::vector<double> x(n);
    for (std::size_t r = n; r-- > 0;) {
        double value = b[r];
        for (std::size_t j = r + 1; j < n; ++j)
            value -= a[r * n + j] * x[j];
        x[r] = value / a[r * n + r];
        if (!std::isfinite(x[r]))
            return {};
    }
    return x;
}
bool positive_definite(std::vector<double> a, std::size_t n, double floor) {
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j <= i; ++j) {
            double value = a[i * n + j];
            for (std::size_t k = 0; k < j; ++k)
                value -= a[i * n + k] * a[j * n + k];
            if (i == j) {
                if (!(value > floor))
                    return false;
                a[i * n + j] = std::sqrt(value);
            } else
                a[i * n + j] = value / a[j * n + j];
        }
    return true;
}
double percentile(std::vector<double> values, double p) {
    if (values.empty())
        return -1;
    std::sort(values.begin(), values.end());
    return values[std::size_t(p * (values.size() - 1))];
}
bool measured_basis(const ResponseCurve &curve, const Basis &basis) {
    for (std::size_t i = 0; i < curve.knots; ++i)
        if (basis[i] > 1e-12 && !curve.measured[i])
            return false;
    return true;
}
detail::CurveDataRank identify_data_coordinates(std::vector<double> matrix, std::size_t n) {
    std::vector<double> vectors(n * n);
    for (std::size_t i = 0; i < n; ++i)
        vectors[i * n + i] = 1;
    detail::CurveDataRank out;
    out.identified.resize(n);
    // Own symmetric Jacobi diagonalization of the EFFECTIVE DATA Gram matrix.
    // The curvature penalty and identity ridge must never create evidence.
    for (std::size_t iteration = 0; iteration < 64 * n * n; ++iteration) {
        std::size_t p = 0, q = 1;
        double largest = 0, scale = 0;
        for (std::size_t i = 0; i < n; ++i) {
            scale = std::max(scale, std::abs(matrix[i * n + i]));
            for (std::size_t j = i + 1; j < n; ++j)
                if (std::abs(matrix[i * n + j]) > largest) {
                    largest = std::abs(matrix[i * n + j]);
                    p = i;
                    q = j;
                }
        }
        if (largest <= std::max(1e-16, 1e-12 * scale)) {
            out.converged = true;
            break;
        }
        const auto cross = .5 * (matrix[p * n + q] + matrix[q * n + p]);
        const auto tau = (matrix[q * n + q] - matrix[p * n + p]) / (2 * cross);
        const auto t = std::copysign(1., tau) / (std::abs(tau) + std::sqrt(1 + tau * tau));
        const auto cosine = 1 / std::sqrt(1 + t * t), sine = t * cosine;
        const auto pp = matrix[p * n + p], qq = matrix[q * n + q];
        for (std::size_t i = 0; i < n; ++i) {
            if (i != p && i != q) {
                const auto a = matrix[i * n + p], b = matrix[i * n + q];
                matrix[i * n + p] = matrix[p * n + i] = cosine * a - sine * b;
                matrix[i * n + q] = matrix[q * n + i] = sine * a + cosine * b;
            }
            const auto a = vectors[i * n + p], b = vectors[i * n + q];
            vectors[i * n + p] = cosine * a - sine * b;
            vectors[i * n + q] = sine * a + cosine * b;
        }
        matrix[p * n + p] = pp - t * cross;
        matrix[q * n + q] = qq + t * cross;
        matrix[p * n + q] = matrix[q * n + p] = 0;
    }
    if (!out.converged)
        return out;
    double maximum = 0;
    for (std::size_t i = 0; i < n; ++i)
        maximum = std::max(maximum, matrix[i * n + i]);
    if (!(maximum > 0)) {
        out.converged = false;
        return out;
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (matrix[i * n + i] < -1e-10 * maximum) {
            out.converged = false;
            return out;
        }
        out.rank += matrix[i * n + i] > 1e-8 * maximum;
    }
    for (std::size_t k = 0; k < n; ++k) {
        double null_projection = 0;
        for (std::size_t i = 0; i < n; ++i)
            if (matrix[i * n + i] <= 1e-8 * maximum)
                null_projection += vectors[k * n + i] * vectors[k * n + i];
        out.identified[k] = null_projection <= 1e-8;
    }
    return out;
}
struct Neighbours {
    std::array<std::size_t, 4> indices;
    std::array<double, 4> weights;
};
std::optional<Neighbours> neighbours(std::size_t width, std::size_t height, Point2d p) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || p.x < 0 || p.y < 0 || p.x > width - 1 || p.y > height - 1)
        return {};
    const auto x = std::size_t(p.x), y = std::size_t(p.y);
    const auto xx = std::min(x + 1, width - 1), yy = std::min(y + 1, height - 1);
    const double u = p.x - x, v = p.y - y;
    return Neighbours{{y * width + x, y * width + xx, yy * width + x, yy * width + xx},
                      {(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v}};
}
} // namespace

namespace detail {
CurveDataRank identify_curve_data(std::span<const double> gram, std::size_t n) {
    if (!n || n > 14 * maximum_knots || gram.size() != n * n)
        throw std::invalid_argument("Invalid response data Gram dimensions");
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            if (!std::isfinite(gram[i * n + j]) || std::abs(gram[i * n + j] - gram[j * n + i]) > 1e-10)
                throw std::invalid_argument("Malformed response data Gram");
    return identify_data_coordinates({gram.begin(), gram.end()}, n);
}
KnotQp solve_knot_qp(std::span<const double> hessian, std::span<const double> rhs, double minimum_slope,
                     double maximum_slope, std::size_t maximum_iterations) {
    const std::array<KnotQpBlock, 1> blocks{{{rhs.size(), minimum_slope, maximum_slope}}};
    return solve_block_knot_qp(hessian, rhs, blocks, maximum_iterations);
}
KnotQp solve_block_knot_qp(std::span<const double> hessian, std::span<const double> rhs,
                           std::span<const KnotQpBlock> blocks, std::size_t maximum_iterations) {
    const auto n = rhs.size(), m = 2 * n;
    if (blocks.empty() || blocks.size() > 14 || n < 3 || n > 14 * maximum_knots || hessian.size() != n * n ||
        maximum_iterations < 1 || maximum_iterations > 2048)
        throw std::invalid_argument("Invalid bounded knot QP");
    std::size_t count = 0;
    for (const auto &block : blocks) {
        if (block.knots < 3 || block.knots > maximum_knots || !std::isfinite(block.minimum_slope) ||
            !std::isfinite(block.maximum_slope) || block.minimum_slope <= 0 || block.minimum_slope >= 1 ||
            block.maximum_slope <= block.minimum_slope || block.maximum_slope > 128)
            throw std::invalid_argument("Invalid bounded knot block");
        count += block.knots;
    }
    if (count != n)
        throw std::invalid_argument("Bounded curve blocks do not partition the objective");
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(rhs[i]))
            throw std::invalid_argument("Nonfinite knot QP RHS");
        for (std::size_t j = 0; j < n; ++j)
            if (!std::isfinite(hessian[i * n + j]) || std::abs(hessian[i * n + j] - hessian[j * n + i]) > 1e-10)
                throw std::invalid_argument("Nonfinite or asymmetric knot QP");
    }
    if (!positive_definite({hessian.begin(), hessian.end()}, n, 0))
        throw std::invalid_argument("Knot QP Hessian is not positive definite");
    std::vector<std::vector<double>> g(m, std::vector<double>(n));
    std::vector<double> h(m);
    KnotQp out;
    out.values.resize(n);
    std::size_t offset = 0;
    for (const auto &block : blocks) {
        const auto k = block.knots;
        g[2 * offset][offset] = 1;
        g[2 * offset + 1][offset + k - 1] = -1;
        h[2 * offset + 1] = -1;
        for (std::size_t i = 1; i < k; ++i) {
            g[2 * (offset + i)][offset + i] = g[2 * (offset + i) + 1][offset + i - 1] = 1;
            g[2 * (offset + i)][offset + i - 1] = g[2 * (offset + i) + 1][offset + i] = -1;
            h[2 * (offset + i)] = block.minimum_slope / (k - 1);
            h[2 * (offset + i) + 1] = -block.maximum_slope / (k - 1);
        }
        const auto initial_slope = std::min(1., block.maximum_slope);
        for (std::size_t i = 0; i < k; ++i)
            out.values[offset + i] = .5 + initial_slope * (double(i) / (k - 1) - .5);
        offset += k;
    }
    std::vector<std::size_t> working;
    const auto independent = [&](std::size_t extra) {
        if (working.size() >= n)
            return false;
        auto rows = working;
        rows.push_back(extra);
        std::vector<double> gram(rows.size() * rows.size());
        for (std::size_t i = 0; i < rows.size(); ++i)
            for (std::size_t j = 0; j < rows.size(); ++j)
                gram[i * rows.size() + j] = dot(g[rows[i]], g[rows[j]]);
        return positive_definite(std::move(gram), rows.size(), 1e-10);
    };
    for (std::size_t iteration = 0; iteration < maximum_iterations; ++iteration) {
        out.iterations = iteration + 1;
        std::vector<double> gradient(n);
        for (std::size_t i = 0; i < n; ++i)
            gradient[i] = dot(hessian.subspan(i * n, n), out.values) - rhs[i];
        const auto dimension = n + working.size();
        std::vector<double> system(dimension * dimension), right(dimension);
        for (std::size_t i = 0; i < n; ++i) {
            right[i] = -gradient[i];
            for (std::size_t j = 0; j < n; ++j)
                system[i * dimension + j] = hessian[i * n + j];
            for (std::size_t j = 0; j < working.size(); ++j) {
                system[i * dimension + n + j] = -g[working[j]][i];
                system[(n + j) * dimension + i] = g[working[j]][i];
            }
        }
        const auto step = linear_solve(std::move(system), std::move(right));
        if (!step) {
            out.status = "singular_active_set";
            return out;
        }
        double magnitude = 0;
        for (std::size_t i = 0; i < n; ++i)
            magnitude = std::max(magnitude, std::abs((*step)[i]));
        if (magnitude < 1e-10) {
            std::optional<std::size_t> remove;
            double smallest = -1e-9;
            for (std::size_t j = 0; j < working.size(); ++j)
                if ((*step)[n + j] < smallest) {
                    smallest = (*step)[n + j];
                    remove = j;
                }
            if (remove) {
                working.erase(working.begin() + std::ptrdiff_t(*remove));
                continue;
            }
            out.multipliers.assign(m, 0);
            for (std::size_t j = 0; j < working.size(); ++j)
                out.multipliers[working[j]] = (*step)[n + j];
            out.primal_error = out.dual_error = out.stationarity_error = out.complementarity_error = 0;
            for (std::size_t j = 0; j < m; ++j) {
                const auto slack = dot(g[j], out.values) - h[j];
                out.primal_error = std::max(out.primal_error, -slack);
                out.dual_error = std::max(out.dual_error, -out.multipliers[j]);
                out.complementarity_error = std::max(out.complementarity_error, std::abs(slack * out.multipliers[j]));
                for (std::size_t i = 0; i < n; ++i)
                    gradient[i] -= g[j][i] * out.multipliers[j];
            }
            for (const auto v : gradient)
                out.stationarity_error = std::max(out.stationarity_error, std::abs(v));
            out.converged = out.primal_error <= 1e-9 && out.dual_error <= 1e-8 && out.stationarity_error <= 1e-8 &&
                            out.complementarity_error <= 1e-8;
            out.status = out.converged ? "kkt_verified" : "kkt_residual_not_small";
            return out;
        }
        double alpha = 1;
        std::optional<std::size_t> blocking;
        for (std::size_t j = 0; j < m; ++j) {
            if (std::find(working.begin(), working.end(), j) != working.end())
                continue;
            const auto direction = dot(g[j], std::span<const double>(*step).first(n));
            if (direction < -1e-12 && independent(j)) {
                const auto limit = std::max(0., dot(g[j], out.values) - h[j]) / -direction;
                if (limit < alpha) {
                    alpha = limit;
                    blocking = j;
                }
            }
        }
        for (std::size_t i = 0; i < n; ++i)
            out.values[i] += alpha * (*step)[i];
        if (blocking && alpha < 1 - 1e-12)
            working.push_back(*blocking);
        for (std::size_t j = 0; j < m; ++j)
            if (dot(g[j], out.values) - h[j] < -1e-8) {
                out.status = "numerical_feasibility_lost";
                return out;
            }
    }
    out.status = "qp_iteration_budget";
    return out;
}
} // namespace detail

void validate_curve_config(const CurveConfig &c) {
    if (c.knots < 3 || c.knots > maximum_knots || c.minimum_training < 16 || c.minimum_training > 10000 ||
        c.minimum_validation < 8 || c.minimum_validation > 10000 || c.iterations < 1 || c.iterations > 16 ||
        c.maximum_qp_iterations < 1 || c.maximum_qp_iterations > 2048 || c.minimum_knot_windows < 1 ||
        c.minimum_knot_windows > 128 || !std::isfinite(c.minimum_slope) || !std::isfinite(c.maximum_slope) ||
        c.minimum_slope <= 0 || c.minimum_slope >= 1 || c.maximum_slope <= c.minimum_slope || c.maximum_slope > 128 ||
        !std::isfinite(c.curvature_weight) || c.curvature_weight < 0 || c.curvature_weight > 1 ||
        !std::isfinite(c.ridge_weight) || c.ridge_weight < 1e-10 || c.ridge_weight > 1e-3 ||
        !std::isfinite(c.minimum_correlation) || c.minimum_correlation <= 0 || c.minimum_correlation >= 1 ||
        !std::isfinite(c.median_limit) || !std::isfinite(c.p95_limit) || c.median_limit <= 0 ||
        c.p95_limit < c.median_limit)
        throw std::invalid_argument("Invalid monotone response configuration");
}
void validate_curve(const ResponseCurve &curve) {
    if (curve.knots < 3 || curve.knots > maximum_knots || !std::isfinite(curve.minimum_slope) ||
        !std::isfinite(curve.maximum_slope) || curve.minimum_slope <= 0 || curve.maximum_slope < curve.minimum_slope)
        throw std::invalid_argument("Malformed response curve");
    for (std::size_t i = 0; i < curve.knots; ++i) {
        if (!std::isfinite(curve.values[i]) || curve.values[i] < 0 || curve.values[i] > 1)
            throw std::invalid_argument("Response candidate outside physical unit range");
        if (i) {
            const auto slope = (curve.values[i] - curve.values[i - 1]) * (curve.knots - 1);
            if (!(slope > 0) || slope < curve.minimum_slope - 2e-9 || slope > curve.maximum_slope + 2e-9)
                throw std::invalid_argument("Response candidate violates slope bounds");
        }
    }
}
Basis response_basis(double x, std::size_t knots) {
    if (knots < 3 || knots > maximum_knots || !std::isfinite(x) || x < 0 || x > 1)
        throw std::invalid_argument("Invalid native response basis");
    const double position = x * (knots - 1);
    const auto i = std::min(knots - 2, std::size_t(position));
    Basis out{};
    out[i] = 1 - (position - i);
    out[i + 1] = position - i;
    return out;
}
double evaluate_candidate(const ResponseCurve &curve, double value) {
    validate_curve(curve);
    const auto basis = response_basis(value, curve.knots);
    return dot(std::span<const double>(curve.values).first(curve.knots),
               std::span<const double>(basis).first(curve.knots));
}
std::optional<double> measured_response(const ResponseCurve &curve, double value) {
    validate_curve(curve);
    const auto basis = response_basis(value, curve.knots);
    if (!measured_basis(curve, basis))
        return {};
    return dot(std::span<const double>(curve.values).first(curve.knots),
               std::span<const double>(basis).first(curve.knots));
}
std::optional<double> invert_measured_response(const ResponseCurve &curve, double value) {
    validate_curve(curve);
    if (!std::isfinite(value) || value < curve.values[0] || value > curve.values[curve.knots - 1])
        return {};
    const auto upper =
        std::upper_bound(curve.values.begin(), curve.values.begin() + std::ptrdiff_t(curve.knots), value);
    const auto i = std::min(curve.knots - 2, std::size_t(upper - curve.values.begin() - 1));
    const auto t = (value - curve.values[i]) / (curve.values[i + 1] - curve.values[i]);
    if ((1 - t > 1e-12 && !curve.measured[i]) || (t > 1e-12 && !curve.measured[i + 1]))
        return {};
    return (i + t) / (curve.knots - 1);
}

CurveFit fit_response_curve(std::span<const CurveObservation> observations, const CurveConfig &c) {
    validate_curve_config(c);
    if (observations.size() > 500000)
        throw std::invalid_argument("Response observation budget exceeded");
    CurveFit out;
    out.validation_limits_informative = c.p95_limit < 1;
    out.residuals.resize(observations.size(), -1);
    out.curve.knots = c.knots;
    out.curve.minimum_slope = c.minimum_slope;
    out.curve.maximum_slope = c.maximum_slope;
    std::vector<const CurveObservation *> training, validation;
    long double variance = 0;
    double sx = 0, sy = 0, xx = 0, yy = 0;
    for (const auto &p : observations) {
        if (!std::isfinite(p.target) || p.target < 0 || p.target > 1 || !std::isfinite(p.native_quantization) ||
            p.native_quantization < 0 || p.native_quantization > .02)
            throw std::invalid_argument("Response target or nominal quantization is invalid");
        double sum = 0;
        for (std::size_t i = 0; i < maximum_knots; ++i) {
            if (!std::isfinite(p.basis[i]) || p.basis[i] < 0 || p.basis[i] > 1 || (i >= c.knots && p.basis[i] != 0))
                throw std::invalid_argument("Response basis is not a convex native moment");
            sum += p.basis[i];
        }
        if (std::abs(sum - 1) > 1e-9)
            throw std::invalid_argument("Response basis lost native pixel mass");
        if (!p.eligible)
            continue;
        (p.validation ? validation : training).push_back(&p);
        if (!p.validation) {
            double x = 0;
            for (std::size_t i = 0; i < c.knots; ++i) {
                x += p.basis[i] * double(i) / (c.knots - 1);
                out.curve.training_windows[i] += p.basis[i] > 1e-4;
            }
            sx += x;
            sy += p.target;
            xx += x * x;
            yy += p.target * p.target;
            variance += p.native_quantization * p.native_quantization;
        }
    }
    out.training = training.size();
    out.validation = validation.size();
    if (out.training < c.minimum_training || out.validation < c.minimum_validation) {
        out.status = "insufficient_observations";
        return out;
    }
    if (xx / out.training - std::pow(sx / out.training, 2) < 1e-8 ||
        yy / out.training - std::pow(sy / out.training, 2) < 1e-10) {
        out.status = "insufficient_variation";
        return out;
    }
    for (std::size_t i = 0; i < c.knots; ++i)
        out.curve.measured[i] = out.curve.training_windows[i] >= c.minimum_knot_windows;
    std::vector<double> weights(training.size(), 1), deviations(training.size());
    std::vector<double> fitted_data_hessian;
    for (std::size_t iteration = 0; iteration < c.iterations; ++iteration) {
        std::vector<double> h(c.knots * c.knots), b(c.knots);
        for (std::size_t row = 0; row < training.size(); ++row) {
            const auto &p = *training[row];
            const auto w = weights[row] / training.size();
            for (std::size_t i = 0; i < c.knots; ++i) {
                b[i] += w * p.basis[i] * p.target;
                for (std::size_t j = 0; j < c.knots; ++j)
                    h[i * c.knots + j] += w * p.basis[i] * p.basis[j];
            }
        }
        fitted_data_hessian = h;
        for (std::size_t i = 0; i < c.knots; ++i) {
            h[i * c.knots + i] += c.ridge_weight;
            b[i] += c.ridge_weight * double(i) / (c.knots - 1);
        }
        for (std::size_t i = 1; i + 1 < c.knots; ++i) {
            constexpr std::array<double, 3> second{1, -2, 1};
            for (std::size_t j = 0; j < 3; ++j)
                for (std::size_t k = 0; k < 3; ++k)
                    h[(i + j - 1) * c.knots + i + k - 1] += c.curvature_weight * second[j] * second[k];
        }
        const auto fit = detail::solve_knot_qp(h, b, c.minimum_slope, c.maximum_slope, c.maximum_qp_iterations);
        out.qp_iterations += fit.iterations;
        if (!fit.converged) {
            out.status = fit.status;
            return out;
        }
        out.maximum_kkt_error = std::max({out.maximum_kkt_error, fit.primal_error, fit.dual_error,
                                          fit.stationarity_error, fit.complementarity_error});
        for (std::size_t i = 0; i < c.knots; ++i) {
            if (fit.values[i] < -1e-12 || fit.values[i] > 1 + 1e-12) {
                out.status = "qp_endpoint_roundoff_exceeded";
                return out;
            }
            out.curve.values[i] = std::clamp(fit.values[i], 0., 1.);
            out.maximum_roundoff_clamp =
                std::max(out.maximum_roundoff_clamp, std::abs(out.curve.values[i] - fit.values[i]));
        }
        validate_curve(out.curve);
        for (std::size_t row = 0; row < training.size(); ++row)
            deviations[row] = std::abs(dot(std::span<const double>(out.curve.values).first(c.knots),
                                           std::span<const double>(training[row]->basis).first(c.knots)) -
                                       training[row]->target);
        const double delta = std::max(3 * std::sqrt(double(variance / training.size())),
                                      2.5 * percentile(deviations, .5) / .6744897501960817);
        for (std::size_t row = 0; row < training.size(); ++row)
            weights[row] = deviations[row] > delta && deviations[row] > 0 ? delta / deviations[row] : 1;
    }
    const auto data = identify_data_coordinates(std::move(fitted_data_hessian), c.knots);
    out.data_rank_converged = data.converged;
    out.data_rank = data.rank;
    for (std::size_t i = 0; i < c.knots; ++i)
        out.curve.measured[i] =
            out.curve.training_windows[i] >= c.minimum_knot_windows && data.converged && data.identified[i];
    out.available = true;
    std::vector<double> errors, predicted, observed;
    for (std::size_t row = 0; row < observations.size(); ++row) {
        const auto &p = observations[row];
        if (!p.eligible)
            continue;
        const auto value = dot(std::span<const double>(out.curve.values).first(c.knots),
                               std::span<const double>(p.basis).first(c.knots));
        out.residuals[row] = std::abs(value - p.target);
        if (p.validation) {
            out.unknown_validation += !measured_basis(out.curve, p.basis);
            predicted.push_back(value);
            observed.push_back(p.target);
            errors.push_back(out.residuals[row]);
        }
    }
    const auto a = std::accumulate(predicted.begin(), predicted.end(), 0.) / predicted.size();
    const auto b = std::accumulate(observed.begin(), observed.end(), 0.) / observed.size();
    double aa = 0, bb = 0, ab = 0;
    for (std::size_t i = 0; i < predicted.size(); ++i) {
        aa += (predicted[i] - a) * (predicted[i] - a);
        bb += (observed[i] - b) * (observed[i] - b);
        ab += (predicted[i] - a) * (observed[i] - b);
    }
    out.correlation = aa > 0 && bb > 0 ? ab / std::sqrt(aa * bb) : -1;
    out.median = percentile(errors, .5);
    out.p95 = percentile(errors, .95);
    out.supported = out.validation_limits_informative && out.data_rank_converged && out.unknown_validation == 0 &&
                    out.correlation >= c.minimum_correlation && out.median <= c.median_limit && out.p95 <= c.p95_limit;
    out.status = !out.validation_limits_informative        ? "uninformative_validation_limits"
                 : !out.data_rank_converged                ? "data_rank_unavailable"
                 : out.unknown_validation                  ? "unknown_knot_validation"
                 : out.correlation < c.minimum_correlation ? "weak_validation_correlation"
                 : !out.supported                          ? "contradictory_validation_residual"
                                                           : "conditional_monotone_curve_supported";
    return out;
}

NativeCurveImage::NativeCurveImage(const RgbImage &image, std::size_t knots)
    : width_(image.width), height_(image.height), knots_(knots) {
    const auto area = checked_area(width_, height_);
    if (!width_ || !height_ || area > 8000000 || image.pixels.size() != 3 * area || knots < 3 || knots > maximum_knots)
        throw std::invalid_argument("Invalid native curve image or budget");
    std::array<float, 256> lut;
    for (std::size_t i = 0; i < 256; ++i)
        lut[i] = float(srgb_to_linear(i / 255.));
    pixels_.resize(area);
    for (std::size_t i = 0; i < area; ++i)
        for (std::size_t c = 0; c < 3; ++c)
            pixels_[i][c] = lut[image.pixels[3 * i + c]];
}
std::optional<BasisWindow> NativeCurveImage::window(const Homography &h, Point2d target, std::size_t channel,
                                                    std::size_t radius) const {
    if (pixels_.size() != width_ * height_)
        throw std::logic_error("Moved-from or malformed native curve image");
    if (channel >= 3 || radius < 1 || radius > 4 || !std::isfinite(target.x) || !std::isfinite(target.y))
        throw std::invalid_argument("Invalid native basis window");
    BasisWindow out;
    const auto side = 2 * radius + 1;
    for (int dy = -int(radius); dy <= int(radius); ++dy)
        for (int dx = -int(radius); dx <= int(radius); ++dx) {
            const auto p = project(h, {target.x + dx, target.y + dy});
            const auto taps = p ? neighbours(width_, height_, *p) : std::nullopt;
            if (!taps)
                return {};
            double raw = 0;
            for (std::size_t j = 0; j < 4; ++j) {
                const auto value = pixels_[taps->indices[j]][channel];
                const auto basis = response_basis(value, knots_);
                raw += taps->weights[j] * value;
                for (std::size_t k = 0; k < knots_; ++k)
                    out.basis[k] += taps->weights[j] * basis[k] / (side * side);
            }
            out.raw_mean += raw / (side * side);
            const auto cached = float(raw);
            out.source_working_range &= cached >= .01 && cached <= .99;
        }
    const auto mass = std::accumulate(out.basis.begin(), out.basis.begin() + std::ptrdiff_t(knots_), 0.);
    out.mass_roundoff = std::abs(mass - 1);
    if (!(mass > 0) || out.mass_roundoff > 1e-12)
        throw std::runtime_error("Native response basis lost geometric mass beyond roundoff");
    // Remove only floating summation roundoff, not bad samples or colour errors.
    for (std::size_t k = 0; k < knots_; ++k)
        out.basis[k] /= mass;
    return out;
}
PreparedCurveImage NativeCurveImage::prepare_candidates(const std::array<ResponseCurve, 3> &curves) const {
    for (const auto &curve : curves) {
        validate_curve(curve);
        if (curve.knots != knots_)
            throw std::invalid_argument("Prepared curve knot grid differs from native moments");
    }
    PreparedCurveImage out;
    out.width_ = width_;
    out.height_ = height_;
    out.pixels_.resize(pixels_.size());
    out.measured_.resize(pixels_.size());
    for (std::size_t i = 0; i < pixels_.size(); ++i)
        for (std::size_t c = 0; c < 3; ++c) {
            out.pixels_[i][c] = evaluate_candidate(curves[c], pixels_[i][c]);
            if (measured_response(curves[c], pixels_[i][c]))
                out.measured_[i] |= std::uint8_t(1U << c);
        }
    return out;
}
std::optional<CurveColourSample> PreparedCurveImage::sample_candidate(Point2d source) const {
    if (!width_ || !height_ || pixels_.size() != width_ * height_ || measured_.size() != pixels_.size())
        throw std::logic_error("Unprepared native response sampler");
    const auto taps = neighbours(width_, height_, source);
    if (!taps)
        return {};
    CurveColourSample out;
    out.measured_channels = 7;
    for (std::size_t i = 0; i < 4; ++i) {
        if (taps->weights[i] <= 0)
            continue;
        out.measured_channels &= measured_[taps->indices[i]];
        for (std::size_t c = 0; c < 3; ++c)
            out.value[c] += taps->weights[i] * pixels_[taps->indices[i]][c];
    }
    return out;
}
PreparedCurveImage NativeCurveImage::prepare_composed(const std::array<ResponseCurve, 3> &source,
                                                      const std::array<ResponseCurve, 3> &target) const {
    for (std::size_t c = 0; c < 3; ++c) {
        validate_curve(source[c]);
        validate_curve(target[c]);
        if (source[c].knots != knots_ || target[c].knots != knots_)
            throw std::invalid_argument("Composed response knot grid differs");
    }
    if (pixels_.size() != width_ * height_)
        throw std::logic_error("Moved-from native response image");
    PreparedCurveImage out;
    out.width_ = width_;
    out.height_ = height_;
    out.pixels_.resize(pixels_.size());
    out.measured_.resize(pixels_.size());
    for (std::size_t i = 0; i < pixels_.size(); ++i)
        for (std::size_t c = 0; c < 3; ++c) {
            const auto common = measured_response(source[c], pixels_[i][c]);
            const auto value = common ? invert_measured_response(target[c], *common) : std::nullopt;
            if (value) {
                out.pixels_[i][c] = *value;
                out.measured_[i] |= std::uint8_t(1U << c);
            }
        }
    return out;
}
std::optional<CurveColourSample> PreparedCurveImage::window(const Homography &h, Point2d target,
                                                            std::size_t radius) const {
    if (radius < 1 || radius > 4 || !std::isfinite(target.x) || !std::isfinite(target.y))
        throw std::invalid_argument("Invalid prepared response window");
    CurveColourSample out;
    out.measured_channels = 7;
    const auto side = 2 * radius + 1;
    for (int y = -int(radius); y <= int(radius); ++y)
        for (int x = -int(radius); x <= int(radius); ++x) {
            const auto point = project(h, {target.x + x, target.y + y});
            const auto sample = point ? sample_candidate(*point) : std::nullopt;
            if (!sample)
                return {};
            out.measured_channels &= sample->measured_channels;
            for (std::size_t c = 0; c < 3; ++c)
                out.value[c] += sample->value[c] / (side * side);
        }
    return out;
}
std::optional<Colour> PreparedCurveImage::sample_supported_rgb(Point2d source) const {
    const auto sample = sample_candidate(source);
    if (!sample || sample->measured_channels != 7)
        return {};
    return sample->value;
}
} // namespace panorama::response
