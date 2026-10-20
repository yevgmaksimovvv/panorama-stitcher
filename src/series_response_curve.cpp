#include "panorama/series_response_curve.hpp"
#include "panorama/detail/bounded_curve_qp.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>

namespace panorama::response {
namespace {
using Edge = std::pair<std::size_t, std::size_t>;
Edge key(const SeriesCurveObservation &p) { return std::minmax(p.first, p.second); }
double moment(const ResponseCurve &curve, const Basis &basis) {
    return std::inner_product(basis.begin(), basis.begin() + std::ptrdiff_t(curve.knots), curve.values.begin(), 0.);
}
bool known(const ResponseCurve &curve, const Basis &basis) {
    for (std::size_t i = 0; i < curve.knots; ++i)
        if (basis[i] > 1e-12 && !curve.measured[i])
            return false;
    return true;
}
double quantile(std::vector<double> values, double q) {
    if (values.empty())
        return -1;
    std::sort(values.begin(), values.end());
    return values[std::size_t(q * (values.size() - 1))];
}
void validate_basis(const Basis &basis, std::size_t knots) {
    double sum = 0;
    for (std::size_t i = 0; i < maximum_knots; ++i) {
        if (!std::isfinite(basis[i]) || basis[i] < 0 || basis[i] > 1 || (i >= knots && basis[i] != 0))
            throw std::invalid_argument("Malformed native series response moment");
        sum += basis[i];
    }
    if (std::abs(sum - 1) > 1e-9)
        throw std::invalid_argument("Series response moment lost mass");
}
struct SparseRow {
    std::array<std::size_t, 2 * maximum_knots> index{};
    std::array<double, 2 * maximum_knots> value{};
    std::size_t size = 0;
    double rhs = 0;
};
} // namespace
SeriesCurveFit fit_series_response(std::size_t frames, std::size_t reference,
                                   std::span<const SeriesCurveObservation> observations, const CurveConfig &c) {
    validate_curve_config(c);
    if (frames < 2 || frames > 15 || reference >= frames || observations.size() > 500000)
        throw std::invalid_argument("Invalid series response dimensions or budget");
    SeriesCurveFit out;
    out.reference = reference;
    out.variables = (frames - 1) * c.knots;
    out.curves.resize(frames);
    for (std::size_t f = 0; f < frames; ++f) {
        auto &curve = out.curves[f];
        curve.knots = c.knots;
        curve.minimum_slope = c.minimum_slope;
        curve.maximum_slope = c.maximum_slope;
        for (std::size_t i = 0; i < c.knots; ++i) {
            curve.values[i] = double(i) / (c.knots - 1);
            curve.measured[i] = f == reference;
        }
    }
    // The exact identity anchor requires slope one to be admissible.
    if (c.maximum_slope < 1)
        throw std::invalid_argument("Identity series reference violates configured slopes");
    std::vector<const SeriesCurveObservation *> training;
    std::map<Edge, std::size_t> edges;
    long double floor_variance = 0;
    for (const auto &p : observations) {
        if (p.first >= frames || p.second >= frames || p.first == p.second || !std::isfinite(p.reference_scale_floor) ||
            p.reference_scale_floor < 0 || p.reference_scale_floor > .02)
            throw std::invalid_argument("Invalid series response observation");
        validate_basis(p.first_basis, c.knots);
        validate_basis(p.second_basis, c.knots);
        const auto [it, inserted] = edges.emplace(key(p), out.pairs.size());
        if (inserted)
            out.pairs.push_back({it->first.first, it->first.second});
        auto &edge = out.pairs[it->second];
        if (!p.eligible)
            continue;
        if (p.validation) {
            ++edge.validation;
            continue;
        }
        ++edge.training;
        training.push_back(&p);
        floor_variance += p.reference_scale_floor * p.reference_scale_floor;
        for (std::size_t i = 0; i < c.knots; ++i) {
            out.curves[p.first].training_windows[i] += p.first_basis[i] > 1e-4;
            out.curves[p.second].training_windows[i] += p.second_basis[i] > 1e-4;
        }
    }
    // Connectivity uses training only. Validation cannot anchor an unseen frame.
    std::vector<bool> connected(frames);
    connected[reference] = true;
    for (std::size_t pass = 0; pass < frames; ++pass)
        for (const auto &edge : out.pairs)
            if (edge.training >= c.minimum_training && (connected[edge.first] || connected[edge.second]))
                connected[edge.first] = connected[edge.second] = true;
    if (!std::all_of(connected.begin(), connected.end(), [](bool v) { return v; })) {
        out.status = "disconnected_training_reference";
        return out;
    }
    const auto n = out.variables;
    const auto offset = [&](std::size_t frame) { return (frame < reference ? frame : frame - 1) * c.knots; };
    const auto row_for = [&](const SeriesCurveObservation &p) {
        SparseRow row;
        const auto add = [&](std::size_t f, const Basis &basis, double sign) {
            if (f == reference) {
                row.rhs -= sign * moment(out.curves[f], basis);
                return;
            }
            for (std::size_t i = 0; i < c.knots; ++i)
                if (basis[i] != 0) {
                    row.index[row.size] = offset(f) + i;
                    row.value[row.size++] = sign * basis[i];
                }
        };
        add(p.first, p.first_basis, 1);
        add(p.second, p.second_basis, -1);
        return row;
    };
    std::vector<SparseRow> rows;
    for (const auto *p : training)
        rows.push_back(row_for(*p));
    std::vector<double> weights(training.size(), 1), residuals(training.size()), data_hessian;
    const auto training_edges =
        std::count_if(out.pairs.begin(), out.pairs.end(), [](const auto &p) { return p.training > 0; });
    const std::vector<detail::KnotQpBlock> blocks(frames - 1, {c.knots, c.minimum_slope, c.maximum_slope});
    for (std::size_t iteration = 0; iteration < c.iterations; ++iteration) {
        std::vector<double> h(n * n), b(n);
        for (std::size_t r = 0; r < rows.size(); ++r) {
            const auto &row = rows[r];
            // Equal total base mass for each supplied edge; robust weights use
            // training only and never remove an edge from later validation.
            const auto w = weights[r] / (training_edges * out.pairs[edges.at(key(*training[r]))].training);
            for (std::size_t i = 0; i < row.size; ++i) {
                b[row.index[i]] += w * row.value[i] * row.rhs;
                for (std::size_t j = 0; j < row.size; ++j)
                    h[row.index[i] * n + row.index[j]] += w * row.value[i] * row.value[j];
            }
        }
        data_hessian = h;
        for (std::size_t f = 0; f < frames; ++f)
            if (f != reference) {
                const auto base = offset(f);
                for (std::size_t i = 0; i < c.knots; ++i) {
                    h[(base + i) * n + base + i] += c.ridge_weight;
                    b[base + i] += c.ridge_weight * double(i) / (c.knots - 1);
                }
                for (std::size_t i = 1; i + 1 < c.knots; ++i) {
                    constexpr std::array<double, 3> second{1, -2, 1};
                    for (std::size_t j = 0; j < 3; ++j)
                        for (std::size_t k = 0; k < 3; ++k)
                            h[(base + i + j - 1) * n + base + i + k - 1] += c.curvature_weight * second[j] * second[k];
                }
            }
        const auto qp = detail::solve_block_knot_qp(h, b, blocks, c.maximum_qp_iterations);
        out.qp_iterations += qp.iterations;
        if (!qp.converged) {
            out.status = qp.status;
            return out;
        }
        out.maximum_kkt_error = std::max(
            {out.maximum_kkt_error, qp.primal_error, qp.dual_error, qp.stationarity_error, qp.complementarity_error});
        for (std::size_t f = 0; f < frames; ++f)
            if (f != reference) {
                for (std::size_t i = 0; i < c.knots; ++i) {
                    const auto value = qp.values[offset(f) + i];
                    if (value < -1e-12 || value > 1 + 1e-12) {
                        out.status = "qp_endpoint_roundoff_exceeded";
                        return out;
                    }
                    out.curves[f].values[i] = std::clamp(value, 0., 1.);
                }
                validate_curve(out.curves[f]);
            }
        for (std::size_t r = 0; r < training.size(); ++r) {
            const auto &p = *training[r];
            residuals[r] =
                std::abs(moment(out.curves[p.first], p.first_basis) - moment(out.curves[p.second], p.second_basis));
        }
        const auto delta = std::max(3 * std::sqrt(double(floor_variance / training.size())),
                                    2.5 * quantile(residuals, .5) / .6744897501960817);
        for (std::size_t r = 0; r < training.size(); ++r)
            weights[r] = residuals[r] > delta && residuals[r] > 0 ? delta / residuals[r] : 1;
    }
    const auto rank = detail::identify_curve_data(data_hessian, n);
    out.data_rank = rank.rank;
    out.data_rank_converged = rank.converged;
    for (std::size_t f = 0; f < frames; ++f)
        if (f != reference)
            for (std::size_t i = 0; i < c.knots; ++i)
                out.curves[f].measured[i] = rank.converged && rank.identified[offset(f) + i] &&
                                            out.curves[f].training_windows[i] >= c.minimum_knot_windows;
    out.available = true;
    std::vector<std::vector<double>> a(edges.size()), b(edges.size()), errors(edges.size());
    for (const auto &p : observations)
        if (p.eligible && p.validation) {
            const auto e = edges.at(key(p));
            const auto first = moment(out.curves[p.first], p.first_basis),
                       second = moment(out.curves[p.second], p.second_basis);
            // Canonical edge orientation makes correlation independent of CSV row direction.
            a[e].push_back(p.first < p.second ? first : second);
            b[e].push_back(p.first < p.second ? second : first);
            errors[e].push_back(std::abs(first - second));
            out.pairs[e].unknown_validation +=
                !known(out.curves[p.first], p.first_basis) || !known(out.curves[p.second], p.second_basis);
        }
    out.latent_supported = rank.converged && c.p95_limit < 1;
    for (std::size_t e = 0; e < out.pairs.size(); ++e) {
        auto &p = out.pairs[e];
        p.median = quantile(errors[e], .5);
        p.p95 = quantile(errors[e], .95);
        if (!a[e].empty()) {
            const auto ma = std::accumulate(a[e].begin(), a[e].end(), 0.) / a[e].size();
            const auto mb = std::accumulate(b[e].begin(), b[e].end(), 0.) / b[e].size();
            double aa = 0, bb = 0, ab = 0;
            for (std::size_t i = 0; i < a[e].size(); ++i) {
                aa += (a[e][i] - ma) * (a[e][i] - ma);
                bb += (b[e][i] - mb) * (b[e][i] - mb);
                ab += (a[e][i] - ma) * (b[e][i] - mb);
            }
            p.correlation = aa > 0 && bb > 0 ? ab / std::sqrt(aa * bb) : -1;
        }
        p.latent_supported = c.p95_limit < 1 && p.training >= c.minimum_training &&
                             p.validation >= c.minimum_validation && p.unknown_validation == 0 &&
                             p.correlation >= c.minimum_correlation && p.median <= c.median_limit &&
                             p.p95 <= c.p95_limit;
        out.latent_supported &= p.latent_supported;
    }
    out.status = out.latent_supported ? "common_scale_only_native_validation_required" : "common_scale_not_supported";
    return out;
}
} // namespace panorama::response
