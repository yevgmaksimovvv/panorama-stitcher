#include "reference_series_photometry.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace reference {
namespace {
std::vector<long double> qr(std::vector<std::vector<long double>> columns, const std::vector<long double> &rhs) {
    const auto n = columns.size();
    const auto m = rhs.size();
    std::vector<std::vector<long double>> q;
    std::vector<long double> r(n * n), projected(n);
    for (std::size_t j = 0; j < n; ++j) {
        auto column = columns[j];
        for (int pass = 0; pass < 2; ++pass)
            for (std::size_t k = 0; k < j; ++k) {
                long double dot = 0;
                for (std::size_t row = 0; row < m; ++row)
                    dot += q[k][row] * column[row];
                r[k * n + j] += dot;
                for (std::size_t row = 0; row < m; ++row)
                    column[row] -= dot * q[k][row];
            }
        long double norm = 0;
        for (auto value : column)
            norm += value * value;
        norm = std::sqrt(norm);
        if (!(norm > 1e-18L))
            throw std::runtime_error("Independent colour QR is rank deficient");
        r[j * n + j] = norm;
        for (auto &value : column)
            value /= norm;
        for (std::size_t row = 0; row < m; ++row)
            projected[j] += column[row] * rhs[row];
        q.push_back(std::move(column));
    }
    for (std::size_t i = n; i-- > 0;) {
        for (std::size_t j = i + 1; j < n; ++j)
            projected[i] -= r[i * n + j] * projected[j];
        projected[i] /= r[i * n + i];
    }
    return projected;
}
std::vector<long double> fit(std::size_t count, std::size_t anchor, std::span<const ColourEdge> edges,
                             std::size_t channel, const std::vector<long double> *gains) {
    std::vector<std::size_t> variables;
    for (std::size_t i = 0; i < count; ++i)
        if (i != anchor)
            variables.push_back(i);
    std::vector<long double> values(count);
    for (int iteration = 0; iteration < 8; ++iteration) {
        std::vector<std::vector<long double>> columns(count - 1, std::vector<long double>(edges.size()));
        std::vector<long double> rhs(edges.size());
        for (std::size_t row = 0; row < edges.size(); ++row) {
            const auto &e = edges[row];
            const long double delta =
                gains ? e.bias[channel] * (*gains)[e.target] : std::log((long double)e.gain[channel]);
            const auto error = std::abs(values[e.source] - values[e.target] - delta);
            const long double bound = gains ? .01L : .05L;
            const auto weight = std::sqrt(error > bound ? bound / error : 1.L);
            rhs[row] = weight * delta;
            for (std::size_t j = 0; j < variables.size(); ++j)
                columns[j][row] =
                    weight * ((variables[j] == e.source ? 1.L : 0.L) - (variables[j] == e.target ? 1.L : 0.L));
        }
        const auto solution = qr(std::move(columns), rhs);
        for (std::size_t j = 0; j < variables.size(); ++j)
            values[variables[j]] = solution[j];
    }
    return values;
}
} // namespace
std::vector<ColourMap> joint_colour_oracle(std::size_t count, std::size_t anchor, std::size_t reference,
                                           std::span<const ColourEdge> edges) {
    if (count < 2 || count > 15 || anchor >= count || reference >= count)
        throw std::invalid_argument("Invalid independent colour graph");
    for (const auto &edge : edges) {
        if (edge.source >= count || edge.target >= count || edge.source == edge.target)
            throw std::invalid_argument("Invalid independent colour graph edge");
        for (std::size_t c = 0; c < 3; ++c)
            if (!(edge.gain[c] > 0) || !std::isfinite(edge.gain[c]) || !std::isfinite(edge.bias[c]))
                throw std::invalid_argument("Invalid independent colour graph relation");
    }
    std::vector<ColourMap> maps(count);
    for (std::size_t c = 0; c < 3; ++c) {
        const auto logs = fit(count, anchor, edges, c, nullptr);
        std::vector<long double> gains(count);
        for (std::size_t i = 0; i < count; ++i)
            gains[i] = std::exp(logs[i]);
        const auto offsets = fit(count, anchor, edges, c, &gains);
        for (std::size_t i = 0; i < count; ++i) {
            maps[i].gain[c] = double(gains[i] / gains[reference]);
            maps[i].bias[c] = double((offsets[i] - offsets[reference]) / gains[reference]);
        }
    }
    return maps;
}
} // namespace reference
