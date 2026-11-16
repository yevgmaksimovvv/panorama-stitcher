#include "panorama/native_area_guard.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace panorama {
namespace {
using Colour = std::array<float, 3>;
struct Edge {
    std::size_t first, second;
    std::optional<std::array<double, 3>> primary, mixed;
};
Colour interpolate(const Colour &mixture, const Colour &primary, float weight) {
    Colour out;
    for (unsigned c = 0; c < 3; ++c)
        out[c] = float(std::lerp(double(mixture[c]), double(primary[c]), double(weight)));
    return out;
}
void validate(const std::optional<std::array<double, 3>> &contrast) {
    if (contrast)
        for (auto v : *contrast)
            if (!std::isfinite(v) || v < 0)
                throw std::invalid_argument("Invalid acquired native area contrast");
}
double excess(const Colour &a, const Colour &b, const std::array<double, 3> &native) {
    double value = 0;
    for (unsigned c = 0; c < 3; ++c)
        value = std::max(value, std::abs(double(a[c]) - b[c]) - native[c]);
    return value;
}
} // namespace
NativeAreaGuardResult
guard_native_area_preference(std::size_t width, std::size_t height, std::span<const std::uint8_t> observed,
                             std::span<const std::uint8_t> variable, std::span<const Colour> primary,
                             std::span<const Colour> mixture, const NativeAreaContrast &contrast,
                             double threshold, std::size_t maximum_rounding_steps) {
    if (!width || !height || width > 8'000'000 / height || observed.size() != width * height ||
        variable.size() != observed.size() || primary.size() != observed.size() ||
        mixture.size() != observed.size() || !contrast || !std::isfinite(threshold) || threshold < 0 ||
        threshold > 1 || !maximum_rounding_steps || maximum_rounding_steps > 4096)
        throw std::invalid_argument("Invalid native area preference context or work budget");
    const auto area = observed.size();
    const auto missing = std::numeric_limits<std::uint32_t>::max();
    NativeAreaGuardResult out;
    out.component.assign(area, missing);
    out.rgb.assign(primary.begin(), primary.end());
    for (std::size_t p = 0; p < area; ++p) {
        if (observed[p] > 1 || variable[p] > 1 || (variable[p] && !observed[p]))
            throw std::invalid_argument("Invalid native area preference mask");
        if (observed[p])
            for (unsigned c = 0; c < 3; ++c)
                if (!std::isfinite(primary[p][c]) || !std::isfinite(mixture[p][c]) ||
                    (!variable[p] && primary[p][c] != mixture[p][c]))
                    throw std::invalid_argument("Invalid or changing fixed area RGB");
    }
    std::vector<std::vector<std::size_t>> components;
    for (std::size_t seed = 0; seed < area; ++seed)
        if (variable[seed] && out.component[seed] == missing) {
            const auto id = std::uint32_t(components.size());
            components.push_back({seed});
            out.component[seed] = id;
            for (std::size_t j = 0; j < components.back().size(); ++j) {
                const auto p = components.back()[j];
                for (auto q : {p % width ? p - 1 : area, p % width + 1 < width ? p + 1 : area,
                               p >= width ? p - width : area, p + width < area ? p + width : area})
                    if (q < area && variable[q] && out.component[q] == missing) {
                        out.component[q] = id;
                        components.back().push_back(q);
                    }
            }
        }
    std::vector<std::vector<Edge>> edges(components.size());
    for (std::size_t p = 0; p < area; ++p)
        if (observed[p])
            for (auto q : {p % width + 1 < width ? p + 1 : area, p + width < area ? p + width : area}) {
                if (q == area || !observed[q] || (!variable[p] && !variable[q]))
                    continue;
                const auto id = variable[p] ? out.component[p] : out.component[q];
                if (variable[p] && variable[q] && out.component[p] != out.component[q])
                    throw std::logic_error("Adjacent area variables lost their component");
                Edge e{p, q, contrast(p, q, true), contrast(p, q, false)};
                validate(e.primary);
                validate(e.mixed);
                edges[id].push_back(e);
                ++out.checked_edges;
            }
    out.primary_weights.resize(components.size(), 1);
    for (std::size_t id = 0; id < components.size(); ++id) {
        bool primary_safe = true;
        for (const auto &e : edges[id])
            primary_safe &= e.primary && excess(primary[e.first], primary[e.second], *e.primary) <= threshold;
        if (primary_safe) {
            ++out.primary_only_components;
            continue;
        }
        double lower = 0, upper = 1;
        for (const auto &e : edges[id]) {
            if (!e.mixed) {
                out.blocking_edge = std::array{e.first, e.second};
                out.status = "refused_unknown_area_mixture_contrast";
                out.rgb.clear();
                return out;
            }
            for (unsigned c = 0; c < 3; ++c) {
                const auto offset = double(mixture[e.first][c]) - mixture[e.second][c],
                           direction = (double(primary[e.first][c]) - mixture[e.first][c]) -
                                       (double(primary[e.second][c]) - mixture[e.second][c]),
                           bound = (*e.mixed)[c] + threshold;
                if (direction == 0) {
                    if (std::abs(offset) > bound) {
                        lower = 1;
                        upper = 0;
                    }
                } else {
                    const auto a = (-bound - offset) / direction, b = (bound - offset) / direction;
                    lower = std::max(lower, std::min(a, b));
                    upper = std::min(upper, std::max(a, b));
                }
            }
        }
        if (lower > upper) {
            out.status = "refused_infeasible_area_preference_interval";
            out.rgb.clear();
            return out;
        }
        auto weight = float(upper);
        // The primary-only endpoint was separately refused. A genuine mixture
        // uses the measured mixed contributor set, and must remain below one.
        if (double(weight) > upper || weight == 1)
            weight = std::nextafter(weight, -std::numeric_limits<float>::infinity());
        bool safe = false;
        double maximum = 0;
        for (std::size_t step = 0; step < maximum_rounding_steps && double(weight) >= lower; ++step) {
            safe = true;
            maximum = 0;
            for (const auto &e : edges[id]) {
                const auto a = variable[e.first] ? interpolate(mixture[e.first], primary[e.first], weight)
                                                 : primary[e.first],
                           b = variable[e.second] ? interpolate(mixture[e.second], primary[e.second], weight)
                                                  : primary[e.second];
                const auto value = excess(a, b, *e.mixed);
                maximum = std::max(maximum, value);
                safe &= value <= threshold;
            }
            if (safe)
                break;
            weight = std::nextafter(weight, -std::numeric_limits<float>::infinity());
        }
        if (!safe) {
            out.status = "refused_area_preference_float_witness";
            out.rgb.clear();
            return out;
        }
        out.primary_weights[id] = weight;
        ++out.mixed_components;
        out.maximum_excess = std::max(out.maximum_excess, maximum);
        for (auto p : components[id])
            out.rgb[p] = interpolate(mixture[p], primary[p], weight);
    }
    // Audit the actual output again, including the separately accepted pure
    // primary components. No feasibility interval substitutes for float RGB.
    for (std::size_t id = 0; id < components.size(); ++id)
        for (const auto &e : edges[id]) {
            const auto &native = out.primary_weights[id] == 1 ? e.primary : e.mixed;
            if (!native)
                throw std::logic_error("Area preference adopted an unmeasured contributor set");
            const auto value = excess(out.rgb[e.first], out.rgb[e.second], *native);
            out.maximum_excess = std::max(out.maximum_excess, value);
            if (value > threshold)
                throw std::logic_error("Area preference final float audit contradicts its witness");
        }
    out.feasible = true;
    out.status = "supported_native_area_primary_preference";
    return out;
}
} // namespace panorama
