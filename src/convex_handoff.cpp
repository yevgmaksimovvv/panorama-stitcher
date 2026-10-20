#include "panorama/convex_handoff.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace panorama {
ConvexHandoff find_convex_handoff(std::array<float, 3> first, std::array<float, 3> second,
                                  std::span<const ConvexHandoffEdge> edges, double threshold) {
    if (edges.empty() || edges.size() > 4 || !std::isfinite(threshold) || threshold <= 0 || threshold > 1)
        throw std::invalid_argument("Invalid convex handoff constraints");
    ConvexHandoff out;
    for (const auto &e : edges)
        for (std::size_t c = 0; c < 3; ++c) {
            if (!std::isfinite(first[c]) || !std::isfinite(second[c]) || !std::isfinite(e.neighbour[c]) ||
                !std::isfinite(e.native_contrast[c]) || e.native_contrast[c] < 0)
                throw std::invalid_argument("Nonfinite/unobserved convex handoff evidence");
            const double a = first[c], d = double(second[c]) - a, b = e.native_contrast[c] + threshold;
            if (d == 0) {
                if (std::abs(a - e.neighbour[c]) > b)
                    return out;
                continue;
            }
            const auto x = (e.neighbour[c] - b - a) / d, y = (e.neighbour[c] + b - a) / d;
            out.lower = std::max(out.lower, std::min(x, y));
            out.upper = std::min(out.upper, std::max(x, y));
        }
    if (out.lower > out.upper || out.upper <= 0 || out.lower >= 1)
        return out;
    out.weights[1] = float((out.lower + out.upper) / 2);
    out.weights[0] = 1.f - out.weights[1];
    if (out.weights[0] <= 0 || out.weights[1] <= 0)
        return out;
    for (std::size_t c = 0; c < 3; ++c)
        out.rgb[c] = float(double(out.weights[0]) * first[c] + double(out.weights[1]) * second[c]);
    out.maximum_excess = 0;
    for (const auto &e : edges)
        for (std::size_t c = 0; c < 3; ++c)
            out.maximum_excess = std::max(out.maximum_excess, std::abs(double(out.rgb[c]) - e.neighbour[c]) -
                                                                  e.native_contrast[c]);
    out.feasible = out.maximum_excess <= threshold;
    return out;
}
ConvexHandoff propose_convex_handoff_options(std::array<float, 3> first, std::array<float, 3> second,
                                             std::span<const std::vector<ConvexHandoffEdge>> neighbours,
                                             double threshold,
                                             std::span<const std::array<float, 3>> already_tried) {
    if (neighbours.empty() || neighbours.size() > 4 || already_tried.size() > 1024)
        throw std::invalid_argument("Invalid observed neighbour-option budget");
    std::vector<double> ends{0, 1};
    for (const auto &options : neighbours) {
        if (options.empty() || options.size() > 15)
            throw std::invalid_argument("Unknown/too many neighbour source options");
        for (const auto &e : options) {
            const auto interval = find_convex_handoff(first, second, std::span(&e, 1), threshold);
            if (interval.feasible) {
                ends.push_back(interval.lower);
                ends.push_back(interval.upper);
            }
        }
    }
    std::sort(ends.begin(), ends.end());
    ends.erase(std::unique(ends.begin(), ends.end()), ends.end());
    std::vector<std::array<double, 2>> ranges;
    for (std::size_t i = 1; i < ends.size(); ++i)
        if (ends[i] > ends[i - 1])
            ranges.push_back({ends[i - 1], ends[i]});
    std::sort(ranges.begin(), ranges.end(), [](auto a, auto b) {
        return a[1] - a[0] != b[1] - b[0] ? a[1] - a[0] > b[1] - b[0] : a[0] < b[0];
    });
    for (auto range : ranges) {
        ConvexHandoff out;
        out.lower = range[0];
        out.upper = range[1];
        out.weights[1] = float((range[0] + range[1]) / 2);
        out.weights[0] = 1.f - out.weights[1];
        if (out.weights[0] <= 0 || out.weights[1] <= 0)
            continue;
        for (std::size_t c = 0; c < 3; ++c)
            out.rgb[c] = float(double(out.weights[0]) * first[c] + double(out.weights[1]) * second[c]);
        if (std::find(already_tried.begin(), already_tried.end(), out.rgb) != already_tried.end())
            continue;
        out.maximum_excess = 0;
        for (const auto &options : neighbours) {
            double best = std::numeric_limits<double>::infinity();
            for (const auto &e : options) {
                double excess = 0;
                for (std::size_t c = 0; c < 3; ++c)
                    excess = std::max(excess,
                                      std::abs(double(out.rgb[c]) - e.neighbour[c]) - e.native_contrast[c]);
                best = std::min(best, excess);
            }
            out.maximum_excess = std::max(out.maximum_excess, best);
        }
        out.feasible = out.maximum_excess <= threshold;
        if (out.feasible)
            return out;
    }
    return {};
}
} // namespace panorama
