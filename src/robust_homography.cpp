#include "panorama/robust_homography.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace panorama {
namespace {
double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const auto n = values.size();
    return n % 2 ? values[n / 2] : (values[n / 2 - 1] + values[n / 2]) / 2;
}
std::optional<std::vector<std::array<double, 4>>> residuals(std::span<const PointPair> points,
                                                            const Homography &h) {
    const auto back = invert_homography(h);
    if (!back)
        return {};
    std::vector<std::array<double, 4>> result;
    for (const auto &p : points) {
        const auto a = project(h, p.left), b = project(*back, p.right);
        if (!a || !b)
            return {};
        result.push_back({a->x - p.right.x, a->y - p.right.y, b->x - p.left.x, b->y - p.left.y});
    }
    return result;
}
double squared(const std::array<double, 4> &r) {
    double result = 0;
    for (auto x : r)
        result += x * x;
    return result / 2;
}
double cost(std::span<const std::array<double, 4>> r, double scale) {
    double value = 0;
    for (const auto &p : r)
        value += scale * scale * std::log1p(squared(p) / (scale * scale));
    return value;
}
double maximum(const Homography &h) {
    double value = 0;
    for (auto x : h) {
        if (!std::isfinite(x))
            throw std::invalid_argument("Nonfinite robust homography");
        value = std::max(value, std::abs(x));
    }
    return value;
}
} // namespace
RobustHomographyFit refine_homography_robust(std::span<const PointPair> points, const Homography &initial) {
    if (points.size() < 8 || points.size() > 1000)
        throw std::invalid_argument("Robust homography needs 8..1000 fixed observations");
    for (const auto &p : points)
        for (auto q : {p.left, p.right})
            if (!std::isfinite(q.x) || !std::isfinite(q.y) || std::abs(q.x) > 1e9 || std::abs(q.y) > 1e9)
                throw std::invalid_argument("Invalid robust fitting observation");
    const auto scale = maximum(initial);
    if (!(scale > 0))
        throw std::invalid_argument("Zero robust initial homography");
    auto old = residuals(points, initial);
    if (!old)
        throw std::invalid_argument("Unbounded robust initial homography");
    std::vector<double> signed_residuals;
    for (const auto &r : *old)
        signed_residuals.insert(signed_residuals.end(), r.begin(), r.end());
    const auto centre = median(signed_residuals);
    for (auto &v : signed_residuals)
        v = std::abs(v - centre);
    RobustHomographyFit out;
    out.initial = out.proposed = initial;
    // 1.4826022185 is the Gaussian MAD consistency factor, not an acceptance
    // gate. Freeze the estimated scale for the whole monotone optimization.
    out.noise_scale = std::max(1e-6, 1.482602218505602 * median(signed_residuals));
    const auto noise = out.noise_scale;
    out.cost_before = out.cost_after = cost(*old, noise);
    if (!std::isfinite(out.cost_before))
        throw std::invalid_argument("Unbounded robust initial cost");
    const auto pivot =
        std::size_t(std::max_element(initial.begin(), initial.end(),
                                     [](double a, double b) { return std::abs(a) < std::abs(b); }) -
                    initial.begin());
    auto current = initial;
    for (auto &v : current)
        v /= initial[pivot];
    std::vector<double> weights(points.size());
    for (std::size_t iteration = 0; iteration < 24; ++iteration) {
        for (std::size_t i = 0; i < weights.size(); ++i)
            weights[i] = 1 / (1 + squared((*old)[i]) / (noise * noise));
        auto proposal = fit_weighted_homography(points, weights);
        if (!proposal || std::abs((*proposal)[pivot]) < 1e-12 * maximum(*proposal))
            break;
        const auto denominator = (*proposal)[pivot];
        for (auto &v : *proposal)
            v /= denominator;
        bool moved = false;
        for (double fraction = 1; fraction >= 1. / 1024; fraction *= .5) {
            Homography next;
            for (std::size_t k = 0; k < 9; ++k)
                next[k] = std::lerp(current[k], (*proposal)[k], fraction);
            auto r = residuals(points, next);
            if (!r)
                continue;
            const auto candidate_cost = cost(*r, noise);
            if (!std::isfinite(candidate_cost) || candidate_cost >= out.cost_after)
                continue;
            const auto reduction = out.cost_after - candidate_cost;
            current = next;
            old = std::move(r);
            out.proposed = current;
            out.cost_after = candidate_cost;
            out.accepted_costs.push_back(candidate_cost);
            moved = reduction > 1e-12 * std::max(1., out.cost_after);
            break;
        }
        if (!moved)
            break;
    }
    out.improved = out.cost_after < out.cost_before - 1e-10 * std::max(1., out.cost_before);
    const auto initial_back = *invert_homography(initial), final_back = *invert_homography(out.proposed);
    const auto final = *residuals(points, out.proposed);
    for (std::size_t i = 0; i < points.size(); ++i) {
        out.errors_before.push_back(symmetric_transfer_error(initial, initial_back, points[i]));
        out.errors_after.push_back(symmetric_transfer_error(out.proposed, final_back, points[i]));
        out.weights.push_back(1 / (1 + squared(final[i]) / (noise * noise)));
    }
    return out;
}
} // namespace panorama
