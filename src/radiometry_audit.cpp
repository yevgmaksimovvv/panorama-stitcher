#include "panorama/radiometry_audit.hpp"
#include "panorama/image.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace panorama::radiometry {
WindowResidualAuditSet audit_window_residuals(std::size_t width, std::size_t height, const PairEvidence &e) {
    const auto area = checked_area(width, height);
    if (area > 8'000'000 || e.observations.size() > 64'000 || !e.grid_step || e.grid_step > 8'000'000 ||
        e.observation_radius > 8)
        throw std::invalid_argument("Invalid window-residual audit dimensions/budget");
    WindowResidualAuditSet out;
    out.grid_step = e.grid_step;
    out.observation_radius = e.observation_radius;
    out.windows.reserve(e.observations.size());
    std::unordered_map<std::size_t, std::size_t> locations;
    locations.reserve(e.observations.size());
    std::array<double, 3> limits{-1, -1, -1};
    for (std::size_t c = 0; c < 3; ++c) {
        const auto &f = e.channels[c];
        if (f.candidate_available && std::isfinite(f.proposed_gain) && f.proposed_gain > 0 &&
            std::isfinite(f.proposed_bias) && std::isfinite(f.validation_p95_limit) && f.validation_p95_limit > 0) {
            const auto scale = f.fitted_source_to_target ? 1. : f.proposed_gain;
            if (std::isfinite(scale * f.validation_p95_limit) && scale * f.validation_p95_limit > 0)
                limits[c] = scale * f.validation_p95_limit;
        }
    }
    for (const auto &s : e.observations) {
        if (s.pixel >= area || s.valid_channels > 7 || s.range_channels > 7 ||
            (s.valid_channels & s.range_channels) != s.valid_channels ||
            (s.validation && s.valid_channels != s.range_channels) ||
            !locations.emplace(s.pixel, out.windows.size()).second)
            throw std::invalid_argument("Invalid/duplicate window-residual audit observation");
        WindowResidualAudit w;
        w.pixel = s.pixel;
        w.validation = s.validation;
        w.range_channels = s.range_channels;
        w.calibration_channels = s.valid_channels;
        for (std::size_t c = 0; c < 3; ++c) {
            if (!std::isfinite(s.source[c]) || !std::isfinite(s.target[c]) || s.source[c] < 0 || s.source[c] > 1 ||
                s.target[c] < 0 || s.target[c] > 1)
                throw std::invalid_argument("Nonfinite/out-of-range original window value");
            if (!(s.range_channels & (1U << c)))
                continue;
            ++out.range_eligible_channels;
            if (limits[c] <= 0) {
                ++out.unavailable_channels;
                continue;
            }
            const auto &f = e.channels[c];
            const auto error = std::abs(f.proposed_gain * s.source[c] + f.proposed_bias - s.target[c]);
            const auto normalized = error / limits[c];
            if (!std::isfinite(error) || !std::isfinite(normalized)) {
                ++out.unavailable_channels;
                continue;
            }
            w.assessed_channels |= std::uint8_t(1U << c);
            w.target_errors[c] = error;
            w.normalized_errors[c] = normalized;
            ++out.assessed_channels;
            if (normalized > 1)
                w.exceeded_channels |= std::uint8_t(1U << c);
        }
        if (w.exceeded_channels) {
            ++out.exceeded_windows;
            s.validation ? ++out.exceeded_validation_windows : ++out.exceeded_training_windows;
        }
        out.windows.push_back(w);
    }
    std::vector<std::size_t> order(out.windows.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](auto a, auto b) { return out.windows[a].pixel < out.windows[b].pixel; });
    const auto radius = static_cast<int>(out.maximum_neighbour_steps);
    for (auto first : order) {
        if (!out.windows[first].exceeded_channels || out.windows[first].component)
            continue;
        ResidualComponent component;
        component.id = out.components.size() + 1;
        std::size_t min_x = width - 1, min_y = height - 1, max_x = 0, max_y = 0;
        std::vector<std::size_t> queue{first};
        out.windows[first].component = component.id;
        for (std::size_t i = 0; i < queue.size(); ++i) {
            const auto &w = out.windows[queue[i]];
            const auto x = w.pixel % width, y = w.pixel / width;
            min_x = std::min(min_x, x);
            min_y = std::min(min_y, y);
            max_x = std::max(max_x, x);
            max_y = std::max(max_y, y);
            ++component.windows;
            w.validation ? ++component.validation_windows : ++component.training_windows;
            for (std::size_t c = 0; c < 3; ++c)
                if (w.exceeded_channels & (1U << c)) {
                    ++component.exceeded_channels[c];
                    component.maximum_normalized_error =
                        std::max(component.maximum_normalized_error, w.normalized_errors[c]);
                }
            for (int dy = -radius; dy <= radius; ++dy)
                for (int dx = -radius; dx <= radius; ++dx) {
                    if (!dx && !dy)
                        continue;
                    const auto nx = static_cast<long long>(x) + dx * static_cast<long long>(e.grid_step),
                               ny = static_cast<long long>(y) + dy * static_cast<long long>(e.grid_step);
                    if (nx < 0 || ny < 0 || nx >= static_cast<long long>(width) || ny >= static_cast<long long>(height))
                        continue;
                    const auto found = locations.find(std::size_t(ny) * width + std::size_t(nx));
                    if (found != locations.end()) {
                        auto &next = out.windows[found->second];
                        if (next.exceeded_channels && !next.component) {
                            next.component = component.id;
                            queue.push_back(found->second);
                        }
                    }
                }
        }
        component.x = min_x > e.observation_radius ? min_x - e.observation_radius : 0;
        component.y = min_y > e.observation_radius ? min_y - e.observation_radius : 0;
        component.width = max_x + std::min(e.observation_radius, width - 1 - max_x) - component.x + 1;
        component.height = max_y + std::min(e.observation_radius, height - 1 - max_y) - component.y + 1;
        out.components.push_back(component);
    }
    return out;
}
} // namespace panorama::radiometry
