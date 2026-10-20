#pragma once
#include <array>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>
namespace reference {
struct SeriesFitObservation {
    std::size_t source, target;
    double ax, ay, bx, by, weight;
};
struct SeriesNumericalStep {
    double cost = 0;
    std::vector<double> step;
};
SeriesNumericalStep numerical_series_step(std::span<const std::pair<std::size_t, std::size_t>> dimensions,
                                          std::span<const SeriesFitObservation> observations,
                                          std::span<const std::array<double, 9>> initial, std::size_t reference,
                                          double damping);
} // namespace reference
