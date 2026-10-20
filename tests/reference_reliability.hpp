#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

// Independent oracle: no panorama headers, no production projection, hull,
// covariance, percentile, assess, or visualization calls.
namespace reference {
using ReliabilityMatrix = std::array<double, 9>;
struct ReliabilitySample {
    double ax, ay, bx, by, error;
    bool inlier;
};
struct ReliabilitySettings {
    std::size_t aw, ah, bw, bh, cell_size = 32, minimum_support = 4, high_support = 6;
    double radius = 24, threshold = 2.5, high_error = 1.5, high_drift = .75, maximum_drift = 3;
    bool gates = false;
};
struct ReliabilityCell {
    double x = 0, y = 0, residual = -1, drift = -1, spread = 0, index = -1;
    std::size_t pixels = 0, inliers = 0, outliers = 0;
    bool inside = false, conflict = false;
    unsigned level = 0;
};
struct ReliabilityOracle {
    std::vector<ReliabilityCell> cells;
    std::vector<std::uint8_t> mask;
};
ReliabilityOracle reliability_oracle(const std::optional<ReliabilityMatrix> &model,
                                     const std::vector<ReliabilityMatrix> &subsets,
                                     const std::vector<ReliabilitySample> &points, const ReliabilitySettings &settings);
} // namespace reference
