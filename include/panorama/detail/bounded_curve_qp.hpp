#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace panorama::response::detail {
struct KnotQp {
    bool converged = false;
    std::string_view status = "not_processed";
    std::size_t iterations = 0;
    std::vector<double> values, multipliers;
    double primal_error = -1, dual_error = -1, stationarity_error = -1, complementarity_error = -1;
};
struct KnotQpBlock {
    std::size_t knots = 9;
    double minimum_slope = 1. / 64, maximum_slope = 64;
};
struct CurveDataRank {
    bool converged = false;
    std::size_t rank = 0;
    std::vector<std::uint8_t> identified;
};
// Data-only rank: neither regularization nor monotonicity creates observations.
CurveDataRank identify_curve_data(std::span<const double> gram, std::size_t dimension);
// Independent bounded chains, coupled ONLY by the supplied objective.
KnotQp solve_block_knot_qp(std::span<const double> hessian, std::span<const double> rhs,
                           std::span<const KnotQpBlock> blocks, std::size_t maximum_iterations = 256);
// min .5*x'H*x-b'x, 0<=x0, x_last<=1,
// minimum_slope/(n-1) <= x_i-x_(i-1) <= maximum_slope/(n-1).
KnotQp solve_knot_qp(std::span<const double> hessian, std::span<const double> rhs, double minimum_slope,
                     double maximum_slope, std::size_t maximum_iterations = 256);
} // namespace panorama::response::detail
