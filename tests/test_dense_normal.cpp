#include "panorama/detail/dense_normal.hpp"
#include "panorama/detail/normal_rank.hpp"
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace panorama::detail;
namespace {
void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}

void solve() {
    std::vector<double> step;
    const std::array g{0., 18.};
    require(solve_positive_normal({4, 2, 2, 10}, g, step) && step == std::vector<double>{1, -2},
            "Expected A * step = -g");
    require(!solve_positive_normal({1, 1, 1, 1}, g, step), "Singular system accepted");
    require(!solve_positive_normal({1, 2, 2, 1}, g, step), "Negative pivot accepted");
    require(!solve_positive_normal({std::numeric_limits<double>::infinity()}, std::array{1.}, step),
            "Infinite pivot accepted");
    require(!solve_positive_normal({1}, std::array{std::numeric_limits<double>::quiet_NaN()}, step),
            "Nonfinite solution accepted");
}

void rank() {
    const std::vector<double> deficient{1, 1, 0, 1, 1, 0, 0, 0, .5};
    require(normal_rank(deficient, 3) == std::pair<std::size_t, double>{2, .5},
            "Rank check stopped before pivoting past a zero diagonal");
    // All three diagonal entries tie. Choosing the last one first would give 1/4.
    const std::vector<double> tied{1, 0, .5, 0, 1, .75, .5, .75, 1};
    require(scaled_normal_rank(tied, 3) == std::pair<std::size_t, double>{3, .1875},
            "Equal pivots must retain the first index");
    require(normal_rank({std::numeric_limits<double>::infinity()}, 1).first == 0,
            "Infinite pivot counted towards rank");
    constexpr double limit = 64 * std::numeric_limits<double>::epsilon() * 2;
    require(normal_rank({limit, 0, 0, .5}, 2) == std::pair<std::size_t, double>{1, .5},
            "Pivot at the tolerance counted towards rank");
    const double above = std::nextafter(limit, 1.);
    require(normal_rank({above, 0, 0, .5}, 2) == std::pair<std::size_t, double>{2, above},
            "Pivot immediately above the tolerance lost");
    std::vector<double> step;
    require(solve_positive_normal({limit, 0, 0, 1}, std::array{limit, 1.}, step),
            "Rank tolerance was applied to a positive Cholesky pivot");
}

void dimensions() {
    std::vector<double> step{42};
    for (const auto &matrix : {std::vector<double>{1, 0, 0}, std::vector<double>{1, 0, 0, 1, 0}}) {
        require(!solve_positive_normal(matrix, std::array{1., 1.}, step) && step == std::vector<double>{42},
                "Wrong matrix size was accepted or touched the output");
        require(normal_rank(matrix, 2) == std::pair<std::size_t, double>{0, -1},
                "Invalid dimensions reported a rank");
    }
    require(scaled_normal_rank({1}, std::numeric_limits<std::size_t>::max()) ==
                std::pair<std::size_t, double>{0, -1},
            "Overflowing matrix size was accepted");
}
} // namespace

int main() {
    try {
        solve();
        rank();
        dimensions();
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
