#include "panorama/detail/fixed_point_iteration.hpp"
#include <iostream>
#include <limits>
using namespace panorama;
using namespace panorama::detail;
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Supply fixed-point solver case");
        const std::string_view name = argv[1];
        if (name == "oscillation") {
            const Point2d truth{10, -3};
            const auto map = [&](Point2d p) -> std::optional<Point2d> {
                return Point2d{truth.x - .9 * (p.x - truth.x), truth.y - .9 * (p.y - truth.y)};
            };
            const auto raw = iterate_fixed_point(Point2d{100, -50}, 64, 1e-4, map, false),
                       fixed = iterate_fixed_point(Point2d{100, -50}, 64, 1e-4, map, true);
            require(!raw.converged && fixed.converged && fixed.damped_updates > 0 && fixed.residual <= 1e-4,
                    "Oscillating contraction was not solved with the unchanged full residual bound");
            require(std::hypot(fixed.mapped.x - truth.x, fixed.mapped.y - truth.y) <= 1e-4,
                    "Damped solver differs from independent analytic fixed point");
            std::cout << "Raw residual " << raw.residual << " / damped " << fixed.residual << " iterations "
                      << fixed.iterations << '\n';
        } else if (name == "monotone") {
            const auto map = [](Point2d p) -> std::optional<Point2d> {
                return Point2d{.3 * p.x + 7, .3 * p.y - 2.1};
            };
            const auto a = iterate_fixed_point(Point2d{100, -50}, 64, 1e-4, map, false),
                       b = iterate_fixed_point(Point2d{100, -50}, 64, 1e-4, map, true);
            require(a.converged && b.converged && a.mapped.x == b.mapped.x && a.mapped.y == b.mapped.y &&
                        a.iterations == b.iterations && b.damped_updates == 0,
                    "Nonoscillating numerical path changed");
        } else if (name == "budget") {
            const auto flip = [](Point2d p) -> std::optional<Point2d> { return Point2d{-p.x, -p.y}; };
            const auto early = iterate_fixed_point(Point2d{1, 1}, 2, 1e-4, flip, true),
                       done = iterate_fixed_point(Point2d{1, 1}, 3, 1e-4, flip, true);
            require(!early.converged && early.residual > 1e-4 && done.converged && done.residual == 0,
                    "Reduced step was confused with a verified fixed-point residual");
            const auto absent =
                iterate_fixed_point(Point2d{0, 0}, 64, 1e-4, [](Point2d p) -> std::optional<Point2d> {
                    return Point2d{p.x + 1, p.y};
                });
            require(!absent.converged && absent.residual == 1,
                    "A mapping without a fixed point was called converged");
        } else if (name == "unavailable") {
            const auto r = iterate_fixed_point(Point2d{0, 0}, 10, 1e-4,
                                               [](Point2d) -> std::optional<Point2d> { return {}; });
            require(!r.converged && !r.mapping_available && r.residual < 0,
                    "Unavailable mapping became a zero residual");
            bool rejected = false;
            try {
                iterate_fixed_point(Point2d{0, 0}, 0, 1e-4,
                                    [](Point2d p) -> std::optional<Point2d> { return p; });
            } catch (const std::invalid_argument &) {
                rejected = true;
            }
            require(rejected, "Zero solver budget accepted");
        } else
            throw std::invalid_argument("Unknown fixed-point solver case");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
