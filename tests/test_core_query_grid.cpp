#include "core_query_grid.hpp"
#include <iostream>
#include <limits>
#include <set>

int main() {
    try {
        const auto require = [](bool ok) {
            if (!ok) throw std::runtime_error("Fixed query grid contract failed");
        };
        const panorama::Point2d centre{5.25, 631.5};
        const auto original = verification::core_query_grid(centre, 6, 6);
        const auto dense = verification::core_query_grid(centre, 6, 6, true);
        require(original.size() == 221 && dense.size() == 442);
        std::set<std::pair<double, double>> coordinates;
        for (std::size_t i = 0; i < 221; ++i) {
            const auto x = int(i % 17) - 8, y = int(i / 17) - 6;
            require(original[i].x == centre.x + 6 * x && original[i].y == centre.y + 6 * y);
            require(dense[i].x == original[i].x && dense[i].y == original[i].y);
            require(dense[i + 221].x == original[i].x + 3 && dense[i + 221].y == original[i].y - 3);
        }
        for (auto p : dense) coordinates.emplace(p.x, p.y);
        require(coordinates.size() == dense.size());
        require(dense.front().x < 0 && dense.back().y > 640); // No visibility-driven cropping.
        // Exercise several image-independent origins/scales. Test the geometry,
        // not a lucky count of image matches from the development scene.
        for (auto origin : {panorama::Point2d{0, 0}, panorama::Point2d{63.5, 95.5},
                            panorama::Point2d{799, 639}, panorama::Point2d{1211.25, 509.75}})
            for (double sx : {3., 6., 25.}) {
                const auto points = verification::core_query_grid(origin, sx, sx * 1.5, true);
                for (std::size_t i = 0; i < 221; ++i) {
                    require(points[i].x == origin.x + (int(i % 17) - 8) * sx);
                    require(points[i].y == origin.y + (int(i / 17) - 6) * sx * 1.5);
                    require(points[i + 221].x == points[i].x + sx / 2);
                    require(points[i + 221].y == points[i].y - sx * .75);
                }
            }
        for (double bad : {0., -1., std::numeric_limits<double>::infinity(),
                           std::numeric_limits<double>::quiet_NaN()}) {
            bool rejected = false;
            try { (void)verification::core_query_grid(centre, bad, 6); }
            catch (const std::invalid_argument &) { rejected = true; }
            require(rejected);
        }
        std::cout << "221 baseline queries preserved; 442 fixed distinct queries; invalid inputs rejected\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
