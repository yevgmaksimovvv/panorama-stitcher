#include "panorama/projective_lattice.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace panorama;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
int main() {
    try {
        const MeshDomain grid{-100, -100, 300, 300, 9, 9};
        const std::vector<CoupledDeformationFrame> frames{{128, 128, identity_homography, {}},
                                                          {128, 128, identity_homography, {}}};
        std::vector<Homography> nodes;
        for (std::size_t y = 0; y < grid.rows; ++y)
            for (std::size_t x = 0; x < grid.columns; ++x) {
                const auto rx = grid.left + x * 50, ry = grid.top + y * 50;
                auto h = identity_homography;
                h[2] = .02 * rx + .01 * ry + 7;
                h[5] = -.01 * rx + .03 * ry - 3;
                auto ref = identity_homography;
                const auto scale = (x + y) % 2 ? -7.25 : 3.125;
                for (auto &v : h)
                    v *= scale;
                for (auto &v : ref)
                    v *= scale;
                nodes.push_back(ref);
                nodes.push_back(h);
            }
        const ProjectiveLattice lattice(grid, frames, nodes);
        double maximum = 0;
        for (unsigned y = 0; y <= 20; ++y)
            for (unsigned x = 0; x <= 20; ++x) {
                const Point2d p{-.5 + 6.4 * x, -.5 + 6.4 * y};
                const auto r = lattice.reference_point(1, p);
                require(r.has_value(), "Affine-feedback lattice query did not converge");
                // Independent exact solution (I-A) r = p+t, in long double.
                const long double px = p.x + 7, py = p.y - 3, det = .98L * .97L + .0001L;
                const long double tx = (.97L * px + .01L * py) / det, ty = (-.01L * px + .98L * py) / det;
                maximum = std::max(maximum, double(std::hypot(r->x - tx, r->y - ty)));
                const auto ref = lattice.reference_point(0, p);
                require(ref && ref->x == p.x && ref->y == p.y, "Matrix scale/gauge changed reference pixels");
            }
        require(maximum < 1e-7, "Lattice interpolation disagrees with independent implicit affine truth");
        require(!lattice.reference_point(1, {50, 50}, 1),
                "Lattice returned its last iterate after numerical exhaustion");
        auto bad = nodes;
        bad[1] = {1, 0, 0, 0, 1, 0, 1, 0, -64};
        bool refused = false;
        try {
            (void)ProjectiveLattice(grid, frames, bad);
        } catch (const std::invalid_argument &) {
            refused = true;
        }
        require(refused, "Lattice admitted a pole in an original acquired image");
        std::cout << "Projective lattice: 441 independent feedback/gauge queries, maximum " << maximum
                  << " px\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
