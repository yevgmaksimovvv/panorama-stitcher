#include "mesh_fixture.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>
using namespace panorama;
using namespace verification::native_io;
int main(int argc, char **argv) {
    try {
        require(argc == 3, "Usage: panorama_inspect_mesh_core_geometry MESH_RUN CORE_RENDER_RUN");
        const auto meshes = verification::source_mesh_fixture(fs::canonical(argv[1]));
        const auto root = fs::canonical(argv[2]);
        const auto core = csv(root / "atlas-core.csv", 10 + meshes.size()),
                   canvas = csv(root / "canvas.csv", 4);
        require(canvas.size() == 1, "Core chart origin missing");
        std::cout << std::setprecision(17);
        for (const auto &r : core) {
            require(index(r[2]) == 1 && index(r[3]) == 1 && index(r[6]) == 1 && index(r[7]) == 1,
                    "Core is not pixel-resolved");
            const Point2d a{number(canvas[0][0]) + number(r[0]), number(canvas[0][1]) + number(r[1])},
                b{number(canvas[0][0]) + number(r[4]), number(canvas[0][1]) + number(r[5])};
            std::cout << "CORE " << a.x << ' ' << a.y << " -> " << b.x << ' ' << b.y << '\n';
            for (std::size_t f = 0; f < meshes.size(); ++f) {
                const auto &m = meshes[f];
                const auto &g = m.domain();
                const auto vertices = m.vertices();
                std::vector<Point2d> boundary;
                for (std::size_t x = 0; x < g.columns; ++x)
                    boundary.push_back(vertices[x]);
                for (std::size_t y = 1; y < g.rows; ++y)
                    boundary.push_back(vertices[y * g.columns + g.columns - 1]);
                for (std::size_t x = g.columns - 1; x-- > 0;)
                    boundary.push_back(vertices[(g.rows - 1) * g.columns + x]);
                for (std::size_t y = g.rows - 1; --y > 0;)
                    boundary.push_back(vertices[y * g.columns]);
                for (unsigned i = 0; i <= 8; ++i) {
                    const auto t = i / 8.;
                    const auto q = m.query_reference({a.x + t * (b.x - a.x), a.y + t * (b.y - a.y)});
                    std::cout << "F" << f << " t " << t << " inside " << q.inside;
                    if (q.point)
                        std::cout << " original " << q.point->x << ' ' << q.point->y;
                    std::cout << '\n';
                }
                for (std::size_t k = 0; k < boundary.size(); ++k) {
                    const auto p = boundary[k], q = boundary[(k + 1) % boundary.size()];
                    const long double dx = b.x - a.x, dy = b.y - a.y, ex = q.x - p.x, ey = q.y - p.y,
                                      den = dx * ey - dy * ex;
                    if (den == 0)
                        continue;
                    const long double t = ((p.x - a.x) * ey - (p.y - a.y) * ex) / den,
                                      u = ((p.x - a.x) * dy - (p.y - a.y) * dx) / den;
                    if (t >= 0 && t <= 1 && u >= 0 && u <= 1)
                        std::cout << "BOUNDARY F" << f << " edge " << k << " t " << t << '\n';
                }
            }
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
