#include "panorama/inverse_mesh.hpp"
#include "reference_source_mesh.hpp"
#include <cmath>
#include <iostream>
#include <numbers>
#include <stdexcept>
using namespace panorama;
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
template <class F> std::vector<Point2d> vertices(MeshDomain d, F f) {
    std::vector<Point2d> out;
    for (std::size_t y = 0; y < d.rows; ++y)
        for (std::size_t x = 0; x < d.columns; ++x)
            out.push_back(f(d.left + double(x) / (d.columns - 1) * (d.right - d.left),
                            d.top + double(y) / (d.rows - 1) * (d.bottom - d.top)));
    return out;
}
int main() {
    try {
        const MeshDomain d{-100, -100, 300, 300, 17, 17};
        // Independent analytic bilinear coordinate map. Both cross terms are
        // nonzero; this is not a translation-only roundtrip of implementation.
        const auto truth = [](long double x, long double y) {
            return std::array<long double, 2>{1.03L * x + .02L * y + 7 + .0001L * x * y,
                                              -.01L * x + .98L * y - 3 - .00007L * x * y};
        };
        const auto p = vertices(d, [&](double x, double y) {
            const auto q = truth(x, y);
            return Point2d{double(q[0]), double(q[1])};
        });
        const InverseMesh mesh(d, 128, 128, p);
        require(mesh.certificate().injective && mesh.certificate().complete_source,
                "Analytic valid mesh not certified");
        long double forward_error = 0, back_error = 0;
        for (unsigned y = 0; y < 39; ++y)
            for (unsigned x = 0; x < 41; ++x) {
                const long double rx = -95.L + x * 9.75L, ry = -96.L + y * 10.25L;
                const auto q = truth(rx, ry);
                const auto s = mesh.source_point({double(rx), double(ry)});
                require(s.has_value(), "Bilinear independent query unavailable");
                forward_error = std::max(forward_error, std::hypot(s->x - q[0], s->y - q[1]));
                const auto r = mesh.reference_point({double(q[0]), double(q[1])});
                require(r.has_value(), "Certified mesh lost an independent inverse query");
                back_error = std::max(back_error, std::hypot(r->x - rx, r->y - ry));
            }
        require(forward_error < 1e-10 && back_error < 1e-6,
                "Mesh disagrees with analytic native-pixel truth");
        require(!mesh.source_point({-101, 0}) && !mesh.reference_point({10000, 10000}),
                "Mesh silently extrapolated outside its domain");
        auto folded = p;
        folded[8 * d.columns + 8] = {-400, -400};
        const InverseMesh bad(d, 128, 128, folded);
        require(!bad.certificate().injective && bad.certificate().rejected_cells > 0 &&
                    !bad.source_point({0, 0}),
                "Folded mesh was renderable");
        const MeshDomain angular{0, 0, 1, 1, 33, 3};
        const auto twice = vertices(angular, [](double x, double y) {
            const auto a = x * 4 * std::numbers::pi, r = 100 + 50 * y;
            return Point2d{r * std::cos(a), -r * std::sin(a)};
        });
        const InverseMesh overlap(angular, 128, 128, twice);
        require(!overlap.certificate().injective && overlap.certificate().rejected_cells == 0,
                "Positive local determinants concealed a globally overlapping mesh");
        const MeshDomain small{-10, -10, 90, 90, 3, 3};
        const auto plain = vertices(small, [](double x, double y) { return Point2d{x, y}; });
        const InverseMesh cropped(small, 128, 128, plain);
        require(cropped.certificate().injective && !cropped.certificate().complete_source,
                "Incomplete source coverage was certified");
        const MeshDomain tiny{20, 20, 80, 80, 3, 3};
        const auto tiny_vertices = vertices(tiny, [](double x, double y) { return Point2d{x, y}; });
        const InverseMesh nested(tiny, 128, 128, tiny_vertices);
        require(nested.certificate().injective && !nested.certificate().complete_source,
                "An entirely enclosed small patch was mistaken for complete source coverage");
        bool refused = false;
        try {
            (void)mesh.reference_point({10, 10}, 0);
        } catch (const std::invalid_argument &) {
            refused = true;
        }
        require(refused, "Invalid mesh solver budget admitted");
        const auto short_run = mesh.reference_point({123.456, 117.89}, 1);
        require(!short_run, "Exhausted nonlinear inverse solver claimed convergence");
        const auto unknown = mesh.inverse_query({123.456, 117.89}, 1);
        require(unknown.inside && !unknown.point && unknown.status == "inverse_iteration_budget",
                "Numerical exhaustion became an invented outside-image observation");
        const auto absent = mesh.inverse_query({10000, 10000});
        require(!absent.inside && !absent.point && absent.status == "outside_mesh",
                "Known geometric absence was confused with inverse exhaustion");
        // Source-domain parameterization includes the whole acquired rectangle,
        // even if its projective extension has a pole elsewhere in the canvas.
        const MeshDomain native{-.5, -.5, 127.5, 127.5, 17, 17};
        const auto source_nodes = vertices(native, [&](double x, double y) {
            const auto q = truth(x, y);
            return Point2d{double(q[0]), double(q[1])};
        });
        const ForwardSourceMesh source_mesh(128, 128, 17, 17, source_nodes);
        require(source_mesh.certificate().injective, "Valid whole-original source mesh refused");
        const verification::mesh_oracle::Map independent(source_mesh);
        double maximum_source_cycle = 0;
        for (unsigned y = 0; y <= 128; ++y)
            for (unsigned x = 0; x <= 128; ++x) {
                const Point2d original{-.5 + x, -.5 + y};
                const auto common = source_mesh.original_to_reference(original);
                const auto back = common ? source_mesh.reference_to_original(*common) : std::nullopt;
                const auto analytic = common ? independent.inverse({common->x, common->y}) : std::nullopt;
                require(back.has_value(), "Whole-original mesh lost a source or exact boundary point");
                require(analytic &&
                            std::hypot((*analytic)[0] - original.x, (*analytic)[1] - original.y) < 1e-6L,
                        "Independent quadratic source inverse disagrees at acquired pixels/boundaries");
                maximum_source_cycle =
                    std::max(maximum_source_cycle, std::hypot(back->x - original.x, back->y - original.y));
            }
        require(maximum_source_cycle < 1e-6,
                "Whole-source inverse position error exceeded independent control");
        std::cout << "Whole source: 16641 queries including every border, maximum cycle "
                  << maximum_source_cycle << " px\n";
        std::cout << "Inverse mesh: 1599 independent bilinear queries, errors " << double(forward_error)
                  << " / " << double(back_error)
                  << " native px; local folds, global overlap and crop controls refused\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
