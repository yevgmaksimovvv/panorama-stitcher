#include "panorama/native_mesh_construction.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace panorama;
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
int main() {
    try {
        std::vector<CoupledDeformationFrame> frames{{128, 96, identity_homography, {}},
                                                    {128, 96, identity_homography, {}}};
        std::vector<CoupledDeformationObservation> points;
        for (unsigned y = 0; y < 5; ++y)
            for (unsigned x = 0; x < 6; ++x)
                points.push_back({0, 1, {16. + 16 * x, 16. + 12 * y}, {12. + 16 * x, 13. + 12 * y}});
        const LocalProjectiveModel model(frames, points, 0);
        std::size_t callbacks = 0;
        const auto result =
            build_native_source_meshes(model, {}, [&](const NativeMeshConstructionProgress &p) {
                require(p.completed == p.total && p.total > 0, "Small mesh lost its completion callback");
                ++callbacks;
            });
        require(result.complete && result.meshes.size() == 2 && callbacks == 3 &&
                    result.source_vertices == 126,
                "Complete native mesh construction lost an original domain");
        double maximum = 0;
        for (unsigned y = 0; y <= 32; ++y)
            for (unsigned x = 0; x <= 32; ++x) {
                const Point2d p{-.5 + x * 4., -.5 + y * 3.};
                const auto q = result.meshes[1].original_to_reference(p);
                require(q.has_value(), "Mesh constructor omitted the original boundary/interior");
                maximum = std::max(maximum, std::hypot(q->x - p.x - 4, q->y - p.y - 3));
            }
        require(maximum < .001, "Constructed source field disagrees with independent translation truth");
        NativeMeshConstructionConfig single;
        single.workers = 1;
        const auto sequential = build_native_source_meshes(model, single);
        require(sequential.complete, "Single-worker construction failed");
        for (std::size_t f = 0; f < 2; ++f)
            for (std::size_t k = 0; k < result.meshes[f].vertices().size(); ++k) {
                const auto a = result.meshes[f].vertices()[k], b = sequential.meshes[f].vertices()[k];
                require(a.x == b.x && a.y == b.y, "Worker scheduling changed the numerical source mesh");
            }
        const auto resumed = build_native_source_meshes(model, {}, {}, result.meshes);
        require(resumed.complete && resumed.lattice_vertices == 0, "Explicit numerical seed was not reused");
        auto budget = NativeMeshConstructionConfig{};
        budget.maximum_frame_vertices = 4;
        require(!build_native_source_meshes(model, budget).complete,
                "Source vertex budget became an implicit coarser/partial mesh");
        budget = {};
        budget.maximum_lattice_vertices = 4;
        const auto exhausted = build_native_source_meshes(model, budget);
        require(!exhausted.complete && exhausted.meshes.empty() &&
                    exhausted.status == "source_mesh_lattice_budget",
                "Numerical lattice budget exhaustion was not retained");
        budget.warm_start = NativeMeshWarmStart::global_projective;
        const auto direct = build_native_source_meshes(model, budget);
        require(direct.complete && direct.lattice_vertices == 0 &&
                    direct.source_vertices == result.source_vertices,
                "Global-H numerical seed changed/dropped the original-domain source grid");
        double difference = 0;
        for (std::size_t f = 0; f < 2; ++f)
            for (std::size_t i = 0; i < result.meshes[f].vertices().size(); ++i) {
                const auto a = result.meshes[f].vertices()[i], b = direct.meshes[f].vertices()[i];
                difference = std::max(difference, std::hypot(a.x - b.x, a.y - b.y));
            }
        require(difference <= 2 * budget.tolerance_pixels,
                "Numerical warm start changed the fitted source mapping");
        bool threw = false;
        try {
            (void)build_native_source_meshes(model, {},
                                             [](const auto &) { throw std::logic_error("callback"); });
        } catch (const std::logic_error &e) {
            threw = std::string_view(e.what()) == "callback";
        }
        require(threw, "Worker swallowed a callback exception");
        budget = {};
        budget.workers = 0;
        threw = false;
        try {
            (void)build_native_source_meshes(model, budget);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        require(threw, "Invalid worker budget accepted");
        std::cout << "Independent native mesh construction: 1089 unseen queries, max " << maximum
                  << " px; deterministic workers and refusal controls passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
