#include "panorama/adaptive_native_refinement.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace panorama;
using Point = std::array<long double, 2>;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
// Closed-form physical model independent of production H/field evaluators.
Point displacement(Point p) {
    const auto r = std::hypot(p[0] - .5L, p[1] - .5L) / .25L;
    const auto w = r >= 1 ? 0.L : std::pow(1 - r, 4) * (1 + 4 * r);
    return {.012L * w, .003L * w};
}
const Point shift[3]{{0, 0}, {4, -3}, {-5, 2}};
Point original(std::size_t f, Point world, bool local) {
    const Point q{(world[0] - shift[f][0] + .5L) / 800, (world[1] - shift[f][1] + .5L) / 640};
    auto p = q;
    if (f == 2 && local) {
        bool converged = false;
        for (unsigned i = 0; i < 256; ++i) {
            const auto d = displacement(p);
            const Point next{q[0] - d[0], q[1] - d[1]};
            converged =
                std::hypot(next[0] - p[0], next[1] - p[1]) < 64 * std::numeric_limits<long double>::epsilon();
            p = next;
            if (converged)
                break;
        }
        require(converged, "Independent original-coordinate oracle did not converge");
    }
    return {800 * p[0] - .5L, 640 * p[1] - .5L};
}
Point predicted(const AdaptiveNativeRefinement &fit, std::size_t f, Point p) {
    const auto &field = fit.model.proposed[f];
    if (field) {
        const Point u{(p[0] + .5L) / 800, (p[1] + .5L) / 640};
        Point d{};
        for (std::size_t k = 0; k < field->centres.size(); ++k) {
            const auto r = std::hypot(u[0] - field->centres[k].x, u[1] - field->centres[k].y) / field->radius;
            const auto w = r >= 1 ? 0.L : std::pow(1 - r, 4) * (1 + 4 * r);
            d[0] += w * field->coefficients[k].x;
            d[1] += w * field->coefficients[k].y;
        }
        p[0] += 800 * d[0];
        p[1] += 640 * d[1];
    }
    const auto &h = fit.model.proposed_poses[f];
    const auto z = h[6] * p[0] + h[7] * p[1] + h[8];
    return {(h[0] * p[0] + h[1] * p[1] + h[2]) / z, (h[3] * p[0] + h[4] * p[1] + h[5]) / z};
}
void append(std::vector<CoupledDeformationObservation> &to, Point world, bool local) {
    for (unsigned f = 0; f < 3; ++f) {
        const auto t = (f + 1) % 3;
        const auto a = original(f, world, local), b = original(t, world, local);
        to.push_back({f, t, {double(a[0]), double(a[1])}, {double(b[0]), double(b[1])}});
    }
}
void controls() {
    std::vector<CoupledDeformationFrame> frames(3);
    for (auto &f : frames) {
        f.width = 800;
        f.height = 640;
    }
    std::vector<CoupledDeformationObservation> global;
    for (unsigned y = 0; y < 6; ++y)
        for (unsigned x = 0; x < 6; ++x) {
            const Point q{60.L + 136 * x, 60.L + 104 * y};
            const auto p = original(2, q, false);
            if (std::hypot((p[0] + .5L) / 800 - .5L, (p[1] + .5L) / 640 - .5L) > .3L)
                append(global, q, false);
        }
    const auto planar = refine_adaptive_native_geometry(frames, global, {}, 0);
    require(planar.available && planar.supported_camera_graph_connected && !planar.local_model_requested &&
                !planar.model.proposed[0] && !planar.model.proposed[1] && !planar.model.proposed[2],
            "A projective scene acquired unnecessary residual fields");
    std::vector<CoupledDeformationObservation> local;
    for (unsigned y = 0; y < 8; ++y)
        for (unsigned x = 0; x < 10; ++x)
            append(local, {330.L + 14 * x, 250.L + 18 * y}, true);
    LocalDeformation dictionary{.25, 0, {}, {{.5, .5}}, {{0, 0}}};
    require(certify_local_deformation(dictionary), "Zero dictionary is invalid");
    frames[2].prior = dictionary;
    const auto fit = refine_adaptive_native_geometry(frames, global, local, 0);
    require(fit.available && fit.local_model_requested && !fit.local_candidates[0] &&
                fit.local_candidates[1] && fit.local_candidates[2],
            "Residual edge endpoints were guessed or omitted");
    require(fit.calibration.proposed_poses == planar.calibration.proposed_poses,
            "Dense local observations leaked into global camera calibration");
    require(fit.model.proposed_poses == fit.calibration.proposed_poses && !fit.model.proposed[0],
            "Residual fitting changed the fixed global geometry/reference");
    require(fit.model.fitting_residuals.size() == global.size() + local.size(),
            "Hierarchical fitting erased observations");
    long double maximum = 0, planar_maximum = 0;
    for (unsigned y = 0; y < 7; ++y)
        for (unsigned x = 0; x < 9; ++x) {
            const Point q{337.L + 14 * x, 259.L + 18 * y};
            for (unsigned f = 1; f < 3; ++f) {
                const auto a = predicted(fit, f, original(f, q, true));
                maximum = std::max(maximum, std::hypot(a[0] - q[0], a[1] - q[1]));
                const auto b = predicted(planar, f, original(f, q, false));
                planar_maximum = std::max(planar_maximum, std::hypot(b[0] - q[0], b[1] - q[1]));
            }
        }
    std::cout << "hierarchical independent heldout: projective " << double(planar_maximum) << " px, local "
              << double(maximum) << " px\n";
    require(planar_maximum < .01 && maximum < .2, "Independent heldout refuted hierarchical refinement");
    // Renumber all frames AND the immutable reference; no frame ID owns error.
    const std::array<std::size_t, 3> permutation{2, 0, 1};
    auto renumbered = frames;
    for (std::size_t f = 0; f < frames.size(); ++f)
        renumbered[permutation[f]] = frames[f];
    const auto remap = [&](auto observations) {
        for (auto &o : observations) {
            o.source = permutation[o.source];
            o.target = permutation[o.target];
        }
        return observations;
    };
    const auto invariant =
        refine_adaptive_native_geometry(renumbered, remap(global), remap(local), permutation[0]);
    require(invariant.available, "Renumbering frames changed refinement availability");
    for (unsigned f = 0; f < 3; ++f) {
        require(invariant.local_candidates[permutation[f]] == fit.local_candidates[f],
                "Frame ID changed residual model activation");
        const Point q{391, 323}, p = original(f, q, true);
        const auto a = predicted(fit, f, p), b = predicted(invariant, permutation[f], p);
        require(std::hypot(a[0] - b[0], a[1] - b[1]) < 1e-7L,
                "Frame ordering changed the physical estimated map");
    }
    auto disconnected = global;
    std::erase_if(disconnected, [](const auto &o) { return o.source == 2 || o.target == 2; });
    const auto unsupported = refine_adaptive_native_geometry(frames, disconnected, local, 0);
    require(!unsupported.available && !unsupported.supported_camera_graph_connected &&
                unsupported.calibration.proposed_poses.empty(),
            "Regularization manufactured an unsupported camera");
    std::vector<CoupledDeformationObservation> line;
    for (unsigned i = 0; i < 20; ++i)
        append(line, {100.L + 20 * i, 200}, false);
    const auto degenerate = refine_adaptive_native_geometry(frames, line, {}, 0);
    require(!degenerate.available && !degenerate.supported_camera_graph_connected,
            "Collinear points were mistaken for complete projective evidence");
    std::vector<CoupledDeformationObservation> duplicated;
    for (unsigned repeat = 0; repeat < 8; ++repeat)
        for (Point p : {Point{100, 100}, Point{650, 100}, Point{100, 500}, Point{650, 500}})
            append(duplicated, p, false);
    const auto sparse = refine_adaptive_native_geometry(frames, duplicated, {}, 0);
    require(!sparse.available && !sparse.supported_camera_graph_connected,
            "Duplicating four landmarks manufactured eight-point camera support");
    auto invalid = local;
    invalid[0].target = frames.size();
    bool threw = false;
    try {
        (void)refine_adaptive_native_geometry(frames, disconnected, invalid, 0);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    require(threw, "Early unsupported-graph refusal concealed invalid local input");
    auto exact = global;
    for (auto &o : exact)
        o.target_point = o.source_point;
    const auto unchanged = refine_adaptive_native_geometry(frames, exact, {}, 0);
    require(unchanged.available && !unchanged.local_model_requested && unchanged.calibration.iterations == 0,
            "An already exact global model was treated as a fitting failure");
}
} // namespace
int main() {
    try {
        controls();
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
