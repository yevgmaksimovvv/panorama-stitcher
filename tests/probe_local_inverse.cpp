#include "native_probe_io.hpp"
#include "panorama/inverse_mesh.hpp"
#include "panorama/local_projective_model.hpp"
#include <iomanip>
#include <iostream>
using namespace panorama;
using namespace verification::native_io;
int main(int argc, char **argv) {
    try {
        require(argc == 4 || argc == 5,
                "Supply native series run, new output, source frame and optional vertex");
        const auto run = fs::canonical(argv[1]), out = fs::weakly_canonical(argv[2]);
        const auto source = index(argv[3]);
        require(!fs::exists(out), "Local inverse diagnostic output must be new");
        const auto sizes = csv(run / "native-global-baseline/sources.csv", 4),
                   poses = csv(run / "native-global-baseline/poses.csv", 10),
                   global = csv(run / "native-global-proposal/poses.csv", 10),
                   observations = csv(run / "native-features.csv", 6);
        require(sizes.size() == poses.size() && source < sizes.size(), "Local model frame count differs");
        std::vector<CoupledDeformationFrame> frames;
        std::size_t reference = sizes.size();
        for (std::size_t f = 0; f < sizes.size(); ++f) {
            Homography h{};
            for (unsigned k = 0; k < 9; ++k)
                h[k] = number(poses[f][k + 1]);
            frames.push_back({index(sizes[f][1]), index(sizes[f][2]), h, {}});
            bool identity = h[8] != 0;
            for (unsigned k = 0; k < 9 && identity; ++k)
                identity = std::abs(h[k] / h[8] - identity_homography[k]) < 1e-12;
            if (identity) {
                require(reference == sizes.size(), "Ambiguous reference frame");
                reference = f;
            }
        }
        require(reference < sizes.size() && reference != source, "Invalid local model reference/source");
        std::vector<CoupledDeformationObservation> points;
        for (const auto &r : observations)
            points.push_back(
                {index(r[0]), index(r[1]), {number(r[2]), number(r[3])}, {number(r[4]), number(r[5])}});
        const LocalProjectiveModel model(frames, points, reference);
        require(global.size() == frames.size(), "Saved fitted model lost a source");
        double disagreement = 0;
        for (std::size_t f = 0; f < frames.size(); ++f) {
            Homography h{};
            for (unsigned k = 0; k < 9; ++k)
                h[k] = number(global[f][k + 1]);
            for (Point2d p : std::array<Point2d, 5>{{{-.5, -.5},
                                                     {frames[f].width - .5, -.5},
                                                     {-.5, frames[f].height - .5},
                                                     {frames[f].width - .5, frames[f].height - .5},
                                                     {frames[f].width / 2., frames[f].height / 2.}}}) {
                const auto a = project(h, p), b = project(model.frames()[f].pose, p);
                require(a && b, "Fitted model context crosses an original corner");
                disagreement = std::max(disagreement, std::hypot(a->x - b->x, a->y - b->y));
            }
        }
        require(disagreement < 1e-7, "Rebuilt local model differs from saved image-derived context");
        fs::create_directories(out);
        std::ofstream table(out / "nodes.csv");
        table << std::setprecision(17) << "vertex,sx,sy,available,iterations,residual,status\n";
        const auto w = frames[source].width, h = frames[source].height, step = std::size_t(16),
                   nx = (w + step - 1) / step + 1, ny = (h + step - 1) / step + 1;
        bool failed = false;
        std::vector<Point2d> vertices(nx * ny);
        const auto first = argc == 5 ? index(argv[4]) : 0, end = argc == 5 ? first + 1 : nx * ny;
        require(first < nx * ny && end <= nx * ny, "Diagnostic vertex outside source lattice");
        for (std::size_t id = first; id < end; ++id) {
            const Point2d p{-.5 + double(id % nx) / (nx - 1) * w, -.5 + double(id / nx) / (ny - 1) * h};
            const auto initial = project(model.frames()[source].pose, p);
            require(bool(initial), "Global source seed is unbounded");
            const auto result = model.map_pair(source, reference, p, 64, 1e-4, *initial);
            if (result.available)
                vertices[id] = result.reference_point;
            if (argc == 5) {
                const auto raw = model.map_pair(source, reference, p, 64, 1e-4, *initial, false);
                std::ofstream compare(out / "comparison.json");
                compare << std::setprecision(17) << std::boolalpha << "{\"frame\":" << source
                        << ",\"vertex\":" << id << ",\"raw_converged\":" << raw.available
                        << ",\"raw_iterations\":" << raw.iterations
                        << ",\"raw_residual\":" << raw.numerical_update
                        << ",\"damped_converged\":" << result.available
                        << ",\"damped_iterations\":" << result.iterations
                        << ",\"damped_residual\":" << result.numerical_update
                        << ",\"damped_updates\":" << result.damped_updates
                        << ",\"same_tolerance\":0.0001,\"same_iteration_limit\":64,\"model_context_"
                           "disagreement\":"
                        << disagreement << ",\"mesh_or_panorama_adopted\":false}\n";
                finish(compare);
                std::cout << "Same source node raw residual " << raw.numerical_update << " / damped "
                          << result.numerical_update << " / iterations " << result.iterations << '\n';
            }
            table << id << ',' << p.x << ',' << p.y << ',' << result.available << ',' << result.iterations
                  << ',' << result.numerical_update << ',' << result.status << '\n';
            if (result.available)
                continue;
            failed = true;
            std::ofstream trace(out / "fixed-point-trace.csv");
            trace << std::setprecision(17)
                  << "iteration,x,y,next_x,next_y,update,bandwidth,fit_iterations,weighted_error,status\n";
            auto q = *initial;
            for (unsigned i = 0; i < 64; ++i) {
                const auto fit = model.estimate(q);
                require(fit.available, "Trace model estimate is unavailable");
                const auto next = project(fit.poses[source], p);
                require(bool(next), "Trace projection is unbounded");
                const auto update = std::hypot(next->x - q.x, next->y - q.y);
                trace << i << ',' << q.x << ',' << q.y << ',' << next->x << ',' << next->y << ',' << update
                      << ',' << fit.bandwidth_pixels << ',' << fit.iterations << ','
                      << fit.weighted_squared_error << ',' << fit.status << '\n';
                q = *next;
            }
            finish(trace);
            std::ofstream state(out / "failure.json");
            state << std::setprecision(17) << "{\"frame\":" << source << ",\"vertex\":" << id
                  << ",\"sx\":" << p.x << ",\"sy\":" << p.y << ",\"residual\":" << result.numerical_update
                  << ",\"iterations\":" << result.iterations
                  << ",\"model_context_maximum_disagreement\":" << disagreement << ",\"status\":\""
                  << result.status << "\",\"mesh_or_panorama_adopted\":false}\n";
            finish(state);
            std::cout << "Failed source " << source << " vertex " << id << " / " << p.x << ',' << p.y
                      << " residual " << result.numerical_update << " / " << result.status << '\n';
            break;
        }
        if (!failed && argc == 4) {
            const ForwardSourceMesh mesh(w, h, nx, ny, vertices);
            const auto &cert = mesh.certificate();
            std::ofstream certfile(out / "certificate.json");
            certfile << std::boolalpha << std::setprecision(17) << "{\"frame\":" << source
                     << ",\"vertices\":" << vertices.size() << ",\"injective\":" << cert.injective
                     << ",\"minimum_jacobian\":" << cert.minimum_jacobian
                     << ",\"rejected_cells\":" << cert.rejected_cells << ",\"status\":\"" << cert.status
                     << "\",\"panorama_adopted\":false}\n";
            finish(certfile);
            std::ofstream raw(out / "vertices.csv");
            raw << std::setprecision(17) << "vertex,reference_x,reference_y\n";
            for (std::size_t i = 0; i < vertices.size(); ++i)
                raw << i << ',' << vertices[i].x << ',' << vertices[i].y << '\n';
            finish(raw);
            std::cout << "Source mesh certificate " << cert.status << " / min Jacobian "
                      << cert.minimum_jacobian << " / rejected " << cert.rejected_cells << '\n';
        }
        finish(table);
        std::cout << "Local inverse diagnostic completed; failure " << failed << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
