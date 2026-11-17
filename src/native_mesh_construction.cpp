#include "panorama/native_mesh_construction.hpp"
#include "panorama/projective_lattice.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace panorama {
namespace {
struct NumericalRefusal {
    std::string_view status;
    std::optional<NativeMeshConstructionFailure> failure{};
};
template <class Operation>
void parallel_nodes(std::size_t count, std::size_t workers, Operation operation,
                    const std::function<void(std::size_t)> &progress) {
    std::atomic<std::size_t> next = 0;
    std::atomic<bool> failed = false;
    std::size_t completed = 0;
    std::exception_ptr failure;
    std::mutex mutex;
    const auto run = [&] {
        try {
            while (!failed.load()) {
                const auto id = next.fetch_add(1);
                if (id >= count)
                    break;
                operation(id);
                std::lock_guard lock(mutex);
                ++completed;
                if (progress && (completed == count || completed % 500 == 0))
                    progress(completed);
            }
        } catch (...) {
            std::lock_guard lock(mutex);
            if (!failure)
                failure = std::current_exception();
            failed = true;
        }
    };
    // Threads join during stack unwinding as well as normal completion.
    std::vector<std::jthread> threads;
    for (std::size_t i = 0; i < std::min(workers, count); ++i)
        threads.emplace_back(run);
    for (auto &thread : threads)
        thread.join();
    if (failure)
        std::rethrow_exception(failure);
}
} // namespace
void validate_native_mesh_construction_config(const NativeMeshConstructionConfig &c) {
    if (c.warm_start != NativeMeshWarmStart::common_lattice &&
        c.warm_start != NativeMeshWarmStart::global_projective)
        throw std::invalid_argument("Invalid native mesh numerical warm start");
    if (c.grid_step < 1 || c.grid_step > 1024 || c.maximum_frame_vertices < 4 ||
        c.maximum_frame_vertices > 65536 || c.maximum_lattice_vertices < 4 ||
        c.maximum_lattice_vertices > 40000 || c.maximum_iterations < 1 || c.maximum_iterations > 256 ||
        c.workers < 1 || c.workers > 2 || !std::isfinite(c.tolerance_pixels) || c.tolerance_pixels <= 0 ||
        c.tolerance_pixels > 1e-4)
        throw std::invalid_argument("Invalid native mesh construction budget/configuration");
}
NativeMeshConstruction
build_native_source_meshes(const LocalProjectiveModel &model, const NativeMeshConstructionConfig &c,
                           const std::function<void(const NativeMeshConstructionProgress &)> &progress,
                           std::span<const ForwardSourceMesh> seed) {
    validate_native_mesh_construction_config(c);
    const auto frames = model.frames();
    if (!seed.empty() && seed.size() != frames.size())
        throw std::invalid_argument("Native mesh numerical seed frame count differs");
    for (std::size_t f = 0; f < seed.size(); ++f)
        if (seed[f].width() != frames[f].width || seed[f].height() != frames[f].height ||
            !seed[f].certificate().injective)
            throw std::invalid_argument("Native mesh numerical seed source domain differs");
    NativeMeshConstruction out;
    try {
        // Check all source budgets before fitting the potentially costly lattice.
        for (const auto &f : frames) {
            const auto nx = (f.width + c.grid_step - 1) / c.grid_step + 1;
            const auto ny = (f.height + c.grid_step - 1) / c.grid_step + 1;
            if (nx > c.maximum_frame_vertices / ny)
                throw NumericalRefusal{"source_mesh_vertex_budget"};
        }
        std::optional<ProjectiveLattice> lattice;
        if (seed.empty() && c.warm_start == NativeMeshWarmStart::common_lattice) {
            double left = 0, top = 0, right = 0, bottom = 0;
            bool first = true;
            for (const auto &f : frames)
                for (double y : {-.5, double(f.height) - .5})
                    for (double x : {-.5, double(f.width) - .5}) {
                        const auto p = project(f.pose, {x, y});
                        if (!p || std::abs(p->x) > 1e9 || std::abs(p->y) > 1e9)
                            throw NumericalRefusal{"source_mesh_initial_chart_unbounded"};
                        if (first) {
                            left = right = p->x;
                            top = bottom = p->y;
                            first = false;
                        }
                        left = std::min(left, p->x);
                        right = std::max(right, p->x);
                        top = std::min(top, p->y);
                        bottom = std::max(bottom, p->y);
                    }
            const auto margin = .125 * std::max(right - left, bottom - top);
            left = std::floor(left - margin);
            right = std::ceil(right + margin);
            top = std::floor(top - margin);
            bottom = std::ceil(bottom + margin);
            const MeshDomain domain{left,
                                    top,
                                    right,
                                    bottom,
                                    std::size_t(std::ceil((right - left) / c.grid_step)) + 1,
                                    std::size_t(std::ceil((bottom - top) / c.grid_step)) + 1};
            if (domain.columns > c.maximum_lattice_vertices / domain.rows)
                throw NumericalRefusal{"source_mesh_lattice_budget"};
            const auto count = domain.columns * domain.rows;
            out.lattice_vertices = count;
            std::vector<Homography> poses(count * frames.size());
            parallel_nodes(
                count, c.workers,
                [&](std::size_t id) {
                    const Point2d p{left +
                                        double(id % domain.columns) / (domain.columns - 1) * (right - left),
                                    top + double(id / domain.columns) / (domain.rows - 1) * (bottom - top)};
                    const auto fit = model.estimate(p);
                    if (!fit.available)
                        throw NumericalRefusal{"source_mesh_lattice_fit_unavailable"};
                    std::copy(fit.poses.begin(), fit.poses.end(),
                              poses.begin() + std::ptrdiff_t(id * frames.size()));
                },
                [&](std::size_t done) {
                    if (progress)
                        progress({"common_lattice", model.reference(), done, count});
                });
            lattice.emplace(domain, frames, poses);
        }
        for (std::size_t f = 0; f < frames.size(); ++f) {
            const auto w = frames[f].width, h = frames[f].height;
            const auto nx = (w + c.grid_step - 1) / c.grid_step + 1;
            const auto ny = (h + c.grid_step - 1) / c.grid_step + 1;
            std::vector<Point2d> vertices(nx * ny);
            parallel_nodes(
                vertices.size(), c.workers,
                [&](std::size_t id) {
                    const Point2d p{-.5 + double(id % nx) / (nx - 1) * w,
                                    -.5 + double(id / nx) / (ny - 1) * h};
                    if (f == model.reference()) {
                        vertices[id] = p;
                        return;
                    }
                    const auto initial = !seed.empty() ? seed[f].original_to_reference(p)
                                         : lattice     ? lattice->reference_point(f, p, c.maximum_iterations)
                                                       : project(frames[f].pose, p);
                    if (!initial)
                        throw NumericalRefusal{"source_mesh_numerical_seed_unavailable"};
                    const auto refined = model.map_pair(f, model.reference(), p, c.maximum_iterations,
                                                        c.tolerance_pixels, *initial);
                    if (!refined.available)
                        throw NumericalRefusal{
                            "source_mesh_full_model_node_unavailable",
                            NativeMeshConstructionFailure{f, id, refined.iterations, p, refined.status,
                                                          refined.status == "local_reference_iteration_budget"
                                                              ? refined.numerical_update
                                                              : -1}};
                    vertices[id] = refined.reference_point;
                },
                [&](std::size_t done) {
                    if (progress)
                        progress({"source_mesh", f, done, vertices.size()});
                });
            out.source_vertices += vertices.size();
            out.meshes.emplace_back(w, h, nx, ny, vertices);
            if (!out.meshes.back().certificate().injective)
                throw NumericalRefusal{"source_mesh_injectivity_unproved"};
        }
        out.complete = true;
        out.status = "complete_injective_source_meshes";
    } catch (const NumericalRefusal &refusal) {
        out.status = refusal.status;
        out.failure = refusal.failure;
    }
    return out;
}
} // namespace panorama
