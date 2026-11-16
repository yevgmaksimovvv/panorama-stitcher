#include "panorama/coupled_deformation.hpp"
#include "panorama/detail/local_kernel_prior.hpp"
#include "panorama/series_graph.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace panorama {
namespace {
bool finite(Point2d p) { return std::isfinite(p.x) && std::isfinite(p.y); }
double kernel(double r) {
    if (r >= 1)
        return 0;
    const auto t = 1 - r;
    return t * t * t * t * (1 + 4 * r);
}
struct Evaluation {
    Point2d projected;
    std::array<double, 4> derivative;
    Point2d deformed;
};
Evaluation evaluate(const CoupledDeformationFrame &frame, const LocalDeformation *field, Point2d p,
                    const Homography &h) {
    if (field) {
        const Point2d unit{(p.x + .5) / frame.width, (p.y + .5) / frame.height};
        Point2d displacement{};
        for (std::size_t i = 0; i < field->centres.size(); ++i) {
            const auto c = field->centres[i];
            const auto w = kernel(std::hypot(unit.x - c.x, unit.y - c.y) / field->radius);
            displacement.x += w * field->coefficients[i].x;
            displacement.y += w * field->coefficients[i].y;
        }
        p.x += frame.width * displacement.x;
        p.y += frame.height * displacement.y;
    }
    const auto z = h[6] * p.x + h[7] * p.y + h[8], x = h[0] * p.x + h[1] * p.y + h[2],
               y = h[3] * p.x + h[4] * p.y + h[5];
    if (!std::isfinite(z) || std::abs(z) < 1e-14)
        throw std::overflow_error("Coupled chart projection crosses a pole");
    Evaluation out{{x / z, y / z},
                   {(h[0] - x / z * h[6]) / z, (h[1] - x / z * h[7]) / z, (h[3] - y / z * h[6]) / z,
                    (h[4] - y / z * h[7]) / z},
                   p};
    if (!finite(out.projected) ||
        !std::all_of(out.derivative.begin(), out.derivative.end(), [](auto v) { return std::isfinite(v); }))
        throw std::overflow_error("Unbounded coupled chart evaluation");
    return out;
}
std::array<double, 4> inverse_native_jacobian(const CoupledDeformationFrame &frame,
                                              const LocalDeformation *field, Point2d p) {
    std::array<double, 4> j{1, 0, 0, 1};
    if (field) {
        const Point2d unit{(p.x + .5) / frame.width, (p.y + .5) / frame.height};
        for (std::size_t i = 0; i < field->centres.size(); ++i) {
            const auto dx = unit.x - field->centres[i].x, dy = unit.y - field->centres[i].y;
            const auto r = std::hypot(dx, dy) / field->radius;
            if (r >= 1)
                continue;
            const auto g = -20 * std::pow(1 - r, 3) / (field->radius * field->radius);
            const auto c = field->coefficients[i];
            j[0] += c.x * g * dx;
            j[1] += double(frame.width) / frame.height * c.x * g * dy;
            j[2] += double(frame.height) / frame.width * c.y * g * dx;
            j[3] += c.y * g * dy;
        }
    }
    const auto determinant = j[0] * j[3] - j[1] * j[2];
    if (!std::isfinite(determinant) || determinant <= 0)
        throw std::overflow_error("Unproved native inverse Jacobian");
    return {j[3] / determinant, -j[1] / determinant, -j[2] / determinant, j[0] / determinant};
}
using Camera = std::array<double, 8>;
struct CameraDifferential {
    std::array<double, 4> inverse_jacobian;
    std::array<std::array<double, 8>, 2> parameters;
};
CameraDifferential camera_differential(const CoupledDeformationFrame &frame, const Camera &t, Point2d point) {
    const auto u = (point.x + .5) / frame.width, v = (point.y + .5) / frame.height,
               z = 1 + t[6] * u + t[7] * v;
    if (!(z > 0) || !std::isfinite(z))
        throw std::overflow_error("Coupled camera differential crosses a horizon");
    const auto x = ((1 + t[0]) * u + t[1] * v + t[2]) / z, y = (t[3] * u + (1 + t[4]) * v + t[5]) / z;
    const std::array<double, 4> j{
        (1 + t[0] - x * t[6]) / z, double(frame.width) / frame.height * (t[1] - x * t[7]) / z,
        double(frame.height) / frame.width * (t[3] - y * t[6]) / z, (1 + t[4] - y * t[7]) / z};
    const auto determinant = j[0] * j[3] - j[1] * j[2];
    if (!(determinant > 0) || !std::isfinite(determinant))
        throw std::overflow_error("Unproved camera inverse derivative");
    const double w = frame.width, h = frame.height;
    return {{j[3] / determinant, -j[1] / determinant, -j[2] / determinant, j[0] / determinant},
            {{{w * u / z, w * v / z, w / z, 0, 0, 0, -w * x * u / z, -w * x * v / z},
              {0, 0, 0, h * u / z, h * v / z, h / z, -h * y * u / z, -h * y * v / z}}}};
}
std::optional<Homography> camera_pose(const CoupledDeformationFrame &frame, const Camera &t,
                                      const LocalDeformation *field) {
    if (std::all_of(t.begin(), t.end(), [](double x) { return x == 0; }))
        return frame.pose;
    const auto bx = field ? field->displacement_bound.x : 0, by = field ? field->displacement_bound.y : 0;
    const auto u = std::min(-bx * t[6], (1 + bx) * t[6]), v = std::min(-by * t[7], (1 + by) * t[7]);
    const auto uncertainty = 256 * std::numeric_limits<double>::epsilon() * (1 + std::abs(u) + std::abs(v));
    if (!(1 + u + v > uncertainty))
        return {};
    const Homography g{1 + t[0], t[1], t[2], t[3], 1 + t[4], t[5], t[6], t[7], 1};
    const auto determinant =
        g[0] * (g[4] - g[5] * g[7]) - g[1] * (g[3] - g[5] * g[6]) + g[2] * (g[3] * g[7] - g[4] * g[6]);
    if (!(determinant > 0) || !std::isfinite(determinant))
        return {};
    const double w = frame.width, h = frame.height;
    const Homography normalize{1 / w, 0, .5 / w, 0, 1 / h, .5 / h, 0, 0, 1},
        pixels{w, 0, -.5, 0, h, -.5, 0, 0, 1};
    const auto a = multiply_homographies(g, normalize);
    const auto b = a ? multiply_homographies(pixels, *a) : std::nullopt;
    const auto pose = b ? multiply_homographies(frame.pose, *b) : std::nullopt;
    return pose && invert_homography(*pose) ? pose : std::nullopt;
}
} // namespace
CoupledDeformationRefinement
refine_coupled_deformations(std::span<const CoupledDeformationFrame> frames,
                            std::span<const CoupledDeformationObservation> fitting, std::size_t reference,
                            const CoupledDeformationConfig &config, std::span<const double> row_weights) {
    if (frames.size() < 2 || frames.size() > 15 || reference >= frames.size() || fitting.size() < 8 ||
        fitting.size() > 4096 || !std::isfinite(config.new_field_radius) || config.new_field_radius < 1e-4 ||
        config.new_field_radius > 2 || !std::isfinite(config.regularization) || config.regularization <= 0 ||
        config.regularization > 1 || config.maximum_iterations == 0 || config.maximum_iterations > 32 ||
        !std::isfinite(config.huber_native_threshold) || config.huber_native_threshold < 0 ||
        config.huber_native_threshold > 1e6 || (!config.refine_local_fields && !config.refine_global_poses))
        throw std::invalid_argument("Invalid coupled deformation configuration/budget");
    if ((!row_weights.empty() && row_weights.size() != fitting.size()) ||
        std::any_of(row_weights.begin(), row_weights.end(),
                    [](double w) { return !std::isfinite(w) || w <= 0 || w > 1; }))
        throw std::invalid_argument("Invalid positive coupled fitting row weights");
    CoupledDeformationRefinement result;
    std::vector<std::vector<Point2d>> locations(frames.size());
    for (const auto &f : frames) {
        if (f.width < 2 || f.height < 2 || f.width > 100000 || f.height > 100000 ||
            !invert_homography(f.pose))
            throw std::invalid_argument("Invalid coupled original frame/pose");
        if (f.prior)
            (void)local_displacement(*f.prior, {.5, .5});
        result.proposed.push_back(f.prior);
        result.proposed_poses.push_back(f.pose);
    }
    const auto note = [&](std::size_t i, Point2d p) {
        if (i >= frames.size() || !finite(p) || p.x < 0 || p.y < 0 || p.x > frames[i].width - 1 ||
            p.y > frames[i].height - 1)
            throw std::invalid_argument("Coupled fitting point is outside original pixels");
        if (i == reference)
            return;
        const auto u = (p.x + .5) / frames[i].width, v = (p.y + .5) / frames[i].height;
        locations[i].push_back({u, v});
    };
    for (const auto &o : fitting) {
        if (o.source == o.target)
            throw std::invalid_argument("Coupled observation is a self edge");
        note(o.source, o.source_point);
        note(o.target, o.target_point);
    }
    const auto pose_unknowns =
        config.refine_global_poses
            ? 8 * std::count_if(locations.begin(), locations.end(), [](const auto &v) { return !v.empty(); })
            : 0;
    std::vector<std::size_t> offsets(frames.size(), std::numeric_limits<std::size_t>::max());
    std::size_t n = 0;
    result.basis_grids.resize(frames.size());
    const auto dictionary = [&](std::size_t f, std::size_t columns,
                                std::size_t rows) -> std::optional<LocalDeformation> {
        auto d = frames[f].prior.value_or(LocalDeformation{});
        if (!frames[f].prior)
            d.radius = config.new_field_radius;
        std::vector<bool> occupied(columns * rows);
        for (auto p : locations[f])
            occupied[std::min(rows - 1, std::size_t(p.y * rows)) * columns +
                     std::min(columns - 1, std::size_t(p.x * columns))] = true;
        for (std::size_t k = 0; k < occupied.size(); ++k)
            if (occupied[k]) {
                const Point2d centre{(k % columns + .5) / columns, (k / columns + .5) / rows};
                if (std::any_of(d.centres.begin(), d.centres.end(),
                                [&](auto p) { return p.x == centre.x && p.y == centre.y; }))
                    continue;
                if (d.centres.size() == 128)
                    return {};
                d.centres.push_back(centre);
                d.coefficients.push_back({0, 0});
            }
        return d;
    };
    for (std::size_t f = 0; f < frames.size(); ++f) {
        if (!config.refine_local_fields || frames[f].field_fixed || locations[f].empty())
            continue;
        std::size_t columns = 32, rows = 24;
        while (true) {
            auto d = dictionary(f, columns, rows);
            if (d) {
                result.proposed[f] = std::move(d);
                result.basis_grids[f] = {columns, rows};
                break;
            }
            if (columns == 1 && rows == 1) {
                result.status = "refused_coupled_basis_budget";
                result.proposed.clear();
                return result;
            }
            columns = (columns + 1) / 2;
            rows = (rows + 1) / 2;
        }
    }
    // The computational budget chooses the dictionary BEFORE any fit/score.
    // Coarsen all active frames together; never favour a frame by its residual.
    while (true) {
        n = 0;
        for (std::size_t f = 0; f < frames.size(); ++f)
            if (config.refine_local_fields && !frames[f].field_fixed && !locations[f].empty())
                n += 2 * result.proposed[f]->centres.size();
        if (n + pose_unknowns <= 768)
            break;
        bool changed = false;
        for (std::size_t f = 0; f < frames.size(); ++f)
            if (config.refine_local_fields && !frames[f].field_fixed && !locations[f].empty()) {
                auto &grid = result.basis_grids[f];
                if (grid[0] == 1 && grid[1] == 1)
                    continue;
                grid = {(grid[0] + 1) / 2, (grid[1] + 1) / 2};
                auto d = dictionary(f, grid[0], grid[1]);
                if (!d) {
                    result.status = "refused_coupled_basis_budget";
                    result.proposed.clear();
                    return result;
                }
                result.proposed[f] = std::move(d);
                changed = true;
            }
        if (!changed) {
            result.status = "refused_coupled_unknown_budget";
            result.proposed.clear();
            return result;
        }
    }
    n = 0;
    for (std::size_t f = 0; f < frames.size(); ++f)
        if (config.refine_local_fields && !frames[f].field_fixed && !locations[f].empty()) {
            if (!certify_local_deformation(*result.proposed[f]))
                throw std::logic_error("Zero-expanded coupled prior lost its certificate");
            offsets[f] = n;
            n += 2 * result.proposed[f]->centres.size();
        }
    std::vector<std::size_t> pose_offsets(frames.size(), std::numeric_limits<std::size_t>::max());
    std::vector<Camera> cameras(frames.size());
    if (config.refine_global_poses)
        for (std::size_t f = 0; f < frames.size(); ++f)
            if (!locations[f].empty()) {
                pose_offsets[f] = n;
                n += 8;
            }
    if (n == 0 || n > 768) {
        result.status = "refused_coupled_unknown_budget";
        result.proposed.clear();
        return result;
    }
    result.unknowns = n;
    const auto baseline = result.proposed;
    std::vector<detail::LocalKernelPrior> priors(frames.size());
    for (std::size_t f = 0; f < frames.size(); ++f)
        if (offsets[f] != std::numeric_limits<std::size_t>::max()) {
            priors[f] = detail::local_kernel_prior(baseline[f]->centres, baseline[f]->radius);
            if (!priors[f].available) {
                result.status = priors[f].status;
                result.proposed.clear();
                return result;
            }
        }
    const auto field = [&](const auto &values, std::size_t i) { return values[i] ? &*values[i] : nullptr; };
    const double normalization = 1 / std::sqrt(2. * frames[reference].width * frames[reference].height);
    const double huber =
        config.huber_native_threshold / std::sqrt(double(frames[reference].width) * frames[reference].height);
    const auto relatives = [&](std::span<const Homography> poses) {
        std::vector<std::array<Homography, 2>> relative;
        for (const auto &o : fitting) {
            const auto source_inverse = invert_homography(poses[o.source]),
                       target_inverse = invert_homography(poses[o.target]);
            if (!source_inverse || !target_inverse)
                throw std::overflow_error("Singular coupled candidate camera");
            const auto forward = multiply_homographies(*target_inverse, poses[o.source]),
                       backward = multiply_homographies(*source_inverse, poses[o.target]);
            if (!forward || !backward)
                throw std::overflow_error("Unbounded coupled relative homography");
            relative.push_back({*forward, *backward});
        }
        return relative;
    };
    struct Direction {
        Point2d predicted;
        std::array<double, 4> source_jacobian, target_jacobian;
        Point2d source_deformed, target_deformed;
    };
    const auto direction = [&](const auto &values, std::size_t from, std::size_t to, Point2d p,
                               const Homography &h) {
        const auto a = evaluate(frames[from], field(values, from), p, h);
        const auto target =
            undeform_image_coordinate(field(values, to), frames[to].width, frames[to].height, a.projected);
        if (!target)
            throw std::overflow_error("Coupled native inverse did not reach its certified tolerance");
        const auto b = inverse_native_jacobian(frames[to], field(values, to), *target);
        std::array<double, 4> product{};
        for (unsigned i = 0; i < 2; ++i)
            for (unsigned j = 0; j < 2; ++j)
                for (unsigned k = 0; k < 2; ++k)
                    product[2 * i + j] += b[2 * i + k] * a.derivative[2 * k + j];
        return Direction{*target, product, b, a.deformed, a.projected};
    };
    const auto score = [&](const auto &values, std::span<const Homography> poses,
                           const std::vector<Camera> &parameters, std::vector<double> *residuals = nullptr) {
        const auto relative = relatives(poses);
        double data = 0, penalty = 0, unweighted = 0, robust_data = 0;
        if (residuals)
            residuals->clear();
        for (std::size_t index = 0; index < fitting.size(); ++index) {
            const auto &o = fitting[index];
            double squared = 0;
            for (unsigned reverse = 0; reverse < 2; ++reverse) {
                const auto from = reverse ? o.target : o.source, to = reverse ? o.source : o.target;
                const auto p = reverse ? o.target_point : o.source_point,
                           q = reverse ? o.source_point : o.target_point;
                const auto measurement = direction(values, from, to, p, relative[index][reverse]);
                const auto mapped = measurement.predicted;
                if (config.refine_global_poses) {
                    (void)camera_differential(frames[from], parameters[from], measurement.source_deformed);
                    (void)camera_differential(frames[to], parameters[to], measurement.target_deformed);
                }
                squared += (mapped.x - q.x) * (mapped.x - q.x) + (mapped.y - q.y) * (mapped.y - q.y);
            }
            const auto error = std::sqrt(squared) * normalization;
            unweighted += error * error;
            if (row_weights.empty())
                data += error * error;
            else
                data += error * error * row_weights[index] * row_weights[index];
            if (huber > 0) {
                const auto loss = error <= huber ? error * error : huber * (2 * error - huber);
                robust_data += row_weights.empty() ? loss : loss * row_weights[index] * row_weights[index];
            }
            if (residuals)
                residuals->push_back(error);
        }
        for (std::size_t f = 0; f < frames.size(); ++f)
            if (offsets[f] != std::numeric_limits<std::size_t>::max())
                for (std::size_t k = 0; k < values[f]->centres.size(); ++k) {
                    const auto count = values[f]->centres.size();
                    Point2d row{};
                    for (std::size_t j = k; j < count; ++j) {
                        const auto a = values[f]->coefficients[j], b = baseline[f]->coefficients[j];
                        const auto weight = priors[f].upper[k * count + j];
                        row.x += weight * (a.x - b.x);
                        row.y += weight * (a.y - b.y);
                    }
                    penalty += row.x * row.x + row.y * row.y;
                }
        if (config.refine_global_poses)
            for (const auto &camera : parameters)
                for (auto value : camera)
                    penalty += value * value;
        if (!std::isfinite(data + penalty))
            throw std::overflow_error("Unbounded coupled fitting objective");
        if (huber == 0)
            robust_data = data;
        return std::array<double, 4>{data, robust_data + config.regularization * penalty, unweighted,
                                     robust_data};
    };
    const auto initial = score(result.proposed, result.proposed_poses, cameras);
    result.initial_squared_error = initial[0];
    result.initial_objective = initial[1];
    result.initial_unweighted_squared_error = initial[2];
    result.initial_robust_data_loss = initial[3];
    auto current = initial;
    result.optimization_status = "refused_iteration_budget";
    for (std::size_t iteration = 0; iteration < config.maximum_iterations; ++iteration) {
        result.sweeps = iteration + 1;
        bool sweep_accepted = false;
        std::vector<bool> frozen(frames.size());
        std::vector<bool> frozen_poses(frames.size());
        for (std::size_t block = 0; block < (config.refine_global_poses ? 2 : 1) * frames.size(); ++block) {
            const auto relative = relatives(result.proposed_poses);
            ++result.linear_solves;
            std::vector<double> r(n * n), right(n), row(n);
            const auto root = std::sqrt(config.regularization);
            for (std::size_t f = 0; f < frames.size(); ++f)
                if (pose_offsets[f] != std::numeric_limits<std::size_t>::max())
                    for (std::size_t k = 0; k < 8; ++k) {
                        const auto i = pose_offsets[f] + k;
                        r[i * n + i] = root;
                        right[i] = frozen_poses[f] ? 0 : -root * cameras[f][k];
                    }
            for (std::size_t f = 0; f < frames.size(); ++f)
                if (offsets[f] != std::numeric_limits<std::size_t>::max())
                    for (std::size_t k = 0; k < result.proposed[f]->centres.size(); ++k) {
                        const auto i = offsets[f] + 2 * k;
                        const auto count = result.proposed[f]->centres.size();
                        for (std::size_t j = k; j < count; ++j) {
                            const auto weight = root * priors[f].upper[k * count + j];
                            r[i * n + offsets[f] + 2 * j] = weight;
                            r[(i + 1) * n + offsets[f] + 2 * j + 1] = weight;
                            if (!frozen[f]) {
                                right[i] -= weight * (result.proposed[f]->coefficients[j].x -
                                                      baseline[f]->coefficients[j].x);
                                right[i + 1] -= weight * (result.proposed[f]->coefficients[j].y -
                                                          baseline[f]->coefficients[j].y);
                            }
                        }
                    }
            const auto append = [&](double value) {
                for (std::size_t k = 0; k < n; ++k) {
                    if (row[k] == 0)
                        continue;
                    const auto norm = std::hypot(r[k * n + k], row[k]), c = r[k * n + k] / norm,
                               s = row[k] / norm;
                    for (std::size_t j = k; j < n; ++j) {
                        const auto a = r[k * n + j], b = row[j];
                        r[k * n + j] = c * a + s * b;
                        row[j] = -s * a + c * b;
                    }
                    const auto old = right[k];
                    right[k] = c * old + s * value;
                    value = -s * old + c * value;
                }
            };
            for (std::size_t index = 0; index < fitting.size(); ++index) {
                const auto &o = fitting[index];
                const std::array<Direction, 2> measured{
                    direction(result.proposed, o.source, o.target, o.source_point, relative[index][0]),
                    direction(result.proposed, o.target, o.source, o.target_point, relative[index][1])};
                double robust_multiplier = 1;
                if (huber > 0) {
                    const auto a = measured[0].predicted, b = measured[1].predicted;
                    const auto error =
                        normalization *
                        std::sqrt(std::pow(a.x - o.target_point.x, 2) + std::pow(a.y - o.target_point.y, 2) +
                                  std::pow(b.x - o.source_point.x, 2) + std::pow(b.y - o.source_point.y, 2));
                    if (error > huber)
                        robust_multiplier = std::sqrt(huber / error);
                }
                for (unsigned reverse = 0; reverse < 2; ++reverse) {
                    const auto from = reverse ? o.target : o.source, to = reverse ? o.source : o.target;
                    const auto p = reverse ? o.target_point : o.source_point,
                               q = reverse ? o.source_point : o.target_point;
                    const auto &mapped = measured[reverse];
                    std::array<CameraDifferential, 2> camera_geometry{};
                    if (config.refine_global_poses) {
                        camera_geometry[0] =
                            camera_differential(frames[from], cameras[from], mapped.source_deformed);
                        camera_geometry[1] =
                            camera_differential(frames[to], cameras[to], mapped.target_deformed);
                    }
                    for (unsigned channel = 0; channel < 2; ++channel) {
                        std::fill(row.begin(), row.end(), 0);
                        const auto put = [&](std::size_t f, Point2d point,
                                             const std::array<double, 4> &jacobian, double sign) {
                            if (offsets[f] == std::numeric_limits<std::size_t>::max() || frozen[f])
                                return;
                            const auto &d = *result.proposed[f];
                            const Point2d unit{(point.x + .5) / frames[f].width,
                                               (point.y + .5) / frames[f].height};
                            for (std::size_t k = 0; k < d.centres.size(); ++k) {
                                const auto w = kernel(
                                    std::hypot(unit.x - d.centres[k].x, unit.y - d.centres[k].y) / d.radius);
                                row[offsets[f] + 2 * k] +=
                                    sign * w * jacobian[channel * 2] * frames[f].width * normalization;
                                row[offsets[f] + 2 * k + 1] +=
                                    sign * w * jacobian[channel * 2 + 1] * frames[f].height * normalization;
                            }
                        };
                        put(from, p, mapped.source_jacobian, 1);
                        put(to, mapped.predicted, mapped.target_jacobian, -1);
                        const auto put_camera = [&](std::size_t f, const CameraDifferential &c,
                                                    const std::array<double, 4> &jacobian, double sign) {
                            if (pose_offsets[f] == std::numeric_limits<std::size_t>::max() || frozen_poses[f])
                                return;
                            std::array<double, 4> chain{};
                            for (unsigned i = 0; i < 2; ++i)
                                for (unsigned j = 0; j < 2; ++j)
                                    for (unsigned k = 0; k < 2; ++k)
                                        chain[2 * i + j] +=
                                            jacobian[2 * i + k] * c.inverse_jacobian[2 * k + j];
                            for (unsigned k = 0; k < 8; ++k)
                                row[pose_offsets[f] + k] += sign * normalization *
                                                            (chain[2 * channel] * c.parameters[0][k] +
                                                             chain[2 * channel + 1] * c.parameters[1][k]);
                        };
                        if (config.refine_global_poses) {
                            put_camera(from, camera_geometry[0], mapped.source_jacobian, 1);
                            put_camera(to, camera_geometry[1], mapped.target_jacobian, -1);
                        }
                        auto rhs =
                            normalization * (channel ? q.y - mapped.predicted.y : q.x - mapped.predicted.x);
                        if (!row_weights.empty()) {
                            for (auto &value : row)
                                value *= row_weights[index];
                            rhs *= row_weights[index];
                        }
                        if (robust_multiplier != 1) {
                            for (auto &value : row)
                                value *= robust_multiplier;
                            rhs *= robust_multiplier;
                        }
                        append(rhs);
                    }
                }
            }
            std::vector<double> delta(n);
            for (std::size_t i = n; i-- > 0;) {
                auto value = right[i];
                for (std::size_t j = i + 1; j < n; ++j)
                    value -= r[i * n + j] * delta[j];
                delta[i] = value / r[i * n + i];
                if (!std::isfinite(delta[i]))
                    throw std::overflow_error("Nonfinite coupled QR update");
            }
            bool accepted = false;
            std::vector<bool> uncertified(frames.size());
            std::vector<bool> uncertified_poses(frames.size());
            for (unsigned trial = 0; trial <= 10; ++trial) {
                const auto amount = std::ldexp(1., -int(trial));
                auto candidate = result.proposed;
                auto candidate_cameras = cameras;
                auto candidate_poses = result.proposed_poses;
                bool certified = true;
                for (std::size_t f = 0; f < frames.size(); ++f)
                    if (offsets[f] != std::numeric_limits<std::size_t>::max()) {
                        for (std::size_t k = 0; k < candidate[f]->centres.size(); ++k) {
                            candidate[f]->coefficients[k].x += amount * delta[offsets[f] + 2 * k];
                            candidate[f]->coefficients[k].y += amount * delta[offsets[f] + 2 * k + 1];
                        }
                        const bool valid = certify_local_deformation(*candidate[f]);
                        certified &= valid;
                        if (trial == 0 && !valid)
                            uncertified[f] = true;
                    }
                for (std::size_t f = 0; f < frames.size(); ++f)
                    if (pose_offsets[f] != std::numeric_limits<std::size_t>::max()) {
                        for (std::size_t k = 0; k < 8; ++k)
                            candidate_cameras[f][k] += amount * delta[pose_offsets[f] + k];
                        const auto pose = camera_pose(frames[f], candidate_cameras[f], field(candidate, f));
                        if (!pose) {
                            certified = false;
                            if (trial == 0)
                                uncertified_poses[f] = true;
                        } else
                            candidate_poses[f] = *pose;
                    }
                if (block == 0 && trial == 0) {
                    result.last_joint_unproved_coefficients.assign(frames.size(), {});
                    for (std::size_t f = 0; f < frames.size(); ++f)
                        if (candidate[f])
                            result.last_joint_unproved_coefficients[f] = candidate[f]->coefficients;
                }
                if (!certified)
                    continue;
                std::array<double, 4> next{};
                try {
                    next = score(candidate, candidate_poses, candidate_cameras);
                } catch (const std::overflow_error &) {
                    continue;
                }
                if (!(next[1] < current[1]))
                    continue;
                double maximum_bound = 0;
                for (const auto &d : candidate)
                    if (d)
                        maximum_bound = std::max(maximum_bound, d->lipschitz_bound);
                std::uint16_t frozen_mask = 0;
                std::uint16_t frozen_pose_mask = 0;
                for (std::size_t f = 0; f < frozen.size(); ++f)
                    if (frozen[f])
                        frozen_mask |= std::uint16_t(1U << f);
                for (std::size_t f = 0; f < frozen_poses.size(); ++f)
                    if (frozen_poses[f])
                        frozen_pose_mask |= std::uint16_t(1U << f);
                result.steps.push_back(
                    {amount, next[0], next[1], maximum_bound, iteration, frozen_mask, frozen_pose_mask});
                result.proposed = std::move(candidate);
                result.proposed_poses = std::move(candidate_poses);
                cameras = std::move(candidate_cameras);
                current = next;
                accepted = true;
                ++result.iterations;
                break;
            }
            sweep_accepted |= accepted;
            bool added_constraint = false, free_variables = false;
            for (std::size_t f = 0; f < frames.size(); ++f) {
                if (uncertified[f] && !frozen[f]) {
                    frozen[f] = true;
                    added_constraint = true;
                }
                if (uncertified_poses[f] && !frozen_poses[f]) {
                    frozen_poses[f] = true;
                    added_constraint = true;
                }
                free_variables |= offsets[f] != std::numeric_limits<std::size_t>::max() && !frozen[f];
                free_variables |=
                    pose_offsets[f] != std::numeric_limits<std::size_t>::max() && !frozen_poses[f];
            }
            if (!added_constraint || !free_variables)
                break;
        }
        if (!sweep_accepted) {
            result.optimization_status = "no_certified_training_descent";
            break;
        }
    }
    const auto final = score(result.proposed, result.proposed_poses, cameras, &result.fitting_residuals);
    result.final_squared_error = final[0];
    result.final_objective = final[1];
    result.final_unweighted_squared_error = final[2];
    result.final_robust_data_loss = final[3];
    result.available = result.iterations > 0;
    result.status =
        result.available ? "certified_coupled_training_proposal" : "refused_no_certified_training_descent";
    return result;
}
} // namespace panorama
