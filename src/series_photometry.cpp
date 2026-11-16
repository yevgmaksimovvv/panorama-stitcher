#include "panorama/detail/colour_correspondences.hpp"
#include "panorama/series_photometry.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
namespace panorama {
namespace {
using Colour = std::array<float, 3>;
constexpr std::array<double, 3> luminance{.2126, .7152, .0722};
double quantile(std::vector<double> values, double probability) {
    if (values.empty())
        return -1;
    std::sort(values.begin(), values.end());
    return values[std::size_t(probability * (values.size() - 1))];
}
struct LinearImage {
    std::size_t width = 0, height = 0;
    std::vector<Colour> pixels;
    std::span<const std::uint8_t> codes;
};
std::optional<Colour> sample(const LinearImage &image, Point2d point) {
    if (!std::isfinite(point.x) || !std::isfinite(point.y) || point.x < 0 || point.y < 0 ||
        point.x > image.width - 1 || point.y > image.height - 1)
        return {};
    const auto x = std::size_t(point.x);
    const auto y = std::size_t(point.y);
    const auto xx = std::min(x + 1, image.width - 1);
    const auto yy = std::min(y + 1, image.height - 1);
    Colour value;
    for (std::size_t c = 0; c < 3; ++c)
        value[c] = float(std::lerp(std::lerp(double(image.pixels[y * image.width + x][c]),
                                             double(image.pixels[y * image.width + xx][c]), point.x - x),
                                   std::lerp(double(image.pixels[yy * image.width + x][c]),
                                             double(image.pixels[yy * image.width + xx][c]), point.x - x),
                                   point.y - y));
    return value;
}
std::uint64_t key(const RgbImage &image) { return rgb8_fingerprint(image); }
bool finite_pose(const Homography &h, const RgbImage &image) {
    double sign = 0;
    for (auto p :
         {Point2d{0, 0}, Point2d{double(image.width - 1), 0},
          Point2d{double(image.width - 1), double(image.height - 1)}, Point2d{0, double(image.height - 1)}}) {
        const auto q = project(h, p);
        const double z = h[6] * p.x + h[7] * p.y + h[8];
        if (!q || (sign && sign * z <= 0) || std::abs(q->x) > 200000 || std::abs(q->y) > 200000)
            return false;
        sign = z;
    }
    return true;
}
void observe(SeriesColourEdge &edge, const LinearImage &source, const LinearImage &target,
             const Homography &target_to_source, std::size_t step, std::size_t radius,
             const std::array<float, 256> &quantization, bool joint_rgb_clipping,
             const LocalDeformation *source_field, const LocalDeformation *target_field,
             const ForwardSourceMesh *source_mesh,const ForwardSourceMesh *target_mesh,
             std::size_t previous_step = 0) {
    edge.grid_step = step;
    const auto mapped_point = [&](Point2d native_target) -> std::optional<Point2d> {
        if(source_mesh && target_mesh) return map_source_mesh_pair(*target_mesh,*source_mesh,native_target);
        if (!source_field && !target_field)
            return project(target_to_source, native_target); // Preserve legacy samples exactly.
        const auto prepared =
            deform_image_coordinate(target_field, target.width, target.height, native_target);
        const auto mapped = project(target_to_source, prepared);
        if (!mapped)
            throw std::runtime_error("Deformed photometry crosses a projective pole");
        const auto original = undeform_image_coordinate(source_field, source.width, source.height, *mapped);
        if (!original)
            throw std::runtime_error("Deformed photometry inverse exhausted; evidence is unknown");
        return original;
    };
    const auto coordinate = [step](std::size_t start, std::size_t extent) {
        if (step < 32)
            return start; // Preserve the ordinary fine-grid observation cohort.
        const auto end = std::min(extent, start + step);
        const auto first_block = (start + 31) / 32 * 32;
        const auto blocks = end > first_block ? (end - first_block) / 32 : 0;
        // One complete native 32px block inside this coarse cell. Rotate the
        // chosen block with cell ordinal, so 64/128px grids cannot lock onto
        // one train/validation phase. Partial border cells remain explicit.
        return blocks ? first_block + 32 * ((start / step) % blocks) + 16 : start;
    };
    for (std::size_t row = 0; row < target.height; row += step)
        for (std::size_t column = 0; column < target.width; column += step) {
            if (previous_step && row % previous_step == 0 && column % previous_step == 0)
                continue; // Already observed on the coarser nested grid.
            const auto x = coordinate(column, target.width);
            const auto y = coordinate(row, target.height);
            const bool validation = (x / 32 + y / 32) % 4 == 0;
            SeriesColourAttempt attempt{{double(x), double(y)}, validation, "outside_source"};
            const auto p = mapped_point(attempt.target);
            const auto raw = p ? sample(source, *p) : std::nullopt;
            if (!raw) {
                edge.attempts.push_back(attempt);
                continue;
            }
            if (x < radius || y < radius || x + radius >= target.width || y + radius >= target.height) {
                attempt.status = "image_border";
                edge.attempts.push_back(attempt);
                continue;
            }
            if ((x - radius) / 32 != x / 32 || (x + radius) / 32 != x / 32 || (y - radius) / 32 != y / 32 ||
                (y + radius) / 32 != y / 32) {
                attempt.status = "validation_block_boundary";
                edge.attempts.push_back(attempt);
                continue;
            }
            std::array<double, 3> a{}, b{};
            bool measured = true;
            std::array<bool, 3> valid{true, true, true};
            for (std::size_t yy = y - radius; yy <= y + radius && measured; ++yy)
                for (std::size_t xx = x - radius; xx <= x + radius; ++xx) {
                    const auto q = mapped_point({double(xx), double(yy)});
                    const auto colour = q ? sample(source, *q) : std::nullopt;
                    if (!colour) {
                        measured = false;
                        attempt.status = "incomplete_common_patch";
                        break;
                    }
                    const auto &other = target.pixels[yy * target.width + xx];
                    for (std::size_t c = 0; c < 3; ++c) {
                        if ((*colour)[c] < .01 || (*colour)[c] > .99 || other[c] < .01 || other[c] > .99) {
                            valid[c] = false;
                            if (joint_rgb_clipping) {
                                measured = false;
                                attempt.status = "clipped_patch";
                                break;
                            }
                        }
                        a[c] += (*colour)[c];
                        b[c] += other[c];
                    }
                    if (!measured)
                        break;
                }
            if (measured) {
                SeriesColourObservation point;
                point.valid_channels = 0;
                for (std::size_t c = 0; c < 3; ++c)
                    if (valid[c])
                        point.valid_channels |= std::uint8_t(1U << c);
                if (!point.valid_channels) {
                    attempt.status = "clipped_patch";
                    edge.attempts.push_back(attempt);
                    continue;
                }
                point.source = *p;
                point.target = attempt.target;
                point.source_raw = *raw;
                point.target_raw = target.pixels[y * target.width + x];
                point.validation = validation;
                const auto sx = std::size_t(std::llround(p->x));
                const auto sy = std::size_t(std::llround(p->y));
                const double area = (2 * radius + 1) * (2 * radius + 1);
                for (std::size_t c = 0; c < 3; ++c) {
                    point.source_mean[c] = float(a[c] / area);
                    point.target_mean[c] = float(b[c] / area);
                    point.source_native_quantization[c] =
                        quantization[source.codes[3 * (sy * source.width + sx) + c]];
                    point.target_native_quantization[c] =
                        quantization[target.codes[3 * (y * target.width + x) + c]];
                }
                edge.observations.push_back(point);
                attempt.status = point.valid_channels == 7 ? "measured_mean" : "measured_partial_channels";
            }
            edge.attempts.push_back(attempt);
        }
}
bool solve_spd(std::vector<double> matrix, std::vector<double> rhs, std::vector<double> &solution) {
    const auto n = rhs.size();
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j <= i; ++j) {
            double value = matrix[i * n + j];
            for (std::size_t k = 0; k < j; ++k)
                value -= matrix[i * n + k] * matrix[j * n + k];
            if (i == j) {
                if (!std::isfinite(value) || value <= 1e-16)
                    return false;
                matrix[i * n + j] = std::sqrt(value);
            } else
                matrix[i * n + j] = value / matrix[j * n + j];
        }
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < i; ++j)
            rhs[i] -= matrix[i * n + j] * rhs[j];
        rhs[i] /= matrix[i * n + i];
    }
    solution.resize(n);
    for (std::size_t i = n; i-- > 0;) {
        double value = rhs[i];
        for (std::size_t j = i + 1; j < n; ++j)
            value -= matrix[j * n + i] * solution[j];
        solution[i] = value / matrix[i * n + i];
        if (!std::isfinite(solution[i]))
            return false;
    }
    return true;
}
std::optional<std::vector<double>> graph_fit(const SeriesPhotometry &state,
                                             std::span<const std::size_t> order,
                                             std::span<const std::size_t> ranks, std::size_t channel,
                                             const std::vector<double> *gains, std::size_t iterations,
                                             bool matched_information = false) {
    const auto n = order.size() - 1;
    std::vector<double> values(order.size());
    for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
        std::vector<double> matrix(n * n), rhs(n);
        for (const auto &edge : state.edges)
            if (edge.eligible) {
                const auto &fit = edge.channels[channel];
                const auto a = edge.source;
                const auto b = edge.target;
                if (matched_information && !edge.matched_information_log_ratio)
                    return {};
                const double delta = matched_information ? *edge.matched_information_log_ratio
                                     : gains             ? fit.bias * (*gains)[b]
                                                         : std::log(fit.gain);
                const double residual = values[a] - values[b] - delta;
                const double limit = gains ? .01 : .05;
                const double weight = std::abs(residual) > limit ? limit / std::abs(residual) : 1;
                const auto i = ranks[a];
                const auto j = ranks[b];
                if (i) {
                    matrix[(i - 1) * n + i - 1] += weight;
                    rhs[i - 1] += weight * delta;
                }
                if (j) {
                    matrix[(j - 1) * n + j - 1] += weight;
                    rhs[j - 1] -= weight * delta;
                }
                if (i && j) {
                    matrix[(i - 1) * n + j - 1] -= weight;
                    matrix[(j - 1) * n + i - 1] -= weight;
                }
            }
        std::vector<double> proposal;
        if (!solve_spd(std::move(matrix), std::move(rhs), proposal))
            return {};
        for (std::size_t i = 0; i < n; ++i)
            values[order[i + 1]] = proposal[i];
    }
    return values;
}
void reason(SeriesPhotometry &out, std::string_view value) {
    if (std::find(out.reasons.begin(), out.reasons.end(), value) == out.reasons.end())
        out.reasons.push_back(value);
}
} // namespace
void validate_series_photometry_config(const SeriesPhotometryConfig &c) {
    (void)radiometry::fit_relation({}, c.fit);
    if (c.grid_step < 4 || c.grid_step > 64 || c.patch_radius < 1 || c.patch_radius > 4 ||
        c.maximum_samples_per_edge < 256 || c.maximum_samples_per_edge > 64000 ||
        c.maximum_total_attempts < c.maximum_samples_per_edge || c.maximum_total_attempts > 1000000 ||
        c.graph_iterations < 1 || c.graph_iterations > 16 || !std::isfinite(c.maximum_map_gain) ||
        c.maximum_map_gain < 1 || c.maximum_map_gain > 128 ||
        !std::isfinite(c.maximum_introduced_clipping_fraction) ||
        c.maximum_introduced_clipping_fraction < 0 || c.maximum_introduced_clipping_fraction > .5 ||
        !std::isfinite(c.maximum_reference_clipped_fraction) || c.maximum_reference_clipped_fraction < 0 ||
        c.maximum_reference_clipped_fraction > .5 || !std::isfinite(c.minimum_reference_snr) ||
        c.minimum_reference_snr < 1)
        throw std::invalid_argument("Invalid series photometry budget/configuration");
    if (c.sampling_geometry != SeriesPhotometryGeometry::series_poses &&
        c.sampling_geometry != SeriesPhotometryGeometry::direct_pairs)
        throw std::invalid_argument("Invalid photometry sampling geometry mode");
}
SeriesPhotometry estimate_series_photometry(std::span<const RgbImage> images,
                                            const SeriesPipelineResult &geometry,
                                            const SeriesPhotometryConfig &config,
                                            std::span<const std::optional<LocalDeformation>> deformations,
                                            std::span<const ForwardSourceMesh> meshes) {
    validate_series_photometry_config(config);
    const auto n = images.size();
    if (n < 5 || n > 15 || geometry.initial.frames.size() != n ||
        geometry.initial.edges.size() != n * (n - 1) / 2)
        throw std::invalid_argument("Series photometry requires complete matching 5..15-frame geometry");
    if (!deformations.empty() && deformations.size() != n)
        throw std::invalid_argument("Photometry deformation slots differ from original images");
    const bool deformed =
        std::any_of(deformations.begin(), deformations.end(), [](const auto &d) { return d.has_value(); });
    if(!meshes.empty()) {
        if(meshes.size()!=n || deformed || config.sampling_geometry!=SeriesPhotometryGeometry::series_poses)
            throw std::invalid_argument("Photometry mesh slots/policy differ");
        for(std::size_t f=0;f<n;++f)
            if(!meshes[f].certificate().injective || meshes[f].width()!=images[f].width || meshes[f].height()!=images[f].height)
                throw std::invalid_argument("Photometry mesh has no matching whole-source certificate");
    }
    if (deformed && config.sampling_geometry != SeriesPhotometryGeometry::series_poses)
        throw std::invalid_argument(
            "Global-chart deformations cannot modify independently fitted direct-pair geometry");
    for (const auto &d : deformations)
        if (d)
            (void)local_displacement(*d, {.5, .5});
    std::size_t total = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const auto area = checked_area(images[i].width, images[i].height);
        if (images[i].width < 2 || images[i].height < 2 || area > 8000000 || total + area > 32000000 ||
            images[i].pixels.size() != 3 * area || geometry.initial.frames[i].width != images[i].width ||
            geometry.initial.frames[i].height != images[i].height)
            throw std::invalid_argument("Series photometry image buffer/budget differs from geometry");
        total += area;
    }
    SeriesPhotometry out;
    out.sampling_geometry = !meshes.empty()? "mesh_series_poses":deformed ? "deformed_series_poses"
                            : config.sampling_geometry == SeriesPhotometryGeometry::series_poses
                                ? "series_poses"
                                : "direct_pairs";
    if (deformed)
        out.source_deformations.assign(deformations.begin(), deformations.end());
    out.source_meshes.assign(meshes.begin(),meshes.end());
    out.clipping_policy = config.joint_rgb_clipping ? "rgb_joint" : "per_channel";
    out.correspondence_policy =
        config.require_native_correspondences ? "native_adaptive_geometry" : "fixed_warp_overlap";
    out.correspondence_descriptor = !config.require_native_correspondences ? "none"
        : config.match_colour_window_means ? "colour_window_means_v1" : "pixel_values";
    out.correspondence_window_radius = config.require_native_correspondences && config.match_colour_window_means
        ? config.patch_radius : 0;
    out.cohort_selection = !config.require_native_correspondences ? "none"
        : config.training_colour_consistency ? "training_colour_consistency_v2" : "geometry_only_v1";
    out.frames.resize(n);
    if (!geometry.geometry_supported || !geometry.initial.graph.accepted) {
        out.status = "refused_geometry_not_supported";
        out.reasons.push_back("geometry_not_supported");
        return out;
    }
    if (geometry.diagnostic_poses.size() != n ||
        geometry.protected_edges.size() != geometry.initial.edges.size())
        throw std::invalid_argument("Malformed supported geometry supplied to photometry");
    out.sampling_poses = geometry.diagnostic_poses;
    std::vector<Homography> inverse;
    std::vector<LinearImage> linear;
    std::array<float, 256> lut, quantization;
    for (std::size_t i = 0; i < 256; ++i)
        lut[i] = float(srgb_to_linear(i / 255.));
    for (std::size_t i = 0; i < 256; ++i) {
        const auto code = std::clamp<std::size_t>(i, 1, 254);
        quantization[i] = float((srgb_to_linear((code + 1) / 255.) - srgb_to_linear((code - 1) / 255.)) /
                                (2 * std::sqrt(12.)));
    }
    for (std::size_t i = 0; i < n; ++i) {
        const auto inv = invert_homography(geometry.diagnostic_poses[i]);
        if (!inv || !finite_pose(geometry.diagnostic_poses[i], images[i])) {
            out.status = "refused_geometry_footprint";
            out.reasons.push_back("unsupported_geometry_footprint");
            return out;
        }
        inverse.push_back(*inv);
        LinearImage cache{images[i].width, images[i].height,
                          std::vector<Colour>(images[i].width * images[i].height), images[i].pixels};
        for (std::size_t j = 0; j < cache.pixels.size(); ++j) {
            bool clipped = false;
            for (std::size_t c = 0; c < 3; ++c) {
                const auto byte = images[i].pixels[3 * j + c];
                cache.pixels[j][c] = lut[byte];
                clipped |= byte >= 250;
            }
            out.frames[i].native_clipped += clipped;
        }
        linear.push_back(std::move(cache));
        out.frames[i].native_measured = true;
        out.frames[i].stable_key = key(images[i]);
    }
    std::vector<std::size_t> order(n), ranks(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
        if (out.frames[a].stable_key != out.frames[b].stable_key)
            return out.frames[a].stable_key < out.frames[b].stable_key;
        if (images[a].width != images[b].width)
            return images[a].width < images[b].width;
        if (images[a].height != images[b].height)
            return images[a].height < images[b].height;
        return images[a].pixels < images[b].pixels;
    });
    for (std::size_t i = 0; i < n; ++i)
        ranks[order[i]] = i;
    out.canonical_anchor = order.front();
    std::vector<std::uint8_t> seen(n * n);
    for (std::size_t e = 0; e < geometry.initial.edges.size(); ++e) {
        const auto &original = geometry.initial.edges[e];
        auto a = original.source;
        auto b = original.target;
        if (a >= n || b >= n || a == b || geometry.protected_edges[e] > 1 || seen[a * n + b] ||
            seen[b * n + a])
            throw std::invalid_argument("Malformed or duplicated geometry edge");
        seen[a * n + b] = 1;
        if (ranks[a] < ranks[b])
            std::swap(a, b);
        SeriesColourEdge edge;
        edge.geometric_edge = e;
        edge.source = a;
        edge.target = b;
        edge.status = geometry.protected_edges[e] ? "pending" : "unavailable_geometry_edge";
        out.edges.push_back(std::move(edge));
    }
    std::sort(out.edges.begin(), out.edges.end(), [&](const auto &a, const auto &b) {
        return std::array{ranks[a.target], ranks[a.source]} < std::array{ranks[b.target], ranks[b.source]};
    });
    const auto allowance = std::min(config.maximum_samples_per_edge,
                                    config.maximum_total_attempts / geometry.initial.edges.size());
    for (auto &edge : out.edges) {
        if (edge.status != "pending")
            continue;
        const auto &target = linear[edge.target];
        std::size_t step = config.grid_step;
        while (((target.width + step - 1) / step) * ((target.height + step - 1) / step) > allowance)
            step *= 2;
        if (step > config.grid_step &&
            std::find(out.warnings.begin(), out.warnings.end(),
                      "sampling_grid_coarsened_by_explicit_budget") == out.warnings.end())
            out.warnings.push_back("sampling_grid_coarsened_by_explicit_budget");
        if (step >= 32 && std::find(out.warnings.begin(), out.warnings.end(),
                                    "coarse_grid_uses_stratified_native_block_centres") == out.warnings.end())
            out.warnings.push_back("coarse_grid_uses_stratified_native_block_centres");
        auto transform = multiply_homographies(inverse[edge.source], geometry.diagnostic_poses[edge.target]);
        if (config.sampling_geometry == SeriesPhotometryGeometry::direct_pairs) {
            const auto &native = geometry.initial.edges[edge.geometric_edge];
            if (!native.mandatory_pair_gates_passed || !native.model ||
                !finite_pose(*native.model, images[native.source]))
                throw std::invalid_argument(
                    "Protected colour pair lacks independently supported direct geometry");
            transform = edge.target == native.source ? native.model : invert_homography(*native.model);
        }
        if (!transform)
            throw std::invalid_argument("Invalid relative photometry pose");
        edge.sampling_model = transform;
        observe(edge, linear[edge.source], target, *transform, step, config.patch_radius, quantization,
                config.joint_rgb_clipping,
                deformed && deformations[edge.source] ? &*deformations[edge.source] : nullptr,
                deformed && deformations[edge.target] ? &*deformations[edge.target] : nullptr,
                meshes.empty()?nullptr:&meshes[edge.source],meshes.empty()?nullptr:&meshes[edge.target]);
        if (config.refine_sparse_training) {
            const auto required = config.require_native_correspondences && config.training_colour_consistency
                ? std::max((4 * config.fit.minimum_training + 2) / 3, 4 * config.fit.minimum_validation)
                : config.fit.minimum_training;
            while (step > 4 && step < 32 && step % 2 == 0) {
                std::array<std::size_t, 3> training{};
                for (const auto &point : edge.observations)
                    if (!point.validation)
                        for (std::size_t c = 0; c < 3; ++c)
                            training[c] += bool(point.valid_channels & (1U << c));
                const auto finer = step / 2;
                const auto work = ((target.width + finer - 1) / finer) * ((target.height + finer - 1) / finer);
                if (*std::min_element(training.begin(), training.end()) >= required || work > allowance)
                    break;
                observe(edge, linear[edge.source], target, *transform, finer, config.patch_radius, quantization,
                    config.joint_rgb_clipping,
                    deformed && deformations[edge.source] ? &*deformations[edge.source] : nullptr,
                    deformed && deformations[edge.target] ? &*deformations[edge.target] : nullptr,
                    meshes.empty()?nullptr:&meshes[edge.source], meshes.empty()?nullptr:&meshes[edge.target], step);
                step = finer;
                if (std::find(out.warnings.begin(), out.warnings.end(), "sampling_grid_refined_for_sparse_training") == out.warnings.end())
                    out.warnings.push_back("sampling_grid_refined_for_sparse_training");
            }
        }
        out.attempts += edge.attempts.size();
        if (config.require_native_correspondences) {
            std::vector<Point2d> queries;
            for (auto &point : edge.observations) {
                queries.push_back(point.target);
                point.geometry_channels = 0;
            }
            NativeImageGeometryConfig gates;
            if (config.match_colour_window_means) {
                gates.sampling = NativePatchSampling::common_footprint;
                gates.descriptor = NativePatchDescriptor::colour_window_means;
                gates.colour_window_radius = config.patch_radius;
            }
            for (std::size_t channel = 0; channel < 3; ++channel) {
                auto &evidence = edge.correspondence_geometry[channel];
                for (std::size_t start = 0; start < queries.size(); start += 4096) {
                    const auto cohort=std::span<const Point2d>(queries).subspan(start,std::min<std::size_t>(4096,queries.size()-start));
                    auto measured = meshes.empty()?measure_native_pair_points(
                        images[edge.target], images[edge.source], *transform,
                        cohort,
                        gates, deformed && deformations[edge.target] ? &*deformations[edge.target] : nullptr,
                        deformed && deformations[edge.source] ? &*deformations[edge.source] : nullptr,
                        channel):measure_native_mapped_points(images[edge.target],images[edge.source],cohort,
                            [&](Point2d p){return map_source_mesh_pair(meshes[edge.target],meshes[edge.source],p);},
                            [&](Point2d p){return map_source_mesh_pair(meshes[edge.source],meshes[edge.target],p);},gates,channel,
                            config.match_colour_window_means ? transform : std::nullopt);
                    for (std::size_t j = 0; j < measured.size(); ++j) {
                        auto &p = measured[j];
                        p.cell = start + j;
                        p.source = edge.target;
                        p.target = edge.source;
                    }
                    evidence.insert(evidence.end(), measured.begin(), measured.end());
                }
            }
            std::array<bool, 3> complete_colour{};
            if (config.training_colour_consistency) {
                edge.training_colour_proposals = detail::training_colour_consistency(edge, config.fit);
                for (std::size_t channel = 0; channel < 3; ++channel)
                    complete_colour[channel] = edge.training_colour_proposals[channel].supported;
            }
            detail::qualify_native_colour_cohort(edge, complete_colour);
        }
        edge.eligible = true;
        for (std::size_t channel = 0; channel < 3; ++channel) {
            std::vector<radiometry::Sample> samples, raw;
            for (const auto &point : edge.observations) {
                const bool valid = point.valid_channels & point.geometry_channels & (1U << channel);
                samples.push_back({valid ? point.source_mean[channel] : 0,
                                   valid ? point.target_mean[channel] : 0, point.validation});
                raw.push_back({valid ? point.source_raw[channel] : 0, valid ? point.target_raw[channel] : 0,
                               point.validation});
            }
            edge.channels[channel] = radiometry::fit_relation(samples, config.fit);
            edge.raw_channels[channel] = radiometry::fit_relation(raw, config.fit);
            const auto &fit = edge.channels[channel];
            edge.eligible &= fit.supported;
            edge.critical_conflict |= fit.reason == "weak_validation_correlation" ||
                                      fit.reason == "contradictory_validation_residual" ||
                                      fit.reason == "unsupported_gain";
        }
        edge.status = edge.eligible            ? "supported_pair_relationship"
                      : edge.critical_conflict ? "critical_pair_photometric_conflict"
                                               : "unavailable_pair_evidence";
        if (edge.critical_conflict)
            reason(out, "protected_edge_has_contradictory_photometry");
    }
    std::vector<std::uint8_t> connected(n);
    connected[order.front()] = 1;
    for (std::size_t iteration = 0; iteration < n; ++iteration)
        for (const auto &edge : out.edges)
            if (edge.eligible && (connected[edge.source] || connected[edge.target]))
                connected[edge.source] = connected[edge.target] = 1;
    if (std::count(connected.begin(), connected.end(), 1) != int(n))
        reason(out, "photometric_graph_disconnected_or_unknown");
    if (!out.reasons.empty()) {
        out.status = "refused_photometric_evidence";
        return out;
    }
    std::vector<SeriesColourMap> canonical(n);
    for (std::size_t channel = 0; channel < 3; ++channel) {
        const auto logs = graph_fit(out, order, ranks, channel, nullptr, config.graph_iterations);
        if (!logs || std::any_of(logs->begin(), logs->end(), [](double v) { return std::abs(v) > 100; })) {
            reason(out, "singular_or_unbounded_log_gain_graph");
            break;
        }
        std::vector<double> gains(n);
        for (std::size_t i = 0; i < n; ++i)
            canonical[i].gain[channel] = gains[i] = std::exp((*logs)[i]);
        const auto offsets = graph_fit(out, order, ranks, channel, &gains, config.graph_iterations);
        if (!offsets) {
            reason(out, "singular_offset_graph");
            break;
        }
        for (std::size_t i = 0; i < n; ++i)
            canonical[i].bias[channel] = (*offsets)[i];
    }
    if (!out.reasons.empty()) {
        out.status = "refused_joint_graph_fit";
        return out;
    }
    for (auto &edge : out.edges)
        if (edge.eligible) {
            edge.joint_validated = true;
            double sigma_a = 0, sigma_b = 0, range_a = 0, range_b = 0, native_a = 0, native_b = 0;
            for (std::size_t channel = 0; channel < 3; ++channel) {
                const auto &fit = edge.channels[channel];
                const double gain =
                    canonical[edge.source].gain[channel] / canonical[edge.target].gain[channel];
                const double bias =
                    (canonical[edge.source].bias[channel] - canonical[edge.target].bias[channel]) /
                    canonical[edge.target].gain[channel];
                std::vector<double> errors;
                for (const auto &point : edge.observations)
                    if (point.validation &&
                        (point.valid_channels & point.geometry_channels & (1U << channel))) {
                        double error =
                            std::abs(gain * point.source_mean[channel] + bias - point.target_mean[channel]);
                        if (!fit.fitted_source_to_target)
                            error /= gain;
                        errors.push_back(error);
                    }
                edge.joint_validation_median[channel] = quantile(errors, .5);
                edge.joint_validation_p95[channel] = quantile(errors, .95);
                edge.joint_validated &=
                    errors.size() >= config.fit.minimum_validation &&
                    edge.joint_validation_median[channel] <= fit.validation_median_limit + 1e-12 &&
                    edge.joint_validation_p95[channel] <= fit.validation_p95_limit + 1e-12;
                double variance_a = 0, variance_b = 0;
                std::size_t native_count = 0;
                for (const auto &point : edge.observations)
                    if (!point.validation &&
                        (point.valid_channels & point.geometry_channels & (1U << channel))) {
                        variance_a += double(point.source_native_quantization[channel]) *
                                      point.source_native_quantization[channel];
                        variance_b += double(point.target_native_quantization[channel]) *
                                      point.target_native_quantization[channel];
                        ++native_count;
                    }
                const double native_sigma_a = native_count ? std::sqrt(variance_a / native_count) : 0;
                const double native_sigma_b = native_count ? std::sqrt(variance_b / native_count) : 0;
                sigma_a += luminance[channel] * canonical[edge.source].gain[channel] * native_sigma_a;
                sigma_b += luminance[channel] * canonical[edge.target].gain[channel] * native_sigma_b;
                range_a += luminance[channel] * fit.source_range;
                range_b += luminance[channel] * fit.target_range;
                native_a += luminance[channel] * native_sigma_a;
                native_b += luminance[channel] * native_sigma_b;
            }
            auto &a = out.frames[edge.source];
            auto &b = out.frames[edge.target];
            if (sigma_a > 0 && sigma_b > 0)
                edge.matched_information_log_ratio = std::log(sigma_a / sigma_b);
            else
                reason(out, "native_information_comparison_unavailable");
            a.canonical_quantization_sigma = std::max(a.canonical_quantization_sigma, sigma_a);
            b.canonical_quantization_sigma = std::max(b.canonical_quantization_sigma, sigma_b);
            const double snr_a = native_a > 0 ? range_a / native_a : -1;
            const double snr_b = native_b > 0 ? range_b / native_b : -1;
            a.minimum_evidence_snr = a.measurements ? std::min(a.minimum_evidence_snr, snr_a) : snr_a;
            b.minimum_evidence_snr = b.measurements ? std::min(b.minimum_evidence_snr, snr_b) : snr_b;
            const auto count =
                std::count_if(edge.observations.begin(), edge.observations.end(),
                              [](const auto &p) { return bool(p.valid_channels & p.geometry_channels); });
            a.measurements += count;
            b.measurements += count;
            if (!edge.joint_validated)
                reason(out, "joint_maps_fail_individual_edge_holdout");
        }
    if (!out.reasons.empty()) {
        out.status = "refused_joint_photometric_consistency";
        return out;
    }
    const auto information = graph_fit(out, order, ranks, 0, nullptr, config.graph_iterations, true);
    if (!information) {
        out.status = "refused_reference_information_graph";
        out.reasons.push_back("reference_information_graph_not_identifiable");
        return out;
    }
    const auto minimum_information = *std::min_element(information->begin(), information->end());
    for (std::size_t i = 0; i < n; ++i) {
        out.frames[i].matched_information_penalty = std::exp((*information)[i] - minimum_information);
        if (!std::isfinite(out.frames[i].matched_information_penalty)) {
            out.status = "refused_unbounded_reference_information";
            out.reasons.push_back("reference_information_scale_unbounded");
            return out;
        }
    }
    std::optional<std::size_t> best;
    std::vector<std::vector<SeriesColourMap>> candidates;
    for (auto anchor : order) {
        SeriesColourReference candidate;
        candidate.frame = anchor;
        candidate.information_proxy = out.frames[anchor].canonical_quantization_sigma;
        candidate.matched_information_penalty = out.frames[anchor].matched_information_penalty;
        candidate.admissible = out.frames[anchor].measurements >= 32 && candidate.information_proxy > 0 &&
                               out.frames[anchor].minimum_evidence_snr >= config.minimum_reference_snr &&
                               double(out.frames[anchor].native_clipped) / linear[anchor].pixels.size() <=
                                   config.maximum_reference_clipped_fraction;
        candidate.maximum_introduced_fraction = 0;
        std::vector<SeriesColourMap> maps(n);
        for (std::size_t i = 0; i < n; ++i) {
            bool bounded = true;
            for (std::size_t channel = 0; channel < 3; ++channel) {
                maps[i].gain[channel] = canonical[i].gain[channel] / canonical[anchor].gain[channel];
                maps[i].bias[channel] = (canonical[i].bias[channel] - canonical[anchor].bias[channel]) /
                                        canonical[anchor].gain[channel];
                bounded &= std::isfinite(maps[i].gain[channel]) && std::isfinite(maps[i].bias[channel]) &&
                           maps[i].gain[channel] >= 1 / config.maximum_map_gain &&
                           maps[i].gain[channel] <= config.maximum_map_gain &&
                           std::abs(maps[i].bias[channel]) <= 16;
            }
            std::size_t clipped = 0;
            if (bounded)
                for (const auto &pixel : linear[i].pixels) {
                    bool introduced = false;
                    for (std::size_t channel = 0; channel < 3; ++channel) {
                        const double raw = pixel[channel];
                        const double value = maps[i].gain[channel] * raw + maps[i].bias[channel];
                        introduced |= (value < -1e-12 && raw > 0) || (value > 1 + 1e-12 && raw < .995);
                    }
                    clipped += introduced;
                }
            else
                clipped = linear[i].pixels.size();
            candidate.introduced_clipping.push_back(clipped);
            const double fraction = double(clipped) / linear[i].pixels.size();
            candidate.maximum_introduced_fraction = std::max(candidate.maximum_introduced_fraction, fraction);
            candidate.admissible &= bounded && fraction <= config.maximum_introduced_clipping_fraction;
        }
        candidate.status =
            candidate.admissible ? "admissible_original_frame_gauge" : "rejected_reference_quality_or_maps";
        out.reference_candidates.push_back(std::move(candidate));
        candidates.push_back(std::move(maps));
    }
    double minimum_information_proxy = std::numeric_limits<double>::infinity();
    for (const auto &candidate : out.reference_candidates)
        if (candidate.admissible)
            minimum_information_proxy =
                std::min(minimum_information_proxy, candidate.matched_information_penalty);
    for (std::size_t i = 0; i < out.reference_candidates.size(); ++i) {
        const auto &candidate = out.reference_candidates[i];
        if (candidate.admissible &&
            candidate.matched_information_penalty <= 1.01 * minimum_information_proxy &&
            (!best || candidate.maximum_introduced_fraction <
                          out.reference_candidates[*best].maximum_introduced_fraction))
            best = i;
    }
    if (!best) {
        out.status = "refused_no_adequate_original_reference";
        out.reasons.push_back("no_reference_satisfies_individual_frame_safeguards");
        return out;
    }
    out.reference = out.reference_candidates[*best].frame;
    for (std::size_t i = 0; i < n; ++i) {
        out.frames[i].map = candidates[*best][i];
        out.frames[i].introduced_clipping = out.reference_candidates[*best].introduced_clipping[i];
    }
    out.supported = true;
    out.status = "joint_photometry_supported_with_warnings";
    out.warnings.insert(out.warnings.end(),
                        {"conditional_patch_mean_validation_not_pixel_geometry_or_heldout_scene_calibration",
                         "reference_information_proxy_uses_quantization_not_measured_sensor_noise",
                         "unique_region_colour_and_multiframe_seams_not_certified"});
    if (std::any_of(out.frames.begin(), out.frames.end(),
                    [](const auto &f) { return f.introduced_clipping > 0; }))
        out.warnings.push_back("introduced_clipping_is_recorded_per_original_frame");
    if (config.sampling_geometry == SeriesPhotometryGeometry::direct_pairs)
        out.warnings.push_back("direct_pair_colour_calibration_does_not_certify_final_global_overlap");
    return out;
}
bool series_photometry_geometry_matches(const SeriesPhotometry &result, std::span<const Homography> poses,
                                        std::span<const std::optional<LocalDeformation>> deformations,
                                        std::span<const ForwardSourceMesh> meshes) {
    if (!deformations.empty() && deformations.size() != poses.size())
        return false;
    const auto active = [](const auto &fields) {
        return std::any_of(fields.begin(), fields.end(), [](const auto &d) { return d.has_value(); });
    };
    // Analytical fixtures may supply known maps without measured observations.
    // They must not authorize an unmeasured nonlinear calibration.
    if(meshes.size()!=result.source_meshes.size()) return false;
    for(std::size_t f=0;f<meshes.size();++f)
        if(!same_source_mesh(meshes[f],result.source_meshes[f])) return false;
    if (result.sampling_poses.empty())
        return result.source_deformations.empty() && !active(deformations) && meshes.empty();
    if ((result.sampling_geometry != "series_poses" && result.sampling_geometry != "deformed_series_poses" && result.sampling_geometry!="mesh_series_poses") ||
        result.sampling_poses.size() != poses.size() || result.frames.size() != poses.size() ||
        (!result.source_deformations.empty() && result.source_deformations.size() != poses.size()))
        return false;
    for (std::size_t i = 0; i < poses.size(); ++i) {
        for (std::size_t k = 0; k < 9; ++k)
            if (!std::isfinite(poses[i][k]) || poses[i][k] != result.sampling_poses[i][k])
                return false;
        const auto *a = result.source_deformations.empty() || !result.source_deformations[i]
                            ? nullptr
                            : &*result.source_deformations[i];
        const auto *b = deformations.empty() || !deformations[i] ? nullptr : &*deformations[i];
        if (bool(a) != bool(b))
            return false;
        if (!a)
            continue;
        try {
            (void)local_displacement(*a, {.5, .5});
            (void)local_displacement(*b, {.5, .5});
        } catch (const std::exception &) {
            return false;
        }
        if (a->radius != b->radius || a->centres.size() != b->centres.size())
            return false;
        for (std::size_t k = 0; k < a->centres.size(); ++k)
            if (a->centres[k].x != b->centres[k].x || a->centres[k].y != b->centres[k].y ||
                a->coefficients[k].x != b->coefficients[k].x || a->coefficients[k].y != b->coefficients[k].y)
                return false;
    }
    return true;
}
std::vector<SeriesColourMap> supported_series_colour_maps(const SeriesPhotometry &result) {
    if (!result.supported || !result.reasons.empty() || result.frames.size() < 5 ||
        result.frames.size() > 15 || result.reference >= result.frames.size())
        throw std::logic_error("Refused photometry cannot publish colour maps");
    std::vector<SeriesColourMap> maps;
    for (const auto &frame : result.frames) {
        if (!frame.native_measured || frame.measurements < 32 || !(frame.canonical_quantization_sigma > 0))
            throw std::logic_error("Unmeasured photometric frame cannot publish colour maps");
        for (std::size_t c = 0; c < 3; ++c)
            if (!std::isfinite(frame.map.gain[c]) || !std::isfinite(frame.map.bias[c]) ||
                frame.map.gain[c] <= 0 || frame.map.gain[c] > 128 || std::abs(frame.map.bias[c]) > 16)
                throw std::logic_error("Invalid accepted photometric map");
        maps.push_back(frame.map);
    }
    if (maps[result.reference].gain != std::array<double, 3>{1, 1, 1} ||
        maps[result.reference].bias != std::array<double, 3>{0, 0, 0})
        throw std::logic_error("Photometric reference must preserve its original RGB");
    return maps;
}
std::vector<SeriesColourMap> series_render_colour_maps(const SeriesPhotometry &result,
                                                       SeriesColourPolicy policy) {
    if (policy == SeriesColourPolicy::validated_only)
        return supported_series_colour_maps(result);
    if (policy != SeriesColourPolicy::original_colours_for_review || result.frames.size() < 5 ||
        result.frames.size() > 15 ||
        (result.sampling_geometry != "series_poses" && result.sampling_geometry != "deformed_series_poses") ||
        !result.attempts)
        throw std::logic_error("Original-colour review needs complete active photometric measurements");
    for (const auto &frame : result.frames)
        if (!frame.native_measured)
            throw std::logic_error("Original-colour review lost a bound source identity");
    return std::vector<SeriesColourMap>(result.frames.size());
}
} // namespace panorama
