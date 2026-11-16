#include "panorama/series_area_borders.hpp"
#include "panorama/native_border_reconstruction.hpp"
#include "panorama/native_projective_source.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace panorama {
namespace {
void require(bool v, const char *m) {
    if (!v)
        throw std::invalid_argument(m);
}
} // namespace
SeriesAreaBorderReview review_series_area_borders(std::span<const RgbImage> images,
                                                  const SeriesComposition &base,
                                                  const SeriesPhotometry &photo, double threshold,
                                                  std::size_t cache_budget,
                                                  const SeriesAreaProgress &progress) {
    SeriesAreaBorderReview out;
    out.threshold = threshold;
    require(std::isfinite(threshold) && threshold >= 0 && threshold <= 1 && cache_budget &&
                cache_budget <= 64'000'000,
            "Invalid series area reconstruction threshold or work budget");
    if (!base.completed) {
        out.status = "refused_area_incomplete_baseline";
        return out;
    }
    if (base.surface.kind != SeriesSurfaceKind::planar) {
        out.status = "refused_area_nonplanar_chart";
        return out;
    }
    if (!base.blends.empty()) {
        out.status = "refused_area_feathered_baseline";
        return out;
    }
    const auto n = images.size();
    auto area = checked_area(base.panorama.width, base.panorama.height);
    require(std::abs(double(base.origin_x)) <= 1e9 && std::abs(double(base.origin_y)) <= 1e9,
            "Area baseline origin exceeds the certified source coordinate domain");
    const auto notify = [&](std::string_view stage, std::size_t done, std::size_t total) {
        if (progress)
            progress(stage, done, total);
    };
    const bool mesh_model = !base.source_meshes.empty();
    require(n >= 5 && n <= 15 && area && area <= 8'000'000 &&
                (!mesh_model || base.source_meshes.size() == n) && base.source_index.size() == area &&
                base.linear_rgb.size() == area && photo.frames.size() == n &&
                (base.source_deformations.empty() || base.source_deformations.size() == n),
            "Incomplete source-bound area review context");
    if (std::any_of(base.source_deformations.begin(), base.source_deformations.end(),
                    [](const auto &field) { return field.has_value(); })) {
        out.status = "refused_area_local_field_requires_native_mesh";
        return out;
    }
    if (!mesh_model && base.source_poses.empty()) {
        out.status = "refused_area_missing_owned_source_model";
        return out;
    }
    require(base.source_poses.empty() || base.source_poses.size() == n,
            "Area review owned global pose slots differ");
    if (area > cache_budget / n) {
        out.status = "refused_area_source_canvas_work_budget";
        return out;
    }
    const auto policy = base.original_colours_for_review ? SeriesColourPolicy::original_colours_for_review
                                                         : SeriesColourPolicy::validated_only;
    const auto maps = series_render_colour_maps(photo, policy);
    if (!base.original_colours_for_review)
        require(series_photometry_geometry_matches(photo,
                                                   base.source_poses.empty()
                                                       ? std::span<const Homography>(photo.sampling_poses)
                                                       : std::span<const Homography>(base.source_poses),
                                                   base.source_deformations, base.source_meshes),
                "Area review colour calibration is stale for these actual source models");
    std::vector<NativeProjectiveSource> projective;
    std::vector<ForwardSourceMesh> footprints;
    for (std::size_t f = 0; f < n; ++f) {
        const auto &im = images[f];
        require((!mesh_model || (im.width == base.source_meshes[f].width() &&
                                 im.height == base.source_meshes[f].height())) &&
                    im.pixels.size() == 3 * checked_area(im.width, im.height) &&
                    rgb8_fingerprint(im) == photo.frames[f].stable_key,
                "Area review original RGB identity differs from calibration");
        out.original_fingerprints.push_back(rgb8_fingerprint(im));
        if (mesh_model)
            footprints.push_back(base.source_meshes[f]);
        else {
            projective.emplace_back(im.width, im.height, base.source_poses[f]);
            footprints.push_back(projective.back().coverage_only_footprint());
        }
    }
    out.width = base.panorama.width;
    out.height = base.panorama.height;
    out.frames = n;
    out.origin_x = base.origin_x;
    out.origin_y = base.origin_y;
    out.primary = base.source_index;
    out.colour_maps = maps;
    out.source_meshes = base.source_meshes;
    out.source_kind = mesh_model ? SeriesAreaSourceKind::native_mesh : SeriesAreaSourceKind::homography;
    if (!mesh_model)
        out.source_homographies = base.source_poses;
    const auto native_point = [&](std::size_t f, Point2d world) {
        return mesh_model ? source_mesh_original_coordinate(base.source_meshes[f], world, 256)
                          : projective[f].reference_to_original(world);
    };
    std::array<double, 256> lookup{};
    for (unsigned i = 0; i < 256; ++i)
        lookup[i] = srgb_to_linear(i / 255.);
    const auto point = [&](std::size_t f, Point2d world) -> std::optional<std::array<double, 3>> {
        const auto p = native_point(f, world);
        if (!p)
            return {};
        auto value = reconstruct_native_border(images[f], p->x, p->y, lookup,
                                               NativeBorderReconstruction::constant_edge)
                         .linear_rgb;
        for (unsigned c = 0; c < 3; ++c)
            value[c] = maps[f].gain[c] * value[c] + maps[f].bias[c];
        return value;
    };
    std::vector<std::uint8_t> observed(area);
    std::vector<std::uint16_t> bits(area);
    std::unordered_map<std::size_t, const SeriesBlendPixel *> blended;
    for (const auto &b : base.convex_handoffs) {
        require(b.pixel < area && base.source_index[b.pixel] != 255 && !blended.contains(b.pixel),
                "Invalid area baseline convex pixel");
        double sum = 0;
        for (std::size_t f = 0; f < b.weights.size(); ++f) {
            require(std::isfinite(b.weights[f]) && b.weights[f] >= 0 && b.weights[f] <= 1 &&
                        (f < n || b.weights[f] == 0),
                    "Invalid area baseline convex weight");
            sum += b.weights[f];
        }
        require(std::abs(sum - 1) < 1e-5, "Area baseline convex weights are not normalized");
        blended.emplace(b.pixel, &b);
    }
    for (std::size_t p = 0; p < area; ++p)
        if (base.source_index[p] != 255) {
            const auto primary = base.source_index[p];
            require(primary < n, "Invalid area baseline primary source");
            observed[p] = 1;
            ++out.original_covered;
            const Point2d world{double(base.origin_x) + p % out.width, double(base.origin_y) + p / out.width};
            std::array<double, 3> expected{};
            const auto found = blended.find(p);
            if (found == blended.end()) {
                const auto value = point(primary, world);
                require(value.has_value(), "Area baseline primary has no acquired point");
                expected = *value;
                bits[p] = std::uint16_t(1U << primary);
            } else
                for (std::size_t f = 0; f < n; ++f)
                    if (found->second->weights[f] > 0) {
                        const auto value = point(f, world);
                        require(value.has_value(), "Area baseline mixture has no acquired point");
                        bits[p] |= std::uint16_t(1U << f);
                        for (unsigned c = 0; c < 3; ++c)
                            expected[c] += found->second->weights[f] * (*value)[c];
                    }
            for (unsigned c = 0; c < 3; ++c) {
                require(std::isfinite(base.linear_rgb[p][c]), "Nonfinite area baseline RGB");
                out.maximum_baseline_rgb_error =
                    std::max(out.maximum_baseline_rgb_error, std::abs(expected[c] - base.linear_rgb[p][c]));
                ++out.baseline_rgb_channels_checked;
            }
        }
    notify("baseline_rgb", area, area);
    require(out.maximum_baseline_rgb_error <= 2e-6,
            "Area review baseline RGB is stale for its original sources");
    // Preserve the baseline rectangle, extending it only when the actual
    // acquired mesh vertices escape its OUTER pixel-box boundaries.
    auto left = base.origin_x, top = base.origin_y, right = left + static_cast<long long>(out.width),
         bottom = top + static_cast<long long>(out.height);
    for (const auto &mesh : footprints)
        for (auto v : mesh.vertices()) {
            if (v.x < double(left) - .5)
                left -= static_cast<long long>(std::floor(double(left) - .5 - v.x)) + 1;
            if (v.y < double(top) - .5)
                top -= static_cast<long long>(std::floor(double(top) - .5 - v.y)) + 1;
            if (v.x > double(right) - .5)
                right += static_cast<long long>(std::floor(v.x - (double(right) - .5))) + 1;
            if (v.y > double(bottom) - .5)
                bottom += static_cast<long long>(std::floor(v.y - (double(bottom) - .5))) + 1;
        }
    const auto width = std::size_t(right - left), height = std::size_t(bottom - top);
    if (!width || !height || width > 8'000'000 / height || width * height > cache_budget / n) {
        out.status = "refused_complete_area_canvas_work_budget";
        return out;
    }
    auto baseline_rgb = base.linear_rgb;
    if (left != base.origin_x || top != base.origin_y || width != out.width || height != out.height) {
        std::vector<std::uint8_t> next_primary(width * height, 255), next_observed(width * height);
        std::vector<std::uint16_t> next_bits(width * height);
        std::vector<std::array<float, 3>> next_rgb(width * height);
        for (std::size_t p = 0; p < area; ++p) {
            const auto q = (std::size_t(base.origin_y - top) + p / out.width) * width +
                           std::size_t(base.origin_x - left) + p % out.width;
            next_primary[q] = out.primary[p];
            next_observed[q] = observed[p];
            next_bits[q] = bits[p];
            next_rgb[q] = baseline_rgb[p];
        }
        out.primary = std::move(next_primary);
        observed = std::move(next_observed);
        bits = std::move(next_bits);
        baseline_rgb = std::move(next_rgb);
    }
    out.width = width;
    out.height = height;
    out.origin_x = left;
    out.origin_y = top;
    area = width * height;
    const auto point_observed = observed;
    const NativeAreaRegion region{double(left), double(top), width, height};
    out.acquired_coverage = rasterize_native_coverage_union(footprints, region);
    notify("coverage_union", area, area);
    std::vector<std::vector<double>> source_coverage;
    for (std::size_t f = 0; f < n; ++f) {
        source_coverage.push_back(
            rasterize_native_coverage_union(std::span<const ForwardSourceMesh>(&footprints[f], 1), region)
                .coverage);
        notify("source_coverage", f + 1, n);
    }
    out.reconstruction.rgb = baseline_rgb;
    out.reconstruction.changed.resize(area);
    out.reconstruction.contributors = bits;
    out.area_only.resize(area);
    out.risk.resize(area);
    for (std::size_t p = 0; p < area; ++p) {
        require(!point_observed[p] || out.acquired_coverage.coverage[p] > 0,
                "Acquired union lost an observed baseline centre");
        if (out.acquired_coverage.coverage[p] <= 0)
            continue;
        observed[p] = 1;
        if (!point_observed[p]) {
            out.area_only[p] = 1;
            ++out.area_only_pixels_added;
            out.reconstruction.changed[p] = 1;
        } else
            out.reconstruction.changed[p] = source_coverage[out.primary[p]][p] < 1 - 1e-9;
        out.reconstruction.changed_pixels += out.reconstruction.changed[p];
    }
    // A partial acquired view can cross a pixel boundary while missing the
    // neighbouring pixel's CENTRE. Keep the comparison operator observable:
    // promote that neighbour to area sampling using GEOMETRY ONLY. No RGB or
    // mismatch selects this closure, and no source-centre observation is forged.
    std::vector<std::size_t> closure;
    for (std::size_t p = 0; p < area; ++p)
        if (out.reconstruction.changed[p])
            closure.push_back(p);
    const auto area_views = [&](std::size_t p) {
        std::uint16_t mask = 0;
        for (std::size_t f = 0; f < n; ++f)
            if (source_coverage[f][p] > 0)
                mask |= std::uint16_t(1U << f);
        return mask;
    };
    struct PointViews {
        std::uint16_t queried = 0, inside = 0;
    };
    std::unordered_map<std::size_t, PointViews> point_views;
    for (std::size_t k = 0; k < closure.size(); ++k) {
        const auto p = closure[k];
        const auto mask = area_views(p);
        for (auto q : {p % width ? p - 1 : area, p % width + 1 < width ? p + 1 : area,
                       p >= width ? p - width : area, p + width < area ? p + width : area}) {
            if (q == area || !observed[q] || out.reconstruction.changed[q])
                continue;
            const auto common = std::uint16_t(mask & area_views(q));
            if (!common)
                continue;
            auto &cache = point_views[q];
            bool point_observable = false;
            for (std::size_t f = 0; f < n; ++f)
                if (common & (1U << f)) {
                    if (!(cache.queried & (1U << f))) {
                        cache.queried |= std::uint16_t(1U << f);
                        if (native_point(
                                f, {double(out.origin_x) + q % width, double(out.origin_y) + q / width}))
                            cache.inside |= std::uint16_t(1U << f);
                    }
                    if (cache.inside & (1U << f)) {
                        point_observable = true;
                        break;
                    }
                }
            if (!point_observable) {
                out.reconstruction.changed[q] = 1;
                ++out.reconstruction.changed_pixels;
                ++out.operator_closure_pixels_added;
                closure.push_back(q);
            }
        }
    }
    notify("geometry_operator_closure", out.operator_closure_pixels_added, area);
    const auto &changed = out.reconstruction.changed;
    std::vector<NativeAreaFragment> fragments;
    for (std::size_t f = 0; f < n; ++f) {
        require(fragments.size() < 1'000'000, "Native fragment allocation work budget exhausted");
        auto next = mesh_model ? collect_native_area_fragments(images[f], base.source_meshes[f], region,
                                                               changed, f, {}, 1'000'000 - fragments.size())
                               : collect_native_area_fragments(images[f], projective[f], region, changed, f,
                                                               {}, 1'000'000 - fragments.size());
        fragments.insert(fragments.end(), std::make_move_iterator(next.begin()),
                         std::make_move_iterator(next.end()));
        notify("native_fragments", f + 1, n);
    }
    out.native_fragments = fragments.size();
    std::sort(fragments.begin(), fragments.end(), [](const auto &a, const auto &b) {
        return std::array{a.pixel, a.source, a.native_pixel} < std::array{b.pixel, b.source, b.native_pixel};
    });
    std::vector<std::size_t> source_order(n);
    std::iota(source_order.begin(), source_order.end(), 0);
    std::sort(source_order.begin(), source_order.end(), [&](auto a, auto b) {
        if (photo.frames[a].stable_key != photo.frames[b].stable_key)
            return photo.frames[a].stable_key < photo.frames[b].stable_key;
        return a < b;
    });
    const auto absent = std::numeric_limits<std::uint32_t>::max();
    std::vector<std::uint32_t> fusion_index(area, absent);
    std::vector<NativeFragmentFusion> fusions;
    std::vector<std::uint16_t> preferred_bits = bits;
    auto preferred = baseline_rgb;
    std::size_t offset = 0, completed = 0;
    for (std::size_t p = 0; p < area; ++p)
        if (changed[p]) {
            while (offset < fragments.size() && fragments[offset].pixel < p)
                ++offset;
            const auto first = offset;
            while (offset < fragments.size() && fragments[offset].pixel == p)
                ++offset;
            require(first < offset, "Acquired output area has no native source fragments");
            if (out.primary[p] == 255) {
                for (auto f : source_order)
                    if (std::any_of(fragments.begin() + std::ptrdiff_t(first),
                                    fragments.begin() + std::ptrdiff_t(offset),
                                    [&](const auto &piece) { return piece.source == f; })) {
                        out.primary[p] = std::uint8_t(f);
                        break;
                    }
            }
            auto priority = source_order;
            const auto it = std::find(priority.begin(), priority.end(), out.primary[p]);
            require(it != priority.end(), "Acquired area has no primary source identity");
            std::rotate(priority.begin(), it, it + 1);
            auto fusion = integrate_native_area_fragments(
                std::span<const NativeAreaFragment>(fragments).subspan(first, offset - first), maps,
                priority);
            require(fusion.coverage > 0, "Native fragments lost positive acquired union area");
            out.maximum_area_partition_error =
                std::max(out.maximum_area_partition_error,
                         std::abs(fusion.coverage - out.acquired_coverage.coverage[p]));
            require(out.maximum_area_partition_error < 2e-8,
                    "Native fragment partition contradicts acquired union geometry");
            out.acquired_coverage.coverage[p] = fusion.coverage;
            out.fusion_segment_pairs += fusion.segment_pairs;
            out.fusion_vertical_segments += fusion.vertical_segments;
            require(out.fusion_segment_pairs <= 128'000'000 && out.fusion_vertical_segments <= 64'000'000,
                    "Native fragment fusion work budget exhausted");
            if (fusion.overlap_area > 0) {
                out.overlap.push_back({p, fusion.overlap_area, fusion.overlap_disagreement_integral,
                                       fusion.maximum_overlap_disagreement});
                out.maximum_overlap_disagreement =
                    std::max(out.maximum_overlap_disagreement, fusion.maximum_overlap_disagreement);
                if (fusion.maximum_overlap_disagreement > threshold)
                    out.risk[p] |= 4;
            }
            preferred_bits[p] = 0;
            out.reconstruction.contributors[p] = 0;
            for (std::size_t f = 0; f < n; ++f) {
                if (fusion.preferred_source_mass[f] > 0)
                    preferred_bits[p] |= std::uint16_t(1U << f);
                if (fusion.uniform_source_mass[f] > 0)
                    out.reconstruction.contributors[p] |= std::uint16_t(1U << f);
                if (fusion.available_source_mass[f] > 0) {
                    out.area_samples.push_back(
                        {p, f, fusion.available_source_mass[f], fusion.available_raw_integrals[f]});
                    out.ownership.push_back({p, f, fusion.preferred_source_mass[f],
                                             fusion.uniform_source_mass[f], fusion.preferred_raw_integrals[f],
                                             fusion.uniform_raw_integrals[f]});
                }
            }
            require(out.area_samples.size() <= 2'000'000, "Native area provenance work budget exhausted");
            for (unsigned c = 0; c < 3; ++c) {
                preferred[p][c] = float(fusion.preferred_integral[c] / fusion.coverage);
                out.reconstruction.rgb[p][c] = float(fusion.uniform_integral[c] / fusion.coverage);
            }
            fusion_index[p] = std::uint32_t(fusions.size());
            fusions.push_back(std::move(fusion));
            if (++completed % 512 == 0)
                notify("fragment_fusion", completed, out.reconstruction.changed_pixels);
        }
    notify("fragment_fusion", completed, out.reconstruction.changed_pixels);
    long double union_area = 0;
    out.acquired_coverage.covered_pixels = 0;
    out.acquired_coverage.fractional_pixels = 0;
    for (auto value : out.acquired_coverage.coverage) {
        union_area += value;
        out.acquired_coverage.covered_pixels += value > 0;
        out.acquired_coverage.fractional_pixels += value > 0 && value < 1;
    }
    out.acquired_coverage.acquired_union_area = double(union_area);
    std::vector<NativeAreaFragment>().swap(fragments);
    std::vector<std::vector<double>>().swap(source_coverage);
    const auto sample = [&](std::size_t f, std::size_t p) -> std::optional<std::array<double, 3>> {
        if (!changed[p])
            return point(f, {double(out.origin_x) + p % out.width, double(out.origin_y) + p / out.width});
        const auto &fusion = fusions[fusion_index[p]];
        if (!fusion.available_source_mass[f])
            return {};
        // Native support must cover the SAME aperture as the rendered mean.
        // A small corner of that aperture is not a full native observation.
        const auto alpha = out.acquired_coverage.coverage[p], mass = fusion.available_source_mass[f];
        const auto roundoff =
            128 * std::numeric_limits<double>::epsilon() * (fusion.fragment_count + 1) * (alpha + mass);
        if (std::abs(alpha - mass) > roundoff)
            return {};
        std::array<double, 3> value{};
        for (unsigned c = 0; c < 3; ++c)
            value[c] =
                maps[f].gain[c] * fusion.available_raw_integrals[f][c] / fusion.available_source_mass[f] +
                maps[f].bias[c];
        return value;
    };
    const NativeAreaContrast contrast = [&](std::size_t p, std::size_t q,
                                            bool pure) -> std::optional<std::array<double, 3>> {
        const auto contributors = [&](std::size_t at) {
            return pure && changed[at] ? preferred_bits[at] : out.reconstruction.contributors[at];
        };
        bool known = false;
        std::array<double, 3> native{};
        for (std::size_t f = 0; f < n; ++f)
            if ((contributors(p) | contributors(q)) & (1U << f)) {
                const auto a = sample(f, p), b = sample(f, q);
                if (a && b) {
                    known = true;
                    for (unsigned c = 0; c < 3; ++c)
                        native[c] = std::max(native[c], std::abs((*a)[c] - (*b)[c]));
                }
            }
        if (known)
            return native;
        // Variation is nonnegative. Zero is a conservative lower bound, NOT a
        // measured zero gradient. Use this proof only if the preferred output
        // already has a small absolute jump; do not flatten a larger unknown.
        double jump = 0;
        for (unsigned c = 0; c < 3; ++c)
            jump = std::max(jump, std::abs(double(preferred[p][c]) - preferred[q][c]));
        return jump <= threshold ? std::optional{std::array<double, 3>{}} : std::nullopt;
    };
    out.preference = guard_native_area_preference(out.width, out.height, observed, changed, preferred,
                                                  out.reconstruction.rgb, contrast, threshold);
    out.completed = true;
    if (!out.preference.feasible) {
        out.reconstruction.rgb = preferred;
        out.selected_primary_weights.assign(out.preference.primary_weights.size(), 1);
    } else {
        out.reconstruction.rgb = std::move(out.preference.rgb);
        out.selected_primary_weights = out.preference.primary_weights;
    }
    out.review_available = true;
    out.reconstruction.maximum_change = 0;
    for (std::size_t p = 0; p < area; ++p)
        if (changed[p]) {
            if (out.selected_primary_weights[out.preference.component[p]] == 1)
                out.reconstruction.contributors[p] = preferred_bits[p];
            for (unsigned c = 0; c < 3; ++c)
                if (point_observed[p])
                    out.reconstruction.maximum_change =
                        std::max(out.reconstruction.maximum_change,
                                 std::abs(double(out.reconstruction.rgb[p][c]) - baseline_rgb[p][c]));
        }
    for (std::size_t p = 0; p < area; ++p)
        if (observed[p])
            for (auto q : {p % out.width + 1 < out.width ? p + 1 : area,
                           p + out.width < area ? p + out.width : area}) {
                if (q == area || !observed[q] ||
                    (!changed[p] && !changed[q] &&
                     out.reconstruction.contributors[p] == out.reconstruction.contributors[q] &&
                     std::has_single_bit(out.reconstruction.contributors[p])))
                    continue;
                SeriesAreaEdge edge;
                edge.first = p;
                edge.second = q;
                for (std::size_t f = 0; f < n; ++f)
                    if ((out.reconstruction.contributors[p] | out.reconstruction.contributors[q]) &
                        (1U << f)) {
                        const auto a = sample(f, p), b = sample(f, q);
                        if (a && b) {
                            edge.known = true;
                            for (unsigned c = 0; c < 3; ++c)
                                edge.native_contrast[c] =
                                    std::max(edge.native_contrast[c], std::abs((*a)[c] - (*b)[c]));
                        }
                    }
                if (!edge.known && !changed[p] && !changed[q]) {
                    const Point2d a{double(out.origin_x) + p % out.width,
                                    double(out.origin_y) + p / out.width},
                        b{double(out.origin_x) + q % out.width, double(out.origin_y) + q / out.width};
                    const auto bridge = measure_subpixel_bridge(
                        a, b,
                        [&](Point2d at) -> std::optional<std::array<float, 3>> {
                            const auto v = point(out.primary[p], at);
                            if (!v)
                                return {};
                            return std::array<float, 3>{float((*v)[0]), float((*v)[1]), float((*v)[2])};
                        },
                        [&](Point2d at) -> std::optional<std::array<float, 3>> {
                            const auto v = point(out.primary[q], at);
                            if (!v)
                                return {};
                            return std::array<float, 3>{float((*v)[0]), float((*v)[1]), float((*v)[2])};
                        });
                    if (bridge.observed) {
                        edge.known = true;
                        edge.native_contrast = bridge.native_contrast;
                    }
                }
                for (unsigned c = 0; c < 3; ++c)
                    edge.excess = std::max(edge.excess, std::abs(double(out.reconstruction.rgb[p][c]) -
                                                                 out.reconstruction.rgb[q][c]) -
                                                            edge.native_contrast[c]);
                out.maximum_excess = std::max(out.maximum_excess, edge.excess);
                edge.absolute_jump_bound = !edge.known && edge.excess <= threshold;
                out.unknown += !edge.known;
                out.absolute_jump_bound_edges += edge.absolute_jump_bound;
                out.unproved_transitions += !edge.known && !edge.absolute_jump_bound;
                out.conflicts += edge.known && edge.excess > threshold;
                const auto risk = edge.known                 ? (edge.excess > threshold ? 1U : 0U)
                                  : edge.absolute_jump_bound ? 8U
                                                             : 2U;
                out.risk[p] |= risk;
                out.risk[q] |= risk;
                out.edges.push_back(edge);
                require(out.edges.size() <= 2'000'000, "Area edge provenance exceeds work budget");
            }
    out.transitions_supported = !out.conflicts && !out.unproved_transitions;
    out.complete_area_export = out.review_available;
    out.status = out.transitions_supported ? "review_native_area_borders_transitions_supported"
                                           : "review_complete_area_with_quality_risks";
    return out;
}
} // namespace panorama
