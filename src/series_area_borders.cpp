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
struct BoundaryPortion {
    std::size_t source;
    double mass;
    std::array<double,3> rgb;
};
const std::vector<std::pair<int,int>> &boundary_bridge_offsets() {
    static const auto offsets=[] {
        std::vector<std::pair<int,int>> points;
        for (int v=-7;v<=7;++v)
            for (int u=-15;u<=15;++u)
                points.emplace_back(u,v);
        const auto squared=[](auto p){return p.first*p.first+p.second*p.second;};
        std::ranges::stable_sort(points,{},squared);
        return points;
    }();
    return offsets;
}
struct FaceSupport {
    std::uint16_t sources=0;
    std::array<double,15> nearest;
    std::vector<std::pair<double,double>> intervals;
};
FaceSupport face_support(std::span<const NativeAreaFragment> fragments,bool horizontal,double face) {
    FaceSupport result;
    result.nearest.fill(std::numeric_limits<double>::infinity());
    for (const auto &fragment:fragments) {
        double low=1.,high=-1.;
        for (std::size_t i=0;i<fragment.vertices;++i) {
            const auto p=fragment.polygon[i];
            const auto normal=horizontal ? p.x : p.y, tangent=horizontal ? p.y : p.x;
            result.nearest[fragment.source]=std::min(result.nearest[fragment.source],std::abs(normal-face));
            if (normal==face) {
                low=std::min(low,tangent);
                high=std::max(high,tangent);
            }
        }
        if (low<=high) {
            result.sources|=std::uint16_t(1U<<fragment.source);
            result.intervals.emplace_back(low,high);
        }
    }
    return result;
}

using NativeColour = std::array<float, 3>;
using PointColour = std::array<double, 3>;

void notify(const SeriesAreaProgress &progress, std::string_view stage, std::size_t done, std::size_t total) {
    if (progress)
        progress(stage, done, total);
}

// A refusal returns the evidence collected so far. Invalid inputs still throw.
bool validate_baseline(std::span<const RgbImage> images, const SeriesComposition &base,
                       const SeriesPhotometry &photo, std::size_t cache_budget, SeriesAreaBorderReview &out) {
    const auto threshold = out.threshold;
    require(std::isfinite(threshold) && threshold >= 0 && threshold <= 1 && cache_budget &&
                cache_budget <= 64'000'000,
            "Invalid series area reconstruction threshold or work budget");
    if (!base.completed) {
        out.status = "refused_area_incomplete_baseline";
        return false;
    }
    if (base.surface.kind != SeriesSurfaceKind::planar) {
        out.status = "refused_area_nonplanar_chart";
        return false;
    }
    if (!base.blends.empty()) {
        out.status = "refused_area_feathered_baseline";
        return false;
    }
    const auto n = images.size();
    const auto area = checked_area(base.panorama.width, base.panorama.height);
    require(std::abs(double(base.origin_x)) <= 1e9 && std::abs(double(base.origin_y)) <= 1e9,
            "Area baseline origin exceeds the certified source coordinate domain");
    const bool mesh_model = !base.source_meshes.empty();
    require(n >= 5 && n <= 15 && area && area <= 8'000'000 &&
                (!mesh_model || base.source_meshes.size() == n) && base.source_index.size() == area &&
                base.linear_rgb.size() == area && photo.frames.size() == n &&
                (base.source_deformations.empty() || base.source_deformations.size() == n),
            "Incomplete source-bound area review context");
    if (std::any_of(base.source_deformations.begin(), base.source_deformations.end(),
                    [](const auto &field) { return field.has_value(); })) {
        out.status = "refused_area_local_field_requires_native_mesh";
        return false;
    }
    if (!mesh_model && base.source_poses.empty()) {
        out.status = "refused_area_missing_owned_source_model";
        return false;
    }
    require(base.source_poses.empty() || base.source_poses.size() == n,
            "Area review owned global pose slots differ");
    if (area > cache_budget / n) {
        out.status = "refused_area_source_canvas_work_budget";
        return false;
    }
    return true;
}

struct BoundSources {
    std::span<const RgbImage> images;
    const SeriesComposition &base;
    std::vector<SeriesColourMap> maps;
    std::vector<NativeProjectiveSource> projective;
    std::vector<ForwardSourceMesh> footprints;
    std::array<double, 256> lookup{};

    // Projective footprints describe coverage only. Invert the actual pose for sampling.
    std::optional<Point2d> native_point(std::size_t f, Point2d world) const {
        if (!base.source_meshes.empty())
            return source_mesh_original_coordinate(base.source_meshes[f], world, 256);
        return projective[f].reference_to_original(world);
    }

    std::optional<PointColour> point(std::size_t f, Point2d world) const {
        const auto p = native_point(f, world);
        if (!p)
            return {};
        auto value = reconstruct_native_border(images[f], p->x, p->y, lookup,
                                               NativeBorderReconstruction::constant_edge)
                         .linear_rgb;
        for (unsigned c = 0; c < 3; ++c)
            value[c] = maps[f].gain[c] * value[c] + maps[f].bias[c];
        return value;
    }
};

BoundSources bind_sources(std::span<const RgbImage> images, const SeriesComposition &base,
                          const SeriesPhotometry &photo, SeriesAreaBorderReview &out) {
    const auto n = images.size();
    const bool mesh_model = !base.source_meshes.empty();
    const auto policy = base.original_colours_for_review ? SeriesColourPolicy::original_colours_for_review
                                                         : SeriesColourPolicy::validated_only;
    BoundSources sources{images, base, series_render_colour_maps(photo, policy), {}, {}};
    auto &projective = sources.projective;
    auto &footprints = sources.footprints;
    if (!base.original_colours_for_review)
        require(series_photometry_geometry_matches(photo,
                                                   base.source_poses.empty()
                                                       ? std::span<const Homography>(photo.sampling_poses)
                                                       : std::span<const Homography>(base.source_poses),
                                                   base.source_deformations, base.source_meshes),
                "Area review colour calibration is stale for these actual source models");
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
    out.colour_maps = sources.maps;
    out.source_meshes = base.source_meshes;
    out.source_kind = mesh_model ? SeriesAreaSourceKind::native_mesh : SeriesAreaSourceKind::homography;
    if (!mesh_model)
        out.source_homographies = base.source_poses;
    for (unsigned i = 0; i < 256; ++i)
        sources.lookup[i] = srgb_to_linear(i / 255.);
    return sources;
}

// observed, bits and rgb follow the expanded chart. Convex handoffs keep baseline indices.
struct PointRaster {
    std::vector<std::uint8_t> observed;
    std::vector<std::uint16_t> bits;
    std::vector<NativeColour> rgb;
    std::unordered_map<std::size_t, const SeriesBlendPixel *> blended;
};

PointRaster verify_points(const BoundSources &sources, const SeriesAreaProgress &progress,
                          SeriesAreaBorderReview &out) {
    const auto &base = sources.base;
    const auto n = out.frames, area = out.width * out.height;
    PointRaster points;
    auto &observed = points.observed;
    auto &bits = points.bits;
    auto &blended = points.blended;
    observed.resize(area);
    bits.resize(area);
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
                const auto value = sources.point(primary, world);
                require(value.has_value(), "Area baseline primary has no acquired point");
                expected = *value;
                bits[p] = std::uint16_t(1U << primary);
            } else
                for (std::size_t f = 0; f < n; ++f)
                    if (found->second->weights[f] > 0) {
                        const auto value = sources.point(f, world);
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
    notify(progress, "baseline_rgb", area, area);
    require(out.maximum_baseline_rgb_error <= 2e-6,
            "Area review baseline RGB is stale for its original sources");
    return points;
}

bool expand_chart(const BoundSources &sources, std::size_t cache_budget, PointRaster &points,
                  SeriesAreaBorderReview &out) {
    const auto &base = sources.base;
    const auto &footprints = sources.footprints;
    const auto n = out.frames, area = out.width * out.height;
    auto &observed = points.observed;
    auto &bits = points.bits;
    auto &baseline_rgb = points.rgb;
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
        return false;
    }
    baseline_rgb = base.linear_rgb;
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
    return true;
}

using SourceCoverage = std::vector<std::vector<double>>;

void close_area_operators(const BoundSources &sources, const SourceCoverage &source_coverage,
                          std::span<const std::uint8_t> observed, SeriesAreaBorderReview &out) {
    const auto width = out.width, area = observed.size(), n = out.frames;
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
                        if (sources.native_point(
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
}

// Keep point observations immutable. Positive union area can add support without a measured centre.
std::vector<std::uint8_t> evaluate_coverage(const BoundSources &sources, const PointRaster &points,
                                            const SeriesAreaProgress &progress, SeriesAreaBorderReview &out) {
    const auto &footprints = sources.footprints;
    const auto &point_observed = points.observed;
    auto observed = point_observed;
    const auto n = out.frames, area = observed.size();
    const NativeAreaRegion region{double(out.origin_x), double(out.origin_y), out.width, out.height};
    out.acquired_coverage = rasterize_native_coverage_union(footprints, region);
    notify(progress, "coverage_union", area, area);
    SourceCoverage source_coverage;
    for (std::size_t f = 0; f < n; ++f) {
        source_coverage.push_back(
            rasterize_native_coverage_union(std::span<const ForwardSourceMesh>(&footprints[f], 1), region)
                .coverage);
        notify(progress, "source_coverage", f + 1, n);
    }
    out.reconstruction.rgb = points.rgb;
    out.reconstruction.changed.resize(area);
    out.reconstruction.contributors = points.bits;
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
    close_area_operators(sources, source_coverage, observed, out);
    notify(progress, "geometry_operator_closure", out.operator_closure_pixels_added, area);
    return observed;
}

// Only changed pixels have a fusion. Keep ranges and fusions in the same raster order.
struct FragmentField {
    std::vector<NativeAreaFragment> fragments;
    std::vector<std::size_t> source_order;
    std::vector<std::uint32_t> fusion_index;
    std::vector<NativeFragmentFusion> fusions;
    std::vector<std::pair<std::size_t, std::size_t>> fragment_ranges;
    std::vector<std::uint16_t> preferred_bits;
    std::vector<NativeColour> preferred;

    std::vector<std::size_t> prioritize(std::size_t source) const {
        auto priority=source_order;
        const auto it=std::ranges::find(priority,source);
        require(it!=priority.end(),"Acquired area has no primary source identity");
        std::rotate(priority.begin(),it,it+1);
        return priority;
    }

    std::span<const NativeAreaFragment> fragments_at(std::size_t p) const {
        const auto [first,count]=fragment_ranges[fusion_index[p]];
        return std::span<const NativeAreaFragment>(fragments).subspan(first,count);
    }
};

FragmentField collect_fragments(const BoundSources &sources, const SeriesPhotometry &photo,
                                const SeriesAreaProgress &progress, SeriesAreaBorderReview &out) {
    FragmentField field;
    auto &fragments = field.fragments;
    auto &source_order = field.source_order;
    const auto &images = sources.images;
    const auto &base = sources.base;
    const auto &projective = sources.projective;
    const bool mesh_model = !base.source_meshes.empty();
    const auto n = out.frames;
    const auto &region = out.acquired_coverage.region;
    const auto &changed = out.reconstruction.changed;
    for (std::size_t f = 0; f < n; ++f) {
        require(fragments.size() < 1'000'000, "Native fragment allocation work budget exhausted");
        auto next = mesh_model ? collect_native_area_fragments(images[f], base.source_meshes[f], region,
                                                               changed, f, {}, 1'000'000 - fragments.size())
                               : collect_native_area_fragments(images[f], projective[f], region, changed, f,
                                                               {}, 1'000'000 - fragments.size());
        fragments.insert(fragments.end(), std::make_move_iterator(next.begin()),
                         std::make_move_iterator(next.end()));
        notify(progress, "native_fragments", f + 1, n);
    }
    out.native_fragments = fragments.size();
    std::sort(fragments.begin(), fragments.end(), [](const auto &a, const auto &b) {
        return std::array{a.pixel, a.source, a.native_pixel} < std::array{b.pixel, b.source, b.native_pixel};
    });
    source_order.resize(n);
    std::iota(source_order.begin(), source_order.end(), 0);
    std::sort(source_order.begin(), source_order.end(), [&](auto a, auto b) {
        if (photo.frames[a].stable_key != photo.frames[b].stable_key)
            return photo.frames[a].stable_key < photo.frames[b].stable_key;
        return a < b;
    });
    return field;
}

void update_union_totals(NativeCoverageUnion &coverage) {
    long double union_area = 0;
    coverage.covered_pixels = 0;
    coverage.fractional_pixels = 0;
    for (auto value : coverage.coverage) {
        union_area += value;
        coverage.covered_pixels += value > 0;
        coverage.fractional_pixels += value > 0 && value < 1;
    }
    coverage.acquired_union_area = double(union_area);
}

// Reject a partition that disagrees with the geometric union before adopting its refined area.
void record_fusion(std::size_t p, const NativeFragmentFusion &fusion, FragmentField &field,
                   SeriesAreaBorderReview &out) {
    const auto n = out.frames;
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
        if (fusion.maximum_overlap_disagreement > out.threshold)
            out.risk[p] |= 4;
    }
    field.preferred_bits[p] = 0;
    out.reconstruction.contributors[p] = 0;
    for (std::size_t f = 0; f < n; ++f) {
        if (fusion.preferred_source_mass[f] > 0)
            field.preferred_bits[p] |= std::uint16_t(1U << f);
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
        field.preferred[p][c] = float(fusion.preferred_integral[c] / fusion.coverage);
        out.reconstruction.rgb[p][c] = float(fusion.uniform_integral[c] / fusion.coverage);
    }
}

void integrate_fragments(const BoundSources &sources, const PointRaster &points,
                         const SeriesAreaProgress &progress, FragmentField &field, SeriesAreaBorderReview &out) {
    const auto area = points.observed.size();
    const auto &maps = sources.maps;
    const auto &changed = out.reconstruction.changed;
    const auto &fragments = field.fragments;
    const auto absent = std::numeric_limits<std::uint32_t>::max();
    field.fusion_index.assign(area, absent);
    field.preferred_bits = points.bits;
    field.preferred = points.rgb;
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
                for (auto f : field.source_order)
                    if (std::any_of(fragments.begin() + std::ptrdiff_t(first),
                                    fragments.begin() + std::ptrdiff_t(offset),
                                    [&](const auto &piece) { return piece.source == f; })) {
                        out.primary[p] = std::uint8_t(f);
                        break;
                    }
            }
            auto fusion = integrate_native_area_fragments(
                std::span<const NativeAreaFragment>(fragments).subspan(first, offset - first), maps,
                field.prioritize(out.primary[p]));
            record_fusion(p, fusion, field, out);
            field.fusion_index[p] = std::uint32_t(field.fusions.size());
            field.fusions.push_back(std::move(fusion));
            field.fragment_ranges.emplace_back(first, offset - first);
            if (++completed % 512 == 0)
                notify(progress, "fragment_fusion", completed, out.reconstruction.changed_pixels);
        }
    notify(progress, "fragment_fusion", completed, out.reconstruction.changed_pixels);
    update_union_totals(out.acquired_coverage);
}

double jump(const NativeColour &a, const NativeColour &b) {
    return std::max({std::abs(double(a[0])-b[0]),std::abs(double(a[1])-b[1]),std::abs(double(a[2])-b[2])});
}

// Preference, edge checks and repair trials must sample the same current reconstruction.
struct BoundaryMeasurements {
    const BoundSources &sources;
    const PointRaster &points;
    FragmentField &field;
    std::size_t cache_budget;
    SeriesAreaBorderReview &out;

    Point2d world(std::size_t pixel) const {
        return {double(out.origin_x) + pixel % out.width, double(out.origin_y) + pixel / out.width};
    }

    std::optional<PointColour> sample(std::size_t f, std::size_t p) const {
        const auto &maps = sources.maps;
        if (!out.reconstruction.changed[p])
            return sources.point(f, world(p));
        const auto &fusion = field.fusions[field.fusion_index[p]];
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
    }

    std::vector<BoundaryPortion> rendered_portions(std::size_t pixel) const {
        const auto width = out.width, n = out.frames;
        const auto &base = sources.base;
        const auto &blended = points.blended;
        const auto &maps = sources.maps;
        std::vector<BoundaryPortion> result;
        if (out.reconstruction.changed[pixel]) {
            const auto &fusion=field.fusions[field.fusion_index[pixel]];
            const auto weight=out.selected_primary_weights[out.preference.component[pixel]];
            for (std::size_t f=0;f<n;++f) {
                const auto mass=std::lerp(fusion.uniform_source_mass[f],fusion.preferred_source_mass[f],weight);
                if (mass<=0)
                    continue;
                std::array<double,3> rgb;
                for (std::size_t c=0;c<3;++c) {
                    const auto integral=std::lerp(fusion.uniform_raw_integrals[f][c],
                                                  fusion.preferred_raw_integrals[f][c],weight);
                    rgb[c]=maps[f].gain[c]*integral/mass+maps[f].bias[c];
                }
                result.push_back({f,mass,rgb});
            }
            return result;
        }
        const auto original_x=out.origin_x-base.origin_x+static_cast<long long>(pixel%width),
                   original_y=out.origin_y-base.origin_y+static_cast<long long>(pixel/width);
        require(original_x>=0 && original_y>=0 && std::size_t(original_x)<base.panorama.width &&
                    std::size_t(original_y)<base.panorama.height,"Area bridge lost its original point raster");
        const auto prior=blended.find(std::size_t(original_y)*base.panorama.width+std::size_t(original_x));
        for (std::size_t f=0;f<n;++f) {
            const double weight=prior==blended.end() ? double(out.primary[pixel]==f) : prior->second->weights[f];
            if (weight>0)
                result.push_back({f,weight,sources.point(f,world(pixel)).value()});
        }
        return result;
    }

    void area_bridge(SeriesAreaEdge &edge, bool check_mixture, std::vector<SeriesAreaBridge> *ledger) const {
        const auto n = out.frames;
        const auto &footprints = sources.footprints;
        const auto p=edge.first,q=edge.second;
        const auto from=world(p),to=world(q);
        const auto dx=to.x-from.x,dy=to.y-from.y;
        const auto mask=std::uint16_t(out.reconstruction.contributors[p]|out.reconstruction.contributors[q]);
        std::array<std::array<double,3>,15> common{};
        Point2d anchor;
        double overlap_piece_area=0;
        const auto observe_anchor=[&](Point2d at) {
            for (std::size_t f=0;f<n;++f) {
                if (!(mask&(1U<<f)))
                    continue;
                if (out.area_bridge_probes==cache_budget)
                    return false;
                ++out.area_bridge_probes;
                const auto rgb=sources.point(f,at);
                if (!rgb)
                    return false;
                common[f]=*rgb;
            }
            return true;
        };
        bool shared=false;
        // Search the interiors of the two pixel boxes, nearest the seam first.
        // Only geometric availability can choose an anchor.
        for (const auto [u,v]:boundary_bridge_offsets()) {
            anchor={.5*(from.x+to.x)+(dx*u-dy*v)/16.,.5*(from.y+to.y)+(dy*u+dx*v)/16.};
            shared=observe_anchor(anchor);
            if (shared)
                break;
        }
        if (!shared && out.area_bridge_probes<cache_budget) {
            std::vector<std::reference_wrapper<const ForwardSourceMesh>> participants;
            for (std::size_t f=0;f<n;++f)
                if (mask&(1U<<f))
                    participants.emplace_back(footprints[f]);
            const auto available=cache_budget-out.area_bridge_probes;
            auto remaining=available;
            const NativeAreaRegion region{from.x,from.y,std::size_t(1+dx),std::size_t(1+dy)};
            const auto witness=native_shared_area_witness(participants,region,remaining);
            out.area_bridge_probes+=available-remaining;
            if (witness) {
                anchor=witness->point;
                shared=observe_anchor(anchor);
                overlap_piece_area=witness->area;
            }
        }
        if (!shared)
            return;
        std::array<std::array<double,3>,2> native{},at_anchor{};
        const std::array endpoints{p,q};
        double replay_error=0;
        for (std::size_t side=0;side<endpoints.size();++side) {
            double mass=0;
            for (const auto &part:rendered_portions(endpoints[side])) {
                require(mask&(1U<<part.source),"Area bridge used an unreported source");
                mass+=part.mass;
                for (std::size_t c=0;c<3;++c) {
                    native[side][c]+=part.mass*part.rgb[c];
                    at_anchor[side][c]+=part.mass*common[part.source][c];
                }
            }
            require(mass>0,"Area bridge had no observed colour at an endpoint");
            for (std::size_t c=0;c<3;++c) {
                native[side][c]/=mass;
                at_anchor[side][c]/=mass;
                replay_error=std::max(replay_error,std::abs(native[side][c]-out.reconstruction.rgb[endpoints[side]][c]));
            }
        }
        if (replay_error>2e-6)
            return;
        double mismatch=0;
        for (std::size_t a=0;a<n;++a)
            if (mask&(1U<<a))
                for (std::size_t b=a+1;b<n;++b)
                    if (mask&(1U<<b))
                        for (std::size_t c=0;c<3;++c)
                            mismatch=std::max(mismatch,std::abs(common[a][c]-common[b][c]));
        double rendered_gap=0;
        for (std::size_t c=0;c<3;++c) {
            // Count only the measured within-source variation in the actual
            // direction of the jump. Changes that cancel are not evidence.
            const auto jump=native[1][c]-native[0][c];
            const auto variation=(at_anchor[0][c]-native[0][c])+(native[1][c]-at_anchor[1][c]);
            edge.native_contrast[c]=std::max(0.,jump>=0 ? variation : -variation);
            rendered_gap=std::max(rendered_gap,std::abs(at_anchor[0][c]-at_anchor[1][c]));
        }
        edge.known=true;
        edge.excess=check_mixture ? rendered_gap : mismatch;
        if (ledger)
            ledger->push_back({p,q,anchor,mask,mismatch,replay_error,overlap_piece_area,rendered_gap,check_mixture});
    }

    SeriesAreaEdge measure_edge(std::size_t p, std::size_t q, bool check_mixture,
                                std::vector<SeriesAreaBridge> *ledger) const {
        const auto n = out.frames;
        const auto threshold = out.threshold;
        const auto &changed = out.reconstruction.changed;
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
            const auto a = world(p), b = world(q);
            const auto bridge = measure_subpixel_bridge(
                a, b,
                [&](Point2d at) -> std::optional<std::array<float, 3>> {
                    const auto v = sources.point(out.primary[p], at);
                    if (!v)
                        return {};
                    return std::array<float, 3>{float((*v)[0]), float((*v)[1]), float((*v)[2])};
                },
                [&](Point2d at) -> std::optional<std::array<float, 3>> {
                    const auto v = sources.point(out.primary[q], at);
                    if (!v)
                        return {};
                    return std::array<float, 3>{float((*v)[0]), float((*v)[1]), float((*v)[2])};
                });
            if (bridge.observed) {
                edge.known = true;
                edge.native_contrast = bridge.native_contrast;
            }
        }
        if (!edge.known && (changed[p] || changed[q]) && out.area_bridge_probes<cache_budget &&
            (check_mixture || jump(out.reconstruction.rgb[p],out.reconstruction.rgb[q])>threshold))
            area_bridge(edge,check_mixture,ledger);
        for (unsigned c = 0; c < 3; ++c)
            edge.excess = std::max(edge.excess, std::abs(double(out.reconstruction.rgb[p][c]) -
                                                         out.reconstruction.rgb[q][c]) -
                                                    edge.native_contrast[c]);
        edge.absolute_jump_bound = !edge.known && edge.excess <= threshold;
        return edge;
    }
};

void select_preference(const BoundaryMeasurements &measurements, std::span<const std::uint8_t> observed) {
    auto &out = measurements.out;
    const auto n = out.frames, area = observed.size();
    const auto threshold = out.threshold;
    const auto &changed = out.reconstruction.changed;
    const auto &preferred_bits = measurements.field.preferred_bits;
    const auto &preferred = measurements.field.preferred;
    const NativeAreaContrast contrast = [&](std::size_t p, std::size_t q,
                                            bool pure) -> std::optional<PointColour> {
        const auto contributors = [&](std::size_t at) {
            return pure && changed[at] ? preferred_bits[at] : out.reconstruction.contributors[at];
        };
        bool known = false;
        std::array<double, 3> native{};
        for (std::size_t f = 0; f < n; ++f)
            if ((contributors(p) | contributors(q)) & (1U << f)) {
                const auto a = measurements.sample(f, p), b = measurements.sample(f, q);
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
                if (measurements.points.observed[p])
                    out.reconstruction.maximum_change =
                        std::max(out.reconstruction.maximum_change,
                                 std::abs(double(out.reconstruction.rgb[p][c]) - measurements.points.rgb[p][c]));
        }
}

void measure_transitions(const BoundaryMeasurements &measurements, std::span<const std::uint8_t> observed) {
    auto &out = measurements.out;
    const auto width = out.width, area = observed.size();
    const auto &changed = out.reconstruction.changed;
    for (std::size_t p = 0; p < area; ++p)
        if (observed[p])
            for (auto q : {p % width + 1 < width ? p + 1 : area, p + width < area ? p + width : area}) {
                if (q == area || !observed[q] ||
                    (!changed[p] && !changed[q] &&
                     out.reconstruction.contributors[p] == out.reconstruction.contributors[q] &&
                     std::has_single_bit(out.reconstruction.contributors[p])))
                    continue;
                out.edges.push_back(measurements.measure_edge(p,q,false,&out.area_bridges));
                require(out.edges.size() <= 2'000'000, "Area edge provenance exceeds work budget");
            }
}

// Trials restore the previous pixel before ranking. Their work still counts against the shared budget.
void repair_pixel(const BoundaryMeasurements &measurements, std::size_t p, std::span<const std::size_t> incident) {
    auto &out = measurements.out;
    auto &field = measurements.field;
    auto &fusions = field.fusions;
    const auto &maps = measurements.sources.maps;
    const auto n = out.frames;
    const auto threshold = out.threshold;
    constexpr std::size_t maximum_repair_pairs=128'000'000,maximum_repair_segments=64'000'000;
    const auto id=field.fusion_index[p];
    const auto original=fusions[id];
    const auto previous=out.primary[p];
    const auto previous_sources=out.reconstruction.contributors[p];
    const auto previous_rgb=out.reconstruction.rgb[p];
    struct Trial {
        std::size_t source=0,repaired=0;
        std::uint16_t contributors=0;
        NativeColour rgb{};
        NativeFragmentFusion fusion;
        std::vector<SeriesAreaEdge> edges;
        std::vector<SeriesAreaBridge> bridges;
        double worst=0;
    };
    std::optional<Trial> best;
    for (const auto source:field.source_order) {
        if (source==previous || original.available_source_mass[source]<=0)
            continue;
        const auto fragments_at_pixel=field.fragments_at(p);
        Trial trial;
        trial.source=source;
        trial.fusion=integrate_native_area_fragments(fragments_at_pixel,maps,field.prioritize(source));
        if (trial.fusion.segment_pairs>maximum_repair_pairs-out.fusion_segment_pairs ||
            trial.fusion.vertical_segments>maximum_repair_segments-out.fusion_vertical_segments)
            break;
        out.fusion_segment_pairs+=trial.fusion.segment_pairs;
        out.fusion_vertical_segments+=trial.fusion.vertical_segments;
        if (trial.fusion.coverage!=original.coverage)
            continue;
        bool safe=true;
        for (std::size_t c=0;c<3;++c) {
            trial.rgb[c]=float(trial.fusion.preferred_integral[c]/original.coverage);
            safe&=!(previous_rgb[c]>0 && trial.rgb[c]<=0) && !(previous_rgb[c]<1 && trial.rgb[c]>=1);
        }
        if (!safe || trial.rgb==previous_rgb)
            continue;
        for (std::size_t f=0;f<n;++f)
            if (trial.fusion.preferred_source_mass[f]>0)
                trial.contributors|=std::uint16_t(1U<<f);
        out.primary[p]=std::uint8_t(source);
        fusions[id]=trial.fusion;
        out.reconstruction.rgb[p]=trial.rgb;
        out.reconstruction.contributors[p]=trial.contributors;
        for (const auto edge_id:incident) {
            const auto &before=out.edges[edge_id];
            const auto next=measurements.measure_edge(before.first,before.second,true,&trial.bridges);
            if ((!next.known && !next.absolute_jump_bound) || next.excess>threshold) {
                safe=false;
                break;
            }
            const auto q=before.first==p ? before.second : before.first;
            trial.repaired+=before.known && before.excess>threshold &&
                jump(trial.rgb,out.reconstruction.rgb[q])<jump(previous_rgb,out.reconstruction.rgb[q]);
            trial.worst=std::max(trial.worst,next.excess);
            trial.edges.push_back(next);
        }
        out.primary[p]=previous;
        fusions[id]=original;
        out.reconstruction.rgb[p]=previous_rgb;
        out.reconstruction.contributors[p]=previous_sources;
        if (safe && trial.repaired &&
            (!best || trial.repaired>best->repaired ||
             (trial.repaired==best->repaired && trial.worst<best->worst)))
            best=std::move(trial);
    }
    if (!best)
        return;
    fusions[id]=best->fusion;
    out.primary[p]=std::uint8_t(best->source);
    out.reconstruction.rgb[p]=best->rgb;
    out.reconstruction.contributors[p]=best->contributors;
    auto ownership=std::ranges::lower_bound(out.ownership,p,{},&SeriesAreaOwnership::pixel);
    for (;ownership!=out.ownership.end() && ownership->pixel==p;++ownership) {
        ownership->preferred_mass=best->fusion.preferred_source_mass[ownership->source];
        ownership->preferred_raw_integral=best->fusion.preferred_raw_integrals[ownership->source];
    }
    for (std::size_t i=0;i<incident.size();++i)
        out.edges[incident[i]]=best->edges[i];
    std::erase_if(out.area_bridges,[&](const auto &b){return b.first==p || b.second==p;});
    out.area_bridges.insert(out.area_bridges.end(),best->bridges.begin(),best->bridges.end());
    out.priority_repairs.push_back({p,previous,best->source,best->repaired,best->worst});
}

void repair_priorities(const BoundaryMeasurements &measurements, std::span<const std::uint8_t> observed) {
    auto &out = measurements.out;
    const auto width = out.width, area = observed.size();
    const auto threshold = out.threshold;
    const auto &changed = out.reconstruction.changed;
    if (!out.preference.feasible) {
        std::vector<std::size_t> targets;
        for (const auto &edge:out.edges)
            if (edge.known && edge.excess>threshold)
                for (const auto p:{edge.first,edge.second})
                    if (changed[p])
                        targets.push_back(p);
        std::ranges::sort(targets);
        targets.erase(std::unique(targets.begin(),targets.end()),targets.end());
        const auto edge_key=[](const SeriesAreaEdge &e){return std::pair{e.first,e.second};};
        for (const auto p:targets) {
            const auto x=p%width;
            std::vector<std::size_t> incident;
            for (const auto q:{x>0 ? p-1 : area,x+1<width ? p+1 : area,
                                p>=width ? p-width : area,p+width<area ? p+width : area}) {
                if (q==area || !observed[q])
                    continue;
                const auto key=std::pair{std::min(p,q),std::max(p,q)};
                const auto it=std::ranges::lower_bound(out.edges,key,{},edge_key);
                require(it!=out.edges.end() && edge_key(*it)==key,"Area priority repair lost a boundary edge");
                incident.push_back(std::size_t(it-out.edges.begin()));
            }
            repair_pixel(measurements, p, incident);
        }
    }
    std::ranges::sort(out.area_bridges,{},[](const auto &b){return std::pair{b.first,b.second};});
    if (!out.priority_repairs.empty()) {
        out.reconstruction.maximum_change=0;
        for (std::size_t p=0;p<area;++p)
            if (changed[p] && measurements.points.observed[p])
                out.reconstruction.maximum_change=std::max(out.reconstruction.maximum_change,
                    jump(out.reconstruction.rgb[p],measurements.points.rgb[p]));
    }
}

// A mixed pixel can show a jump even when the actual shared face is
// covered by only one original. Keep the coarse risk and export a
// finer, mass-conserving rendition for such observed details.
void add_detail(const SeriesAreaEdge &edge, const FragmentField &field, std::size_t &detail_budget,
                SeriesAreaBorderReview &out) {
    const auto width = out.width, n = out.frames;
    const auto &changed = out.reconstruction.changed;
    const auto &maps = out.colour_maps;
    if (edge.excess<=out.threshold || !changed[edge.first] || !changed[edge.second])
        return;
    const bool horizontal=edge.first/width==edge.second/width;
    const auto a=face_support(field.fragments_at(edge.first),horizontal,.5);
    const auto b=face_support(field.fragments_at(edge.second),horizontal,-.5);
    if (!std::has_single_bit(a.sources) || a.sources!=b.sources)
        return;
    const auto source=std::size_t(std::countr_zero(a.sources));
    double common=0,clearance=std::numeric_limits<double>::infinity();
    for (const auto &[from_a,to_a]:a.intervals)
        for (const auto &[from_b,to_b]:b.intervals)
            common=std::max(common,std::min(to_a,to_b)-std::max(from_a,from_b));
    for (std::size_t f=0;f<n;++f)
        if (f!=source)
            clearance=std::min({clearance,a.nearest[f],b.nearest[f]});
    if (common<=0 || !std::isfinite(clearance) || clearance<=0)
        return;
    std::size_t scale=16;
    while (scale<128 && 1./scale>=clearance)
        scale*=2;
    if (1./scale>=clearance || 2*scale*scale>detail_budget)
        return;
    detail_budget-=2*scale*scale;
    SeriesAreaDetail tile{edge.first,edge.second,source,scale,0,common,0.,0.,{}};
    const std::array parents{edge.first,edge.second};
    for (std::size_t side=0;side<parents.size();++side) {
        const auto p=parents[side];
        tile.cells[side]=subdivide_native_area_pixel(field.fragments_at(p),maps,field.prioritize(out.primary[p]),
            out.selected_primary_weights[out.preference.component[p]],scale);
        long double mass=0;
        std::array<long double,3> integral{};
        for (const auto &sample:tile.cells[side]) {
            mass+=sample.coverage;
            for (std::size_t c=0;c<3;++c)
                integral[c]+=static_cast<long double>(sample.rgb[c])*sample.coverage;
        }
        const auto alpha=out.acquired_coverage.coverage[p];
        tile.alpha_replay_error=std::max(tile.alpha_replay_error,std::abs(double(mass/(scale*scale))-alpha));
        for (std::size_t c=0;c<3;++c)
            tile.rgb_replay_error=std::max(tile.rgb_replay_error,
                std::abs(double(integral[c]/(scale*scale))-alpha*out.reconstruction.rgb[p][c]));
    }
    if (tile.alpha_replay_error>2e-8 || tile.rgb_replay_error>2e-6)
        return;
    for (std::size_t k=0;k<scale;++k) {
        const auto &left=tile.cells[0][horizontal ? k*scale+scale-1 : (scale-1)*scale+k],
                   &right=tile.cells[1][horizontal ? k*scale : k];
        if (left.coverage==0 || right.coverage==0)
            continue;
        if (left.contributors!=a.sources || right.contributors!=a.sources)
            return;
        ++tile.paired_cells;
    }
    if (tile.paired_cells)
        out.detail_tiles.push_back(std::move(tile));
}

void finalize_review(const FragmentField &field, SeriesAreaBorderReview &out) {
    const auto threshold = out.threshold;
    std::size_t detail_budget=256*1024;
    for (const auto &edge:out.edges) {
        add_detail(edge, field, detail_budget, out);
        out.maximum_excess=std::max(out.maximum_excess,edge.excess);
        out.unknown+=!edge.known;
        out.absolute_jump_bound_edges+=edge.absolute_jump_bound;
        out.unproved_transitions+=!edge.known&&!edge.absolute_jump_bound;
        out.conflicts+=edge.known&&edge.excess>threshold;
        const auto risk=edge.known ? (edge.excess>threshold ? 1U : 0U) : edge.absolute_jump_bound ? 8U : 2U;
        out.risk[edge.first]|=risk;
        out.risk[edge.second]|=risk;
    }
    out.transitions_supported = !out.conflicts && !out.unproved_transitions;
    out.complete_area_export = out.review_available;
    out.status = out.transitions_supported ? "review_native_area_borders_transitions_supported"
                                           : "review_complete_area_with_quality_risks";
}
} // namespace

SeriesAreaBorderReview review_series_area_borders(std::span<const RgbImage> images,
                                                  const SeriesComposition &base,
                                                  const SeriesPhotometry &photo, double threshold,
                                                  std::size_t cache_budget,
                                                  const SeriesAreaProgress &progress) {
    SeriesAreaBorderReview out;
    out.threshold = threshold;
    if (!validate_baseline(images, base, photo, cache_budget, out))
        return out;

    const auto sources = bind_sources(images, base, photo, out);
    auto points = verify_points(sources, progress, out);
    if (!expand_chart(sources, cache_budget, points, out))
        return out;

    const auto observed = evaluate_coverage(sources, points, progress, out);
    auto field = collect_fragments(sources, photo, progress, out);
    integrate_fragments(sources, points, progress, field, out);

    const BoundaryMeasurements measurements{sources, points, field, cache_budget, out};
    select_preference(measurements, observed);
    measure_transitions(measurements, observed);
    repair_priorities(measurements, observed);
    finalize_review(field, out);
    return out;
}
} // namespace panorama
