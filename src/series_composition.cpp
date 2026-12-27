#include "panorama/series_composition.hpp"
#include "panorama/blend_guard.hpp"
#include "panorama/constraint_atlas.hpp"
#include "panorama/convex_handoff.hpp"
#include "panorama/detail/window_average.hpp"
#include "panorama/filters.hpp"
#include "panorama/radiometric_band.hpp"
#include "panorama/relative_source_quality.hpp"
#include "panorama/safe_fusion.hpp"
#include "panorama/series_canvas.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace panorama {
namespace {
using Colour = std::array<float, 3>;
constexpr auto no_node = std::numeric_limits<std::size_t>::max();
bool relative_quality_enabled(const SeriesCompositionConfig &config) {
    return config.colour_policy == SeriesColourPolicy::validated_only && config.quality_aware &&
           config.quality_strength > 0 &&
           config.source_quality_mode == SeriesSourceQualityMode::pairwise_detail;
}
struct Layer {
    std::size_t x = 0, y = 0, width = 0, height = 0, original = 0;
    std::vector<Colour> rgb;
    std::vector<float> base, quality, structure, luminance, noise;
    std::vector<std::uint8_t> observed, introduced, native_clipped;
    std::vector<std::uint8_t> centre_supported;
    std::vector<std::uint16_t> better_than;
    ObservedLowBand low_band;
    double information_cost = 0;
    std::optional<std::size_t> at(std::size_t xx, std::size_t yy) const {
        if (xx < x || yy < y || xx - x >= width || yy - y >= height)
            return {};
        const auto i = (yy - y) * width + xx - x;
        return observed[i] ? std::optional{i} : std::nullopt;
    }
};
double difference(const Colour &a, const Colour &b) {
    return std::max(
        {std::abs(double(a[0]) - b[0]), std::abs(double(a[1]) - b[1]), std::abs(double(a[2]) - b[2])});
}
struct Model {
    struct Handoff {
        std::size_t first, second;
        ConvexHandoff value;
        std::vector<Colour> tried;
    };
    std::unordered_map<std::size_t, Handoff> handoffs;
    bool coupled_seed = false; // Candidate only; every original hard row is rechecked.
    std::unordered_map<std::uint64_t, CoverageGapProof> gaps;
    std::unordered_set<std::uint64_t> forced_native_border;
    bool border_review(std::size_t a,std::size_t b) const {
        if(a>b)std::swap(a,b);
        return forced_native_border.contains((std::uint64_t(a)<<32)|b);
    }
    bool gap(std::size_t a, std::size_t b) const {
        if (a > b)
            std::swap(a, b);
        return gaps.contains((std::uint64_t(a) << 32) | b);
    }
    std::size_t width = 0, height = 0;
    std::vector<Layer> layers;
    std::vector<std::uint16_t> domains;
    std::vector<float> best_quality, disagreement, horizontal, vertical;
    std::vector<std::uint8_t> relative_complete;
    std::vector<std::uint16_t> repair_allowed;
    std::vector<std::uint8_t> repair_reference;
    double quality_strength = 0;
    std::function<std::optional<Colour>(std::size_t, Point2d)> original_rgb;
    double edge_scale = 1;
    SourceQualityWindow quality_window;
    std::size_t quality_pairs = 0, quality_pair_pixels = 0, quality_compared_points = 0;
    std::size_t quality_complete_pixels = 0, quality_abstained_overlap_pixels = 0;
    const Colour &selected_rgb(std::size_t p, std::size_t source) const {
        if (const auto it = handoffs.find(p); it != handoffs.end()) {
            if (source != it->second.first && source != it->second.second)
                throw std::logic_error("Convex handoff primary is not a contributing original source");
            return it->second.value.rgb;
        }
        const auto &layer = layers[source];
        return layer.rgb[*layer.at(p % width, p / width)];
    }
    void contributors(std::size_t p, std::size_t source, std::array<bool, 15> &used) const {
        if (const auto it = handoffs.find(p); it != handoffs.end())
            used[it->second.first] = used[it->second.second] = true;
        else
            used[source] = true;
    }
    double unary(std::size_t pixel, std::size_t source) const {
        const auto index = layers[source].at(pixel % width, pixel / width);
        if (!index)
            throw std::logic_error("Requested unobserved composition source");
        const auto q = layers[source].quality[*index];
        double penalty = q >= 0 && best_quality[pixel] > 0 ? 1 - q / best_quality[pixel] : 1;
        if (!relative_complete.empty()) {
            // Establish the non-quality baseline first. A partially observed
            // comparison graph must not become an absolute source ranking.
            penalty = 0;
        }
        if (!repair_reference.empty()) {
            const auto reference = repair_reference[pixel];
            penalty = (repair_allowed[pixel] != (1U << reference)) && source == reference ? 1 : 0;
        }
        return layers[source].base[*index] + layers[source].information_cost +
               quality_strength * std::clamp(penalty, 0., 1.);
    }
    template <class F> void edges(F f) const {
        for (std::size_t y = 0; y < height; ++y)
            for (std::size_t x = 0; x < width; ++x) {
                const auto i = y * width + x;
                if (!domains[i])
                    continue;
                if (x + 1 < width && domains[i + 1] && !gap(i, i + 1))
                    f(i, i + 1, horizontal[i] * edge_scale);
                if (y + 1 < height && domains[i + width] && !gap(i, i + width))
                    f(i, i + width, vertical[i] * edge_scale);
            }
    }
    double energy(std::span<const std::uint8_t> labels) const {
        double result = 0;
        for (std::size_t i = 0; i < domains.size(); ++i)
            if (domains[i])
                result += unary(i, labels[i]);
        edges([&](auto a, auto b, double w) {
            if (labels[a] != labels[b])
                result += w;
        });
        return result;
    }
};
Layer raster_layer(const RgbImage &image, const Homography &pose, const radiometry::ColourMap &colour,
                   const SeriesCanvasPreview &canvas, const SeriesSurface &surface, std::size_t original,
                   const SeriesCompositionConfig &config, std::size_t remaining,
                   const LocalDeformation *deformation,const ForwardSourceMesh *mesh) {
    Layer layer;
    layer.original = original;
    const auto inverse = invert_homography(pose);
    if (!inverse)
        throw std::invalid_argument("Singular composition pose");
    const auto bounds = mesh?std::optional<SeriesSurfaceBounds>{source_mesh_surface_bounds(*mesh)}:
        deformed_series_surface_bounds({image.width, image.height}, pose, surface,
                                                       deformation, 8'000'000, config.pixel_support);
    if (!bounds)
        throw std::invalid_argument("Composition surface footprint has a pole");
    const auto minx = bounds->min_x - canvas.origin_x, miny = bounds->min_y - canvas.origin_y;
    const auto maxx = bounds->max_x - canvas.origin_x, maxy = bounds->max_y - canvas.origin_y;
    // Noise blocks are aligned in the COMMON canvas, not to individual crops.
    const auto block = config.quality.noise_block;
    layer.x = std::size_t(std::max(0., std::floor(minx))) / block * block;
    layer.y = std::size_t(std::max(0., std::floor(miny))) / block * block;
    const auto endx =
        std::min(canvas.checkerboard.width, (std::size_t(std::ceil(maxx)) + block) / block * block);
    const auto endy =
        std::min(canvas.checkerboard.height, (std::size_t(std::ceil(maxy)) + block) / block * block);
    layer.width = endx - layer.x;
    layer.height = endy - layer.y;
    const auto area = checked_area(layer.width, layer.height);
    if (area > remaining)
        throw std::length_error("Registered original-sample cache budget exceeded");
    layer.rgb.resize(area);
    layer.base.resize(area);
    layer.quality.assign(area, -1);
    layer.structure.assign(area, -1);
    layer.observed.resize(area);
    layer.centre_supported.resize(area);
    layer.introduced.resize(area);
    layer.native_clipped.resize(area);
    layer.luminance.resize(area);
    std::array<double, 256> linear;
    for (std::size_t i = 0; i < 256; ++i)
        linear[i] = srgb_to_linear(i / 255.);
    for (std::size_t y = 0; y < layer.height; ++y)
        for (std::size_t x = 0; x < layer.width; ++x) {
            const auto reference = series_reference_point(
                surface, {double(canvas.origin_x) + layer.x + x, double(canvas.origin_y) + layer.y + y});
            auto p = reference ? (mesh?source_mesh_original_coordinate(*mesh,*reference):project(*inverse, *reference)) : std::nullopt;
            if (p && deformation) {
                p = undeform_image_coordinate(deformation, image.width, image.height, *p);
                if (!p)
                    throw std::runtime_error("Local inverse exhausted; registered coverage is unknown");
            }
            if (!p || !inside_pixel_support(image.width, image.height, p->x, p->y, config.pixel_support))
                continue;
            layer.centre_supported[y*layer.width+x]=p->x>=0 && p->y>=0 && p->x<=image.width-1 && p->y<=image.height-1;
            p->x = std::clamp(p->x, 0., double(image.width - 1));
            p->y = std::clamp(p->y, 0., double(image.height - 1));
            const auto i = y * layer.width + x, ix = std::size_t(p->x), iy = std::size_t(p->y);
            const auto xx = std::min(ix + 1, image.width - 1), yy = std::min(iy + 1, image.height - 1);
            const double u = p->x - ix, v = p->y - iy;
            const std::array<std::size_t, 4> index{iy * image.width + ix, iy * image.width + xx,
                                                   yy * image.width + ix, yy * image.width + xx};
            const std::array<double, 4> weights{(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v};
            double gray = 0;
            for (std::size_t c = 0; c < 3; ++c) {
                double value = 0;
                for (std::size_t tap = 0; tap < 4; ++tap)
                    if (weights[tap] > 0) {
                        const auto code = image.pixels[3 * index[tap] + c];
                        value += weights[tap] * linear[code];
                        layer.native_clipped[i] |= code >= 250 || code <= 8;
                    }
                value = colour.gain[c] * value + colour.bias[c];
                if (!std::isfinite(value))
                    throw std::invalid_argument("Nonfinite original composition sample");
                layer.introduced[i] |= value < -1e-12 || value > 1 + 1e-12;
                layer.rgb[i][c] = float(value);
                gray += std::array<double, 3>{.2126, .7152, .0722}[c] * value;
            }
            layer.observed[i] = 1;
            layer.luminance[i] = float(gray);
            const auto distance = std::min({p->x, p->y, image.width - 1 - p->x, image.height - 1 - p->y});
            layer.base[i] = float(config.border_strength / (1 + distance));
        }
    // Pixel-wise threshold flips at codes 8/9 or tiny negative colour offsets
    // must not become strong independent source choices. Penalize the observed
    // FRACTION of native low-information samples over the quality window. The
    // float master retains signed/out-of-unit values: a PNG-only range penalty
    // is not information loss and is available solely as an explicit ablation.
    const auto observed = detail::local_average(layer.width, layer.height, config.quality.radius,
                                                [&](auto i) { return double(layer.observed[i]); });
    const auto exposure =
        detail::local_average(layer.width, layer.height, config.quality.radius, [&](auto i) {
            return double(layer.native_clipped[i] ||
                          (config.penalize_display_clipping && layer.introduced[i]));
        });
    const auto introduced =
        detail::local_average(layer.width, layer.height, config.quality.radius, [&](auto i) {
            return double(config.penalize_display_clipping && layer.introduced[i]);
        });
    for (std::size_t i = 0; i < area; ++i)
        if (layer.observed[i]) {
            if (!(observed[i] > 0))
                throw std::logic_error("Clipping window lost its observed centre");
            const auto support_side = 2 * config.quality.radius + 1;
            const auto density =
                config.normalize_window_costs ? 1. / double(support_side * support_side) : 1.;
            layer.base[i] +=
                float(density * config.clipped_cost * (exposure[i] + 4 * introduced[i]) / observed[i]);
        }
    return layer;
}
void measure_layer_quality(Layer &layer, const SourceQualityWindow &window,
                           const SeriesCompositionConfig &config) {
    if (config.quality_aware || (config.feather_radius && config.radiometric_feather_radius)) {
        FloatImage luminance(layer.width, layer.height);
        std::copy(layer.luminance.begin(), layer.luminance.end(), luminance.pixels().begin());
        const auto quality = analyze_source_quality_windowed(luminance, layer.observed, layer.native_clipped,
                                                             window, config.quality);
        if (relative_quality_enabled(config))
            layer.noise.assign(quality.noise_sigma.pixels().begin(), quality.noise_sigma.pixels().end());
        for (std::size_t i = 0; i < layer.rgb.size(); ++i)
            if (quality.valid.pixels()[i]) {
                layer.quality[i] = quality.score.pixels()[i];
                layer.structure[i] = quality.structure.pixels()[i];
            }
        if (config.feather_radius && config.radiometric_feather_radius) {
            std::vector<float> colour_energy(layer.rgb.size());
            for (std::size_t c = 0; c < 3; ++c) {
                FloatImage channel(layer.width, layer.height);
                for (std::size_t i = 0; i < layer.rgb.size(); ++i)
                    channel.pixels()[i] = layer.rgb[i][c];
                const auto gradient = sobel(gaussian_blur(channel, config.quality.smoothing_sigma));
                for (std::size_t i = 0; i < colour_energy.size(); ++i) {
                    const auto x = double(gradient.x.pixels()[i]), y = double(gradient.y.pixels()[i]);
                    colour_energy[i] = std::max(colour_energy[i], float(x * x + y * y));
                }
            }
            const auto energy = detail::local_average(layer.width, layer.height, config.quality.radius,
                                                      [&](auto p) { return double(colour_energy[p]); });
            for (std::size_t i = 0; i < energy.size(); ++i)
                if (layer.structure[i] >= 0)
                    layer.structure[i] =
                        std::max(layer.structure[i], float(std::sqrt(std::max(0., energy[i]))));
        }
    }
    if (!relative_quality_enabled(config))
        std::vector<float>{}.swap(layer.luminance);
}
Model build_model(std::span<const RgbImage> images, std::span<const Homography> poses,
                  const SeriesPhotometry &photometry, const SeriesCanvasPreview &canvas,
                  const SeriesSurface &surface, const SeriesCompositionConfig &config,
                  std::span<const std::optional<LocalDeformation>> deformations,
                  std::span<const ForwardSourceMesh> meshes) {
    Model model;
    const auto maps = series_render_colour_maps(photometry, config.colour_policy);
    model.width = canvas.checkerboard.width;
    model.height = canvas.checkerboard.height;
    model.quality_strength =
        config.quality_aware && config.source_quality_mode == SeriesSourceQualityMode::normalized_focus
            ? config.quality_strength
            : 0;
    // Local estimates overlap: this regularizer measures their contribution
    // per support window, not as independent pixel evidence. It is NOT a claim
    // that exactly one statistically independent observation lives in a window.
    if (config.normalize_window_costs) {
        const auto side = 2 * config.quality.radius + 1;
        model.quality_strength /= double(side * side);
    }
    std::vector<std::size_t> order(images.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](auto a, auto b) {
        if (photometry.frames[a].stable_key != photometry.frames[b].stable_key)
            return photometry.frames[a].stable_key < photometry.frames[b].stable_key;
        if (images[a].pixels != images[b].pixels)
            return images[a].pixels < images[b].pixels;
        return poses[a] < poses[b];
    });
    std::size_t cached = 0;
    for (const auto source : order) {
        auto layer =
            raster_layer(images[source], poses[source], maps[source], canvas, surface, source, config,
                         config.maximum_cached_pixels - cached,
                         deformations.empty() || !deformations[source] ? nullptr : &*deformations[source],
                         meshes.empty()?nullptr:&meshes[source]);
        cached += layer.rgb.size();
        const auto information = photometry.frames[source].matched_information_penalty;
        if (config.colour_policy == SeriesColourPolicy::validated_only &&
            (!std::isfinite(information) || information < 1))
            throw std::invalid_argument("Source information proxy is not measured on matched overlaps");
        const auto side = 2 * config.quality.radius + 1;
        // Unknown cross-frame information is not a measured zero loss. Review
        // abstains from that ranking, while retaining its original -1 evidence.
        layer.information_cost = config.colour_policy == SeriesColourPolicy::validated_only
                                     ? config.information_strength * std::log(information) /
                                           (config.normalize_window_costs ? double(side * side) : 1.)
                                     : 0;
        model.layers.push_back(std::move(layer));
    }
    if (config.subpixel_bridge_evidence) {
        std::vector<Homography> inverse;
        for (const auto &h : poses) {
            const auto inv = invert_homography(h);
            if (!inv)
                throw std::invalid_argument("Invalid subpixel source pose");
            inverse.push_back(*inv);
        }
        std::array<double, 256> linear;
        for (std::size_t i = 0; i < 256; ++i)
            linear[i] = srgb_to_linear(i / 255.);
        const auto ox = canvas.origin_x, oy = canvas.origin_y;
        model.original_rgb =
            [images, inverse = std::move(inverse), maps, order, surface, ox, oy, deformations, meshes,linear,
             support = config.pixel_support](std::size_t layer, Point2d at) -> std::optional<Colour> {
            const auto source = order.at(layer);
            const auto &image = images[source];
            const auto world = series_reference_point(surface, {double(ox) + at.x, double(oy) + at.y});
            auto p = world ? (meshes.empty()?project(inverse[source], *world):source_mesh_original_coordinate(meshes[source],*world)) : std::nullopt;
            if (p && !deformations.empty() && deformations[source]) {
                p = undeform_image_coordinate(&*deformations[source], image.width, image.height, *p);
                if (!p)
                    throw std::runtime_error("Subpixel source inverse exhausted");
            }
            if (!p || !inside_pixel_support(image.width, image.height, p->x, p->y, support))
                return {};
            p->x = std::clamp(p->x, 0., double(image.width - 1));
            p->y = std::clamp(p->y, 0., double(image.height - 1));
            const auto x = std::size_t(p->x), y = std::size_t(p->y);
            const auto u = p->x - x, v = p->y - y;
            Colour out{};
            for (std::size_t c = 0; c < 3; ++c) {
                double value = 0;
                for (std::size_t dy = 0; dy < 2; ++dy)
                    for (std::size_t dx = 0; dx < 2; ++dx) {
                        const auto code = image.pixels[3 * (std::min(y + dy, image.height - 1) * image.width +
                                                            std::min(x + dx, image.width - 1)) +
                                                       c];
                        value += (dx ? u : 1 - u) * (dy ? v : 1 - v) * linear[code];
                    }
                out[c] = float(maps[source].gain[c] * value + maps[source].bias[c]);
            }
            return out;
        };
    }
    for (const auto &layer : model.layers)
        for (std::size_t p = 0; p < layer.luminance.size(); ++p)
            if (layer.observed[p]) {
                model.quality_window.minimum =
                    std::min(model.quality_window.minimum, double(layer.luminance[p]));
                model.quality_window.maximum =
                    std::max(model.quality_window.maximum, double(layer.luminance[p]));
            }
    for (auto &layer : model.layers) {
        measure_layer_quality(layer, model.quality_window, config);
        if (config.radiometric_band_blending && config.feather_radius && config.radiometric_feather_radius)
            layer.low_band = observed_box_band(layer.width, layer.height, layer.rgb, layer.observed,
                                               config.radiometric_feather_radius);
    }
    std::vector<std::vector<std::uint8_t>> relative_counts;
    if (relative_quality_enabled(config)) {
        std::vector<RegisteredQualitySource> views;
        for (const auto &layer : model.layers)
            views.push_back({layer.x, layer.y, layer.width, layer.height, layer.luminance, layer.noise,
                             layer.quality, layer.observed,
                             photometry.frames[layer.original].canonical_quantization_sigma});
        auto relative = compare_registered_sources(views, model.quality_window, config.quality);
        model.quality_pairs = relative.examined_pairs;
        model.quality_pair_pixels = relative.examined_pixels;
        model.quality_compared_points = relative.compared_points;
        relative_counts = std::move(relative.comparisons);
        for (std::size_t source = 0; source < model.layers.size(); ++source) {
            auto &layer = model.layers[source];
            layer.better_than = std::move(relative.better_than[source]);
            std::vector<float>{}.swap(layer.luminance);
            std::vector<float>{}.swap(layer.noise);
        }
    }
    const auto area = checked_area(model.width, model.height);
    model.domains.resize(area);
    model.best_quality.resize(area);
    model.disagreement.resize(area);
    model.horizontal.resize(area);
    model.vertical.resize(area);
    if (!relative_counts.empty())
        model.relative_complete.resize(area);
    for (std::size_t y = 0; y < model.height; ++y)
        for (std::size_t x = 0; x < model.width; ++x) {
            const auto i = y * model.width + x;
            Colour lo{1e20F, 1e20F, 1e20F}, hi{-1e20F, -1e20F, -1e20F};
            for (std::size_t f = 0; f < model.layers.size(); ++f)
                if (const auto j = model.layers[f].at(x, y)) {
                    model.domains[i] |= std::uint16_t(1U << f);
                    model.best_quality[i] = std::max(model.best_quality[i], model.layers[f].quality[*j]);
                    for (std::size_t c = 0; c < 3; ++c) {
                        lo[c] = std::min(lo[c], model.layers[f].rgb[*j][c]);
                        hi[c] = std::max(hi[c], model.layers[f].rgb[*j][c]);
                    }
                }
            if (model.domains[i]) {
                model.disagreement[i] = float(difference(lo, hi));
                if (!relative_counts.empty()) {
                    const auto neighbours = std::popcount(model.domains[i]) - 1;
                    bool complete = neighbours > 0;
                    for (std::size_t f = 0; f < model.layers.size(); ++f)
                        if (const auto j = model.layers[f].at(x, y))
                            complete &= relative_counts[f][*j] == neighbours;
                    model.relative_complete[i] = complete;
                    model.quality_complete_pixels += complete;
                    model.quality_abstained_overlap_pixels += neighbours > 0 && !complete;
                }
            }
        }
    if (config.prove_coverage_gaps) {
        if (surface.kind != SeriesSurfaceKind::planar)
            throw std::invalid_argument("Continuous coverage proof needs a planar chart");
        std::vector<CoverageGapView> views;
        for (std::size_t f = 0; f < images.size(); ++f) {
            const auto h = invert_homography(poses[f]);
            if (!h)
                throw std::invalid_argument("Singular coverage proof source");
            views.push_back({*h, images[f].width, images[f].height,
                             !deformations.empty() && deformations[f] ? &*deformations[f] : nullptr,
                             meshes.empty()?nullptr:&meshes[f]});
        }
        std::size_t candidates = 0;
        for (std::size_t p = 0; p < model.domains.size(); ++p)
            if (model.domains[p])
                for (auto q : {p % model.width + 1 < model.width ? p + 1 : no_node,
                               p + model.width < model.domains.size() ? p + model.width : no_node}) {
                    if (q == no_node || !model.domains[q] || (model.domains[p] & model.domains[q]))
                        continue;
                    if (++candidates > 8192)
                        throw std::runtime_error("Continuous coverage proof candidate budget exceeded");
                    const auto proof = prove_coverage_gap({double(canvas.origin_x) + p % model.width,
                                                           double(canvas.origin_y) + p / model.width},
                                                          {double(canvas.origin_x) + q % model.width,
                                                           double(canvas.origin_y) + q / model.width},
                                                          views);
                    if (proof.proved)
                        model.gaps.emplace((std::uint64_t(p) << 32) | q, proof);
                }
    }
    const auto weight = [&](std::size_t a, std::size_t b) {
        if (!model.domains[a] || !model.domains[b])
            return 0.F;
        double gradient = 0;
        for (const auto &layer : model.layers) {
            const auto p = layer.at(a % model.width, a / model.width),
                       q = layer.at(b % model.width, b / model.width);
            if (p && q)
                gradient = std::max(gradient, difference(layer.rgb[*p], layer.rgb[*q]));
        }
        return float((config.smoothness +
                      config.disagreement_strength * std::max(model.disagreement[a], model.disagreement[b])) *
                     (1 + config.edge_strength * gradient));
    };
    for (std::size_t y = 0; y < model.height; ++y)
        for (std::size_t x = 0; x < model.width; ++x) {
            const auto i = y * model.width + x;
            if (x + 1 < model.width)
                model.horizontal[i] = weight(i, i + 1);
            if (y + 1 < model.height)
                model.vertical[i] = weight(i, i + model.width);
        }
    return model;
}
struct SeamAudit {
    std::size_t seams = 0, unknown = 0;
    std::size_t radiance_disagreements = 0;
    double maximum_excess = 0, maximum_radiance_difference = 0;
    std::vector<std::pair<std::size_t, std::size_t>> conflicting, unavailable;
    std::vector<SeriesSubpixelSeam> subpixel_seams;
};
struct TransitionEvidence {
    bool known = false;
    double cross_jump = 0, native_jump = 0, excess = 0, radiance_difference = 0;
    std::optional<SubpixelBridge> subpixel;
};
TransitionEvidence transition_evidence(const Model &m, std::size_t a, std::size_t b, std::size_t first,
                                       std::size_t second) {
    TransitionEvidence out;
    if (m.handoffs.contains(a) || m.handoffs.contains(b)) {
        const auto &left = m.selected_rgb(a, first), &right = m.selected_rgb(b, second);
        std::array<bool, 15> contributors{};
        m.contributors(a, first, contributors);
        m.contributors(b, second, contributors);
        std::array<double, 3> native{};
        for (std::size_t source = 0; source < m.layers.size(); ++source)
            if (contributors[source]) {
                const auto &layer = m.layers[source];
                const auto p = layer.at(a % m.width, a / m.width), q = layer.at(b % m.width, b / m.width);
                if (!p || !q)
                    continue;
                out.known = true;
                for (std::size_t c = 0; c < 3; ++c)
                    native[c] = std::max(native[c], std::abs(double(layer.rgb[*p][c]) - layer.rgb[*q][c]));
            }
        out.cross_jump = difference(left, right);
        for (std::size_t c = 0; c < 3; ++c)
            out.excess = std::max(out.excess, std::max(0., std::abs(double(left[c]) - right[c]) - native[c]));
        out.native_jump = *std::max_element(native.begin(), native.end());
        for (auto p : {a, b})
            for (std::size_t f = 0; f < m.layers.size(); ++f)
                if (contributors[f])
                    for (std::size_t g = f + 1; g < m.layers.size(); ++g)
                        if (contributors[g]) {
                            const auto i = m.layers[f].at(p % m.width, p / m.width),
                                       j = m.layers[g].at(p % m.width, p / m.width);
                            if (i && j)
                                out.radiance_difference =
                                    std::max(out.radiance_difference,
                                             difference(m.layers[f].rgb[*i], m.layers[g].rgb[*j]));
                        }
        return out;
    }
    const auto ap = m.layers[first].at(a % m.width, a / m.width),
               aq = m.layers[first].at(b % m.width, b / m.width);
    const auto bp = m.layers[second].at(a % m.width, a / m.width),
               bq = m.layers[second].at(b % m.width, b / m.width);
    if (!ap || !bq)
        throw std::logic_error("Directed seam selected an unobserved endpoint");
    out.cross_jump = difference(m.layers[first].rgb[*ap], m.layers[second].rgb[*bq]);
    if (!aq && !bp && m.original_rgb) {
        const Point2d p{double(a % m.width), double(a / m.width)},
            q{double(b % m.width), double(b / m.width)};
        const auto bridge = measure_subpixel_bridge(
            p, q, [&](Point2d at) { return m.original_rgb(first, at); },
            [&](Point2d at) { return m.original_rgb(second, at); });
        if (bridge.observed) {
            out.known = true;
            // Audit actual cached output endpoints, not the fractional
            // sampler's independently rounded reconstruction of those ends.
            for (std::size_t c = 0; c < 3; ++c)
                out.excess = std::max(out.excess, std::max(0., std::abs(double(m.layers[first].rgb[*ap][c]) -
                                                                        m.layers[second].rgb[*bq][c]) -
                                                                   bridge.native_contrast[c]));
            out.radiance_difference = bridge.mismatch;
            out.native_jump = *std::max_element(bridge.native_contrast.begin(), bridge.native_contrast.end());
            out.subpixel = bridge;
            return out;
        }
    }
    if (aq) {
        out.known = true;
        out.native_jump = difference(m.layers[first].rgb[*ap], m.layers[first].rgb[*aq]);
        out.radiance_difference = std::max(out.radiance_difference,
                                           difference(m.layers[first].rgb[*aq], m.layers[second].rgb[*bq]));
    }
    if (bp) {
        out.known = true;
        out.native_jump =
            std::max(out.native_jump, difference(m.layers[second].rgb[*bp], m.layers[second].rgb[*bq]));
        out.radiance_difference = std::max(out.radiance_difference,
                                           difference(m.layers[first].rgb[*ap], m.layers[second].rgb[*bp]));
    }
    // A strong red edge must not excuse an artificial green/blue jump.
    for (std::size_t c = 0; c < 3; ++c) {
        double native = 0;
        if (aq)
            native = std::abs(double(m.layers[first].rgb[*ap][c]) - m.layers[first].rgb[*aq][c]);
        if (bp)
            native = std::max(native,
                              std::abs(double(m.layers[second].rgb[*bp][c]) - m.layers[second].rgb[*bq][c]));
        const auto cross = std::abs(double(m.layers[first].rgb[*ap][c]) - m.layers[second].rgb[*bq][c]);
        out.excess = std::max(out.excess, std::max(0., cross - native));
    }
    return out;
}
SeamAudit audit_seams(const Model &model, std::span<const std::uint8_t> labels, double threshold,
                     bool include_forced_border=true) {
    SeamAudit audit;
    model.edges([&](std::size_t a, std::size_t b, double) {
        if(!include_forced_border && model.border_review(a,b))return;
        if (labels[a] == labels[b] && !model.handoffs.contains(a) && !model.handoffs.contains(b))
            return;
        ++audit.seams;
        const auto evidence = transition_evidence(model, a, b, labels[a], labels[b]);
        if (evidence.subpixel)
            audit.subpixel_seams.push_back({a, b, model.layers[labels[a]].original,
                                            model.layers[labels[b]].original, *evidence.subpixel});
        audit.unknown += !evidence.known;
        if (!evidence.known)
            audit.unavailable.emplace_back(a, b);
        audit.maximum_excess = std::max(audit.maximum_excess, evidence.excess);
        audit.maximum_radiance_difference =
            std::max(audit.maximum_radiance_difference, evidence.radiance_difference);
        audit.radiance_disagreements += evidence.known && evidence.radiance_difference > threshold;
        if (evidence.known && evidence.excess > threshold)
            audit.conflicting.emplace_back(a, b);
    });
    return audit;
}
bool transition_safe(const Model &m, std::size_t a, std::size_t b, std::size_t first, std::size_t second,
                     double threshold) {
    if (m.gap(a, b))
        return true;
    if(m.border_review(a,b))return true; // Solver only; the final raw audit keeps this conflict.
    if (first == second && !m.handoffs.contains(a) && !m.handoffs.contains(b))
        return true;
    const auto e = transition_evidence(m, a, b, first, second);
    return e.known && e.excess <= threshold;
}
bool propose_convex_handoff(Model &m, const SeriesComposition &out, std::size_t reference, double threshold,
                            std::size_t maximum_pixels) {
    std::vector<std::size_t> points;
    for (const auto &edge : out.atlas_constraint_core)
        for (const auto cell : {edge.first_cell, edge.second_cell})
            if (cell[2] == 1 && cell[3] == 1)
                points.push_back(cell[1] * m.width + cell[0]);
    std::sort(points.begin(), points.end());
    points.erase(std::unique(points.begin(), points.end()), points.end());
    for (auto p : points) {
        if (std::popcount(m.domains[p]) != 2 || (m.domains[p] & (1U << reference)))
            continue;
        std::vector<std::size_t> sources;
        for (std::size_t f = 0; f < m.layers.size(); ++f)
            if (m.domains[p] & (1U << f))
                sources.push_back(f);
        std::vector<std::vector<ConvexHandoffEdge>> edges;
        bool known = true;
        for (auto q :
             {p % m.width ? p - 1 : no_node, p % m.width + 1 < m.width ? p + 1 : no_node,
              p >= m.width ? p - m.width : no_node, p + m.width < m.domains.size() ? p + m.width : no_node}) {
            if (q == no_node || !m.domains[q] || m.gap(p, q))
                continue;
            std::vector<ConvexHandoffEdge> options;
            for (std::size_t neighbour = 0; neighbour < m.layers.size(); ++neighbour)
                if (m.domains[q] & (1U << neighbour)) {
                    std::array<bool, 15> used{};
                    used[sources[0]] = used[sources[1]] = true;
                    m.contributors(q, neighbour, used);
                    ConvexHandoffEdge e;
                    e.neighbour = m.selected_rgb(q, neighbour);
                    bool full = false;
                    for (std::size_t f = 0; f < m.layers.size(); ++f)
                        if (used[f]) {
                            const auto &l = m.layers[f];
                            const auto a = l.at(p % m.width, p / m.width), b = l.at(q % m.width, q / m.width);
                            if (!a || !b)
                                continue;
                            full = true;
                            for (std::size_t c = 0; c < 3; ++c)
                                e.native_contrast[c] = std::max(
                                    e.native_contrast[c], std::abs(double(l.rgb[*a][c]) - l.rgb[*b][c]));
                        }
                    if (full)
                        options.push_back(e);
                }
            if (options.empty()) {
                known = false;
                break;
            }
            edges.push_back(std::move(options));
        }
        if (!known || edges.empty())
            continue;
        const auto prior = m.handoffs.find(p);
        if (prior == m.handoffs.end() && m.handoffs.size() >= maximum_pixels)
            continue;
        const std::span<const Colour> tried = prior == m.handoffs.end()
                                                  ? std::span<const Colour>{}
                                                  : std::span<const Colour>{prior->second.tried};
        const auto &a = m.layers[sources[0]], &b = m.layers[sources[1]];
        const auto value =
            propose_convex_handoff_options(a.rgb[*a.at(p % m.width, p / m.width)],
                                           b.rgb[*b.at(p % m.width, p / m.width)], edges, threshold, tried);
        if (!value.feasible)
            continue;
        if (prior == m.handoffs.end())
            m.handoffs.emplace(p, Model::Handoff{sources[0], sources[1], value, {value.rgb}});
        else {
            prior->second.value = value;
            prior->second.tried.push_back(value.rgb);
        }
        return true;
    }
    return false;
}
struct AtlasCell {
    std::size_t left, top, right, bottom;
};
struct OuterHandoffSeed {
    bool feasible = false;
    std::vector<std::uint8_t> labels;
    std::vector<std::size_t> blocked_pixels;
    std::string_view status = "not_processed";
};
bool possible_outer_handoff(const Model &m, std::size_t a, std::size_t b, std::size_t first,
                            std::size_t second, bool free_a, bool free_b, double threshold) {
    std::array<ConvexHandoffNode, 2> nodes{};
    std::size_t count = 0;
    std::array<bool, 15> used{};
    const auto append = [&](std::size_t p) {
        std::array<std::size_t, 2> ids{};
        std::size_t n = 0;
        for (std::size_t f = 0; f < m.layers.size(); ++f)
            if (m.domains[p] & (1U << f)) {
                if (n == 2)
                    throw std::logic_error("Released convex pixel is not binary");
                ids[n++] = f;
            }
        if (n != 2)
            throw std::logic_error("Released convex pixel lost an original source");
        used[ids[0]] = used[ids[1]] = true;
        nodes[count++] = {m.layers[ids[0]].rgb[*m.layers[ids[0]].at(p % m.width, p / m.width)],
                          m.layers[ids[1]].rgb[*m.layers[ids[1]].at(p % m.width, p / m.width)]};
    };
    if (free_a)
        append(a);
    else
        m.contributors(a, first, used);
    if (free_b)
        append(b);
    else
        m.contributors(b, second, used);
    ConvexHandoffEdge evidence;
    bool observed = false;
    for (std::size_t f = 0; f < m.layers.size(); ++f)
        if (used[f]) {
            const auto p = m.layers[f].at(a % m.width, a / m.width),
                       q = m.layers[f].at(b % m.width, b / m.width);
            if (!p || !q)
                continue;
            observed = true;
            for (unsigned c = 0; c < 3; ++c)
                evidence.native_contrast[c] =
                    std::max(evidence.native_contrast[c],
                             std::abs(double(m.layers[f].rgb[*p][c]) - m.layers[f].rgb[*q][c]));
        }
    if (!observed)
        return false;
    if (free_a && free_b) {
        const std::array<ConvexHandoffLink, 1> edge{{{0, 1, evidence}}};
        return find_convex_handoff_group(nodes, edge, threshold).feasible;
    }
    evidence.neighbour = free_a ? m.selected_rgb(b, second) : m.selected_rgb(a, first);
    return find_convex_handoff(nodes[0].first, nodes[0].second, std::span(&evidence, 1), threshold).feasible;
}
OuterHandoffSeed local_handoff_seed(const Model &m, std::span<const std::size_t> free_pixels,
                                    std::span<const std::uint8_t> current, double threshold) {
    // A proposal for ONE causal patch must not require all other unresolved
    // atlas cores to become feasible first. Retain its boundary source domains
    // and every internal/incident edge. The complete, unrelaxed raster is
    // audited by coarse_cut after installing the proposed original-RGB values.
    std::vector<std::size_t> pixels(free_pixels.begin(), free_pixels.end());
    const auto neighbours = [&](std::size_t p) {
        return std::array<std::size_t, 4>{
            p % m.width ? p - 1 : no_node, p % m.width + 1 < m.width ? p + 1 : no_node,
            p >= m.width ? p - m.width : no_node, p + m.width < m.domains.size() ? p + m.width : no_node};
    };
    for (auto p : free_pixels)
        for (auto q : neighbours(p))
            if (q != no_node && m.domains[q] && !m.gap(p, q))
                pixels.push_back(q);
    std::sort(pixels.begin(), pixels.end());
    pixels.erase(std::unique(pixels.begin(), pixels.end()), pixels.end());
    const auto free = [&](std::size_t p) {
        return std::binary_search(free_pixels.begin(), free_pixels.end(), p);
    };
    const auto count = m.layers.size();
    std::vector<double> unary;
    std::vector<std::uint16_t> domains, rows;
    std::vector<SeamEdge> edges;
    for (auto p : pixels) {
        domains.push_back(m.domains[p]);
        for (std::size_t f = 0; f < count; ++f)
            unary.push_back((m.domains[p] & (1U << f)) ? m.unary(p, f) : 0);
    }
    for (std::size_t i = 0; i < pixels.size(); ++i)
        for (auto q : neighbours(pixels[i])) {
            const auto found = std::lower_bound(pixels.begin(), pixels.end(), q);
            if (found == pixels.end() || *found != q || std::size_t(found - pixels.begin()) <= i ||
                m.gap(pixels[i], q))
                continue;
            const auto j = std::size_t(found - pixels.begin());
            edges.push_back({i, j, 0});
            for (std::size_t f = 0; f < count; ++f) {
                std::uint16_t row = 0;
                if (domains[i] & (1U << f))
                    for (std::size_t g = 0; g < count; ++g)
                        if ((domains[j] & (1U << g)) &&
                            ((free(pixels[i]) || free(q))
                                 ? possible_outer_handoff(m, pixels[i], q, f, g, free(pixels[i]), free(q),
                                                          threshold)
                                 : transition_safe(m, pixels[i], q, f, g, threshold)))
                            row |= std::uint16_t(1U << g);
                rows.push_back(row);
            }
        }
    const auto assignment = solve_constraint_atlas(unary, count, edges, domains, rows);
    OuterHandoffSeed out;
    out.feasible = assignment.feasible;
    out.status = assignment.status;
    if (out.feasible) {
        out.labels.assign(current.begin(), current.end());
        for (std::size_t i = 0; i < pixels.size(); ++i)
            out.labels[pixels[i]] = assignment.labels[i];
    } else {
        for (auto i : assignment.conflict_nodes)
            out.blocked_pixels.push_back(pixels[i]);
    }
    return out;
}
using JointHandoffAttempt = std::vector<std::pair<std::size_t, Colour>>;
std::size_t propose_joint_handoff(Model &m, SeriesComposition &out, std::vector<std::uint8_t> &labels,
                                  std::size_t reference, double threshold, std::size_t budget,
                                  std::vector<JointHandoffAttempt> &history,
                                  std::vector<std::uint8_t> &limits) {
    auto &trial = out.joint_handoff_trials.emplace_back();
    trial.existing_pixels = m.handoffs.size();
    const auto refuse = [&](std::string_view status) -> std::size_t {
        trial.status = status;
        return 0;
    };
    const auto eligible = [&](std::size_t p) {
        return std::popcount(m.domains[p]) == 2 && !(m.domains[p] & (1U << reference));
    };
    std::vector<std::size_t> points;
    for (const auto &edge : out.atlas_constraint_core)
        for (const auto cell : {edge.first_cell, edge.second_cell})
            if (cell[2] == 1 && cell[3] == 1) {
                const auto p = cell[1] * m.width + cell[0];
                if (eligible(p))
                    points.push_back(p);
            }
    std::sort(points.begin(), points.end());
    points.erase(std::unique(points.begin(), points.end()), points.end());
    const auto neighbours = [&](std::size_t p) {
        return std::array<std::size_t, 4>{
            p % m.width ? p - 1 : no_node, p % m.width + 1 < m.width ? p + 1 : no_node,
            p >= m.width ? p - m.width : no_node, p + m.width < m.domains.size() ? p + m.width : no_node};
    };
    const auto within_budget = [&]() {
        trial.pixels = points.size();
        const auto added =
            std::count_if(points.begin(), points.end(), [&](auto p) { return !m.handoffs.contains(p); });
        return points.size() <= budget && m.handoffs.size() + std::size_t(added) <= budget;
    };
    for (std::size_t i = 0; i < points.size(); ++i) {
        if (!within_budget())
            return refuse("refused_connected_pixel_budget");
        for (auto q : neighbours(points[i]))
            if (q != no_node && m.handoffs.contains(q) && eligible(q) &&
                std::find(points.begin(), points.end(), q) == points.end())
                points.push_back(q);
    }
    if (points.size() < 2)
        return refuse("fewer_than_two_eligible_pixels");
    if (!within_budget())
        return refuse("refused_connected_pixel_budget");
    std::sort(points.begin(), points.end());
    auto seed_limits = limits;
    OuterHandoffSeed outside;
    for (std::size_t round = 0; round < budget + 16; ++round) {
        trial.outer_rounds = round + 1;
        for (std::size_t i = 0; i < points.size(); ++i) {
            if (!within_budget())
                return refuse("refused_outer_pixel_budget");
            seed_limits[points[i]] = 1;
            for (auto q : neighbours(points[i]))
                if (q != no_node && m.handoffs.contains(q) && eligible(q) &&
                    std::find(points.begin(), points.end(), q) == points.end())
                    points.push_back(q);
        }
        std::sort(points.begin(), points.end());
        outside = local_handoff_seed(m, points, labels, threshold);
        trial.outer_status = outside.status;
        if (!outside.feasible) {
            bool expanded = false;
            for (const auto p : outside.blocked_pixels) {
                if (eligible(p) && std::find(points.begin(), points.end(), p) == points.end()) {
                    points.push_back(p);
                    expanded = true;
                }
            }
            if (!expanded)
                return refuse("refused_no_expandable_outer_core");
            continue;
        }
        if (!within_budget())
            return refuse("refused_outer_pixel_budget");
        std::vector<std::array<std::size_t, 2>> sources;
        std::vector<ConvexHandoffNode> nodes;
        std::vector<ConvexHandoffLink> links;
        std::vector<std::size_t> boundary_pixels;
        for (auto p : points) {
            std::array<std::size_t, 2> ids{};
            std::size_t n = 0;
            for (std::size_t f = 0; f < m.layers.size(); ++f)
                if (m.domains[p] & (1U << f))
                    ids[n++] = f;
            sources.push_back(ids);
            nodes.push_back({m.layers[ids[0]].rgb[*m.layers[ids[0]].at(p % m.width, p / m.width)],
                             m.layers[ids[1]].rgb[*m.layers[ids[1]].at(p % m.width, p / m.width)]});
        }
        for (std::size_t i = 0; i < points.size(); ++i)
            for (auto q : neighbours(points[i])) {
                const auto p = points[i];
                if (q == no_node || !m.domains[q] || m.gap(p, q))
                    continue;
                const auto found = std::lower_bound(points.begin(), points.end(), q);
                const bool internal = found != points.end() && *found == q;
                const auto j = std::size_t(found - points.begin());
                if (internal && j < i)
                    continue;
                ConvexHandoffLink link;
                link.first = i;
                std::array<bool, 15> used{};
                used[sources[i][0]] = used[sources[i][1]] = true;
                if (internal) {
                    link.second = j;
                    used[sources[j][0]] = used[sources[j][1]] = true;
                } else {
                    auto owner = std::size_t(outside.labels[q]);
                    if (owner >= m.layers.size() || !(m.domains[q] & (1U << owner))) {
                        owner = 0;
                        while (!(m.domains[q] & (1U << owner)))
                            ++owner;
                    }
                    link.evidence.neighbour = m.selected_rgb(q, owner);
                    m.contributors(q, owner, used);
                }
                bool observed = false;
                for (std::size_t f = 0; f < m.layers.size(); ++f)
                    if (used[f]) {
                        const auto a = m.layers[f].at(p % m.width, p / m.width),
                                   b = m.layers[f].at(q % m.width, q / m.width);
                        if (!a || !b)
                            continue;
                        observed = true;
                        for (unsigned c = 0; c < 3; ++c)
                            link.evidence.native_contrast[c] =
                                std::max(link.evidence.native_contrast[c],
                                         std::abs(double(m.layers[f].rgb[*a][c]) - m.layers[f].rgb[*b][c]));
                    }
                if (!observed)
                    return refuse("unobserved_coupled_edge");
                links.push_back(link);
                boundary_pixels.push_back(internal ? no_node : q);
            }
        trial.links = links.size();
        if (links.empty())
            return refuse("no_coupled_edges");
        const auto result = find_convex_handoff_group(nodes, links, threshold,budget);
        trial.iterations += result.iterations;
        trial.maximum_excess = result.maximum_excess;
        if (!result.feasible) {
            // Only constraints that actually caused the interval contradiction
            // may enlarge the patch. Unrelated existing mixtures remain intact.
            bool expanded = false;
            for (auto link : result.conflicting_links) {
                const auto q = boundary_pixels[link];
                if (q != no_node && eligible(q) &&
                    std::find(points.begin(), points.end(), q) == points.end()) {
                    points.push_back(q);
                    expanded = true;
                }
            }
            if (expanded)
                continue;
            return refuse(result.status);
        }
        JointHandoffAttempt attempt;
        for (std::size_t i = 0; i < points.size(); ++i)
            attempt.emplace_back(points[i], result.nodes[i].rgb);
        if (std::find(history.begin(), history.end(), attempt) != history.end())
            return refuse("repeated_coupled_colours");
        history.push_back(attempt);
        std::size_t changed = 0;
        for (std::size_t i = 0; i < points.size(); ++i) {
            const auto previous = m.handoffs.find(points[i]);
            if (previous == m.handoffs.end()) {
                m.handoffs.emplace(
                    points[i],
                    Model::Handoff{sources[i][0], sources[i][1], result.nodes[i], {result.nodes[i].rgb}});
                ++changed;
            } else if (previous->second.value.rgb != result.nodes[i].rgb) {
                previous->second.value = result.nodes[i];
                previous->second.tried.push_back(result.nodes[i].rgb);
                ++changed;
            }
        }
        labels = std::move(outside.labels);
        limits = std::move(seed_limits);
        m.coupled_seed = true;
        trial.changed_pixels = changed;
        trial.status = "proposed_joint_original_rgb";
        return std::max<std::size_t>(1, changed);
    }
    return refuse("refused_outer_round_budget");
}
bool coarse_attempt(const Model &m, const SeriesCompositionConfig &config, std::vector<std::uint8_t> &labels,
                    SeriesComposition &out, std::span<const std::uint8_t> limits,
                    std::vector<AtlasCell> &blocked) {
    auto step = config.coarse_step;
    while (((m.width + step - 1) / step) * ((m.height + step - 1) / step) > 300000)
        ++step;
    const auto count = m.layers.size();
    constexpr auto absent = std::numeric_limits<std::uint32_t>::max();
    std::vector<std::uint32_t> owner(m.domains.size(), absent);
    std::vector<double> unary;
    std::vector<std::uint16_t> allowed;
    std::vector<std::size_t> sizes;
    std::vector<AtlasCell> cells;
    const auto cell = [&](auto &&self, std::size_t left, std::size_t top, std::size_t right,
                          std::size_t bottom) -> void {
        std::uint16_t common = std::uint16_t((1U << count) - 1);
        std::size_t observed = 0;
        std::size_t limit = step;
        std::array<double, 15> costs{};
        for (std::size_t y = top; y < bottom; ++y)
            for (std::size_t x = left; x < right; ++x) {
                const auto p = y * m.width + x;
                if (!m.domains[p])
                    continue;
                ++observed;
                limit = std::min(limit, std::size_t(limits[p]));
                common &= m.domains[p];
                for (std::size_t f = 0; f < count; ++f)
                    if (m.domains[p] & (1U << f))
                        costs[f] += m.unary(p, f);
            }
        if (!observed)
            return;
        if (!common || right - left > limit || bottom - top > limit) {
            if (right - left == 1 && bottom - top == 1)
                throw std::logic_error("Observed pixel has no source domain");
            const auto mx = left + (right - left + 1) / 2, my = top + (bottom - top + 1) / 2;
            self(self, left, top, mx, my);
            if (mx < right)
                self(self, mx, top, right, my);
            if (my < bottom)
                self(self, left, my, mx, bottom);
            if (mx < right && my < bottom)
                self(self, mx, my, right, bottom);
            return;
        }
        if (allowed.size() >= 300000)
            throw std::length_error("Adaptive seam atlas node budget");
        for (auto y = top; y < bottom; ++y)
            for (auto x = left; x < right; ++x)
                if (m.domains[y * m.width + x])
                    owner[y * m.width + x] = std::uint32_t(allowed.size());
        allowed.push_back(common);
        sizes.push_back(observed);
        cells.push_back({left, top, right, bottom});
        unary.insert(unary.end(), costs.begin(), costs.begin() + std::ptrdiff_t(count));
    };
    try {
        for (std::size_t y = 0; y < m.height; y += step)
            for (std::size_t x = 0; x < m.width; x += step)
                cell(cell, x, y, std::min(m.width, x + step), std::min(m.height, y + step));
    } catch (const std::length_error &) {
        out.coarse_nodes = allowed.size();
        out.coarse_step_used = step;
        out.status = "refused_adaptive_atlas_node_budget";
        return false;
    }
    std::vector<SeamEdge> edges;
    std::vector<std::uint16_t> safe_rows;
    std::unordered_map<std::uint64_t, std::size_t> edge_ids;
    m.edges([&](std::size_t a, std::size_t b, double weight) {
        auto na = owner[a], nb = owner[b];
        if (na == absent || nb == absent)
            throw std::logic_error("Adaptive atlas omitted observed source support");
        if (na == nb)
            return;
        if (na > nb) {
            std::swap(na, nb);
            std::swap(a, b);
        }
        const auto [it, inserted] = edge_ids.emplace((std::uint64_t(na) << 32) | nb, edges.size());
        const auto e = it->second;
        if (inserted) {
            edges.push_back({na, nb, 0});
            safe_rows.insert(safe_rows.end(), count, std::uint16_t((1U << count) - 1));
        }
        edges[e].weight += weight;
        for (std::size_t f = 0; f < count; ++f)
            if (allowed[na] & (1U << f))
                for (std::size_t g = 0; g < count; ++g)
                    if ((allowed[nb] & (1U << g)) && (safe_rows[e * count + f] & (1U << g)) &&
                        !transition_safe(m, a, b, f, g, config.conflict_threshold))
                        safe_rows[e * count + f] &= std::uint16_t(~(1U << g));
    });
    if (edges.size() > 1200000) {
        out.status = "refused_adaptive_atlas_edge_budget";
        return false;
    }
    out.coarse_step_used = step;
    out.coarse_nodes = allowed.size();
    const auto safe = [&](std::size_t e, std::uint8_t a, std::uint8_t b) {
        return bool(safe_rows[e * count + a] & (1U << b));
    };
    std::vector<std::uint8_t> current(allowed.size(), 255);
    double energy = 0;
    std::vector<std::size_t> seeds(count), best_order, best_blocked, failed;
    std::array<std::size_t, 15> seed_coverage{};
    std::iota(seeds.begin(), seeds.end(), 0);
    for (std::size_t f = 0; f < count; ++f)
        for (std::size_t p = 0; p < allowed.size(); ++p)
            if (allowed[p] & (1U << f))
                seed_coverage[f] += sizes[p];
    std::sort(seeds.begin(), seeds.end(), [&](auto a, auto b) {
        return seed_coverage[a] != seed_coverage[b] ? seed_coverage[a] > seed_coverage[b] : a < b;
    });
    const auto construct = [&](std::size_t seed) {
        std::array<bool, 15> inserted{};
        std::fill(current.begin(), current.end(), 255);
        out.atlas_source_order.clear();
        for (std::size_t added = 0; added < count; ++added) {
            failed.clear();
            std::vector<std::size_t> candidates;
            std::array<std::size_t, 15> overlap{}, coverage{};
            for (std::size_t f = 0; f < count; ++f)
                if (!inserted[f]) {
                    candidates.push_back(f);
                    for (std::size_t p = 0; p < allowed.size(); ++p)
                        if (allowed[p] & (1U << f)) {
                            coverage[f] += sizes[p];
                            if (current[p] != 255)
                                overlap[f] += sizes[p];
                        }
                }
            std::sort(candidates.begin(), candidates.end(), [&](auto a, auto b) {
                if (!added && (a == seed || b == seed))
                    return a == seed && b != seed;
                if (overlap[a] != overlap[b])
                    return overlap[a] > overlap[b];
                if (coverage[a] != coverage[b])
                    return coverage[a] > coverage[b];
                return a < b;
            });
            bool success = false;
            for (const auto f : candidates) {
                auto fit = fuse_safe_source(unary, count, edges, allowed, current, f, safe);
                if (!fit.feasible) {
                    failed.insert(failed.end(), fit.blocked_nodes.begin(), fit.blocked_nodes.end());
                    continue;
                }
                current = std::move(fit.labels);
                energy = fit.energy;
                inserted[f] = true;
                out.atlas_source_order.push_back(m.layers[f].original);
                success = true;
                break;
            }
            if (!success) {
                return false;
            }
        }
        return true;
    };
    bool complete = m.coupled_seed;
    if (complete) {
        for (std::size_t p = 0; p < owner.size(); ++p)
            if (owner[p] != absent) {
                const auto f = labels[p];
                const auto node = owner[p];
                if (f >= count || !(allowed[node] & (1U << f)) ||
                    (current[node] != 255 && current[node] != f)) {
                    complete = false;
                    break;
                }
                current[node] = f;
            }
        if (complete)
            for (std::size_t e = 0; e < edges.size(); ++e)
                if (!safe(e, current[edges[e].a], current[edges[e].b])) {
                    complete = false;
                    break;
                }
        if (complete) {
            out.atlas_source_order.clear();
            for (auto f : seeds)
                out.atlas_source_order.push_back(m.layers[f].original);
            for (std::size_t i = 0; i < current.size(); ++i)
                energy += unary[i * count + current[i]];
            for (const auto &edge : edges)
                if (current[edge.a] != current[edge.b])
                    energy += edge.weight;
        }
    }
    std::optional<ConstraintAtlas> propagation_failure;
    if (!complete && config.convex_handoff_repair) {
        ConstraintAtlasConfig probe_config;
        probe_config.maximum_decisions = 1;
        auto probe = solve_constraint_atlas(unary, count, edges, allowed, safe_rows, probe_config);
        // A root contradiction already proves that NO insertion order can
        // satisfy this exact cell graph. Coarse cells must refine their causal
        // core; native cells may propose a measured convex handoff. Neither
        // case benefits from rerunning impossible sequential max-flow seeds.
        if (probe.status == "constraint_atlas_infeasible" && !probe.conflict_nodes.empty())
            propagation_failure = std::move(probe);
    }
    if (!complete && !propagation_failure)
        for (const auto seed : seeds) {
            ++out.atlas_seed_attempts;
            if (construct(seed)) {
                complete = true;
                break;
            }
            std::sort(failed.begin(), failed.end());
            failed.erase(std::unique(failed.begin(), failed.end()), failed.end());
            if (out.atlas_source_order.size() > best_order.size() ||
                (out.atlas_source_order.size() == best_order.size() &&
                 (best_blocked.empty() || failed.size() < best_blocked.size()))) {
                best_order = out.atlas_source_order;
                best_blocked = failed;
            }
        }
    if (complete && !m.handoffs.empty())
        for (std::size_t e = 0; e < edges.size(); ++e)
            if (!(safe_rows[e * count + current[edges[e].a]] & (1U << current[edges[e].b]))) {
                complete = false;
                break;
            }
    if (!complete) {
        // Sequential source insertion can fail even when a simultaneous
        // multi-label assignment exists. Search the ORIGINAL hard domains;
        // no source, edge, colour threshold or observed pixel is removed.
        const auto joint = propagation_failure
                               ? std::move(*propagation_failure)
                               : solve_constraint_atlas(unary, count, edges, allowed, safe_rows);
        ++out.constraint_atlas_attempts;
        out.constraint_atlas_revisions += joint.revisions;
        out.constraint_atlas_decisions += joint.decisions;
        out.constraint_atlas_status = joint.status;
        out.constraint_atlas_core_nodes = joint.conflict_nodes.size();
        out.constraint_atlas_core_edges = joint.conflict_edges.size();
        out.atlas_constraint_core.clear();
        const auto original_mask = [&](std::uint16_t mask) {
            std::uint16_t result = 0;
            for (std::size_t f = 0; f < count; ++f)
                if (mask & (1U << f))
                    result |= std::uint16_t(1U << m.layers[f].original);
            return result;
        };
        for (auto e : joint.conflict_edges) {
            const auto &edge = edges[e];
            const auto rectangle = [&](std::size_t node) {
                const auto &c = cells[node];
                return std::array<std::size_t, 4>{c.left, c.top, c.right - c.left, c.bottom - c.top};
            };
            SeriesAtlasCoreEdge proof;
            proof.first_cell = rectangle(edge.a);
            proof.second_cell = rectangle(edge.b);
            proof.first_sources = original_mask(allowed[edge.a]);
            proof.second_sources = original_mask(allowed[edge.b]);
            for (std::size_t f = 0; f < count; ++f)
                if (allowed[edge.a] & (1U << f))
                    proof.allowed_target[m.layers[f].original] = original_mask(safe_rows[e * count + f]);
            out.atlas_constraint_core.push_back(proof);
        }
        if (!joint.feasible && !joint.conflict_nodes.empty()) {
            // Joint infeasibility must refine its own causal cells, not an
            // unrelated binary insertion failure elsewhere in the canvas.
            best_blocked.insert(best_blocked.end(), joint.conflict_nodes.begin(), joint.conflict_nodes.end());
            std::sort(best_blocked.begin(), best_blocked.end());
            best_blocked.erase(std::unique(best_blocked.begin(), best_blocked.end()), best_blocked.end());
        }
        if (joint.feasible) {
            current = joint.labels;
            out.atlas_source_order.clear();
            for (auto source : seeds)
                out.atlas_source_order.push_back(m.layers[source].original);
            energy = 0;
            for (std::size_t p = 0; p < current.size(); ++p)
                energy += unary[p * count + current[p]];
            for (const auto &edge : edges)
                if (current[edge.a] != current[edge.b])
                    energy += edge.weight;
            complete = true;
        }
    }
    if (!complete) {
        out.atlas_source_order = std::move(best_order);
        out.atlas_blocked_nodes = best_blocked.size();
        for (const auto p : best_blocked)
            blocked.push_back(cells[p]);
        out.status = "refused_no_safe_complete_atlas";
        return false;
    }
    out.atlas_blocked_nodes = 0;
    out.constraint_atlas_core_nodes = out.constraint_atlas_core_edges = 0;
    out.atlas_constraint_core.clear();
    if (out.constraint_atlas_status == "constraint_atlas_infeasible")
        out.constraint_atlas_status = "resolved_by_native_refinement";
    for (const auto label : current)
        if (label == 255)
            throw std::logic_error("Safe atlas construction lost a frame footprint");
    bool stationary = false;
    for (std::size_t round = 0; round < config.maximum_rounds; ++round) {
        bool changed = false;
        for (std::size_t f = 0; f < count; ++f) {
            auto fit = fuse_safe_source(unary, count, edges, allowed, current, f, safe);
            if (!fit.feasible)
                throw std::logic_error("Keeping an existing safe atlas became infeasible");
            if (fit.energy < energy - 1e-10 * std::max(1., energy)) {
                // Binary fusion assumes equal-label diagonals are safe. A
                // mixed observation may violate that assumption: verify ALL
                // original hard rows, including equal labels, before adoption.
                if(!m.handoffs.empty()) {
                    bool safe_update=true;
                    for(std::size_t e=0;e<edges.size();++e)
                        if(!(safe_rows[e*count+fit.labels[edges[e].a]]&(1U<<fit.labels[edges[e].b]))) {
                            safe_update=false;break;
                        }
                    if(!safe_update)continue;
                }
                energy = fit.energy;
                current = std::move(fit.labels);
                changed = true;
            }
        }
        if (!changed) {
            stationary = true;
            break;
        }
    }
    if (!stationary) {
        out.status = "refused_coarse_expansion_budget";
        return false;
    }
    for (std::size_t p = 0; p < labels.size(); ++p)
        if (owner[p] != absent)
            labels[p] = current[owner[p]];
    out.coarse_energy = m.energy(labels);
    if (std::abs(out.coarse_energy - energy) > 1e-7 * std::max(1., energy))
        throw std::logic_error("Atlas cost differs from the full native objective");
    const auto audit = audit_seams(m, labels, config.conflict_threshold,false);
    if (audit.unknown || !audit.conflicting.empty())
        throw std::logic_error("Coarse atlas missed a native unsafe transition");
    return true;
}
bool coarse_cut(const Model &m, const SeriesCompositionConfig &config, std::vector<std::uint8_t> &labels,
                std::vector<std::uint8_t> &ambiguous, SeriesComposition &out,
                std::vector<std::uint8_t> *retained_limits = nullptr) {
    ambiguous.assign(m.domains.size(), 0);
    auto step = config.coarse_step;
    while (((m.width + step - 1) / step) * ((m.height + step - 1) / step) > 300000)
        ++step;
    std::vector<std::uint8_t> local_limits;
    auto &limits = retained_limits ? *retained_limits : local_limits;
    if (limits.empty())
        limits.assign(m.domains.size(), std::uint8_t(step));
    else if (limits.size() != m.domains.size())
        throw std::logic_error("Retained atlas partition lost immutable geometry");
    for (const auto &[pixel, value] : m.handoffs) {
        (void)value;
        limits[pixel] = 1;
    }
    for (std::size_t attempt = 0; attempt < 16; ++attempt) {
        std::vector<AtlasCell> blocked;
        const auto safe = coarse_attempt(m, config, labels, out, limits, blocked);
        std::size_t maximum_side = 0;
        for (const auto &cell : blocked)
            maximum_side = std::max({maximum_side, cell.right - cell.left, cell.bottom - cell.top});
        out.atlas_refinement_log.push_back({attempt, out.coarse_nodes, out.constraint_atlas_core_nodes,
                                            out.constraint_atlas_core_edges, maximum_side,
                                            safe ? "safe_complete_atlas" : out.status});
        if (safe)
            return true;
        if (out.status != "refused_no_safe_complete_atlas")
            return false;
        // A self-contained causal contradiction whose ENTIRE core is already
        // single-pixel cannot be repaired by splitting unrelated greedy cells.
        // Preserve that proof for geometry/mixed-source repair instead of
        // exhausting the spatial budget elsewhere in the canvas.
        if (out.constraint_atlas_status == "constraint_atlas_infeasible" &&
            !out.atlas_constraint_core.empty() &&
            std::all_of(out.atlas_constraint_core.begin(), out.atlas_constraint_core.end(),
                        [](const auto &e) {
                            return e.first_cell[2] == 1 && e.first_cell[3] == 1 && e.second_cell[2] == 1 &&
                                   e.second_cell[3] == 1;
                        }))
            return false;
        bool refined = false;
        for (const auto &cell : blocked) {
            const auto size = std::max(cell.right - cell.left, cell.bottom - cell.top);
            if (size <= 1)
                continue;
            const auto next = std::uint8_t((size + 1) / 2);
            for (auto y = cell.top; y < cell.bottom; ++y)
                for (auto x = cell.left; x < cell.right; ++x) {
                    auto &limit = limits[y * m.width + x];
                    if (limit > next) {
                        limit = next;
                        refined = true;
                    }
                }
        }
        if (!refined) {
            for (const auto &cell : blocked)
                for (auto y = cell.top; y < cell.bottom; ++y)
                    for (auto x = cell.left; x < cell.right; ++x) {
                        for (std::size_t a = 0; a < m.layers.size(); ++a)
                            if (const auto ia = m.layers[a].at(x, y))
                                for (std::size_t b = a + 1; b < m.layers.size(); ++b)
                                    if (const auto ib = m.layers[b].at(x, y))
                                        out.atlas_witnesses.push_back(
                                            {x, y, m.layers[a].original, m.layers[b].original,
                                             difference(m.layers[a].rgb[*ia], m.layers[b].rgb[*ib])});
                    }
            return false;
        }
        ++out.atlas_resolution_refinements;
    }
    out.status = "refused_atlas_spatial_refinement_budget";
    return false;
}
struct RegionRefinement {
    bool ok = false, changed = false;
    bool stationary = false, work_limited = false;
};
RegionRefinement solve_refine_region(const Model &m, const SeriesCompositionConfig &config,
                                     std::vector<std::uint8_t> &labels, SeriesComposition &out,
                                     std::vector<std::size_t> queue, std::vector<std::size_t> &nodes,
                                     bool accept_feasible_progress = false) {
    if (queue.size() > config.maximum_refine_nodes) {
        out.status = "refused_refine_region_node_budget";
        return {false, false, false, true};
    }
    if (queue.size() > config.maximum_refine_work_nodes - out.refine_work_nodes) {
        out.status = "refused_tiled_seam_work_budget";
        return {false, false, false, true};
    }
    out.refine_work_nodes += queue.size();
    out.refine_nodes = std::max(out.refine_nodes, queue.size());
    ++out.refine_cuts;
    std::sort(queue.begin(), queue.end());
    struct ResetNodes {
        std::vector<std::size_t> &nodes;
        std::span<const std::size_t> queue;
        ~ResetNodes() {
            for (const auto p : queue)
                nodes[p] = no_node;
        }
    } reset{nodes, queue};
    const auto count = m.layers.size();
    std::vector<double> unary(queue.size() * count);
    std::vector<std::uint16_t> allowed;
    std::vector<std::uint8_t> initial;
    for (std::size_t i = 0; i < queue.size(); ++i) {
        const auto p = queue[i];
        nodes[p] = i;
        allowed.push_back(m.repair_allowed.empty() ? m.domains[p] : m.domains[p] & m.repair_allowed[p]);
        initial.push_back(labels[p]);
        for (std::size_t f = 0; f < count; ++f)
            if (m.domains[p] & (1U << f))
                unary[i * count + f] = m.unary(p, f);
    }
    std::vector<SeamEdge> edges;
    for (std::size_t i = 0; i < queue.size(); ++i) {
        const auto p = queue[i];
        const auto add = [&](std::size_t q, double weight) {
            weight *= m.edge_scale;
            if (!m.domains[q])
                return;
            const auto other = nodes[q];
            if (other != no_node) {
                if (p < q)
                    edges.push_back({i, other, weight});
            } else
                for (std::size_t f = 0; f < count; ++f) {
                    unary[i * count + f] += weight * (f != labels[q]);
                    if ((allowed[i] & (1U << f)) &&
                        !transition_safe(m, p, q, f, labels[q], config.conflict_threshold))
                        allowed[i] &= std::uint16_t(~(1U << f));
                }
        };
        if (p % m.width)
            add(p - 1, m.horizontal[p - 1]);
        if (p % m.width + 1 < m.width)
            add(p + 1, m.horizontal[p]);
        if (p >= m.width)
            add(p - m.width, m.vertical[p - m.width]);
        if (p + m.width < m.domains.size())
            add(p + m.width, m.vertical[p]);
    }
    auto current = initial;
    double energy = 0;
    for (std::size_t i = 0; i < queue.size(); ++i) {
        if (!(allowed[i] & (1U << current[i])))
            throw std::logic_error("Safe atlas lost a fixed-boundary source");
        energy += unary[i * count + current[i]];
    }
    for (const auto &e : edges)
        energy += e.weight * (current[e.a] != current[e.b]);
    const auto before = energy;
    const auto safe = [&](std::size_t e, std::uint8_t a, std::uint8_t b) {
        return transition_safe(m, queue[edges[e].a], queue[edges[e].b], a, b, config.conflict_threshold);
    };
    bool stationary = false;
    for (std::size_t round = 0; round < config.maximum_rounds; ++round) {
        bool changed = false;
        for (std::size_t f = 0; f < count; ++f) {
            auto fit = fuse_safe_source(unary, count, edges, allowed, current, f, safe);
            if (!fit.feasible)
                throw std::logic_error("Existing native safe seam became infeasible");
            if (fit.energy < energy - 1e-10 * std::max(1., energy)) {
                energy = fit.energy;
                current = std::move(fit.labels);
                changed = true;
            }
        }
        if (!changed) {
            stationary = true;
            break;
        }
    }
    if (!stationary) {
        out.status = "refused_full_resolution_expansion_budget";
        if (!accept_feasible_progress) return {false, false, false, true};
    }
    if (energy > before + 1e-8 * std::max(1., before))
        throw std::logic_error("Refinement increased the unchanged local/global-boundary objective");
    RegionRefinement result{true, false, stationary, !stationary};
    for (std::size_t i = 0; i < queue.size(); ++i) {
        result.changed |= labels[queue[i]] != current[i];
        labels[queue[i]] = current[i];
    }
    return result;
}
bool refine_cut(const Model &m, const SeriesCompositionConfig &config, std::size_t radius,
                std::span<const std::uint8_t> ambiguous, std::vector<std::uint8_t> &labels,
                SeriesComposition &out, bool accept_feasible_progress = false) {
    std::vector<std::uint8_t> distance(m.domains.size(), 255);
    std::vector<std::size_t> queue;
    const auto seed = [&](std::size_t p) {
        if (m.domains[p] && distance[p] == 255) {
            distance[p] = 0;
            queue.push_back(p);
        }
    };
    m.edges([&](std::size_t a, std::size_t b, double) {
        if (labels[a] != labels[b]) {
            seed(a);
            seed(b);
        }
    });
    for (std::size_t p = 0; p < ambiguous.size(); ++p)
        if (ambiguous[p])
            seed(p);
    for (std::size_t at = 0; at < queue.size(); ++at) {
        const auto p = queue[at];
        if (distance[p] >= radius)
            continue;
        const auto visit = [&](std::size_t q) {
            if (m.domains[q] && distance[q] == 255) {
                distance[q] = std::uint8_t(distance[p] + 1);
                queue.push_back(q);
            }
        };
        if (p % m.width)
            visit(p - 1);
        if (p % m.width + 1 < m.width)
            visit(p + 1);
        if (p >= m.width)
            visit(p - m.width);
        if (p + m.width < m.domains.size())
            visit(p + m.width);
    }
    out.graph_converged = false;
    out.refine_band_nodes = std::max(out.refine_band_nodes, queue.size());
    if (queue.empty()) {
        out.graph_converged = true;
        return true;
    }
    std::vector<std::size_t> nodes(m.domains.size(), no_node);
    if (queue.size() <= config.maximum_refine_nodes) {
        const auto result = solve_refine_region(m, config, labels, out, std::move(queue), nodes, accept_feasible_progress);
        out.graph_converged = result.ok && result.stationary;
        return result.ok;
    }
    const auto side = std::size_t(std::sqrt(double(config.maximum_refine_nodes)));
    if (side <= 2 * radius + 15) {
        out.status = "refused_full_resolution_seam_budget";
        return false;
    }
    out.tiled_refinement = true;
    const auto core = std::min(config.refine_tile_size, side - 2 * radius);
    const auto columns = (m.width + core - 1) / core;
    const auto rows = ((m.domains.size() / m.width) + core - 1) / core;
    std::vector<std::vector<std::size_t>> buckets(columns * rows);
    for (const auto p : queue) {
        buckets[(p / m.width / core) * columns + (p % m.width / core)].push_back(p);
    }
    std::vector<std::uint32_t> marks(m.domains.size());
    std::uint32_t epoch = 0;
    for (std::size_t sweep = 0; sweep < config.maximum_refine_sweeps; ++sweep) {
        bool changed = false;
        std::size_t processed = 0;
        ++out.refine_sweeps;
        for (std::size_t at = 0; at < buckets.size(); ++at) {
            const auto tile = sweep % 2 ? buckets.size() - 1 - at : at;
            if (buckets[tile].empty())
                continue;
            processed += buckets[tile].size();
            ++epoch;
            if (!epoch) {
                std::fill(marks.begin(), marks.end(), 0);
                ++epoch;
            }
            const auto x0 = (tile % columns) * core, y0 = (tile / columns) * core;
            const auto left = x0 > radius ? x0 - radius : 0;
            const auto top = y0 > radius ? y0 - radius : 0;
            const auto right = std::min(m.width, x0 + core + radius);
            const auto bottom = std::min(m.domains.size() / m.width, y0 + core + radius);
            std::vector<std::size_t> region;
            const auto add = [&](std::size_t p) {
                if (marks[p] != epoch) {
                    marks[p] = epoch;
                    region.push_back(p);
                }
            };
            for (auto by = top / core; by <= (bottom - 1) / core; ++by)
                for (auto bx = left / core; bx <= (right - 1) / core; ++bx)
                    for (const auto p : buckets[by * columns + bx])
                        if (p % m.width >= left && p % m.width < right && p / m.width >= top &&
                            p / m.width < bottom) {
                            add(p);
                        }
            const auto result = solve_refine_region(m, config, labels, out, std::move(region), nodes, accept_feasible_progress);
            if (!result.ok)
                return accept_feasible_progress && result.work_limited;
            changed |= result.changed;
        }
        if (processed != queue.size())
            throw std::logic_error("Tiled refinement omitted full-resolution band pixels");
        if (!changed) {
            out.graph_converged = true;
            return true;
        }
    }
    out.status = "refused_tiled_expansion_budget";
    return accept_feasible_progress;
}
void repair_source_quality(Model &m, const SeriesCompositionConfig &config, std::vector<std::uint8_t> &labels,
                           SeriesComposition &out) {
    m.repair_reference = labels;
    const auto &baseline = m.repair_reference;
    m.repair_allowed.assign(labels.size(), 0);
    std::vector<std::uint8_t> eligible(labels.size());
    for (std::size_t p = 0; p < labels.size(); ++p)
        if (m.domains[p]) {
            const auto reference = baseline[p];
            m.repair_allowed[p] = std::uint16_t(1U << reference);
            for (std::size_t f = 0; f < m.layers.size(); ++f)
                if (const auto i = m.layers[f].at(p % m.width, p / m.width))
                    if (m.layers[f].better_than[*i] & (1U << reference))
                        m.repair_allowed[p] |= std::uint16_t(1U << f);
            eligible[p] = m.repair_allowed[p] != (1U << reference);
            out.quality_repair_eligible_pixels += eligible[p];
        }
    out.quality_repair_status = "no_comparable_quality_improvement";
    if (out.quality_repair_eligible_pixels) {
        const auto side = 2 * config.quality.radius + 1;
        m.quality_strength =
            config.quality_strength / (config.normalize_window_costs ? double(side * side) : 1.);
        // Data density is per support AREA; boundary density is per support
        // LENGTH. Mixing window-area unaries with unnormalized pixel lengths
        // silently multiplies the soft boundary prior by the window side.
        m.edge_scale = config.normalize_window_costs ? 1. / side : 1.;
        out.quality_repair_initial_energy = m.energy(labels);
        SeriesComposition diagnostics;
        auto quality_config = config;
        if (config.maximum_quality_rounds) quality_config.maximum_rounds = config.maximum_quality_rounds;
        if (refine_cut(m, quality_config, config.refine_radius, eligible, labels, diagnostics, true)) {
            out.quality_repair_converged = diagnostics.graph_converged;
            out.quality_repair_budget_limited = !diagnostics.graph_converged;
            const auto patch_side =
                2 * (config.quality.radius + std::size_t(std::ceil(6 * config.quality.smoothing_sigma))) + 1;
            const auto support = enforce_quality_patch_support(
                m.width, m.height, baseline, labels, patch_side, [&](auto p, auto q, auto a, auto b) {
                    return transition_safe(m, p, q, a, b, config.conflict_threshold);
                });
            out.quality_repair_support_reverted_pixels = support.restored_pixels;
            // The support/native rollback changes the optimizer's iterate.
            // Its earlier stationarity is not a proof about the final labels.
            out.quality_repair_converged &= support.restored_pixels == 0;
            const auto audit = audit_seams(m, labels, config.conflict_threshold,false);
            if (audit.unknown || !audit.conflicting.empty())
                throw std::logic_error("Relative quality repair violated the immutable native seam bound");
            for (std::size_t p = 0; p < labels.size(); ++p)
                if (labels[p] != baseline[p]) {
                    if (!eligible[p] || !(m.repair_allowed[p] & (1U << labels[p])))
                        throw std::logic_error(
                            "Quality repair changed an unmeasured/inferior original source");
                    ++out.quality_repair_changed_pixels;
                }
            out.quality_repair_final_energy = m.energy(labels);
            if (out.quality_repair_final_energy >
                out.quality_repair_initial_energy + 1e-8 * std::max(1., out.quality_repair_initial_energy)) {
                labels = baseline;
                out.quality_repair_changed_pixels = 0;
                out.quality_repair_final_energy = out.quality_repair_initial_energy;
                out.quality_repair_converged = false;
            }
            out.quality_repair_adopted = out.quality_repair_changed_pixels > 0;
            out.quality_repair_status = !out.quality_repair_adopted ? "no_safe_quality_change"
                : out.quality_repair_budget_limited ? "supported_feasible_quality_repair_budget_limited"
                : out.quality_repair_converged ? "supported_native_quality_repair"
                : "supported_feasible_quality_repair_support_guarded";
        } else {
            labels = baseline;
            out.quality_repair_status = diagnostics.status;
            out.quality_repair_final_energy = out.quality_repair_initial_energy;
        }
    }
    // Keep baseline seam/information energies comparable. Repair has its own
    // separately reported objective; it may trade regularity for measured detail.
    m.quality_strength = 0;
    m.edge_scale = 1;
    m.repair_allowed.clear();
    m.repair_reference.clear();
}
std::uint64_t image_order_key(const RgbImage &image) { return rgb8_fingerprint(image); }
std::array<std::uint8_t, 3> source_colour(std::size_t index) {
    constexpr std::array<std::array<std::uint8_t, 3>, 15> palette{{{230, 70, 60},
                                                                   {45, 150, 225},
                                                                   {60, 190, 90},
                                                                   {170, 80, 220},
                                                                   {240, 160, 40},
                                                                   {30, 190, 185},
                                                                   {210, 95, 145},
                                                                   {130, 160, 45},
                                                                   {80, 90, 210},
                                                                   {210, 120, 65},
                                                                   {110, 190, 150},
                                                                   {150, 100, 75},
                                                                   {205, 175, 70},
                                                                   {120, 130, 180},
                                                                   {170, 180, 185}}};
    return palette[index];
}
void render(const Model &m, std::span<const std::uint8_t> labels, const SeriesCompositionConfig &config,
            const SeamAudit &audit, SeriesComposition &out) {
    const auto area = m.domains.size();
    const bool focus_quality =
        config.quality_aware && config.source_quality_mode == SeriesSourceQualityMode::normalized_focus;
    out.panorama = {m.width, m.height, std::vector<std::uint8_t>(3 * area)};
    out.source_map = out.panorama;
    out.source_index.assign(area, 255);
    out.selected_source_pixels.assign(m.layers.size(), 0);
    if (out.original_colours_for_review || out.native_geometry_review || !m.gaps.empty() || !m.handoffs.empty() || !m.forced_native_border.empty())
        out.review_risk.resize(area);
    std::vector<Colour> rendered(area);
    std::vector<std::vector<float>> wide;
    if (config.feather_radius && config.radiometric_feather_radius && out.seam_supported) {
        wide.resize(m.layers.size());
        for (std::size_t f = 0; f < m.layers.size(); ++f) {
            const auto weights = detail::local_average(m.width, m.height, config.radiometric_feather_radius,
                                                       [&](auto p) { return labels[p] == f ? 1. : 0.; });
            const auto &layer = m.layers[f];
            wide[f].resize(layer.rgb.size());
            for (std::size_t y = 0; y < layer.height; ++y)
                for (std::size_t x = 0; x < layer.width; ++x)
                    wide[f][y * layer.width + x] = float(weights[(layer.y + y) * m.width + layer.x + x]);
        }
    }
    std::vector<std::uint8_t> near_seam(area);
    if (config.feather_radius && out.seam_supported)
        m.edges([&](std::size_t a, std::size_t b, double) {
            if (labels[a] != labels[b]) {
                near_seam[a] = 1;
                near_seam[b] = 1;
            }
        });
    auto grown = near_seam;
    for (std::size_t round = 0; round < config.feather_radius; ++round) {
        for (std::size_t p = 0; p < area; ++p)
            if (near_seam[p]) {
                if (p % m.width)
                    grown[p - 1] = 1;
                if (p % m.width + 1 < m.width)
                    grown[p + 1] = 1;
                if (p >= m.width)
                    grown[p - m.width] = 1;
                if (p + m.width < area)
                    grown[p + m.width] = 1;
            }
        near_seam = grown;
    }
    for (std::size_t p = 0; p < area; ++p)
        if (m.domains[p]) {
            const auto x = p % m.width, y = p / m.width, f = std::size_t(labels[p]);
            if (!(m.domains[p] & (1U << f)))
                throw std::logic_error("Series seam selected a source outside coverage");
            const auto &primary = m.layers[f];
            const auto local = *primary.at(x, y);
            out.source_index[p] = std::uint8_t(primary.original);
            if (!out.review_risk.empty())
                out.review_risk[p] =
                    std::uint8_t((out.original_colours_for_review ? 2 : 0) | 8 |
                                 ((out.original_colours_for_review || primary.quality[local] < 0) ? 32 : 0) |
                                 (std::popcount(m.domains[p]) == 1 ? 1 : 0) |
                                 (m.disagreement[p] > config.conflict_threshold ? 4 : 0) |
                                 (m.handoffs.contains(p) ? 16 : 0));
            ++out.selected_source_pixels[primary.original];
            out.selected_quality_unknown += primary.quality[local] < 0;
            out.selected_introduced_clipping += primary.introduced[local];
            out.selected_native_low_information += primary.native_clipped[local];
            const auto &selected = m.selected_rgb(p, f);
            std::array<double, 3> value{selected[0], selected[1], selected[2]};
            if (const auto it = m.handoffs.find(p); it != m.handoffs.end()) {
                SeriesBlendPixel blend;
                blend.pixel = p;
                blend.weights[m.layers[it->second.first].original] = it->second.value.weights[0];
                blend.weights[m.layers[it->second.second].original] = it->second.value.weights[1];
                out.convex_handoffs.push_back(blend);
            }
            const bool band =
                !wide.empty() && config.radiometric_band_blending && primary.low_band.valid[local];
            const bool low_frequency = band || (!wide.empty() && primary.structure[local] >= 0 &&
                                                primary.structure[local] <= config.radiometric_texture_limit);
            if ((near_seam[p] || low_frequency) && (!focus_quality || primary.quality[local] >= 0) &&
                !primary.native_clipped[local] &&
                (config.float_colour_blending || !primary.introduced[local])) {
                std::array<double, 15> histogram{};
                const auto radius = config.feather_radius;
                if (low_frequency) {
                    for (std::size_t other = 0; other < m.layers.size(); ++other)
                        if (const auto sample = m.layers[other].at(x, y))
                            histogram[other] = wide[other][*sample];
                } else
                    for (std::size_t yy = y > radius ? y - radius : 0;
                         yy <= std::min(m.height - 1, y + radius); ++yy)
                        for (std::size_t xx = x > radius ? x - radius : 0;
                             xx <= std::min(m.width - 1, x + radius); ++xx) {
                            const auto source = labels[yy * m.width + xx];
                            if (source != 255)
                                ++histogram[source];
                        }
                double sum = 0;
                std::size_t contributors = 0;
                for (std::size_t other = 0; other < m.layers.size(); ++other)
                    if (histogram[other]) {
                        const auto sample = m.layers[other].at(x, y);
                        if (!sample || m.layers[other].native_clipped[*sample] ||
                            (!config.float_colour_blending && m.layers[other].introduced[*sample]) ||
                            (band &&
                             (!m.layers[other].low_band.valid[*sample] ||
                              difference(primary.low_band.rgb[local], m.layers[other].low_band.rgb[*sample]) >
                                  config.radiometric_agreement)) ||
                            (low_frequency && !band &&
                             (m.layers[other].structure[*sample] < 0 ||
                              m.layers[other].structure[*sample] > config.radiometric_texture_limit)) ||
                            (focus_quality &&
                             (m.layers[other].quality[*sample] < 0 ||
                              m.layers[other].quality[*sample] < .9 * primary.quality[local])) ||
                            difference(primary.rgb[local], m.layers[other].rgb[*sample]) >
                                (low_frequency ? config.radiometric_agreement : config.feather_agreement))
                            histogram[other] = 0;
                        sum += histogram[other];
                        contributors += histogram[other] > 0;
                    }
                if (contributors > 1) {
                    out.low_frequency_blended_pixels += low_frequency;
                    SeriesBlendPixel provenance;
                    provenance.pixel = p;
                    provenance.low_frequency = low_frequency;
                    provenance.radiometric_band = band;
                    value = {};
                    for (std::size_t other = 0; other < m.layers.size(); ++other)
                        if (histogram[other]) {
                            const auto &layer = m.layers[other];
                            const auto sample = *layer.at(x, y);
                            const auto weight = float(double(histogram[other]) / sum);
                            provenance.weights[layer.original] = weight;
                            for (std::size_t c = 0; c < 3; ++c)
                                value[c] += weight * double(layer.rgb[sample][c]);
                        }
                    if (band) {
                        std::array<BandColour, 15> low{};
                        std::array<float, 15> weights{};
                        for (std::size_t other = 0; other < m.layers.size(); ++other)
                            if (histogram[other]) {
                                const auto &layer = m.layers[other];
                                low[other] = layer.low_band.rgb[*layer.at(x, y)];
                                weights[other] = provenance.weights[layer.original];
                            }
                        const auto mixed = mix_low_bands(primary.rgb[local], primary.low_band.rgb[local],
                                                         std::span(low).first(m.layers.size()),
                                                         std::span(weights).first(m.layers.size()));
                        for (std::size_t c = 0; c < 3; ++c)
                            value[c] = mixed[c];
                        ++out.radiometric_band_pixels;
                    }
                    out.blends.push_back(provenance);
                }
            }
            const auto colour = source_colour(f);
            for (std::size_t c = 0; c < 3; ++c) {
                rendered[p][c] = float(value[c]);
                out.panorama.pixels[3 * p + c] =
                    std::uint8_t(std::lround(255 * linear_to_srgb(std::clamp(value[c], 0., 1.))));
                out.source_map.pixels[3 * p + c] = colour[c];
            }
        }
    // Validate the actual output against immutable native-edge evidence. A
    // rejected blend is reverted locally; unrelated valid blends stay intact.
    out.maximum_rendered_excess = out.maximum_seam_excess;
    if (out.seam_supported && !out.blends.empty()) {
        std::vector<std::uint8_t> observed(area), blended(area);
        for (std::size_t p = 0; p < area; ++p)
            observed[p] = m.domains[p] != 0;
        for (const auto &blend : out.blends)
            blended[blend.pixel] = 1;
        const auto primary = [&](std::size_t p) -> Colour {
            if (!m.domains[p])
                return {};
            const auto &layer = m.layers[labels[p]];
            return layer.rgb[*layer.at(p % m.width, p / m.width)];
        };
        const auto native = [&](std::size_t a, std::size_t b) -> std::optional<std::array<double, 3>> {
            std::array<double, 3> contrast{};
            bool known = false;
            for (const auto source : {labels[a], labels[b]}) {
                const auto &layer = m.layers[source];
                const auto i = layer.at(a % m.width, a / m.width), j = layer.at(b % m.width, b / m.width);
                if (i && j) {
                    known = true;
                    for (std::size_t c = 0; c < 3; ++c)
                        contrast[c] =
                            std::max(contrast[c], std::abs(double(layer.rgb[*i][c]) - layer.rgb[*j][c]));
                }
            }
            if (!known && m.original_rgb) {
                const Point2d p{double(a % m.width), double(a / m.width)},
                    q{double(b % m.width), double(b / m.width)};
                const auto bridge = measure_subpixel_bridge(
                    p, q, [&](Point2d at) { return m.original_rgb(labels[a], at); },
                    [&](Point2d at) { return m.original_rgb(labels[b], at); });
                if (bridge.observed)
                    return bridge.native_contrast;
            }
            return known ? std::optional{contrast} : std::nullopt;
        };
        const auto guard = guard_blended_rgb(m.width, m.height, observed, rendered, blended, primary, native,
                                             config.conflict_threshold);
        out.refused_blend_edges = guard.blocked_edges;
        out.locally_reverted_blend_pixels = guard.restored_pixels;
        out.maximum_rendered_excess = guard.maximum_excess;
        std::erase_if(out.blends, [&](const auto &blend) {
            if (blended[blend.pixel])
                return false;
            out.low_frequency_blended_pixels -= blend.low_frequency;
            out.radiometric_band_pixels -= blend.radiometric_band;
            for (std::size_t c = 0; c < 3; ++c)
                out.panorama.pixels[3 * blend.pixel + c] = std::uint8_t(
                    std::lround(255 * linear_to_srgb(std::clamp(double(rendered[blend.pixel][c]), 0., 1.))));
            return true;
        });
    }
    out.linear_rgb = std::move(rendered);
    out.seam_overlay = out.panorama;
    m.edges([&](std::size_t a, std::size_t b, double) {
        if (labels[a] != labels[b])
            for (const auto p : {a, b}) {
                out.seam_overlay.pixels[3 * p] = 30;
                out.seam_overlay.pixels[3 * p + 1] = 225;
                out.seam_overlay.pixels[3 * p + 2] = 90;
            }
    });
    for (const auto &edge : audit.conflicting)
        for (const auto p : {edge.first, edge.second}) {
            out.seam_overlay.pixels[3 * p] = 245;
            out.seam_overlay.pixels[3 * p + 1] = 35;
            out.seam_overlay.pixels[3 * p + 2] = 50;
        }
    for (const auto &edge : audit.unavailable)
        for (const auto p : {edge.first, edge.second}) {
            out.seam_overlay.pixels[3 * p] = 255;
            out.seam_overlay.pixels[3 * p + 1] = 165;
            out.seam_overlay.pixels[3 * p + 2] = 35;
        }
}
} // namespace

void validate_series_composition_config(const SeriesCompositionConfig &c) {
    if(c.review_forced_native_border_conflicts && (c.pixel_support!=PixelSupport::complete_pixels ||
       c.feather_radius || !c.subpixel_bridge_evidence))
        throw std::invalid_argument("Native border review requires full-pixel support and original subpixel evidence");
    if (!c.maximum_convex_handoffs || c.maximum_convex_handoffs > 1024)
        throw std::invalid_argument("Invalid convex handoff work budget");
    if (c.prove_coverage_gaps && (c.pixel_support != PixelSupport::complete_pixels || c.feather_radius))
        throw std::invalid_argument(
            "Explicit coverage-gap reconstruction needs full pixel support and no post-feathering");
    if (c.convex_handoff_repair && (c.feather_radius || c.radiometric_band_blending))
        throw std::invalid_argument(
            "Convex handoff fusion requires immutable registered colour and no post-feathering");
    if (c.pixel_support != PixelSupport::sample_centres && c.pixel_support != PixelSupport::complete_pixels)
        throw std::invalid_argument("Invalid original pixel footprint convention");
    if (c.colour_policy != SeriesColourPolicy::validated_only &&
        c.colour_policy != SeriesColourPolicy::original_colours_for_review)
        throw std::invalid_argument("Invalid series colour policy");
    if (c.source_quality_mode != SeriesSourceQualityMode::normalized_focus &&
        c.source_quality_mode != SeriesSourceQualityMode::pairwise_detail)
        throw std::invalid_argument("Invalid series source-quality mode");
    if ((c.projection != SeriesProjectionMode::automatic && c.projection != SeriesProjectionMode::planar &&
         c.projection != SeriesProjectionMode::cylindrical) ||
        !std::isfinite(c.projection_focal) || c.projection_focal < 0 || c.projection_focal > 1000000 ||
        (c.projection == SeriesProjectionMode::planar && c.projection_focal != 0))
        throw std::invalid_argument("Invalid series projection mode or focal parameter");
    if (!c.maximum_canvas_pixels || c.maximum_canvas_pixels > 8000000 || !c.maximum_cached_pixels ||
        c.maximum_cached_pixels > 32000000 || !c.coarse_step || c.coarse_step > 32 ||
        !c.maximum_refine_nodes || c.maximum_refine_nodes > 300000 || !c.refine_radius ||
        c.refine_radius > 32 || !c.maximum_rounds || c.maximum_rounds > 8 || c.maximum_quality_rounds > 8 || c.feather_radius > 4 ||
        c.refine_tile_size < 16 || c.refine_tile_size > 512 || !c.maximum_refine_sweeps ||
        c.maximum_refine_sweeps > 8 || !c.maximum_refine_work_nodes || c.maximum_refine_work_nodes > 64000000)
        throw std::invalid_argument("Invalid series composition budget");
    for (const auto value : {c.quality_strength, c.border_strength, c.clipped_cost, c.smoothness,
                             c.disagreement_strength, c.edge_strength})
        if (!std::isfinite(value) || value < 0 || value > 64)
            throw std::invalid_argument("Invalid composition cost");
    if (!std::isfinite(c.conflict_threshold) || c.conflict_threshold <= 0 || c.conflict_threshold > .5 ||
        !std::isfinite(c.feather_agreement) || c.feather_agreement <= 0 ||
        c.feather_agreement > c.conflict_threshold)
        throw std::invalid_argument("Invalid series seam error bounds");
    validate_source_quality_config(c.quality);
    if (c.radiometric_feather_radius > 64 || !std::isfinite(c.radiometric_texture_limit) ||
        c.radiometric_texture_limit < 0 || c.radiometric_texture_limit > .1 ||
        !std::isfinite(c.radiometric_agreement) || c.radiometric_agreement <= 0 ||
        c.radiometric_agreement > c.conflict_threshold)
        throw std::invalid_argument("Invalid low-frequency radiometric feather bounds");
    if (!std::isfinite(c.information_strength) || c.information_strength < 0 || c.information_strength > 64)
        throw std::invalid_argument("Invalid source information weight");
}
SeriesComposition compose_series(std::span<const RgbImage> images, const SeriesPipelineResult &geometry,
                                 const SeriesPhotometry &photometry, const SeriesCompositionConfig &config,
                                 std::span<const std::optional<LocalDeformation>> deformations,
                                 std::span<const ForwardSourceMesh> meshes,
                                 const NativeImageGeometryAudit *native_geometry) {
    validate_series_composition_config(config);
    if (images.size() < 5 || images.size() > 15)
        throw std::invalid_argument("Composition requires all 5..15 frames");
    if(!meshes.empty()) {
        if(meshes.size()!=images.size() || !deformations.empty() || config.projection==SeriesProjectionMode::cylindrical ||
           config.projection_focal>0)
            throw std::invalid_argument("Composition source meshes require planar slots and mesh-compatible proofs");
        for(std::size_t f=0;f<images.size();++f)
            if(!meshes[f].certificate().injective || meshes[f].width()!=images[f].width || meshes[f].height()!=images[f].height)
                throw std::invalid_argument("Composition mesh original dimensions/certificate differ");
    }
    std::size_t total_pixels = 0;
    for (const auto &image : images) {
        const auto area = checked_area(image.width, image.height);
        if (!image.width || !image.height || area > 8000000 || image.pixels.size() != 3 * area ||
            total_pixels + area > 32000000)
            throw std::invalid_argument("Composition original RGB dimensions/budget exceeded");
        total_pixels += area;
    }
    SeriesComposition out;
    out.source_poses=geometry.diagnostic_poses;
    out.source_meshes.assign(meshes.begin(),meshes.end());
    out.native_geometry_review=!meshes.empty();
    if(native_geometry) {
        const auto&a=*native_geometry;
        validate_native_image_geometry_config(a.configuration);
        if(!a.processing_completed || !a.source_cameras.empty() || a.source_meshes.size()!=meshes.size() ||
           !a.source_deformations.empty() ||
           std::any_of(deformations.begin(), deformations.end(), [](const auto &d) { return d.has_value(); }) ||
           a.original_fingerprints.size()!=images.size() || a.original_sizes.size()!=images.size() ||
           a.original_poses!=geometry.diagnostic_poses || a.pairs.empty() ||
           a.columns!=a.configuration.columns || a.rows!=a.configuration.rows ||
           a.observations.size()!=a.pairs.size()*2*a.columns*a.rows)
            throw std::invalid_argument("Native geometry qualification has a different mesh/image context");
        for(std::size_t f=0;f<images.size();++f)
            if(a.original_fingerprints[f]!=rgb8_fingerprint(images[f]) ||
               a.original_sizes[f]!=std::array{images[f].width,images[f].height} || (!meshes.empty() && !same_source_mesh(a.source_meshes[f],meshes[f])))
                throw std::invalid_argument("Native geometry qualification is stale for these originals or meshes");
        if (!geometry.initial.edges.empty()) {
            if (a.pairs.size() != geometry.initial.edges.size() ||
                geometry.protected_edges.size() != geometry.initial.edges.size())
                throw std::invalid_argument("Native geometry qualification omitted initial pair obligations");
            std::vector<bool> seen(images.size() * images.size());
            for (const auto &pair : a.pairs) {
                if (pair.first >= pair.second || pair.second >= images.size() ||
                    seen[pair.first * images.size() + pair.second])
                    throw std::invalid_argument("Native geometry qualification duplicated/changed a pair");
                seen[pair.first * images.size() + pair.second] = true;
                const auto found = std::find_if(geometry.initial.edges.begin(), geometry.initial.edges.end(),
                    [&](const auto &edge) {
                        return std::min(edge.source, edge.target) == pair.first &&
                               std::max(edge.source, edge.target) == pair.second;
                    });
                if (found == geometry.initial.edges.end() || pair.required !=
                    bool(geometry.protected_edges[std::size_t(found - geometry.initial.edges.begin())]))
                    throw std::invalid_argument("Native geometry qualification changed the required-pair policy");
            }
        }
        out.native_geometry_checked=true;out.native_geometry_supported=a.image_alignment_supported && a.required_graph_connected;
        out.native_geometry_review=!out.native_geometry_supported;
    }
    out.pixel_support = config.pixel_support;
    if (!deformations.empty()) {
        if (deformations.size() != images.size())
            throw std::invalid_argument("Local deformations require complete source slots");
        out.source_deformations.assign(deformations.begin(), deformations.end());
    }
    out.original_colours_for_review = config.colour_policy == SeriesColourPolicy::original_colours_for_review;
    if (!geometry.geometry_supported || !geometry.rejection_reasons.empty()) {
        out.status = "refused_series_geometry";
        return out;
    }
    if (!out.original_colours_for_review && (!photometry.supported || !photometry.reasons.empty())) {
        out.status = "refused_series_photometry";
        return out;
    }
    if (photometry.sampling_geometry != "series_poses" &&
        photometry.sampling_geometry != "deformed_series_poses" && photometry.sampling_geometry!="mesh_series_poses") {
        out.status = "refused_noncanvas_photometry_geometry";
        return out;
    }
    if (geometry.diagnostic_poses.size() != images.size() || photometry.frames.size() != images.size())
        throw std::invalid_argument("Composition geometry/photometry frame arrays differ");
    if (!out.original_colours_for_review &&
        !series_photometry_geometry_matches(photometry, geometry.diagnostic_poses, deformations,meshes))
        throw std::invalid_argument("Colour calibration was measured with different composition geometry");
    const auto maps = series_render_colour_maps(photometry, config.colour_policy);
    for (std::size_t i = 0; i < images.size(); ++i) {
        if (image_order_key(images[i]) != photometry.frames[i].stable_key)
            throw std::invalid_argument("Composition images differ from photometric measurements");
        const auto information = photometry.frames[i].matched_information_penalty;
        if (!out.original_colours_for_review && (!std::isfinite(information) || information < 1))
            throw std::invalid_argument("Source information proxy is not measured on matched overlaps");
    }
    if (geometry.initial.graph.reference >= images.size())
        throw std::invalid_argument("Invalid composition reference frame");
    const auto cylindrical_surface = [&]() {
        const auto reference = geometry.initial.graph.reference;
        const auto &image = images[reference];
        double focal = config.projection_focal;
        if (focal == 0) {
            std::vector<SeriesFrame> frames;
            for (const auto &rgb : images)
                frames.push_back({rgb.width, rgb.height});
            out.projection_focal_fit = estimate_rotation_focal(frames, geometry.diagnostic_poses, reference);
            if (!out.projection_focal_fit.available)
                return false;
            focal = out.projection_focal_fit.focal_ratio * std::max(image.width, image.height);
            out.projection_focal_estimated = true;
        }
        out.surface = {
            SeriesSurfaceKind::cylindrical, focal, {(image.width - 1) / 2., (image.height - 1) / 2.}};
        return true;
    };
    if (config.projection == SeriesProjectionMode::cylindrical || config.projection_focal > 0) {
        if (!cylindrical_surface()) {
            out.status = "refused_unobservable_projection_focal";
            return out;
        }
    }
    auto preview = preview_series_canvas(images, geometry.diagnostic_poses, config.maximum_canvas_pixels, 32,
                                         maps, out.surface, deformations, config.pixel_support,meshes);
    if (meshes.empty() && !preview.written && config.projection == SeriesProjectionMode::automatic &&
        out.surface.kind == SeriesSurfaceKind::planar &&
        (preview.status == "rejected_preview_canvas_budget" ||
         preview.status == "rejected_preview_encoded_side_budget") &&
        cylindrical_surface())
        preview = preview_series_canvas(images, geometry.diagnostic_poses, config.maximum_canvas_pixels, 32,
                                        maps, out.surface, deformations, config.pixel_support);
    if (!preview.written) {
        out.status = preview.status;
        return out;
    }
    out.origin_x = preview.origin_x;
    out.origin_y = preview.origin_y;
    Model model;
    try {
        model = build_model(images, geometry.diagnostic_poses, photometry, preview, out.surface, config,
                            deformations,meshes);
    } catch (const std::length_error &) {
        out.status = "refused_registered_sample_cache_budget";
        return out;
    }
    for (const auto &layer : model.layers)
        out.cached_pixels += layer.rgb.size();
    out.quality_window = model.quality_window;
    out.source_quality_pairs = model.quality_pairs;
    out.source_quality_pair_pixels = model.quality_pair_pixels;
    out.source_quality_compared_points = model.quality_compared_points;
    out.source_quality_complete_pixels = model.quality_complete_pixels;
    out.source_quality_abstained_overlap_pixels = model.quality_abstained_overlap_pixels;
    for (const auto &[key, proof] : model.gaps)
        out.coverage_gaps.push_back({std::size_t(key >> 32), std::size_t(key & 0xffffffffU), proof});
    std::sort(out.coverage_gaps.begin(), out.coverage_gaps.end(), [](const auto &a, const auto &b) {
        return a.first < b.first || (a.first == b.first && a.second < b.second);
    });
    if(config.review_forced_native_border_conflicts) {
        std::vector<Homography> inverse;
        for(const auto&pose:geometry.diagnostic_poses)inverse.push_back(*invert_homography(pose));
        const auto original_at=[&](std::size_t source,std::size_t pixel)->Point2d {
            const auto world=series_reference_point(out.surface,{double(out.origin_x)+pixel%model.width,
                                                                 double(out.origin_y)+pixel/model.width});
            auto p=world?(meshes.empty()?project(inverse[source],*world):source_mesh_original_coordinate(meshes[source],*world)):std::nullopt;
            if(p && !deformations.empty() && deformations[source])
                p=undeform_image_coordinate(&*deformations[source],images[source].width,images[source].height,*p);
            if(!p)throw std::runtime_error("Forced border review lost an observed original coordinate");
            return *p;
        };
        model.edges([&](std::size_t p,std::size_t q,double) {
            if(!std::has_single_bit(model.domains[p]) || !std::has_single_bit(model.domains[q]) || model.domains[p]==model.domains[q])return;
            const auto a=std::size_t(std::countr_zero(model.domains[p])),b=std::size_t(std::countr_zero(model.domains[q]));
            const auto&first=model.layers[a];const auto&second=model.layers[b];
            if(first.centre_supported[*first.at(p%model.width,p/model.width)] ||
               second.centre_supported[*second.at(q%model.width,q/model.width)])return;
            const auto evidence=transition_evidence(model,p,q,a,b);
            if(evidence.known && evidence.excess<=config.conflict_threshold)return;
            if(out.forced_native_border_conflicts.size()>=8192)
                throw std::length_error("Forced native border review ledger work budget exceeded");
            model.forced_native_border.insert((std::uint64_t(std::min(p,q))<<32)|std::max(p,q));
            out.forced_native_border_conflicts.push_back({p,q,first.original,second.original,
                original_at(first.original,p),original_at(second.original,q),evidence.known,evidence.excess,evidence.cross_jump});
        });
    }
    std::vector<std::uint8_t> labels(model.domains.size(), 255), ambiguous;
    for (std::size_t p = 0; p < labels.size(); ++p)
        if (model.domains[p]) {
            ++out.covered_pixels;
            out.overlap_pixels += (model.domains[p] & (model.domains[p] - 1)) != 0;
            for (std::size_t f = 0; f < model.layers.size(); ++f)
                if ((model.domains[p] & (1U << f)) &&
                    (labels[p] == 255 || model.unary(p, f) < model.unary(p, labels[p])))
                    labels[p] = std::uint8_t(f);
        }
    if (out.covered_pixels != preview.covered_pixels || out.overlap_pixels != preview.overlap_pixels)
        throw std::logic_error("Composition original cache changed full observed coverage");
    out.initial_energy = model.energy(labels);
    std::vector<std::uint8_t> retained_limits;
    auto *partition = config.convex_handoff_repair ? &retained_limits : nullptr;
    bool optimized = coarse_cut(model, config, labels, ambiguous, out, partition);
    if (config.convex_handoff_repair) {
        std::size_t reference = 0;
        while (reference < model.layers.size() &&
               model.layers[reference].original != geometry.initial.graph.reference)
            ++reference;
        if (reference == model.layers.size())
            throw std::logic_error("Convex repair lost original reference source");
        std::vector<JointHandoffAttempt> joint_history;
        for (std::size_t work = 0; !optimized && work < config.maximum_convex_handoffs;) {
            const auto changed =
                propose_joint_handoff(model, out, labels, reference, config.conflict_threshold,
                                      config.maximum_convex_handoffs, joint_history, retained_limits);
            if (changed) {
                ++work;
                optimized = coarse_cut(model, config, labels, ambiguous, out, partition);
                // All affected edges of the retained raster assignment were
                // checked jointly. Other causal cores may still need repair;
                // final acceptance still requires the COMPLETE atlas audit.
                if (optimized || work == config.maximum_convex_handoffs)
                    break;
                continue;
            }
            if (!propose_convex_handoff(model, out, reference, config.conflict_threshold,
                                        config.maximum_convex_handoffs))
                break;
            ++work;
            optimized = coarse_cut(model, config, labels, ambiguous, out, partition);
        }
    }
    // Coarse construction already reached its explicit stationary condition
    // and audited EVERY raster edge. Mixed review does not claim a subsequent
    // fine-label optimum; the binary refinement operator has no mixed states.
    if (optimized && config.convex_handoff_repair)
        out.graph_converged = true;
    if (optimized && !config.convex_handoff_repair)
        optimized = refine_cut(model, config, config.refine_radius, ambiguous, labels, out);
    auto audit = audit_seams(model, labels, config.conflict_threshold,false);
    if (optimized && out.graph_converged && audit.conflicting.empty() && !audit.unknown &&
        relative_quality_enabled(config)) {
        repair_source_quality(model, config, labels, out);
        audit = audit_seams(model, labels, config.conflict_threshold,false);
    }
    out.review_atlas_optimized=optimized && out.graph_converged && audit.conflicting.empty() && !audit.unknown;
    audit=audit_seams(model,labels,config.conflict_threshold); // Includes EVERY retained raw conflict.
    out.seam_edges = audit.seams;
    out.subpixel_seams = audit.subpixel_seams;
    out.conflicting_seam_edges = audit.conflicting.size();
    out.unknown_seam_edges = audit.unknown;
    out.seam_radiance_disagreements = audit.radiance_disagreements;
    out.maximum_seam_excess = audit.maximum_excess;
    out.maximum_seam_radiance_difference = audit.maximum_radiance_difference;
    model.edges([&](std::size_t p, std::size_t q, double) {
        if (labels[p] == labels[q] && !model.handoffs.contains(p) && !model.handoffs.contains(q))
            return;
        std::array<bool, 15> used{};
        model.contributors(p, labels[p], used);
        model.contributors(q, labels[q], used);
        for (std::size_t f = 0; f < model.layers.size(); ++f)
            if (used[f]) {
                if (out.raw_seam_samples.size() >= 2'000'000)
                    throw std::length_error(
                        "Complete immutable seam ledger exceeds memory budget; no truncated certificate");
                const auto &l = model.layers[f];
                const auto a = l.at(p % model.width, p / model.width),
                           b = l.at(q % model.width, q / model.width);
                SeriesRawSeamSample row;
                row.first = p;
                row.second = q;
                row.source = l.original;
                row.first_observed = bool(a);
                row.second_observed = bool(b);
                if (a)
                    row.first_rgb = l.rgb[*a];
                if (b)
                    row.second_rgb = l.rgb[*b];
                out.raw_seam_samples.push_back(row);
            }
    });
    out.final_energy = model.energy(labels);
    out.seam_supported = optimized && out.graph_converged && audit.conflicting.empty() && !audit.unknown && out.forced_native_border_conflicts.empty();
    if (out.seam_supported)
        out.status = !out.coverage_gaps.empty() ? "supported_planar_components_with_estimated_gaps"
                     : config.convex_handoff_repair
                         ? (out.original_colours_for_review ? "supported_coarse_convex_review"
                                                            : "supported_calibrated_convex_composition")
                     : out.surface.kind == SeriesSurfaceKind::planar
                         ? "supported_planar_multiframe_composition"
                         : "supported_cylindrical_multiframe_composition";
    else if(out.review_atlas_optimized && !out.forced_native_border_conflicts.empty())
        out.status="review_optimized_with_forced_native_border_conflicts";
    else if (optimized)
        out.status = audit.unknown ? "refused_unknown_seam_observations" : "refused_conflicting_seam";
    out.coverage = std::move(preview.coverage);
    out.checkerboard = std::move(preview.checkerboard);
    render(model, labels, config, audit, out);
    for (const auto &gap : out.coverage_gaps)
        for (auto p : {gap.first, gap.second}) {
            if (!out.review_risk.empty())
                out.review_risk[p] |= 64;
            out.seam_overlay.pixels[3 * p] = 230;
            out.seam_overlay.pixels[3 * p + 1] = 40;
            out.seam_overlay.pixels[3 * p + 2] = 245;
        }
    for(const auto&join:out.forced_native_border_conflicts)for(auto p:{join.first,join.second}) {
        if(out.review_risk.empty())throw std::logic_error("Forced source border review omitted its mandatory risk map");
        out.review_risk[p]|=128;
        out.seam_overlay.pixels[3*p]=255;out.seam_overlay.pixels[3*p+1]=80;out.seam_overlay.pixels[3*p+2]=20;
    }
    out.completed = true;
    return out;
}
bool series_panorama_permitted(const SeriesComposition&result) {
    return !(result.original_colours_for_review || result.native_geometry_review ||
        (!result.source_meshes.empty() && (!result.native_geometry_checked || !result.native_geometry_supported)) || !result.completed || !result.seam_supported ||
        !result.graph_converged || result.conflicting_seam_edges || result.unknown_seam_edges ||
        !result.coverage_gaps.empty() || !result.forced_native_border_conflicts.empty());
}
const RgbImage &renderable_series_panorama(const SeriesComposition &result) {
    if (!series_panorama_permitted(result))
        throw std::logic_error("Refused series composition cannot publish a panorama");
    return result.panorama;
}
} // namespace panorama
