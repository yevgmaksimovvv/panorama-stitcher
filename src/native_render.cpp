#include "panorama/native_render.hpp"
#include "panorama/native_seam_repair.hpp"
#include "panorama/resampling.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace panorama {
namespace {
struct Sample {
    std::array<float, 3> colour{};
    bool observed = false, native_clipped = false;
};
Sample sample(const RgbImage &image, Point2d p, const SeriesColourMap &map,
              const std::array<double, 256> &linear, PixelSupport support) {
    Sample out;
    const bool valid = support == PixelSupport::complete_pixels
                           ? inside_pixel_support(image.width, image.height, p.x, p.y, support)
                           : std::isfinite(p.x) && std::isfinite(p.y) && p.x >= -1e-9 && p.y >= -1e-9 &&
                                 p.x <= image.width - 1 + 1e-9 && p.y <= image.height - 1 + 1e-9;
    if (!valid)
        return out;
    p.x = std::clamp(p.x, 0., double(image.width - 1));
    p.y = std::clamp(p.y, 0., double(image.height - 1));
    const auto x = std::size_t(p.x), y = std::size_t(p.y);
    const auto u = p.x - x, v = p.y - y;
    std::array<double, 3> colour{};
    for (std::size_t dy = 0; dy < 2; ++dy)
        for (std::size_t dx = 0; dx < 2; ++dx) {
            const auto weight = (dx ? u : 1 - u) * (dy ? v : 1 - v);
            if (weight == 0)
                continue;
            const auto i =
                3 * (std::min(y + dy, image.height - 1) * image.width + std::min(x + dx, image.width - 1));
            for (std::size_t c = 0; c < 3; ++c) {
                const auto code = image.pixels[i + c];
                out.native_clipped |= code <= 8 || code >= 250;
                colour[c] += weight * linear[code];
            }
        }
    for (std::size_t c = 0; c < 3; ++c) {
        out.colour[c] = float(map.gain[c] * colour[c] + map.bias[c]);
        if (!std::isfinite(out.colour[c]))
            throw std::overflow_error("Native affine colour overflow");
    }
    out.observed = true;
    return out;
}
void audit_edge(NativePrimaryComposition &out, std::size_t p, std::size_t q, const Sample *a, const Sample *b,
                double threshold, const std::function<void(const NativeSeamObservation &)> &observe) {
    const auto first = out.source_index[p], second = out.source_index[q];
    if (first == 255 || second == 255 || first == second)
        return;
    ++out.seam_edges;
    const bool first_observed = a[first].observed && b[first].observed,
               second_observed = a[second].observed && b[second].observed;
    const bool known = first_observed || second_observed;
    double excess = 0;
    if (known)
        for (std::size_t c = 0; c < 3; ++c) {
            double gradient = 0;
            if (first_observed)
                gradient = std::abs(double(a[first].colour[c]) - b[first].colour[c]);
            if (second_observed)
                gradient = std::max(gradient, std::abs(double(a[second].colour[c]) - b[second].colour[c]));
            excess =
                std::max(excess, std::abs(double(out.linear_rgb[p][c]) - out.linear_rgb[q][c]) - gradient);
        }
    out.maximum_seam_excess = std::max(out.maximum_seam_excess, excess);
    out.unknown_seam_edges += !known;
    out.conflicting_seam_edges += known && excess > threshold;
    if (!known || excess > threshold) {
        const auto flag = std::uint8_t(known ? 1 : 2);
        out.seam_problem_pixels[p] |= flag;
        out.seam_problem_pixels[q] |= flag;
    }
    if ((!known || excess > threshold) && out.seam_witnesses.size() < 512)
        out.seam_witnesses.push_back({p, q, first, second, known, known ? excess : -1});
    if (observe) {
        const auto mask =
            std::uint8_t(unsigned(a[first].observed) | (unsigned(b[first].observed) << 1) |
                         (unsigned(a[second].observed) << 2) | (unsigned(b[second].observed) << 3));
        observe({p,
                 q,
                 first,
                 second,
                 mask,
                 {a[first].colour, b[first].colour, a[second].colour, b[second].colour},
                 known ? excess : -1});
        ++out.emitted_seam_observations;
    }
}
} // namespace
NativePrimaryComposition
render_native_primary(std::span<const RgbImage> originals, std::span<const RgbImage> working,
                      const SeriesPipelineResult &geometry, const SeriesPhotometry &photometry,
                      const SeriesComposition &composition, const NativeRenderConfig &c,
                      const std::function<void(std::size_t, std::size_t)> &progress,
                      const std::function<void(const NativeSeamObservation &)> &seam_observer) {
    if (!c.working_pixel_budget || c.working_pixel_budget > 8'000'000 || !c.maximum_canvas_pixels ||
        c.maximum_canvas_pixels > 32'000'000 || !c.maximum_canvas_side || c.maximum_canvas_side > 32'768 ||
        !c.maximum_original_pixels || c.maximum_original_pixels > 256'000'000 || !c.tile_width ||
        c.tile_width > 2048 || !std::isfinite(c.conflict_threshold) || c.conflict_threshold <= 0 ||
        c.conflict_threshold > 1 || originals.size() < 5 || originals.size() > 15 ||
        originals.size() != working.size())
        throw std::invalid_argument("Invalid native primary renderer dimensions/budget");
    NativePrimaryComposition out;
    if (c.colour_policy != SeriesColourPolicy::validated_only &&
        c.colour_policy != SeriesColourPolicy::original_colours_for_review)
        throw std::invalid_argument("Invalid native colour policy");
    out.original_colours_for_review = c.colour_policy == SeriesColourPolicy::original_colours_for_review;
    validate_native_repair_config(c.repair);
    out.conflict_threshold = c.conflict_threshold;
    if (c.pixel_support != PixelSupport::sample_centres && c.pixel_support != PixelSupport::complete_pixels)
        throw std::invalid_argument("Invalid native source footprint convention");
    if (composition.pixel_support != c.pixel_support)
        throw std::invalid_argument("Native and working source footprint conventions differ");
    out.pixel_support = c.pixel_support;
    if (!composition.coverage_gaps.empty()) {
        out.status = "refused_coverage_gaps_not_reproved_at_native";
        return out;
    }
    if (!composition.convex_handoffs.empty()) {
        out.status = "refused_convex_handoffs_not_transferred_at_native";
        return out;
    }
    if (!composition.source_deformations.empty() &&
        composition.source_deformations.size() != originals.size())
        throw std::invalid_argument("Native deformation source slots differ");
    for (const auto &field : composition.source_deformations)
        if (field) {
            (void)local_displacement(*field, {.5, .5});
        }
    if (!out.original_colours_for_review &&
        !series_photometry_geometry_matches(photometry, geometry.diagnostic_poses, composition.source_deformations))
        throw std::invalid_argument("Native colour calibration differs from bound working geometry");
    if (!composition.subpixel_seams.empty()) {
        out.status = "refused_subpixel_seams_not_remeasured_at_native";
        return out;
    }
    if (!geometry.geometry_supported || (!out.original_colours_for_review && !photometry.supported) ||
        !composition.completed || !composition.seam_supported) {
        out.status = "refused_working_geometry_colour_or_seam";
        return out;
    }
    if (composition.original_colours_for_review != out.original_colours_for_review)
        throw std::invalid_argument("Native and working colour review policies differ");
    const auto n = originals.size(), reference = geometry.initial.graph.reference;
    if (geometry.diagnostic_poses.size() != n || photometry.frames.size() != n || reference >= n ||
        composition.atlas_source_order.size() != n)
        throw std::invalid_argument("Native source identity arrays differ");
    const auto work_area = checked_area(composition.panorama.width, composition.panorama.height);
    if (work_area > 8'000'000 || composition.source_index.size() != work_area)
        throw std::invalid_argument("Native renderer lost working source ownership");
    std::vector<std::uint8_t> seen(n), blended(work_area);
    for (auto id : composition.atlas_source_order) {
        if (id >= n || seen[id]++)
            throw std::invalid_argument("Invalid native fallback source order");
    }
    for (auto id : composition.source_index)
        if (id != 255 && id >= n)
            throw std::invalid_argument("Working primary source is outside the native input slots");
    const auto working_covered = std::count_if(
        composition.source_index.begin(), composition.source_index.end(), [](auto id) { return id != 255; });
    if (!working_covered || std::size_t(working_covered) != composition.covered_pixels)
        throw std::invalid_argument("Working source ownership lost its observed coverage count");
    for (const auto &b : composition.blends) {
        if (b.pixel >= work_area || composition.source_index[b.pixel] == 255 || blended[b.pixel]++)
            throw std::invalid_argument("Invalid/duplicate working blend pixel");
    }
    std::vector<NativePixelGrid> grids;
    std::size_t total_working = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const auto area = checked_area(originals[i].width, originals[i].height);
        if (area > 32'000'000 || originals[i].pixels.size() != 3 * area ||
            area > c.maximum_original_pixels - out.original_pixels)
            throw std::invalid_argument("Original RGB input exceeds native series memory budget");
        out.original_pixels += area;
        const auto prepared = prepare_working_rgb(originals[i], c.working_pixel_budget);
        if (prepared.image.width != working[i].width || prepared.image.height != working[i].height ||
            prepared.image.pixels != working[i].pixels)
            throw std::invalid_argument("Original RGB does not reproduce the bound working analysis image");
        const auto fingerprint = rgb8_fingerprint(working[i]);
        if (fingerprint != photometry.frames[i].stable_key)
            throw std::invalid_argument("Native input is not bound to working photometric measurements");
        out.original_fingerprints.push_back(rgb8_fingerprint(originals[i]));
        out.working_fingerprints.push_back(fingerprint);
        total_working += checked_area(working[i].width, working[i].height);
        if (total_working > 32'000'000)
            throw std::invalid_argument("Working native-analysis image budget exceeded");
        grids.push_back({{originals[i].width, originals[i].height}, {working[i].width, working[i].height}});
    }
    out.coordinates = lift_native_coordinates(grids, geometry.diagnostic_poses, composition.surface,
                                              reference, composition.source_deformations);
    out.canvas = native_canvas_bounds(out.coordinates, c.maximum_canvas_pixels, c.maximum_canvas_side,
                                      c.pixel_support);
    if (!out.canvas.available) {
        out.status = out.canvas.status;
        return out;
    }
    const auto maps = series_render_colour_maps(photometry, c.colour_policy);
    out.colour_maps = maps;
    for (const auto &map : maps)
        for (std::size_t channel = 0; channel < 3; ++channel) {
            const auto gain = map.gain[channel], bias = map.bias[channel];
            const auto limit = double(std::numeric_limits<float>::max());
            if (!std::isfinite(gain) || gain <= 0 || gain > 128 || !std::isfinite(bias) ||
                std::abs(bias) > limit || std::abs(gain + bias) > limit)
                throw std::invalid_argument("Invalid original-RGB affine colour map");
        }
    std::array<double, 256> linear;
    for (std::size_t i = 0; i < 256; ++i)
        linear[i] = srgb_to_linear(i / 255.);
    std::vector<Homography> inverse;
    for (const auto &h : out.coordinates.poses) {
        const auto value = invert_homography(h);
        if (!value)
            throw std::invalid_argument("Singular lifted native source pose");
        inverse.push_back(*value);
    }
    const auto width = out.canvas.width, height = out.canvas.height, area = checked_area(width, height);
    const auto original_location = [&](std::size_t source, Point2d world) -> std::optional<Point2d> {
        const auto ref = series_reference_point(out.coordinates.surface, world);
        auto p = ref ? project(inverse[source], *ref) : std::nullopt;
        if (p && !out.coordinates.source_deformations.empty() &&
            out.coordinates.source_deformations[source]) {
            p = undeform_image_coordinate(&*out.coordinates.source_deformations[source],
                                          originals[source].width, originals[source].height, *p);
            if (!p)
                throw std::runtime_error("Native deformation inverse exhausted; source coverage is unknown");
        }
        return p;
    };
    out.linear_rgb.resize(area);
    out.source_index.assign(area, 255);
    out.coverage_bits.resize(area);
    out.seam_problem_pixels.resize(area);
    if (out.original_colours_for_review)
        out.review_risk.resize(area);
    out.selected_source_pixels.resize(n);
    std::vector<Sample> current(width * n), previous(width * n);
    out.row_cache_bytes = 2 * width * n * sizeof(Sample);
    const std::function<void(const NativeSeamObservation &)> initial_observer =
        c.repair.enabled ? std::function<void(const NativeSeamObservation &)>{} : seam_observer;
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t tile_x = 0; tile_x < width; tile_x += c.tile_width)
            for (std::size_t x = tile_x; x < std::min(width, tile_x + c.tile_width); ++x) {
                const auto p = y * width + x;
                const Point2d world{double(out.canvas.origin_x) + x, double(out.canvas.origin_y) + y};
                auto *samples = current.data() + x * n;
                std::uint16_t bits = 0;
                for (std::size_t i = 0; i < n; ++i) {
                    const auto source = original_location(i, world);
                    samples[i] =
                        source ? sample(originals[i], *source, maps[i], linear, c.pixel_support) : Sample{};
                    if (samples[i].observed)
                        bits |= std::uint16_t(1U << i);
                }
                out.coverage_bits[p] = bits;
                if (!bits)
                    continue;
                if (out.original_colours_for_review) {
                    bool disagree = false;
                    for (std::size_t first = 0; first < n; ++first)
                        if (samples[first].observed)
                            for (std::size_t second = first + 1; second < n; ++second)
                                if (samples[second].observed)
                                    for (std::size_t channel = 0; channel < 3; ++channel)
                                        disagree |=
                                            std::abs(double(samples[first].colour[channel]) -
                                                     samples[second].colour[channel]) > c.conflict_threshold;
                    out.review_risk[p] =
                        std::uint8_t(2 | 8 | 32 | ((bits & (bits - 1)) == 0 ? 1 : 0) | (disagree ? 4 : 0));
                }
                ++out.covered_pixels;
                out.overlap_pixels += (bits & (bits - 1)) != 0;
                std::size_t selected = n;
                const auto work = project(out.coordinates.native_chart_to_working, world);
                if (work) {
                    const auto wx = std::floor(work->x - composition.origin_x + .5),
                               wy = std::floor(work->y - composition.origin_y + .5);
                    if (wx >= 0 && wy >= 0 && wx < composition.panorama.width &&
                        wy < composition.panorama.height) {
                        const auto index = std::size_t(wy) * composition.panorama.width + std::size_t(wx);
                        const auto id = composition.source_index[index];
                        if (id < n && samples[id].observed) {
                            selected = id;
                            ++out.working_primary_pixels;
                            out.untransferred_working_blend_pixels += blended[index] != 0;
                        }
                    }
                }
                if (selected == n) {
                    for (auto i : composition.atlas_source_order)
                        if (samples[i].observed) {
                            selected = i;
                            break;
                        }
                    ++out.fallback_pixels;
                }
                if (selected == n)
                    throw std::logic_error("Observed native union lost its source");
                out.source_index[p] = std::uint8_t(selected);
                out.linear_rgb[p] = samples[selected].colour;
                ++out.selected_source_pixels[selected];
                out.selected_native_clipped_taps += samples[selected].native_clipped;
                bool clipped = false;
                for (auto v : out.linear_rgb[p])
                    clipped |= v < 0 || v > 1;
                out.display_clipped_pixels += clipped;
                if (x)
                    audit_edge(out, p - 1, p, current.data() + (x - 1) * n, samples, c.conflict_threshold,
                               initial_observer);
                if (y)
                    audit_edge(out, p - width, p, previous.data() + x * n, samples, c.conflict_threshold,
                               initial_observer);
            }
        current.swap(previous);
        if (progress && ((y + 1) % 128 == 0 || y + 1 == height))
            progress(y + 1, height);
    }
    out.repair.initial_conflicts = out.conflicting_seam_edges;
    out.repair.initial_unknown = out.unknown_seam_edges;
    if (c.repair.enabled && out.covered_pixels) {
        const auto observe = [&](std::size_t source, std::size_t p) -> std::optional<NativeRepairSample> {
            const Point2d point{double(out.canvas.origin_x) + p % width,
                                double(out.canvas.origin_y) + p / width};
            const auto location = original_location(source, point);
            if (!location)
                return {};
            const auto value = sample(originals[source], *location, maps[source], linear, c.pixel_support);
            if (!value.observed)
                return {};
            return NativeRepairSample{value.colour, value.native_clipped};
        };
        repair_native_primary_seams(out, c.repair, observe);
        out.seam_edges = out.conflicting_seam_edges = out.unknown_seam_edges = out.emitted_seam_observations =
            0;
        out.maximum_seam_excess = 0;
        out.seam_witnesses.clear();
        std::fill(out.seam_problem_pixels.begin(), out.seam_problem_pixels.end(), 0);
        for (std::size_t q = 0; q < area; ++q)
            for (const auto p : {q % width ? q - 1 : area, q >= width ? q - width : area}) {
                if (p == area)
                    continue;
                const auto a = out.source_index[p], b = out.source_index[q];
                if (a == 255 || b == 255 || a == b)
                    continue;
                std::array<Sample, 15> first{}, second{};
                first[a] = {out.linear_rgb[p], true, false};
                second[b] = {out.linear_rgb[q], true, false};
                const auto aq = observe(a, q), bp = observe(b, p);
                if (aq)
                    second[a] = {aq->colour, true, aq->native_clipped};
                if (bp)
                    first[b] = {bp->colour, true, bp->native_clipped};
                audit_edge(out, p, q, first.data(), second.data(), c.conflict_threshold, seam_observer);
            }
        if (out.conflicting_seam_edges > out.repair.initial_conflicts ||
            out.unknown_seam_edges > out.repair.initial_unknown)
            throw std::logic_error("Native repair introduced a new unsupported transition");
    }
    for (std::size_t i = 0; i < n; ++i)
        if (rgb8_fingerprint(originals[i]) != out.original_fingerprints[i] ||
            rgb8_fingerprint(working[i]) != out.working_fingerprints[i])
            throw std::runtime_error("Native source RGB changed during rendering");
    if (!out.covered_pixels) {
        out.linear_rgb.clear();
        out.source_index.clear();
        out.coverage_bits.clear();
        out.seam_problem_pixels.clear();
        out.status = "refused_native_no_observations";
        return out;
    }
    out.completed = true;
    out.seam_supported = out.conflicting_seam_edges == 0 && out.unknown_seam_edges == 0;
    out.status =
        out.seam_supported ? "native_primary_only_diagnostic" : "native_primary_diagnostic_unsupported_seams";
    return out;
}
} // namespace panorama
