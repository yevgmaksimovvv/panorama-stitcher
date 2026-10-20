#include "panorama/native_blend.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace panorama {
namespace {
using Colour = std::array<float, 3>;
struct Observation {
    Colour rgb{};
    bool clipped = false;
};
template <class F> void neighbours(std::size_t p, std::size_t width, std::size_t area, F fn) {
    if (p % width)
        fn(p - 1);
    if (p % width + 1 < width)
        fn(p + 1);
    if (p >= width)
        fn(p - width);
    if (p + width < area)
        fn(p + width);
}
struct Sampler {
    std::span<const RgbImage> images;
    const NativePrimaryComposition &base;
    std::vector<Homography> backwards;
    std::array<double, 256> linear{};
    Sampler(std::span<const RgbImage> originals, const NativePrimaryComposition &primary)
        : images(originals), base(primary) {
        for (const auto &h : base.coordinates.poses) {
            const auto inv = invert_homography(h);
            if (!inv)
                throw std::invalid_argument("Singular native blending pose");
            backwards.push_back(*inv);
        }
        for (std::size_t i = 0; i < 256; ++i)
            linear[i] = srgb_to_linear(i / 255.);
    }
    std::optional<Observation> at(std::size_t source, std::size_t pixel) const {
        const auto &image = images[source];
        const Point2d chart{double(base.canvas.origin_x) + pixel % base.canvas.width,
                            double(base.canvas.origin_y) + pixel / base.canvas.width};
        const auto ref = series_reference_point(base.coordinates.surface, chart);
        auto p = ref ? project(backwards[source], *ref) : std::nullopt;
        const bool expected = base.coverage_bits[pixel] & (1U << source);
        const bool present =
            p && (base.pixel_support == PixelSupport::complete_pixels
                      ? inside_pixel_support(image.width, image.height, p->x, p->y, base.pixel_support)
                      : p->x >= -1e-9 && p->y >= -1e-9 && p->x <= image.width - 1 + 1e-9 &&
                            p->y <= image.height - 1 + 1e-9);
        if (present != expected)
            throw std::logic_error("Native blend sampling changed immutable coverage");
        if (!present)
            return {};
        p->x = std::clamp(p->x, 0., double(image.width - 1));
        p->y = std::clamp(p->y, 0., double(image.height - 1));
        const auto x = std::size_t(p->x), y = std::size_t(p->y);
        const auto u = p->x - x, v = p->y - y;
        Observation out;
        std::array<double, 3> rgb{};
        for (std::size_t dy = 0; dy < 2; ++dy)
            for (std::size_t dx = 0; dx < 2; ++dx) {
                const auto w = (dx ? u : 1 - u) * (dy ? v : 1 - v);
                if (!w)
                    continue;
                const auto i = 3 * (std::min(y + dy, image.height - 1) * image.width +
                                    std::min(x + dx, image.width - 1));
                for (std::size_t c = 0; c < 3; ++c) {
                    const auto code = image.pixels[i + c];
                    out.clipped |= code <= 8 || code >= 250;
                    rgb[c] += w * linear[code];
                }
            }
        for (std::size_t c = 0; c < 3; ++c) {
            out.rgb[c] = float(base.colour_maps[source].gain[c] * rgb[c] + base.colour_maps[source].bias[c]);
            if (!std::isfinite(out.rgb[c]))
                throw std::overflow_error("Native blend original sample overflow");
        }
        if (base.source_index[pixel] == source && out.rgb != base.linear_rgb[pixel])
            throw std::logic_error("Native blend primary does not reproduce immutable original RGB");
        return out;
    }
};
} // namespace
NativeBlendResult blend_native_originals(std::span<const RgbImage> originals,
                                         const NativePrimaryComposition &base,
                                         const SeriesComposition &working, const NativeBlendConfig &config) {
    if (!std::isfinite(config.maximum_native_gradient) || config.maximum_native_gradient < 0 ||
        config.maximum_native_gradient > .02 || !std::isfinite(config.maximum_colour_difference) ||
        config.maximum_colour_difference <= 0 || config.maximum_colour_difference > .06 ||
        !config.maximum_blended_pixels || config.maximum_blended_pixels > 4'000'000)
        throw std::invalid_argument("Invalid native blend evidence/budget");
    NativeBlendResult result;
    if (working.pixel_support != base.pixel_support)
        throw std::invalid_argument("Native blend source support convention differs from working geometry");
    if (!working.coverage_gaps.empty() || !working.convex_handoffs.empty() ||
        !working.subpixel_seams.empty() ||
        std::any_of(working.source_deformations.begin(), working.source_deformations.end(),
                    [](const auto &d) { return d.has_value(); })) {
        result.status = "refused_unlifted_local_geometry_or_subpixel_evidence";
        return result;
    }
    if (!base.completed || !base.seam_supported || !working.completed || !working.seam_supported) {
        result.status = "refused_unsupported_primary_or_working_composition";
        return result;
    }
    const auto n = originals.size(), width = base.canvas.width,
               area = checked_area(width, base.canvas.height);
    const auto ww = working.panorama.width, wh = working.panorama.height, wa = checked_area(ww, wh);
    if (n < 5 || n > 15 || area > 32'000'000 || wa > 8'000'000 || base.linear_rgb.size() != area ||
        base.coverage_bits.size() != area || base.source_index.size() != area ||
        working.source_index.size() != wa || base.coordinates.poses.size() != n ||
        base.colour_maps.size() != n || base.original_fingerprints.size() != n ||
        base.conflict_threshold != .06)
        throw std::invalid_argument("Native blending lost immutable primary dimensions/evidence");
    for (std::size_t i = 0; i < n; ++i)
        if (originals[i].pixels.size() != 3 * checked_area(originals[i].width, originals[i].height) ||
            rgb8_fingerprint(originals[i]) != base.original_fingerprints[i])
            throw std::invalid_argument("Native blend original source identity changed");
    std::vector<int> work_index(wa, -1), active(area, -1);
    for (std::size_t i = 0; i < working.blends.size(); ++i) {
        const auto &b = working.blends[i];
        if (b.pixel >= wa || work_index[b.pixel] >= 0 || working.source_index[b.pixel] >= n)
            throw std::invalid_argument("Invalid native transfer working blend index");
        double sum = 0;
        std::size_t count = 0;
        for (std::size_t s = 0; s < 15; ++s) {
            const auto w = b.weights[s];
            if (!std::isfinite(w) || w < 0 || w > 1 || (s >= n && w != 0))
                throw std::invalid_argument("Invalid original-slot working blend weight");
            sum += w;
            count += w > 0;
        }
        if (std::abs(sum - 1) > 2e-6 || count < 2)
            throw std::invalid_argument("Working blend weights do not form a convex mixture");
        work_index[b.pixel] = int(i);
    }
    for (std::size_t p = 0; p < wa; ++p)
        if (working.source_index[p] != 255 && working.source_index[p] >= n)
            throw std::invalid_argument("Working native-transfer primary source is invalid");
    result.linear_rgb = base.linear_rgb;
    Sampler sampler(originals, base);
    for (std::size_t p = 0; p < area; ++p) {
        const auto primary = base.source_index[p];
        if ((base.coverage_bits[p] == 0) != (primary == 255) ||
            (primary != 255 && (primary >= n || !(base.coverage_bits[p] & (1U << primary)))))
            throw std::invalid_argument("Native blend primary source/coverage is inconsistent");
        if (primary == 255)
            continue;
        const Point2d world{double(base.canvas.origin_x) + p % width,
                            double(base.canvas.origin_y) + p / width};
        const auto location = project(base.coordinates.native_chart_to_working, world);
        if (!location)
            continue;
        const auto wx = location->x - working.origin_x, wy = location->y - working.origin_y;
        if (wx < 0 || wy < 0 || wx >= ww - 1 || wy >= wh - 1)
            continue;
        const auto x = std::size_t(wx), y = std::size_t(wy);
        std::array<double, 15> weights{};
        bool touched = false, usable = true;
        for (std::size_t dy = 0; dy < 2; ++dy)
            for (std::size_t dx = 0; dx < 2; ++dx) {
                const auto factor = (dx ? wx - x : 1 - (wx - x)) * (dy ? wy - y : 1 - (wy - y));
                if (!factor)
                    continue;
                const auto q = (y + dy) * ww + x + dx;
                if (working.source_index[q] == 255) {
                    usable = false;
                    continue;
                }
                const auto id = work_index[q];
                if (id < 0)
                    weights[working.source_index[q]] += factor;
                else {
                    const auto &b = working.blends[std::size_t(id)];
                    touched = true;
                    usable &= b.low_frequency && !b.radiometric_band;
                    for (std::size_t s = 0; s < n; ++s)
                        weights[s] += factor * b.weights[s];
                }
            }
        if (!touched)
            continue;
        ++result.attempted_pixels;
        if (!usable) {
            ++result.footprint_refusals;
            continue;
        }
        if (weights[primary] <= 0) {
            ++result.primary_refusals;
            continue;
        }
        std::array<std::optional<Observation>, 15> values{};
        bool absent = false, clipped = false, detail = false, disagreement = false;
        for (std::size_t s = 0; s < n; ++s)
            if (weights[s] > 0) {
                values[s] = sampler.at(s, p);
                if (!values[s]) {
                    absent = true;
                    continue;
                }
                clipped |= values[s]->clipped;
                for (std::size_t ch = 0; ch < 3; ++ch)
                    disagreement |= std::abs(double(values[s]->rgb[ch]) - base.linear_rgb[p][ch]) >
                                    config.maximum_colour_difference;
                neighbours(p, width, area, [&](auto q) {
                    const auto neighbour = sampler.at(s, q);
                    if (!neighbour) {
                        absent = true;
                        return;
                    }
                    for (std::size_t ch = 0; ch < 3; ++ch)
                        detail |= std::abs(double(values[s]->rgb[ch]) - neighbour->rgb[ch]) >
                                  config.maximum_native_gradient;
                });
            }
        if (absent || clipped || detail || disagreement) {
            result.footprint_refusals += absent;
            result.clipped_refusals += clipped;
            result.detail_refusals += detail;
            result.colour_refusals += disagreement;
            continue;
        }
        const auto sum = std::accumulate(weights.begin(), weights.end(), 0.);
        NativeBlendPixel blend;
        blend.pixel = p;
        std::array<double, 3> colour{};
        for (std::size_t s = 0; s < n; ++s)
            if (weights[s] > 0) {
                blend.weights[s] = float(weights[s] / sum);
                for (std::size_t ch = 0; ch < 3; ++ch)
                    colour[ch] += double(blend.weights[s]) * values[s]->rgb[ch];
            }
        const Colour rgb{float(colour[0]), float(colour[1]), float(colour[2])};
        if (rgb == base.linear_rgb[p]) {
            ++result.unchanged_pixels;
            continue;
        }
        if (result.blends.size() >= config.maximum_blended_pixels)
            throw std::length_error("Native blend proposal budget exceeded; no "
                                    "truncated result permitted");
        active[p] = int(result.blends.size());
        result.blends.push_back(blend);
        result.linear_rgb[p] = rgb;
    }
    result.proposed_pixels = result.blends.size();
    const auto excess = [&](std::size_t p, std::size_t q, bool baseline) {
        const auto a = base.source_index[p], b = base.source_index[q];
        const auto ap = sampler.at(a, p), aq = sampler.at(a, q), bp = sampler.at(b, p), bq = sampler.at(b, q);
        if ((!ap || !aq) && (!bp || !bq))
            return -1.;
        double e = 0;
        for (std::size_t ch = 0; ch < 3; ++ch) {
            double gradient = 0;
            if (ap && aq)
                gradient = std::abs(double(ap->rgb[ch]) - aq->rgb[ch]);
            if (bp && bq)
                gradient = std::max(gradient, std::abs(double(bp->rgb[ch]) - bq->rgb[ch]));
            const auto &rgb = baseline ? base.linear_rgb : result.linear_rgb;
            e = std::max(e, std::abs(double(rgb[p][ch]) - rgb[q][ch]) - gradient);
        }
        return e;
    };
    const auto edges = [&](auto fn) {
        for (std::size_t q = 0; q < area; ++q)
            if (base.coverage_bits[q])
                for (auto p : {q % width ? q - 1 : area, q >= width ? q - width : area})
                    if (p != area && base.coverage_bits[p] &&
                        (active[p] >= 0 || active[q] >= 0 || base.source_index[p] != base.source_index[q]))
                        fn(p, q);
    };
    std::vector<std::size_t> queue;
    const auto restore = [&](std::size_t p) {
        if (active[p] >= 0) {
            active[p] = -1;
            result.linear_rgb[p] = base.linear_rgb[p];
            queue.push_back(p);
            ++result.restored_pixels;
        }
    };
    const auto repair = [&](std::size_t p, std::size_t q) {
        if (!base.coverage_bits[p] || !base.coverage_bits[q])
            return;
        const auto before = excess(p, q, true);
        if (before < 0 || before > base.conflict_threshold)
            throw std::invalid_argument("Native blend immutable baseline is not strictly safe");
        const auto after = excess(p, q, false);
        if (after >= 0 && after <= base.conflict_threshold)
            return;
        if (active[p] < 0 && active[q] < 0)
            throw std::logic_error("Native blend guard lost safe primary fallback");
        ++result.blocked_edges;
        restore(p);
        restore(q);
    };
    edges(repair);
    for (std::size_t i = 0; i < queue.size(); ++i)
        neighbours(queue[i], width, area, [&](auto q) { repair(queue[i], q); });
    edges([&](auto p, auto q) {
        const auto before = excess(p, q, true), after = excess(p, q, false);
        ++result.audited_edges;
        result.unknown_edges += after < 0;
        result.conflicting_edges += after > base.conflict_threshold;
        result.maximum_excess = std::max(result.maximum_excess, after);
        if (base.source_index[p] != base.source_index[q]) {
            ++result.fixed_primary_edges;
            result.fixed_primary_squared_excess_before += before * before;
            result.fixed_primary_squared_excess_after += after * after;
        }
    });
    std::erase_if(result.blends, [&](const auto &b) { return active[b.pixel] < 0; });
    for (std::size_t i = 0; i < n; ++i)
        if (rgb8_fingerprint(originals[i]) != base.original_fingerprints[i])
            throw std::runtime_error("Original source changed during native blending");
    result.completed = true;
    result.edges_supported = !result.unknown_edges && !result.conflicting_edges;
    result.status =
        result.edges_supported ? "native_low_texture_blend_diagnostic" : "refused_native_blend_edges";
    return result;
}
} // namespace panorama
