#include "panorama/regional_canvas.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace panorama {
namespace {
using Polygon = std::vector<Point2d>;
struct Box {
    double x0, y0, x1, y1;
};
bool inside(Point2d p, std::size_t w, std::size_t h) {
    return std::isfinite(p.x) && std::isfinite(p.y) && p.x >= 0 && p.y >= 0 && p.x <= w - 1 && p.y <= h - 1;
}
long double cross(Point2d a, Point2d b, Point2d p) {
    return (static_cast<long double>(b.x) - a.x) * (static_cast<long double>(p.y) - a.y) -
           (static_cast<long double>(b.y) - a.y) * (static_cast<long double>(p.x) - a.x);
}
double signed_area(const Polygon &p) {
    long double sum = 0;
    for (std::size_t i = 0; i < p.size(); ++i) {
        const auto a = p[i], b = p[(i + 1) % p.size()];
        sum += static_cast<long double>(a.x) * b.y - static_cast<long double>(a.y) * b.x;
    }
    return double(sum / 2);
}
Polygon polygon(Box b) {
    if (b.x1 <= b.x0 || b.y1 <= b.y0)
        return {};
    return {{b.x0, b.y0}, {b.x1, b.y0}, {b.x1, b.y1}, {b.x0, b.y1}};
}
Polygon intersection(Polygon subject, const Polygon &clip) {
    if (clip.size() < 3)
        return {};
    for (std::size_t i = 0; i < clip.size() && !subject.empty(); ++i) {
        const auto a = clip[i], b = clip[(i + 1) % clip.size()];
        Polygon result;
        auto previous = subject.back();
        long double previous_side = cross(a, b, previous);
        for (const auto current : subject) {
            const long double side = cross(a, b, current);
            if ((side >= 0) != (previous_side >= 0)) {
                const auto t = previous_side / (previous_side - side);
                result.push_back({double(previous.x + t * (static_cast<long double>(current.x) - previous.x)),
                                  double(previous.y + t * (static_cast<long double>(current.y) - previous.y))});
            }
            if (side >= 0)
                result.push_back(current);
            previous = current;
            previous_side = side;
        }
        subject = std::move(result);
    }
    if (subject.size() < 3 || std::abs(signed_area(subject)) == 0)
        return {};
    return subject;
}
std::optional<Polygon> transformed(const Polygon &p, const Homography &h) {
    Polygon out;
    for (auto v : p) {
        const auto q = project(h, v);
        if (!q)
            return std::nullopt;
        out.push_back(*q);
    }
    if (signed_area(out) < 0)
        std::reverse(out.begin(), out.end());
    return out;
}
std::array<std::vector<Polygon>, 2> domains(const RegionalMotionMap &m) {
    const auto w = m.target_partition ? m.target_width : m.source_width,
               h = m.target_partition ? m.target_height : m.source_height;
    Box selected{0, 0, double(w - 1), double(h - 1)};
    if (m.omission != SpatialOmission::row) {
        const auto col = m.omission == SpatialOmission::cell ? m.partition % m.columns : m.partition;
        selected.x0 = std::min(double(w - 1), double(col) * w / m.columns);
        selected.x1 = std::min(double(w - 1), double(col + 1) * w / m.columns);
    }
    if (m.omission != SpatialOmission::column) {
        const auto row = m.omission == SpatialOmission::cell ? m.partition / m.columns : m.partition;
        selected.y0 = std::min(double(h - 1), double(row) * h / m.rows);
        selected.y1 = std::min(double(h - 1), double(row + 1) * h / m.rows);
    }
    std::array<std::vector<Polygon>, 2> out;
    const auto add = [&](std::size_t region, Box box) {
        auto p = polygon(box);
        if (!p.empty())
            out[region].push_back(std::move(p));
    };
    add(1, selected);
    add(0, {0, 0, double(w - 1), selected.y0});
    add(0, {0, selected.y1, double(w - 1), double(h - 1)});
    add(0, {0, selected.y0, selected.x0, selected.y1});
    add(0, {selected.x1, selected.y0, double(w - 1), selected.y1});
    return out;
}
std::array<std::optional<Point2d>, 2> forward_candidates(const RegionalMotionMap &m, Point2d p) {
    std::array<std::optional<Point2d>, 2> out;
    for (std::size_t i = 0; i < 2; ++i) {
        const auto q = project(m.forward[i], p);
        if (!q)
            continue;
        const auto component = regional_domain_component(m, m.target_partition ? *q : p);
        if (component && *component == i)
            out[i] = q;
    }
    return out;
}
std::array<std::optional<Point2d>, 2> inverse_candidates(const RegionalMotionMap &m, Point2d q) {
    std::array<std::optional<Point2d>, 2> out;
    for (std::size_t i = 0; i < 2; ++i) {
        const auto p = project(m.inverse[i], q);
        if (!p || !inside(*p, m.source_width, m.source_height))
            continue;
        const auto component = regional_domain_component(m, m.target_partition ? q : *p);
        if (component && *component == i)
            out[i] = p;
    }
    return out;
}
std::uint8_t multiplicity(const std::array<std::optional<Point2d>, 2> &p) {
    if (!p[0] && !p[1])
        return 0;
    return p[0] && p[1] && std::hypot(p[0]->x - p[1]->x, p[0]->y - p[1]->y) > 1e-7 ? 2 : 1;
}
void sample_rgb(const RgbImage &input, Point2d p, std::span<std::uint8_t, 3> out,
                const std::array<double, 256> &linear) {
    const auto x0 = std::size_t(p.x), y0 = std::size_t(p.y), x1 = std::min(input.width - 1, x0 + 1),
               y1 = std::min(input.height - 1, y0 + 1);
    const double u = p.x - x0, v = p.y - y0;
    for (std::size_t c = 0; c < 3; ++c) {
        const auto at = [&](auto x, auto y) { return linear[input.pixels[3 * (y * input.width + x) + c]]; };
        const double value = std::lerp(std::lerp(at(x0, y0), at(x1, y0), u), std::lerp(at(x0, y1), at(x1, y1), u), v);
        out[c] = std::uint8_t(std::lround(255 * linear_to_srgb(std::clamp(value, 0., 1.))));
    }
}
} // namespace
std::array<std::optional<Point2d>, 2> regional_source_observations(const RegionalMotionMap &m, Point2d world) {
    if (m.source_width < 2 || m.source_height < 2 || m.target_width < 2 || m.target_height < 2)
        return {};
    return inverse_candidates(m, world);
}
RegionalCanvas build_regional_canvas(const RgbImage &a, const RgbImage &b, const RegionalMotionMap &m,
                                     const RegionalCanvasConfig &config) {
    if (config.maximum_pixels < 1 || config.maximum_pixels > 8000000 || config.tile_size < 1 ||
        config.tile_size > 256 || config.maximum_side < 1 || config.maximum_side > 65536)
        throw std::invalid_argument("Invalid regional full-canvas budget");
    for (const auto *image : {&a, &b}) {
        const auto area = checked_area(image->width, image->height);
        if (image->width < 2 || image->height < 2 || image->width > 65536 || image->height > 65536 || area > 8000000 ||
            image->pixels.size() != 3 * area)
            throw std::invalid_argument("Invalid regional canvas image dimensions/buffer");
    }
    if (a.width != m.source_width || a.height != m.source_height || b.width != m.target_width ||
        b.height != m.target_height)
        throw std::invalid_argument("Regional canvas motion/image dimensions differ");
    RegionalCanvas out;
    RegionalGeometrySplit split;
    split.full_models = {m.forward[0], m.forward[1]};
    split.omission = m.omission;
    split.partition = m.partition;
    split.target_partition = m.target_partition;
    const auto validated = make_regional_motion(split, a.width, a.height, b.width, b.height, m.columns, m.rows);
    if (!validated || validated->inverse != m.inverse) {
        out.status = "rejected_canvas_motion";
        out.reasons.push_back("invalid_motion_or_cached_inverse");
        return out;
    }
    const auto region_domains = domains(m);
    const auto source_frame = polygon({0, 0, double(a.width - 1), double(a.height - 1)});
    for (std::size_t component = 0; component < 2; ++component) {
        const auto whole = transformed(source_frame, m.forward[component]);
        if (!whole) {
            out.status = "rejected_canvas_polygon";
            return out;
        }
        for (const auto &domain : region_domains[component]) {
            RegionalFootprint f;
            f.component = component;
            if (!m.target_partition) {
                f.source = domain;
                const auto q = transformed(domain, m.forward[component]);
                if (!q) {
                    out.status = "rejected_canvas_polygon";
                    return out;
                }
                f.world = *q;
            } else {
                f.world = intersection(*whole, domain);
                if (f.world.empty())
                    continue;
                const auto p = transformed(f.world, m.inverse[component]);
                if (!p) {
                    out.status = "rejected_canvas_polygon";
                    return out;
                }
                f.source = intersection(*p, source_frame);
            }
            if (!f.source.empty() && !f.world.empty())
                out.footprints.push_back(std::move(f));
        }
    }
    // Zero-area source components can still contain an outer pixel-centre
    // edge/corner (e.g. a 2px image with four grid bands). Preserve their
    // projected closures too; area-only clipping must not crop those pixels.
    if (!m.target_partition) {
        const auto edge = [&](Point2d first, Point2d last, std::size_t bands, std::size_t extent, bool horizontal) {
            std::vector<double> cuts{0, horizontal ? last.x : last.y};
            for (std::size_t k = 1; k < bands; ++k) {
                const double cut = double(k) * extent / bands;
                if (cut > 0 && cut < cuts[1])
                    cuts.push_back(cut);
            }
            std::sort(cuts.begin(), cuts.end());
            for (std::size_t k = 1; k < cuts.size(); ++k) {
                const Point2d p = horizontal ? Point2d{cuts[k - 1], first.y} : Point2d{first.x, cuts[k - 1]};
                const Point2d q = horizontal ? Point2d{cuts[k], first.y} : Point2d{first.x, cuts[k]};
                const auto component = regional_domain_component(m, {(p.x + q.x) / 2, (p.y + q.y) / 2});
                if (component)
                    out.footprints.push_back(
                        {*component, {p, q}, {*project(m.forward[*component], p), *project(m.forward[*component], q)}});
            }
        };
        for (double y : {0., double(a.height - 1)})
            edge({0, y}, {double(a.width - 1), y}, m.columns, a.width, true);
        for (double x : {0., double(a.width - 1)})
            edge({x, 0}, {x, double(a.height - 1)}, m.rows, a.height, false);
        for (const auto p : source_frame) {
            const auto component = *regional_domain_component(m, p);
            out.footprints.push_back({component, {p}, {*project(m.forward[component], p)}});
        }
    }
    out.source_area = double(a.width - 1) * (a.height - 1);
    out.area_roundoff_tolerance = std::max(1e-8, 1e-10 * out.source_area);
    double sum = 0;
    for (const auto &f : out.footprints)
        sum += std::abs(signed_area(f.source));
    for (const auto &f : out.footprints)
        if (f.component == 0)
            for (const auto &g : out.footprints)
                if (g.component == 1)
                    out.ambiguous_source_area += std::abs(signed_area(intersection(f.source, g.source)));
    out.assigned_source_area = std::clamp(sum - out.ambiguous_source_area, 0., out.source_area);
    out.unassigned_source_area = std::max(0., out.source_area - out.assigned_source_area);
    const auto source_pixels = checked_area(a.width, a.height);
    out.source_domain_state.resize(source_pixels);
    out.source_domain_bits.resize(source_pixels);
    double native_minx = 0, native_miny = 0, native_maxx = double(b.width - 1), native_maxy = double(b.height - 1);
    for (std::size_t y = 0; y < a.height; ++y)
        for (std::size_t x = 0; x < a.width; ++x) {
            const auto candidates = forward_candidates(m, {double(x), double(y)});
            for (const auto &q : candidates)
                if (q) {
                    native_minx = std::min(native_minx, q->x);
                    native_miny = std::min(native_miny, q->y);
                    native_maxx = std::max(native_maxx, q->x);
                    native_maxy = std::max(native_maxy, q->y);
                }
            const auto i = y * a.width + x;
            out.source_domain_bits[i] = std::uint8_t(bool(candidates[0]) + 2 * bool(candidates[1]));
            out.source_domain_state[i] = multiplicity(candidates);
            out.unassigned_source_pixels += out.source_domain_state[i] == 0;
            out.ambiguous_source_pixels += out.source_domain_state[i] == 2;
        }
    if (out.unassigned_source_area > out.area_roundoff_tolerance || out.unassigned_source_pixels)
        out.reasons.push_back("unassigned_source_domain");
    if (out.ambiguous_source_area > out.area_roundoff_tolerance || out.ambiguous_source_pixels)
        out.reasons.push_back("ambiguous_forward_source_domain");
    if (!out.reasons.empty()) {
        out.status = "rejected_incomplete_source_domain";
        return out;
    }
    out.source_domain_complete = true;
    double minx = native_minx, miny = native_miny, maxx = native_maxx, maxy = native_maxy;
    for (const auto &f : out.footprints)
        for (const auto p : f.world) {
            minx = std::min(minx, p.x);
            miny = std::min(miny, p.y);
            maxx = std::max(maxx, p.x);
            maxy = std::max(maxy, p.y);
        }
    out.origin_x = std::llround(std::floor(minx));
    out.origin_y = std::llround(std::floor(miny));
    out.width = std::size_t(std::ceil(maxx) - out.origin_x + 1);
    out.height = std::size_t(std::ceil(maxy) - out.origin_y + 1);
    if (out.width > config.maximum_side || out.height > config.maximum_side) {
        out.status = "rejected_full_canvas_side_budget";
        out.reasons.push_back("full_union_exceeds_encoded_image_side_budget");
        return out;
    }
    if (out.width > config.maximum_pixels || out.height > config.maximum_pixels ||
        out.width > config.maximum_pixels / out.height) {
        out.status = "rejected_full_canvas_budget";
        out.reasons.push_back("full_union_exceeds_canvas_budget");
        return out;
    }
    const auto area = checked_area(out.width, out.height);
    for (auto &layer : out.layers) {
        layer.rgb = {out.width, out.height, std::vector<std::uint8_t>(3 * area)};
        layer.valid.resize(area);
    }
    out.checkerboard = {out.width, out.height, std::vector<std::uint8_t>(3 * area)};
    out.coverage_bits.resize(area);
    out.source_multiplicity.resize(area);
    out.source_index.assign(area, 255);
    std::array<double, 256> linear;
    for (std::size_t i = 0; i < 256; ++i)
        linear[i] = srgb_to_linear(i / 255.);
    for (std::size_t y = 0; y < out.height; ++y)
        for (std::size_t x = 0; x < out.width; ++x) {
            const auto i = y * out.width + x;
            const Point2d world{double(out.origin_x) + x, double(out.origin_y) + y};
            const auto source = inverse_candidates(m, world);
            out.source_multiplicity[i] = multiplicity(source);
            out.ambiguous_inverse_pixels += out.source_multiplicity[i] == 2;
            std::array<std::size_t, 3> available{};
            std::size_t count = 0;
            for (std::size_t k = 0; k < 3; ++k) {
                const auto p = k < 2 ? source[k] : std::optional<Point2d>{world};
                if (!p || (k == 2 && !inside(*p, b.width, b.height)))
                    continue;
                out.layers[k].valid[i] = 1;
                out.coverage_bits[i] |= std::uint8_t(1U << k);
                available[count++] = k;
                ++out.layer_pixels[k];
                sample_rgb(k < 2 ? a : b, *p, std::span<std::uint8_t, 3>(out.layers[k].rgb.pixels.data() + 3 * i, 3),
                           linear);
            }
            if (!count)
                continue;
            ++out.covered_pixels;
            const bool from_source = out.coverage_bits[i] & 3, from_target = out.coverage_bits[i] & 4;
            out.overlap_pixels += from_source && from_target;
            out.source_only += from_source && !from_target;
            out.target_only += !from_source && from_target;
            const auto selected = available[(x / config.tile_size + y / config.tile_size) % count];
            out.source_index[i] = std::uint8_t(selected);
            ++out.selected_layer_pixels[selected];
            std::copy_n(out.layers[selected].rgb.pixels.begin() + 3 * i, 3, out.checkerboard.pixels.begin() + 3 * i);
        }
    out.available = true;
    out.status = out.ambiguous_inverse_pixels ? "full_union_layers_with_inverse_ambiguity" : "full_union_layers";
    return out;
}
} // namespace panorama
