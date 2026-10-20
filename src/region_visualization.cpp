#include "panorama/region_visualization.hpp"
#include "panorama/codecs.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>

namespace panorama {
namespace {
using Colour = std::array<std::uint8_t, 3>;
Colour colour(std::uint32_t id) {
    // Deterministic HSV palette; same association ID => same colour in both frames.
    const double h = std::fmod(id * .6180339887498949, 1.0) * 6;
    const double x = 1 - std::abs(std::fmod(h, 2.0) - 1);
    std::array<double, 3> c{};
    switch (static_cast<int>(h)) {
    case 0:
        c = {1, x, 0};
        break;
    case 1:
        c = {x, 1, 0};
        break;
    case 2:
        c = {0, 1, x};
        break;
    case 3:
        c = {0, x, 1};
        break;
    case 4:
        c = {x, 0, 1};
        break;
    default:
        c = {1, 0, x};
    }
    Colour result{};
    for (std::size_t k = 0; k < 3; ++k)
        result[k] = static_cast<std::uint8_t>(45 + 210 * c[k]);
    return result;
}
void pixel(RgbImage &a, long long x, long long y, Colour c) {
    if (x < 0 || y < 0 || x >= static_cast<long long>(a.width) || y >= static_cast<long long>(a.height))
        return;
    const auto i = static_cast<std::size_t>(y) * a.width + static_cast<std::size_t>(x);
    for (std::size_t k = 0; k < 3; ++k)
        a.pixels[3 * i + k] = c[k];
}
void line(RgbImage &a, long long x, long long y, long long xx, long long yy, Colour c) {
    const auto dx = std::abs(xx - x), dy = std::abs(yy - y);
    const int sx = x < xx ? 1 : -1, sy = y < yy ? 1 : -1;
    auto e = dx - dy;
    for (;;) {
        pixel(a, x, y, c);
        if (x == xx && y == yy)
            break;
        const auto e2 = 2 * e;
        if (e2 > -dy) {
            e -= dy;
            x += sx;
        }
        if (e2 < dx) {
            e += dx;
            y += sy;
        }
    }
}
void number(RgbImage &a, long long x, long long y, std::size_t value, Colour c) {
    constexpr std::array<std::string_view, 10> font{
        "111101101101111", "010110010010111", "111001111100111", "111001111001111", "101101111001001",
        "111100111001111", "111100111101111", "111001001001001", "111101111101111", "111101111001111"};
    const auto text = std::to_string(value);
    for (std::size_t n = 0; n < text.size(); ++n)
        for (int yy = -1; yy < 11; ++yy)
            for (int xx = -1; xx < 7; ++xx)
                pixel(a, x + 8 * n + xx, y + yy, {15, 20, 25});
    for (std::size_t n = 0; n < text.size(); ++n)
        for (int yy = 0; yy < 5; ++yy)
            for (int xx = 0; xx < 3; ++xx)
                if (font[text[n] - '0'][yy * 3 + xx] == '1')
                    for (int v = 0; v < 2; ++v)
                        for (int u = 0; u < 2; ++u)
                            pixel(a, x + 8 * n + 2 * xx + u, y + 2 * yy + v, c);
}
void ring(RgbImage &out, const RegionMap &m, const BoundaryRing &r, Colour c) {
    const auto coordinate = [&](GridVertex v) {
        return std::pair{std::llround(double(std::min(std::size_t(v.x) * m.step, m.original_width)) - .5),
                         std::llround(double(std::min(std::size_t(v.y) * m.step, m.original_height)) - .5)};
    };
    for (std::size_t i = 0; i < r.vertices.size(); ++i) {
        const auto [x, y] = coordinate(r.vertices[i]);
        const auto [xx, yy] = coordinate(r.vertices[(i + 1) % r.vertices.size()]);
        line(out, x, y, xx, yy, c);
    }
}
void finish(std::ofstream &s) {
    s.flush();
    if (!s)
        throw std::runtime_error("Cannot write region evidence");
}
void check_image(const RgbImage &a, const RegionMap &m) {
    if (a.width != m.original_width || a.height != m.original_height ||
        a.pixels.size() != 3 * checked_area(a.width, a.height))
        throw std::invalid_argument("Region visualization dimensions differ");
}
} // namespace
RgbImage contour_overlay(const RgbImage &a, const RegionAnalysis &r) {
    check_image(a, r.map);
    auto out = a;
    for (const auto &chain : r.contours.chains) {
        const Colour c = chain.closed ? Colour{50, 255, 80} : Colour{0, 220, 255};
        for (auto i : chain.pixels)
            pixel(out, static_cast<long long>((i % r.map.width) * r.map.step),
                  static_cast<long long>((i / r.map.width) * r.map.step), c);
        if (!chain.closed && !chain.pixels.empty())
            for (auto i : {chain.pixels.front(), chain.pixels.back()}) {
                const auto x = static_cast<long long>((i % r.map.width) * r.map.step),
                           y = static_cast<long long>((i / r.map.width) * r.map.step);
                pixel(out, x, y, {255, 80, 60});
            }
    }
    return out;
}
RgbImage region_overlay(const RgbImage &a, const RegionMap &m) {
    check_image(a, m);
    auto out = a;
    for (std::size_t y = 0; y < a.height; ++y)
        for (std::size_t x = 0; x < a.width; ++x) {
            const auto id = m.labels[(y / m.step) * m.width + x / m.step];
            const auto c = colour(id);
            for (std::size_t k = 0; k < 3; ++k)
                out.pixels[3 * (y * a.width + x) + k] =
                    static_cast<std::uint8_t>(.84 * a.pixels[3 * (y * a.width + x) + k] + .16 * c[k]);
        }
    for (std::size_t i = 0; i < m.regions.size(); ++i)
        for (const auto &r : m.regions[i].rings)
            ring(out, m, r, colour(static_cast<std::uint32_t>(i + 1)));
    return out;
}
RgbImage association_overlay(const RgbImage &a, const RgbImage &b, const RegionGuidance &g) {
    check_image(a, g.source.map);
    check_image(b, g.target.map);
    auto aa = a, bb = b;
    std::size_t id = 0;
    for (const auto &m : g.associations)
        if (m.accepted) {
            ++id;
            const auto c = colour(static_cast<std::uint32_t>(id));
            for (auto side : {0, 1}) {
                const auto &map = side ? g.target.map : g.source.map;
                auto &out = side ? bb : aa;
                const auto &r = map.regions[(side ? m.target : m.source) - 1];
                for (const auto &boundary : r.rings)
                    ring(out, map, boundary, c);
                number(out, std::llround((r.centroid_x + .5) * map.step - .5),
                       std::llround((r.centroid_y + .5) * map.step - .5), id, c);
            }
        }
    RgbImage out{a.width + b.width + 20, std::max(a.height, b.height), {}};
    out.pixels.resize(3 * out.width * out.height, 22);
    for (std::size_t y = 0; y < aa.height; ++y)
        std::copy_n(aa.pixels.begin() + static_cast<std::ptrdiff_t>(3 * y * aa.width), 3 * aa.width,
                    out.pixels.begin() + static_cast<std::ptrdiff_t>(3 * y * out.width));
    for (std::size_t y = 0; y < bb.height; ++y)
        std::copy_n(bb.pixels.begin() + static_cast<std::ptrdiff_t>(3 * y * bb.width), 3 * bb.width,
                    out.pixels.begin() + static_cast<std::ptrdiff_t>(3 * (y * out.width + aa.width + 20)));
    return out;
}
RgbImage protected_overlay(const RgbImage &a, const RegionGuidance &g) {
    if (g.groups.size() != a.width * a.height)
        throw std::invalid_argument("Protected region canvas differs");
    auto out = a;
    for (std::size_t i = 0; i < g.groups.size(); ++i)
        if (g.groups[i]) {
            const auto c = colour(g.groups[i]);
            bool border =
                i % a.width == 0 || i / a.width == 0 || i % a.width + 1 == a.width || i / a.width + 1 == a.height;
            if (!border)
                for (auto j : {i - 1, i + 1, i - a.width, i + a.width})
                    border = border || g.groups[j] != g.groups[i];
            for (std::size_t k = 0; k < 3; ++k)
                out.pixels[3 * i + k] = border ? c[k] : static_cast<std::uint8_t>(.8 * a.pixels[3 * i + k] + .2 * c[k]);
        }
    return out;
}
void write_region_analysis(const std::filesystem::path &root, const RgbImage &a, const RegionAnalysis &r) {
    std::filesystem::create_directories(root);
    write_rgb_png(root / "contours.png", contour_overlay(a, r));
    write_rgb_png(root / "regions.png", region_overlay(a, r.map));
    write_pfm(root / "gradient.pfm", r.contours.magnitude);
    write_pfm(root / "suppressed.pfm", r.contours.suppressed);
    RgbImage mask{r.map.width, r.map.height, std::vector<std::uint8_t>(3 * r.map.width * r.map.height)};
    for (std::size_t i = 0; i < r.contours.mask.size(); ++i)
        for (std::size_t k = 0; k < 3; ++k)
            mask.pixels[3 * i + k] = r.contours.mask[i] ? 255 : 0;
    write_rgb_png(root / "edge-mask.png", mask);
    std::ofstream labels(root / "labels.csv");
    for (std::size_t y = 0; y < r.map.height; ++y) {
        for (std::size_t x = 0; x < r.map.width; ++x)
            labels << (x ? "," : "") << r.map.labels[y * r.map.width + x];
        labels << '\n';
    }
    finish(labels);
    std::ofstream chains(root / "chains.csv");
    chains << "chain,closed,point,analysis_x,analysis_y\n";
    for (std::size_t c = 0; c < r.contours.chains.size(); ++c) {
        const auto &chain = r.contours.chains[c];
        for (std::size_t i = 0; i < chain.pixels.size(); ++i)
            chains << c << ',' << chain.closed << ',' << i << ',' << chain.pixels[i] % r.map.width << ','
                   << chain.pixels[i] / r.map.width << '\n';
    }
    finish(chains);
    std::ofstream rings(root / "rings.csv");
    rings << "region,ring,signed_area,point,analysis_corner_x,analysis_corner_y\n";
    for (std::size_t i = 0; i < r.map.regions.size(); ++i)
        for (std::size_t j = 0; j < r.map.regions[i].rings.size(); ++j) {
            const auto &ring = r.map.regions[i].rings[j];
            for (std::size_t k = 0; k < ring.vertices.size(); ++k)
                rings << i + 1 << ',' << j << ',' << ring.signed_area << ',' << k << ',' << ring.vertices[k].x << ','
                      << ring.vertices[k].y << '\n';
        }
    finish(rings);
    std::ofstream json(root / "metrics.json");
    std::size_t closed = 0;
    for (const auto &chain : r.contours.chains)
        closed += chain.closed;
    json << std::setprecision(17) << "{\"analysis_width\":" << r.map.width << ",\"analysis_height\":" << r.map.height
         << ",\"step\":" << r.map.step << ",\"original_width\":" << a.width << ",\"original_height\":" << a.height
         << ",\"regions\":" << r.map.regions.size() << ",\"chains\":" << r.contours.chains.size()
         << ",\"closed_chains\":" << closed << ",\"junctions\":" << r.contours.junctions
         << ",\"edge_low\":" << r.contours.low << ",\"edge_high\":" << r.contours.high
         << ",\"semantic_classes\":false}\n";
    finish(json);
}
void write_region_guidance(const std::filesystem::path &root, const RgbImage &a, const RgbImage &b, const RgbImage &p,
                           const RegionGuidance &g) {
    write_region_analysis(root / "source", a, g.source);
    write_region_analysis(root / "target", b, g.target);
    write_rgb_png(root / "associations.png", association_overlay(a, b, g));
    write_rgb_png(root / "protected.png", protected_overlay(p, g));
    std::ofstream csv(root / "associations.csv");
    csv << std::setprecision(17)
        << "source,target,intersection,iou,margin,source_visibility,target_visibility,stability_iou,accepted,protected_"
           "group,domain_"
           "pixels,coverage_conflict,seam_safety_rejected\n";
    for (const auto &m : g.associations)
        csv << m.source << ',' << m.target << ',' << m.intersection << ',' << m.iou << ',' << m.margin << ','
            << m.source_visibility << ',' << m.target_visibility << ',' << m.stability_iou << ',' << m.accepted << ','
            << m.group << ',' << m.domain_pixels << ',' << m.coverage_conflict << ',' << m.seam_safety_rejected << '\n';
    finish(csv);
    std::ofstream groups(root / "groups.csv");
    for (std::size_t y = 0; y < p.height; ++y) {
        for (std::size_t x = 0; x < p.width; ++x)
            groups << (x ? "," : "") << g.groups[y * p.width + x];
        groups << '\n';
    }
    finish(groups);
    std::ofstream json(root / "metrics.json");
    json << "{\"matched_regions\":" << g.matched_regions << ",\"protected_regions\":" << g.protected_regions
         << ",\"protected_pixels\":" << g.protected_pixels
         << ",\"baseline_conflicting_edges\":" << g.baseline_conflicting_edges
         << ",\"proposed_conflicting_edges\":" << g.proposed_conflicting_edges
         << ",\"seam_fallback\":" << (g.seam_fallback ? "true" : "false")
         << ",\"safety_rejected_regions\":" << g.safety_rejected_regions
         << ",\"association_uses_estimated_geometry\":true,\"semantic_classes\":false}\n";
    finish(json);
}
} // namespace panorama
