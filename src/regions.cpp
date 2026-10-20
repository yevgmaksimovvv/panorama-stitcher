#include "panorama/regions.hpp"
#include "panorama/filters.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

namespace panorama {
namespace {
constexpr std::array<int, 8> dx{1, 1, 0, -1, -1, -1, 0, 1}, dy{0, 1, 1, 1, 0, -1, -1, -1};
std::vector<std::pair<std::size_t, int>> adjacent(std::size_t i, std::size_t w, std::size_t h,
                                                  std::span<const std::uint8_t> mask) {
    std::vector<std::pair<std::size_t, int>> out;
    for (int d = 0; d < 8; ++d) {
        const auto x = static_cast<long long>(i % w) + dx[d], y = static_cast<long long>(i / w) + dy[d];
        if (x < 0 || y < 0 || x >= static_cast<long long>(w) || y >= static_cast<long long>(h))
            continue;
        const auto j = static_cast<std::size_t>(y) * w + static_cast<std::size_t>(x);
        if (!mask[j])
            continue;
        if (dx[d] && dy[d] &&
            (mask[(i / w) * w + static_cast<std::size_t>(x)] || mask[static_cast<std::size_t>(y) * w + i % w]))
            continue;
        out.emplace_back(j, d);
    }
    return out;
}
double bilinear(const FloatImage &a, double x, double y) {
    x = std::clamp(x, 0.0, double(a.width() - 1));
    y = std::clamp(y, 0.0, double(a.height() - 1));
    const auto ix = static_cast<std::size_t>(x), iy = static_cast<std::size_t>(y);
    const auto xx = std::min(ix + 1, a.width() - 1), yy = std::min(iy + 1, a.height() - 1);
    const double u = x - ix, v = y - iy;
    return (1 - u) * (1 - v) * a.at(ix, iy) + u * (1 - v) * a.at(xx, iy) + (1 - u) * v * a.at(ix, yy) +
           u * v * a.at(xx, yy);
}
struct PixelEdge {
    std::uint32_t a, b;
    double weight;
};
class Components {
    std::vector<std::uint32_t> parent;

  public:
    std::vector<std::size_t> size;
    std::vector<double> internal;
    explicit Components(std::size_t n) : parent(n), size(n, 1), internal(n) {
        std::iota(parent.begin(), parent.end(), 0);
    }
    std::uint32_t find(std::uint32_t a) {
        auto root = a;
        while (root != parent[root])
            root = parent[root];
        while (a != root) {
            auto next = parent[a];
            parent[a] = root;
            a = next;
        }
        return root;
    }
    void join(std::uint32_t a, std::uint32_t b, double w) {
        if (size[a] < size[b] || (size[a] == size[b] && a > b))
            std::swap(a, b);
        parent[b] = a;
        size[a] += size[b];
        internal[a] = std::max({w, internal[a], internal[b]});
    }
};
void validate_map(const RegionMap &m) {
    if (m.width == 0 || m.height == 0 || checked_area(m.width, m.height) > 1'000'000 ||
        m.labels.size() != m.width * m.height || m.regions.empty() || m.regions.size() > m.labels.size() ||
        m.step == 0 || m.original_width == 0 || m.original_height == 0 ||
        (m.original_width + m.step - 1) / m.step != m.width || (m.original_height + m.step - 1) / m.step != m.height)
        throw std::invalid_argument("Invalid region map");
    for (auto id : m.labels)
        if (id == 0 || id > m.regions.size())
            throw std::invalid_argument("Invalid region ID");
}
} // namespace

std::vector<ContourChain> trace_edge_chains(std::span<const std::uint8_t> mask, std::size_t w, std::size_t h,
                                            std::size_t *junctions) {
    if (checked_area(w, h) > 1'000'000 || mask.size() != w * h)
        throw std::invalid_argument("Invalid contour mask budget");
    std::vector<std::uint8_t> used(mask.size()), degree(mask.size());
    if (junctions)
        *junctions = 0;
    for (std::size_t i = 0; i < mask.size(); ++i)
        if (mask[i]) {
            degree[i] = static_cast<std::uint8_t>(adjacent(i, w, h, mask).size());
            if (degree[i] > 2 && junctions)
                ++*junctions;
        }
    std::vector<ContourChain> chains;
    const auto walk = [&](std::size_t start, std::size_t next, int direction) {
        ContourChain chain{{start}, false};
        auto from = start, to = next;
        int d = direction;
        for (std::size_t steps = 0; steps <= 4 * mask.size(); ++steps) {
            used[from] |= std::uint8_t(1u << d);
            used[to] |= std::uint8_t(1u << ((d + 4) % 8));
            if (to == start) {
                chain.closed = true;
                break;
            }
            chain.pixels.push_back(to);
            if (degree[to] != 2)
                break;
            const auto candidates = adjacent(to, w, h, mask);
            bool found = false;
            for (auto [j, nd] : candidates)
                if (!(used[to] & (1u << nd))) {
                    from = to;
                    to = j;
                    d = nd;
                    found = true;
                    break;
                }
            if (!found)
                break;
        }
        chains.push_back(std::move(chain));
    };
    for (std::size_t i = 0; i < mask.size(); ++i)
        if (mask[i] && degree[i] != 2) {
            if (degree[i] == 0)
                chains.push_back({{i}, false});
            for (auto [j, d] : adjacent(i, w, h, mask))
                if (!(used[i] & (1u << d)))
                    walk(i, j, d);
        }
    for (std::size_t i = 0; i < mask.size(); ++i)
        if (mask[i])
            for (auto [j, d] : adjacent(i, w, h, mask))
                if (!(used[i] & (1u << d)))
                    walk(i, j, d);
    return chains;
}

EdgeContours detect_contours(const FloatImage &a, double sigma, double high) {
    if (a.pixels().size() > 1'000'000 || !std::isfinite(sigma) || sigma < .3 || sigma > 4 || !std::isfinite(high) ||
        high < 0 || high > 1)
        throw std::invalid_argument("Invalid contour configuration");
    validate_finite(a);
    for (auto value : a.pixels())
        if (value < 0 || value > 1)
            throw std::invalid_argument("Contours require normalized luminance [0,1]");
    const auto gradient = sobel(gaussian_blur(a, sigma));
    const auto w = a.width(), h = a.height();
    EdgeContours out{gradient.magnitude, FloatImage(w, h), std::vector<std::uint8_t>(w * h), {}, 0, 0, 0};
    std::vector<float> positive;
    for (std::size_t y = 1; y + 1 < h; ++y)
        for (std::size_t x = 1; x + 1 < w; ++x) {
            const double m = gradient.magnitude.at(x, y);
            if (m <= 1e-7)
                continue;
            const double u = gradient.x.at(x, y) / m, v = gradient.y.at(x, y) / m;
            if (m > bilinear(gradient.magnitude, x + u, y + v) && m >= bilinear(gradient.magnitude, x - u, y - v)) {
                out.suppressed.at(x, y) = static_cast<float>(m);
                positive.push_back(static_cast<float>(m));
            }
        }
    if (high == 0) {
        if (positive.empty())
            high = .01;
        else {
            const auto q = positive.begin() + static_cast<std::ptrdiff_t>((positive.size() - 1) * 85 / 100);
            std::nth_element(positive.begin(), q, positive.end());
            high = std::max(.01, .6 * (*q));
        }
    }
    out.high = high;
    out.low = .4 * high;
    std::vector<std::size_t> queue;
    for (std::size_t i = 0; i < w * h; ++i)
        if (out.suppressed.pixels()[i] >= high) {
            out.mask[i] = 1;
            queue.push_back(i);
        }
    for (std::size_t q = 0; q < queue.size(); ++q) {
        const auto i = queue[q];
        for (int d = 0; d < 8; ++d) {
            const auto x = static_cast<long long>(i % w) + dx[d], y = static_cast<long long>(i / w) + dy[d];
            if (x < 0 || y < 0 || x >= static_cast<long long>(w) || y >= static_cast<long long>(h))
                continue;
            const auto j = static_cast<std::size_t>(y) * w + static_cast<std::size_t>(x);
            if (!out.mask[j] && out.suppressed.pixels()[j] >= out.low) {
                out.mask[j] = 1;
                queue.push_back(j);
            }
        }
    }
    out.chains = trace_edge_chains(out.mask, w, h, &out.junctions);
    return out;
}

void build_region_boundaries(RegionMap &m) {
    validate_map(m);
    struct Side {
        std::uint32_t region;
        GridVertex from, to;
        int dir;
    };
    std::vector<Side> sides;
    for (auto &r : m.regions)
        r.rings.clear();
    for (std::size_t y = 0; y < m.height; ++y)
        for (std::size_t x = 0; x < m.width; ++x) {
            const auto id = m.labels[y * m.width + x];
            const auto xx = static_cast<std::uint32_t>(x), yy = static_cast<std::uint32_t>(y);
            if (y == 0 || m.labels[(y - 1) * m.width + x] != id)
                sides.push_back({id, {xx, yy}, {xx + 1, yy}, 0});
            if (x + 1 == m.width || m.labels[y * m.width + x + 1] != id)
                sides.push_back({id, {xx + 1, yy}, {xx + 1, yy + 1}, 1});
            if (y + 1 == m.height || m.labels[(y + 1) * m.width + x] != id)
                sides.push_back({id, {xx + 1, yy + 1}, {xx, yy + 1}, 2});
            if (x == 0 || m.labels[y * m.width + x - 1] != id)
                sides.push_back({id, {xx, yy + 1}, {xx, yy}, 3});
        }
    std::vector<std::size_t> order(sides.size());
    std::iota(order.begin(), order.end(), 0);
    const auto key = [&](const Side &s) { return std::tuple{s.region, s.from.y, s.from.x, s.dir}; };
    std::sort(order.begin(), order.end(), [&](auto a, auto b) { return key(sides[a]) < key(sides[b]); });
    std::vector<std::uint8_t> used(sides.size());
    for (auto first : order)
        if (!used[first]) {
            BoundaryRing ring;
            auto current = first;
            for (std::size_t n = 0; n <= sides.size(); ++n) {
                if (used[current])
                    throw std::runtime_error("Region boundary did not close");
                const auto s = sides[current];
                used[current] = 1;
                ring.vertices.push_back(s.from);
                ring.signed_area += .5 * (double(s.from.x) * s.to.y - double(s.to.x) * s.from.y);
                if (s.to.x == sides[first].from.x && s.to.y == sides[first].from.y)
                    break;
                bool found = false;
                for (int turn : {1, 0, 3, 2}) {
                    Side probe{s.region, s.to, {}, (s.dir + turn) % 4};
                    const auto it = std::lower_bound(order.begin(), order.end(), key(probe),
                                                     [&](auto i, const auto &v) { return key(sides[i]) < v; });
                    if (it != order.end() && key(sides[*it]) == key(probe) && !used[*it]) {
                        current = *it;
                        found = true;
                        break;
                    }
                }
                if (!found)
                    throw std::runtime_error("Broken region boundary graph");
            }
            if (ring.vertices.size() < 4 || ring.signed_area == 0)
                throw std::runtime_error("Degenerate region ring");
            m.regions[sides[first].region - 1].rings.push_back(std::move(ring));
        }
}

RegionAnalysis analyze_regions(const RgbImage &image, const RegionConfig &c) {
    const auto area = checked_area(image.width, image.height);
    if (area > 8'000'000 || image.pixels.size() != 3 * area || c.maximum_analysis_pixels == 0 ||
        c.maximum_analysis_pixels > 1'000'000 || c.minimum_size == 0 || c.minimum_size > 1'000'000 ||
        !std::isfinite(c.scale) || c.scale <= 0 || c.scale > 100 || !std::isfinite(c.sigma) || c.sigma < .3 ||
        c.sigma > 4 || !std::isfinite(c.edge_barrier) || c.edge_barrier < 0 || c.edge_barrier > 1)
        throw std::invalid_argument("Invalid region analysis input/configuration");
    std::size_t step = 1;
    while (((image.width + step - 1) / step) * ((image.height + step - 1) / step) > c.maximum_analysis_pixels)
        ++step;
    const auto w = (image.width + step - 1) / step, h = (image.height + step - 1) / step, n = w * h;
    RgbImage small{w, h, std::vector<std::uint8_t>(3 * n)};
    for (std::size_t y = 0; y < h; ++y)
        for (std::size_t x = 0; x < w; ++x) {
            std::array<double, 3> sum{};
            std::size_t count = 0;
            for (std::size_t yy = y * step; yy < std::min((y + 1) * step, image.height); ++yy)
                for (std::size_t xx = x * step; xx < std::min((x + 1) * step, image.width); ++xx) {
                    for (std::size_t k = 0; k < 3; ++k)
                        sum[k] += image.pixels[3 * (yy * image.width + xx) + k];
                    ++count;
                }
            for (std::size_t k = 0; k < 3; ++k)
                small.pixels[3 * (y * w + x) + k] = static_cast<std::uint8_t>(std::lround(sum[k] / count));
        }
    auto contours = detect_contours(to_grayscale(small));
    std::array<FloatImage, 3> colours{FloatImage(w, h), FloatImage(w, h), FloatImage(w, h)};
    for (std::size_t k = 0; k < 3; ++k) {
        for (std::size_t i = 0; i < n; ++i)
            colours[k].pixels()[i] = small.pixels[3 * i + k] / 255.f;
        colours[k] = gaussian_blur(colours[k], c.sigma);
    }
    std::vector<PixelEdge> edges;
    edges.reserve(4 * n);
    for (std::size_t y = 0; y < h; ++y)
        for (std::size_t x = 0; x < w; ++x) {
            const auto i = y * w + x;
            for (const auto [xx, yy] :
                 {std::pair{x + 1, y}, std::pair{x, y + 1}, std::pair{x + 1, y + 1}, std::pair{x ? x - 1 : w, y + 1}}) {
                if (xx >= w || yy >= h)
                    continue;
                const auto j = yy * w + xx;
                double d = 0;
                for (const auto &channel : colours) {
                    const double v = channel.pixels()[i] - channel.pixels()[j];
                    d += v * v;
                }
                edges.push_back({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j),
                                 std::sqrt(d) + c.edge_barrier * double(contours.mask[i] || contours.mask[j])});
            }
        }
    std::sort(edges.begin(), edges.end(),
              [](const auto &a, const auto &b) { return std::tie(a.weight, a.a, a.b) < std::tie(b.weight, b.a, b.b); });
    Components components(n);
    for (const auto e : edges) {
        const auto a = components.find(e.a), b = components.find(e.b);
        if (a == b)
            continue;
        if (e.weight <= std::min(components.internal[a] + c.scale / components.size[a],
                                 components.internal[b] + c.scale / components.size[b]))
            components.join(a, b, e.weight);
    }
    // Explicit minimum-size postpass; this is not the unmodified FH theorem.
    for (const auto e : edges) {
        const auto a = components.find(e.a), b = components.find(e.b);
        if (a != b && (components.size[a] < c.minimum_size || components.size[b] < c.minimum_size))
            components.join(a, b, e.weight);
    }
    RegionMap map{w, h, image.width, image.height, step, std::vector<std::uint32_t>(n), {}};
    std::vector<std::uint32_t> ids(n);
    for (std::size_t i = 0; i < n; ++i) {
        const auto root = components.find(static_cast<std::uint32_t>(i));
        if (!ids[root]) {
            map.regions.emplace_back();
            ids[root] = static_cast<std::uint32_t>(map.regions.size());
        }
        const auto id = ids[root];
        map.labels[i] = id;
        auto &r = map.regions[id - 1];
        ++r.area;
        r.centroid_x += i % w;
        r.centroid_y += i / w;
        r.touches_border = r.touches_border || i % w == 0 || i % w + 1 == w || i / w == 0 || i / w + 1 == h;
        for (std::size_t k = 0; k < 3; ++k)
            r.colour[k] += colours[k].pixels()[i];
    }
    for (auto &r : map.regions) {
        r.centroid_x /= r.area;
        r.centroid_y /= r.area;
        for (auto &v : r.colour)
            v /= r.area;
    }
    build_region_boundaries(map);
    return {std::move(contours), std::move(map)};
}

std::uint32_t region_at(const RegionMap &m, Point2d p) {
    if (!m.width || !m.height || !m.original_width || !m.original_height || !m.step || m.width > 1'000'000 ||
        m.height > 1'000'000 / m.width || m.labels.size() != m.width * m.height)
        throw std::invalid_argument("Invalid region lookup map");
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || p.x < -1e-9 || p.y < -1e-9 ||
        p.x > double(m.original_width - 1) + 1e-9 || p.y > double(m.original_height - 1) + 1e-9)
        return 0;
    const auto x = std::min(m.width - 1, static_cast<std::size_t>(std::max(0.0, p.x + .5)) / m.step);
    const auto y = std::min(m.height - 1, static_cast<std::size_t>(std::max(0.0, p.y + .5)) / m.step);
    return m.labels[y * m.width + x];
}

RegionGuidance associate_mapped_regions(RegionAnalysis source, RegionAnalysis target,
                                        const RegionSourceMapping &mapping, long long ox, long long oy, std::size_t w,
                                        std::size_t height, std::span<const std::uint8_t> valid) {
    validate_map(source.map);
    validate_map(target.map);
    const auto n = checked_area(w, height);
    if (n > 8'000'000 || valid.size() != n || !mapping)
        throw std::invalid_argument("Invalid region association canvas");
    RegionGuidance out{std::move(source), std::move(target), {}, std::vector<std::uint32_t>(n), {0}};
    const auto na = out.source.map.regions.size(), nb = out.target.map.regions.size();
    std::vector<std::uint32_t> la(n), lb(n);
    std::vector<std::size_t> total_a(na + 1), total_b(nb + 1), visible_a(na + 1), visible_b(nb + 1);
    std::vector<std::uint64_t> pairs;
    pairs.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (valid[i] > 3)
            throw std::invalid_argument("Invalid region visibility bits");
        const Point2d q{double(ox) + i % w, double(oy) + i / w};
        if (valid[i] & 1)
            if (const auto p = mapping(q))
                la[i] = region_at(out.source.map, *p);
        if (valid[i] & 2)
            lb[i] = region_at(out.target.map, q);
        if ((valid[i] & 1) && !la[i])
            throw std::invalid_argument("Source label missing inside sampled footprint");
        if ((valid[i] & 2) && !lb[i])
            throw std::invalid_argument("Target label missing inside sampled footprint");
        if (la[i])
            ++total_a[la[i]];
        if (lb[i])
            ++total_b[lb[i]];
        if (valid[i] == 3) {
            ++visible_a[la[i]];
            ++visible_b[lb[i]];
            pairs.push_back((std::uint64_t(la[i]) << 32) | lb[i]);
        }
    }
    std::sort(pairs.begin(), pairs.end());
    std::vector<double> best_a(na + 1), best_b(nb + 1), second_a(na + 1), second_b(nb + 1);
    std::vector<std::uint32_t> target_best(na + 1), source_best(nb + 1);
    const auto update = [](double score, std::uint32_t id, double &best, double &second, std::uint32_t &winner) {
        if (score > best) {
            second = best;
            best = score;
            winner = id;
        } else
            second = std::max(second, score);
    };
    for (std::size_t i = 0; i < pairs.size();) {
        auto j = i + 1;
        while (j < pairs.size() && pairs[j] == pairs[i])
            ++j;
        const auto a = static_cast<std::uint32_t>(pairs[i] >> 32), b = static_cast<std::uint32_t>(pairs[i]);
        const auto intersection = j - i;
        const double score = double(intersection) / (visible_a[a] + visible_b[b] - intersection);
        RegionAssociation match;
        match.source = a;
        match.target = b;
        match.intersection = intersection;
        match.iou = score;
        match.source_visibility = double(visible_a[a]) / total_a[a];
        match.target_visibility = double(visible_b[b]) / total_b[b];
        out.associations.push_back(match);
        update(score, b, best_a[a], second_a[a], target_best[a]);
        update(score, a, best_b[b], second_b[b], source_best[b]);
        i = j;
    }
    std::vector<std::uint32_t> ga(na + 1), gb(nb + 1);
    for (auto &m : out.associations) {
        m.margin = std::min(m.iou - second_a[m.source], m.iou - second_b[m.target]);
        m.accepted = target_best[m.source] == m.target && source_best[m.target] == m.source && m.iou >= .60 &&
                     m.margin >= .10 && m.intersection >= 64 && m.source_visibility >= .5 && m.target_visibility >= .5;
        m.stability_iou = m.iou;
    }
    // Pixel-scale geometric uncertainty must not turn a thin fragment into a
    // confident region identity. Test eight +/-2px translations of the model.
    for (int sy : {-2, 0, 2})
        for (int sx : {-2, 0, 2})
            if (sx || sy) {
                std::vector<std::size_t> va(na + 1), vb(nb + 1), intersection(na + 1);
                for (std::size_t i = 0; i < n; ++i)
                    if (lb[i]) {
                        const auto x = static_cast<long long>(i % w) - sx, y = static_cast<long long>(i / w) - sy;
                        if (x < 0 || y < 0 || x >= static_cast<long long>(w) || y >= static_cast<long long>(height))
                            continue;
                        const auto a = la[static_cast<std::size_t>(y) * w + static_cast<std::size_t>(x)], b = lb[i];
                        if (!a)
                            continue;
                        ++va[a];
                        ++vb[b];
                        if (target_best[a] == b)
                            ++intersection[a];
                    }
                for (auto &m : out.associations)
                    if (m.accepted) {
                        const auto denominator = va[m.source] + vb[m.target] - intersection[m.source];
                        m.stability_iou =
                            std::min(m.stability_iou, denominator ? double(intersection[m.source]) / denominator : 0);
                    }
            }
    for (auto &m : out.associations) {
        m.accepted = m.accepted && m.stability_iou >= .50;
        if (m.accepted) {
            ++out.matched_regions;
            m.group = static_cast<std::uint32_t>(out.allowed.size());
            ga[m.source] = m.group;
            gb[m.target] = m.group;
            out.allowed.push_back(3);
        }
    }
    std::vector<std::size_t> sizes(out.allowed.size());
    for (std::size_t i = 0; i < n; ++i) {
        const auto a = ga[la[i]], b = gb[lb[i]];
        // Exclude conflicting claims, retain both-visible agreement and unique portions.
        const auto g = (a && b && a != b) ? 0 : (a ? a : b);
        out.groups[i] = g;
        if (g) {
            ++sizes[g];
            out.allowed[g] &= valid[i];
        }
    }
    std::vector<std::uint8_t> keep(out.allowed.size());
    for (auto &m : out.associations)
        if (m.group) {
            m.domain_pixels = sizes[m.group];
            m.coverage_conflict = out.allowed[m.group] == 0;
            keep[m.group] = !m.coverage_conflict && sizes[m.group] >= 128 && sizes[m.group] <= n / 5;
            if (keep[m.group]) {
                ++out.protected_regions;
                out.protected_pixels += sizes[m.group];
            }
        }
    for (auto &g : out.groups)
        if (!keep[g])
            g = 0;
    for (auto &m : out.associations)
        if (m.group && !keep[m.group])
            m.group = 0;
    return out;
}
RegionGuidance associate_regions(RegionAnalysis source, RegionAnalysis target, const Homography &h, long long ox,
                                 long long oy, std::size_t w, std::size_t height, std::span<const std::uint8_t> valid) {
    const auto inverse = invert_homography(h);
    if (!inverse)
        throw std::invalid_argument("Invalid region association matrix");
    return associate_mapped_regions(
        std::move(source), std::move(target), [inverse](Point2d q) { return project(*inverse, q); }, ox, oy, w, height,
        valid);
}
} // namespace panorama
