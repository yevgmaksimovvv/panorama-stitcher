#pragma once
#include "panorama/series_composition.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <unordered_map>
namespace verification::mesh_oracle {
using P = std::array<long double, 2>;
inline P sub(P a, P b) { return {a[0] - b[0], a[1] - b[1]}; }
inline long double det(P a, P b) { return a[0] * b[1] - a[1] * b[0]; }
struct Cell {
    P a, b, c, d;
    long double left, right, top, bottom;
    std::size_t x, y;
};
struct Map {
    std::size_t width, height, columns, rows;
    std::vector<Cell> cells;
    std::vector<std::size_t> all_cells;
    std::vector<std::vector<std::size_t>> scan_rows;
    long long first_row = 0;
    explicit Map(const panorama::ForwardSourceMesh &mesh)
        : width(mesh.width()), height(mesh.height()), columns(mesh.domain().columns),
          rows(mesh.domain().rows) {
        const auto p = mesh.vertices();
        const auto at = [&](std::size_t x, std::size_t y) {
            const auto q = p[y * columns + x];
            return P{q.x, q.y};
        };
        for (std::size_t y = 0; y + 1 < rows; ++y)
            for (std::size_t x = 0; x + 1 < columns; ++x) {
                const auto a = at(x, y), b = at(x + 1, y), c = at(x, y + 1), d = at(x + 1, y + 1);
                cells.push_back({a,
                                 sub(b, a),
                                 sub(c, a),
                                 {d[0] - b[0] - c[0] + a[0], d[1] - b[1] - c[1] + a[1]},
                                 std::min({a[0], b[0], c[0], d[0]}),
                                 std::max({a[0], b[0], c[0], d[0]}),
                                 std::min({a[1], b[1], c[1], d[1]}),
                                 std::max({a[1], b[1], c[1], d[1]}),
                                 x,
                                 y});
            }
        all_cells.resize(cells.size());
        for (std::size_t i = 0; i < cells.size(); ++i)
            all_cells[i] = i;
        long double low = cells.front().top, high = cells.front().bottom;
        for (const auto &c : cells) {
            low = std::min(low, c.top);
            high = std::max(high, c.bottom);
        }
        first_row = static_cast<long long>(std::floor(low)) - 1;
        const auto last = static_cast<long long>(std::floor(high)) + 1;
        if (last - first_row < 65536) {
            scan_rows.resize(std::size_t(last - first_row + 1));
            std::size_t links = 0;
            for (std::size_t i = 0; i < cells.size(); ++i) {
                const auto a = static_cast<long long>(std::floor(cells[i].top - 1e-9L)),
                           b = static_cast<long long>(std::floor(cells[i].bottom + 1e-9L));
                if (links + std::size_t(b - a + 1) > 8'000'000) {
                    scan_rows.clear();
                    break;
                }
                links += std::size_t(b - a + 1);
                for (auto y = a; y <= b; ++y)
                    scan_rows[std::size_t(y - first_row)].push_back(i);
            }
        }
    }
    // Independent analytic quadratic inversion, NOT production Newton,
    // production bins, production membership or a production coordinate call.
    std::optional<P> inverse(P q) const {
        if (!std::isfinite(q[0]) || !std::isfinite(q[1]))
            throw std::invalid_argument("Nonfinite independent mesh query");
        std::span<const std::size_t> selected = all_cells;
        if (!scan_rows.empty()) {
            const auto row = static_cast<long long>(std::floor(q[1]));
            if (row < first_row || row - first_row >= static_cast<long long>(scan_rows.size()))
                return {};
            selected = scan_rows[std::size_t(row - first_row)];
        }
        for (const auto id : selected) {
            const auto &c = cells[id];
            if (q[0] < c.left - 1e-9L || q[0] > c.right + 1e-9L || q[1] < c.top - 1e-9L ||
                q[1] > c.bottom + 1e-9L)
                continue;
            const auto e = sub(q, c.a);
            const auto aa = -det(c.b, c.d), bb = det(e, c.d) - det(c.b, c.c), cc = det(e, c.c);
            std::array<long double, 2> roots{};
            std::size_t count = 0;
            const auto scale = std::max({std::abs(aa), std::abs(bb), std::abs(cc), 1.L});
            if (std::abs(aa) <= 128 * std::numeric_limits<long double>::epsilon() * scale) {
                if (bb != 0)
                    roots[count++] = -cc / bb;
            } else {
                const auto discriminant = bb * bb - 4 * aa * cc;
                if (discriminant < 0)
                    continue;
                const auto t = -.5L * (bb + std::copysign(std::sqrt(discriminant), bb));
                if (t != 0) {
                    roots[count++] = t / aa;
                    roots[count++] = cc / t;
                } else
                    roots[count++] = -bb / (2 * aa);
            }
            for (std::size_t i = 0; i < count; ++i) {
                const auto u = roots[i];
                if (u < -1e-10L || u > 1 + 1e-10L)
                    continue;
                const P axis{c.c[0] + c.d[0] * u, c.c[1] + c.d[1] * u},
                    rest{e[0] - c.b[0] * u, e[1] - c.b[1] * u};
                const auto norm = axis[0] * axis[0] + axis[1] * axis[1];
                if (norm == 0)
                    continue;
                const auto v = (rest[0] * axis[0] + rest[1] * axis[1]) / norm;
                if (v < -1e-10L || v > 1 + 1e-10L)
                    continue;
                const P residual{c.a[0] + c.b[0] * u + c.c[0] * v + c.d[0] * u * v - q[0],
                                 c.a[1] + c.b[1] * u + c.c[1] * v + c.d[1] * u * v - q[1]};
                if (std::hypot(residual[0], residual[1]) > 1e-7L)
                    continue;
                return P{-.5L + (c.x + u) / (columns - 1) * width, -.5L + (c.y + v) / (rows - 1) * height};
            }
        }
        return {};
    }
};
inline std::optional<std::array<long double, 3>> sample(const panorama::RgbImage &im, const Map &map, P r,
                                                        const panorama::SeriesColourMap &colour) {
    auto p = map.inverse(r);
    if (!p || (*p)[0] < -.500000001L || (*p)[1] < -.500000001L || (*p)[0] > im.width - .5L + 1e-9L ||
        (*p)[1] > im.height - .5L + 1e-9L)
        return {};
    const auto x = std::clamp((*p)[0], 0.L, im.width - 1.L), y = std::clamp((*p)[1], 0.L, im.height - 1.L);
    const auto ix = std::size_t(x), iy = std::size_t(y);
    std::array<long double, 3> out{};
    static const auto linear_codes = [] {
        std::array<long double, 256> values{};
        for (unsigned i = 0; i < 256; ++i) {
            const auto v = i / 255.L;
            values[i] = v <= .04045L ? v / 12.92L : std::pow((v + .055L) / 1.055L, 2.4L);
        }
        return values;
    }();
    for (unsigned c = 0; c < 3; ++c) {
        long double value = 0;
        for (unsigned dy = 0; dy < 2; ++dy)
            for (unsigned dx = 0; dx < 2; ++dx) {
                const auto code = im.pixels[3 * (std::min(iy + dy, im.height - 1) * im.width +
                                                 std::min(ix + dx, im.width - 1)) +
                                            c];
                const auto linear = linear_codes[code];
                value += (dx ? x - ix : 1 - (x - ix)) * (dy ? y - iy : 1 - (y - iy)) * linear;
            }
        out[c] = colour.gain[c] * value + colour.bias[c];
    }
    return out;
}
struct Check {
    std::size_t pixels = 0, channels = 0, coverage_queries = 0;
    double maximum_float_error = 0;
    int maximum_code_error = 0;
};
inline std::size_t check_gaps(const panorama::SeriesComposition &result,
                              std::span<const panorama::ForwardSourceMesh> meshes) {
    std::size_t checked = 0;
    for (const auto &gap : result.coverage_gaps) {
        if (!gap.proof.proved || gap.proof.begin < 0 || gap.proof.end > 1 ||
            gap.proof.begin >= gap.proof.end || gap.proof.sources.size() != meshes.size())
            throw std::runtime_error("Incomplete mesh gap interval certificate");
        const P a{static_cast<long double>(result.origin_x) + gap.first % result.panorama.width,
                  static_cast<long double>(result.origin_y) + gap.first / result.panorama.width},
            b{static_cast<long double>(result.origin_x) + gap.second % result.panorama.width,
              static_cast<long double>(result.origin_y) + gap.second / result.panorama.width};
        for (std::size_t f = 0; f < meshes.size(); ++f) {
            const auto &w = gap.proof.sources[f];
            if (!w.separating_plane)
                throw std::runtime_error("Mesh gap has no original-footprint separating plane");
            const auto &plane = *w.separating_plane;
            for (auto p : meshes[f].vertices())
                if (static_cast<long double>(plane.normal.x) * p.x +
                        static_cast<long double>(plane.normal.y) * p.y >
                    plane.upper_bound)
                    throw std::runtime_error("Gap plane does not enclose an original mesh cell");
            for (long double t :
                 {static_cast<long double>(gap.proof.begin), static_cast<long double>(gap.proof.end)}) {
                const P r{(1 - t) * a[0] + t * b[0], (1 - t) * a[1] + t * b[1]};
                const auto projection = plane.normal.x * r[0] + plane.normal.y * r[1];
                if (!(projection > plane.upper_bound) || projection < w.minimum_projection ||
                    projection > w.maximum_projection)
                    throw std::runtime_error(
                        "Independent complete-interval dot bounds refute mesh coverage gap");
            }
            ++checked;
        }
    }
    return checked;
}
inline Check check(const panorama::SeriesComposition &result, std::span<const panorama::RgbImage> images,
                   const panorama::SeriesPhotometry &colour,
                   std::span<const panorama::ForwardSourceMesh> meshes, bool complete = false) {
    Check out;
    if (!result.completed)
        return out;
    if (images.size() < 2 || images.size() > 15 || meshes.size() != images.size() ||
        colour.frames.size() != images.size() || !result.panorama.width || !result.panorama.height ||
        result.panorama.width > 8'000'000 / result.panorama.height ||
        result.source_index.size() != result.panorama.width * result.panorama.height ||
        result.linear_rgb.size() != result.source_index.size() ||
        result.panorama.pixels.size() != 3 * result.source_index.size() ||
        result.coverage.width != result.panorama.width || result.coverage.height != result.panorama.height ||
        result.coverage.pixels.size() != result.panorama.pixels.size())
        throw std::invalid_argument("Independent mesh RGB context/buffer dimensions differ");
    std::vector<Map> maps;
    for (const auto &m : meshes)
        maps.emplace_back(m);
    const auto area = result.source_index.size();
    std::set<std::size_t> pixels;
    std::uint64_t state = 0x736f757263656d65ULL;
    for (unsigned i = 0; i < 8192; ++i) {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        pixels.insert((state * 2685821657736338717ULL) % area);
    }
    for (const auto &join : result.forced_native_border_conflicts) {
        pixels.insert(join.first);
        pixels.insert(join.second);
        if (result.seam_supported || !(result.review_risk.at(join.first) & 128) ||
            !(result.review_risk.at(join.second) & 128))
            throw std::runtime_error("Forced border conflict lost its refusal/risk evidence");
        for (auto endpoint :
             {std::pair{join.first, join.first_source}, std::pair{join.second, join.second_source}}) {
            const P r{static_cast<long double>(result.origin_x) + endpoint.first % result.panorama.width,
                      static_cast<long double>(result.origin_y) + endpoint.first / result.panorama.width};
            std::size_t observed = 0;
            for (std::size_t f = 0; f < maps.size(); ++f) {
                const auto p = maps[f].inverse(r);
                observed += bool(p);
                if (p && f == endpoint.second && (*p)[0] >= 0 && (*p)[1] >= 0 &&
                    (*p)[0] <= images[f].width - 1 && (*p)[1] <= images[f].height - 1)
                    throw std::runtime_error("Review exempted a centre-supported native sample");
            }
            if (observed != 1 || result.source_index.at(endpoint.first) != endpoint.second)
                throw std::runtime_error(
                    "Review border pixel had an alternate measured source or changed its forced source");
        }
    }
    std::unordered_map<std::size_t, const panorama::SeriesBlendPixel *> blends;
    for (const auto *rows : {&result.blends, &result.convex_handoffs})
        for (const auto &row : *rows) {
            if (blends.contains(row.pixel) || row.radiometric_band)
                throw std::runtime_error(
                    "Independent mesh RGB oracle encountered ambiguous blend provenance");
            blends.emplace(row.pixel, &row);
            pixels.insert(row.pixel);
        }
    if (pixels.size() > 200000 || (complete && (area > 8'000'000 || area > 50'000'000 / images.size())))
        throw std::runtime_error("Independent mesh RGB audit work budget exceeded");
    auto at = pixels.begin();
    for (std::size_t iteration = 0; iteration < (complete ? area : pixels.size()); ++iteration) {
        const auto p = complete ? iteration : *at++;
        const P r{static_cast<long double>(result.origin_x) + p % result.panorama.width,
                  static_cast<long double>(result.origin_y) + p / result.panorama.width};
        std::array<std::optional<std::array<long double, 3>>, 15> originals;
        bool observed = false;
        for (std::size_t f = 0; f < images.size(); ++f) {
            originals[f] = sample(images[f], maps[f], r, colour.frames[f].map);
            observed = observed || bool(originals[f]);
        }
        ++out.coverage_queries;
        const auto mask = result.coverage.pixels[3 * p];
        if ((mask != 0 && mask != 255) || result.coverage.pixels[3 * p + 1] != mask ||
            result.coverage.pixels[3 * p + 2] != mask)
            throw std::runtime_error("Native coverage mask channels differ or are not binary");
        if (observed != bool(result.coverage.pixels[3 * p]))
            throw std::runtime_error("Actual mesh coverage disagrees with independent quadratic inverse");
        if (!observed) {
            if (result.source_index[p] != 255 || result.linear_rgb[p] != std::array<float, 3>{})
                throw std::runtime_error("Unobserved mesh output invented source provenance or radiance");
            continue;
        }
        const auto primary = result.source_index[p];
        if (primary >= images.size() || !originals[primary])
            throw std::runtime_error("Mesh RGB provenance names an unobserved source");
        auto expected = *originals[primary];
        if (blends.contains(p)) {
            expected = {};
            long double sum = 0;
            for (std::size_t f = 0; f < 15; ++f) {
                const auto weight = blends.at(p)->weights[f];
                if (!weight)
                    continue;
                if (!std::isfinite(weight) || weight < 0 || f >= images.size() || !originals[f])
                    throw std::runtime_error("Invalid mesh RGB original blend contributor");
                sum += weight;
                for (unsigned c = 0; c < 3; ++c)
                    expected[c] += weight * (*originals[f])[c];
            }
            if (std::abs(sum - 1) > 1e-6L)
                throw std::runtime_error("Mesh blend mass differs from one");
        }
        for (unsigned c = 0; c < 3; ++c) {
            if (!std::isfinite(result.linear_rgb[p][c]))
                throw std::runtime_error("Nonfinite observed native radiance");
            out.maximum_float_error =
                std::max(out.maximum_float_error, double(std::abs(expected[c] - result.linear_rgb[p][c])));
            const auto v = std::clamp(expected[c], 0.L, 1.L);
            const auto code = int(
                std::llround(255 * (v <= .0031308L ? 12.92L * v : 1.055L * std::pow(v, 1 / 2.4L) - .055L)));
            out.maximum_code_error =
                std::max(out.maximum_code_error, std::abs(code - int(result.panorama.pixels[3 * p + c])));
            ++out.channels;
        }
        ++out.pixels;
    }
    if (out.maximum_float_error > 2e-6 || out.maximum_code_error > 1)
        throw std::runtime_error("Actual mesh RGB failed independent ORIGINAL-photo oracle");
    return out;
}
} // namespace verification::mesh_oracle
