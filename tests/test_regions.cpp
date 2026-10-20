#include "panorama/composition.hpp"
#include "panorama/regions.hpp"
#include "panorama/seam.hpp"
#include "reference_regions.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>

namespace {
using namespace panorama;
void require(bool v, const char *message) {
    if (!v)
        throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
    bool bad = false;
    try {
        f();
    } catch (const std::exception &) {
        bad = true;
    }
    require(bad, "Invalid region input accepted");
}
RgbImage picture(std::size_t w = 80, std::size_t h = 60) {
    RgbImage a{w, h, std::vector<std::uint8_t>(3 * w * h, 25)};
    for (std::size_t y = 10; y + 10 < h; ++y)
        for (std::size_t x = 12; x + 12 < w; ++x) {
            a.pixels[3 * (y * w + x)] = 220;
            a.pixels[3 * (y * w + x) + 1] = 50;
            a.pixels[3 * (y * w + x) + 2] = 60;
        }
    return a;
}
void chains_test() {
    std::vector<std::uint8_t> mask(121);
    for (std::size_t x = 2; x <= 8; ++x)
        mask[2 * 11 + x] = mask[8 * 11 + x] = 1;
    for (std::size_t y = 2; y <= 8; ++y)
        mask[y * 11 + 2] = mask[y * 11 + 8] = 1;
    auto chains = trace_edge_chains(mask, 11, 11);
    require(chains.size() == 1 && chains[0].closed && chains[0].pixels.size() == 24,
            "Rectangle chain is not a single closed loop");
    mask[2 * 11 + 5] = 0;
    chains = trace_edge_chains(mask, 11, 11);
    require(chains.size() == 1 && !chains[0].closed, "An actual contour gap was fabricated closed");
    std::fill(mask.begin(), mask.end(), 0);
    for (std::size_t x = 2; x <= 8; ++x)
        mask[3 * 11 + x] = 1;
    for (std::size_t y = 3; y <= 8; ++y)
        mask[y * 11 + 5] = 1;
    std::size_t junctions = 0;
    chains = trace_edge_chains(mask, 11, 11, &junctions);
    require(junctions == 1 && chains.size() == 3, "T junction did not split into three chains");
}
void canny_test() {
    FloatImage flat(64, 48, .3f);
    const auto c = detect_contours(flat);
    require(std::count(c.mask.begin(), c.mask.end(), 1) == 0, "Flat field has false contours");
    FloatImage step(64, 48);
    for (std::size_t y = 0; y < 48; ++y)
        for (std::size_t x = 32; x < 64; ++x)
            step.at(x, y) = 1;
    const auto edge = detect_contours(step, 1.2, .05);
    require(std::count(edge.mask.begin(), edge.mask.end(), 1) == 46, "Step edge not one pixel thick");
    for (std::size_t y = 1; y < 47; ++y)
        require(edge.mask[y * 64 + 31] + edge.mask[y * 64 + 32] == 1, "Step edge displaced or doubled");
    require(edge.mask == reference::hysteresis_oracle(edge.suppressed.pixels(), 64, 48, edge.low, edge.high),
            "Hysteresis disagrees with independent wave propagation");
}
void validate_rings(const RegionMap &m) {
    using Edge = std::array<std::uint32_t, 4>;
    std::map<std::uint32_t, std::multiset<Edge>> expected, actual;
    std::vector<std::size_t> area(m.regions.size() + 1);
    for (std::size_t y = 0; y < m.height; ++y)
        for (std::size_t x = 0; x < m.width; ++x) {
            const auto id = m.labels[y * m.width + x];
            ++area[id];
            const auto xx = static_cast<std::uint32_t>(x), yy = static_cast<std::uint32_t>(y);
            if (y == 0 || m.labels[(y - 1) * m.width + x] != id)
                expected[id].insert({xx, yy, xx + 1, yy});
            if (x + 1 == m.width || m.labels[y * m.width + x + 1] != id)
                expected[id].insert({xx + 1, yy, xx + 1, yy + 1});
            if (y + 1 == m.height || m.labels[(y + 1) * m.width + x] != id)
                expected[id].insert({xx + 1, yy + 1, xx, yy + 1});
            if (x == 0 || m.labels[y * m.width + x - 1] != id)
                expected[id].insert({xx, yy + 1, xx, yy});
        }
    for (std::size_t id = 1; id <= m.regions.size(); ++id) {
        double signed_area = 0;
        for (const auto &r : m.regions[id - 1].rings) {
            double s = 0;
            for (std::size_t i = 0; i < r.vertices.size(); ++i) {
                const auto a = r.vertices[i], b = r.vertices[(i + 1) % r.vertices.size()];
                require(std::abs(static_cast<long long>(a.x) - b.x) + std::abs(static_cast<long long>(a.y) - b.y) == 1,
                        "Ring jumps over a boundary gap");
                actual[static_cast<std::uint32_t>(id)].insert({a.x, a.y, b.x, b.y});
                s += .5 * (double(a.x) * b.y - double(b.x) * a.y);
            }
            require(s == r.signed_area, "Exported signed ring area is wrong");
            signed_area += s;
        }
        require(signed_area == area[id], "Signed rings do not reproduce exact region area including holes");
    }
    require(actual == expected, "Region rings omitted, invented or duplicated a boundary edge");
}
void rings_test() {
    RegionMap m{9, 9, 9, 9, 1, std::vector<std::uint32_t>(81, 1), std::vector<ImageRegion>(2)};
    for (std::size_t y = 2; y < 7; ++y)
        for (std::size_t x = 2; x < 7; ++x)
            m.labels[y * 9 + x] = 2;
    build_region_boundaries(m);
    validate_rings(m);
    require(m.regions[0].rings.size() == 2, "Hole not represented as an inner ring");
    m = {2, 2, 2, 2, 1, {1, 2, 2, 1}, std::vector<ImageRegion>(2)};
    build_region_boundaries(m);
    validate_rings(m);
    require(m.regions[0].rings.size() == 2 && m.regions[1].rings.size() == 2,
            "Diagonal touching rings were joined at one vertex");
    std::uint64_t state = 73;
    for (int trial = 0; trial < 100; ++trial) {
        m = {8, 8, 8, 8, 1, std::vector<std::uint32_t>(64), std::vector<ImageRegion>(4)};
        for (auto &id : m.labels) {
            state = state * 6364136223846793005ULL + 1;
            id = 1 + static_cast<std::uint32_t>((state >> 32) % 4);
        }
        build_region_boundaries(m);
        validate_rings(m);
    }
}
void segmentation_test() {
    std::uint64_t state = 71;
    for (int t = 0; t < 30; ++t) {
        RgbImage image{9, 8, std::vector<std::uint8_t>(3 * 72)};
        for (auto &v : image.pixels) {
            state = state * 6364136223846793005ULL + 1;
            v = static_cast<std::uint8_t>(state >> 40);
        }
        RegionConfig c;
        c.scale = .4 + .07 * t;
        c.minimum_size = 1 + t % 6;
        c.edge_barrier = 0;
        const auto actual = analyze_regions(image, c);
        const auto expected = reference::region_partition(image.pixels, 9, 8, c.sigma, c.scale, c.minimum_size);
        require(actual.map.labels == expected,
                "Region partition differs from independent exhaustive component relabel oracle");
        validate_rings(actual.map);
    }
    auto image = picture(81, 61);
    RegionConfig c;
    c.maximum_analysis_pixels = 1300;
    const auto a = analyze_regions(image, c);
    require(a.map.step == 2 && a.map.width == 41 && a.map.height == 31,
            "Analysis budget did not keep clipped final row/column");
    require(region_at(a.map, {80, 60}) > 0, "Last input pixel lost on downsampling");
    validate_rings(a.map);
}
void association_test() {
    const auto image = picture();
    auto a = analyze_regions(image);
    auto b = analyze_regions(image);
    const std::vector<std::uint8_t> valid(80 * 60, 3);
    const auto g = associate_regions(a, b, identity_homography, 0, 0, 80, 60, valid);
    require(g.matched_regions > 0, "No stable identity regions matched");
    for (const auto &m : g.associations)
        require(m.iou == 1 && m.margin == 1 && (m.accepted || m.stability_iou < .5),
                "Identity association has false ambiguity");
    // Two equally plausible target halves: do not force a match.
    RegionMap left{32, 16, 32, 16, 1, std::vector<std::uint32_t>(512, 1), std::vector<ImageRegion>(1)};
    RegionMap right = left;
    right.regions.resize(2);
    for (std::size_t i = 0; i < 512; ++i)
        right.labels[i] = i % 32 < 16 ? 1 : 2;
    auto aa = analyze_regions(picture(32, 24)), bb = aa;
    aa.map = left;
    bb.map = right;
    const auto ambiguous =
        associate_regions(aa, bb, identity_homography, 0, 0, 32, 16, std::vector<std::uint8_t>(512, 3));
    require(ambiguous.matched_regions == 0, "Equal region candidates accepted");
    // Matched region visible uniquely from opposite sides cannot be selected from one frame.
    auto v = valid;
    const auto id = a.map.labels[30 * 80 + 40];
    std::size_t changed = 0;
    for (std::size_t i = 0; i < v.size() && changed < 2; ++i)
        if (a.map.labels[i] == id)
            v[i] = static_cast<std::uint8_t>(++changed);
    const auto conflict = associate_regions(a, b, identity_homography, 0, 0, 80, 60, v);
    require(std::any_of(conflict.associations.begin(), conflict.associations.end(),
                        [](const auto &m) { return m.coverage_conflict && m.group == 0; }),
            "Impossible whole-region coverage not refused");
}
void groupcut_test() {
    std::uint64_t state = 2;
    const auto random = [&] {
        state = state * 6364136223846793005ULL + 1;
        return double((state >> 32) % 30) / 10;
    };
    for (int t = 0; t < 100; ++t) {
        std::vector<double> a(8), b(8);
        for (auto &v : a)
            v = random();
        for (auto &v : b)
            v = random();
        std::vector<SeamEdge> edges;
        for (std::size_t i = 0; i < 7; ++i)
            edges.push_back({i, i + 1, random()});
        const std::vector<std::uint32_t> groups{1, 0, 2, 1, 0, 2, 3, 3};
        std::vector<std::uint8_t> allowed(8, 3);
        allowed[0] = 1;
        allowed[6] = 2;
        const auto cut = grouped_binary_cut(a, b, edges, groups, allowed);
        double best = 1e100;
        for (unsigned mask = 0; mask < 256; ++mask) {
            bool valid = true;
            double e = 0;
            for (std::size_t i = 0; i < 8; ++i) {
                const auto label = (mask >> i) & 1 ? 1 : 2;
                if (!(allowed[i] & label))
                    valid = false;
                e += label == 1 ? a[i] : b[i];
                for (std::size_t j = 0; j < i; ++j)
                    if (groups[i] && groups[i] == groups[j] && (((mask >> i) ^ (mask >> j)) & 1))
                        valid = false;
            }
            for (const auto &edge : edges)
                if (((mask >> edge.a) ^ (mask >> edge.b)) & 1)
                    e += edge.weight;
            if (valid)
                best = std::min(best, e);
        }
        require(std::abs(best - cut.energy) < 1e-8, "Contracted mincut differs from exhaustive constrained optimum");
    }
    const std::vector<double> a{0, 10}, b{10, 0};
    const std::vector<SeamEdge> e{{0, 1, .1}};
    require(minimum_binary_cut(a, b, e).labels[0] != minimum_binary_cut(a, b, e).labels[1],
            "Fixture has no unprotected split");
    const auto cut = grouped_binary_cut(a, b, e, std::vector<std::uint32_t>{1, 1}, std::vector<std::uint8_t>{3, 3});
    require(cut.labels[0] == cut.labels[1], "Must-link did not prevent actual cut");
    rejects([&] { grouped_binary_cut(a, b, e, std::vector<std::uint32_t>{1, 1}, std::vector<std::uint8_t>{1, 2}); });
}
void composition_test() {
    const auto a = picture();
    auto b = a;
    for (std::size_t y = 13; y < 47; ++y)
        for (std::size_t x = 15; x < 65; ++x)
            for (std::size_t k = 0; k < 3; ++k)
                b.pixels[3 * (y * 80 + x) + k] += 2;
    const auto result = compose_pair(a, b, identity_homography);
    require(result.region_guidance.has_value(), "Default composition bypassed regions");
    const auto &g = *result.region_guidance;
    std::vector<int> selection(g.allowed.size(), -1);
    for (std::size_t i = 0; i < g.groups.size(); ++i)
        if (auto id = g.groups[i]) {
            const double alpha = result.source_weight.pixels()[i];
            require(alpha == 0 || alpha == 1, "Protected region feathered");
            const int label = alpha == 1 ? 1 : 2;
            if (selection[id] < 0)
                selection[id] = label;
            require(selection[id] == label, "Protected region split across sources");
        }
}
void invalid_test() {
    auto image = picture();
    image.pixels.pop_back();
    rejects([&] { analyze_regions(image); });
    RegionConfig c;
    c.scale = std::nan("");
    rejects([&] { analyze_regions(picture(), c); });
    c = {};
    c.maximum_analysis_pixels = 0;
    rejects([&] { analyze_regions(picture(), c); });
    rejects([&] { trace_edge_chains({}, 4, 4); });
    rejects([&] { detect_contours(FloatImage(2, 2), 0); });
    RegionMap m;
    rejects([&] { build_region_boundaries(m); });
    rejects([&] { region_at(m, {0, 0}); });
    rejects([&] { detect_contours(FloatImage(2, 2, 2)); });
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc != 2)
            throw std::invalid_argument("Expected test name");
        const std::string_view test = argv[1];
        if (test == "chains")
            chains_test();
        else if (test == "canny")
            canny_test();
        else if (test == "rings")
            rings_test();
        else if (test == "segmentation")
            segmentation_test();
        else if (test == "association")
            association_test();
        else if (test == "groupcut")
            groupcut_test();
        else if (test == "composition")
            composition_test();
        else if (test == "invalid")
            invalid_test();
        else
            throw std::invalid_argument("Unknown region test");
        std::cout << test << " PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
