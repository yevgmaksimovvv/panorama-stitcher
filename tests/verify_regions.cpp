#include "evidence.hpp"
#include "pair_support.hpp"
#include "panorama/alignment.hpp"
#include "panorama/codecs.hpp"
#include "panorama/composition.hpp"
#include "panorama/region_visualization.hpp"
#include "reference_regions.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>

namespace {
namespace fs = std::filesystem;
using namespace panorama;
using namespace verification;
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
void certify(const RegionAnalysis &a, const RgbImage &input) {
    const auto &m = a.map;
    require(m.step == 1, "Real NMS certificate requires original-resolution fixture");
    auto fields = reference::calculate(input.pixels, input.width, input.height, 1.2, 4, reference::Border::Reflect101);
    constexpr std::array<long double, 9> kx{-.125L, 0, .125L, -.25L, 0, .25L, -.125L, 0, .125L};
    constexpr std::array<long double, 9> ky{-.125L, -.25L, -.125L, 0, 0, 0, .125L, .25L, .125L};
    fields[2] = reference::correlate(fields[1], kx, 3, 3, reference::Border::Reflect101);
    fields[3] = reference::correlate(fields[1], ky, 3, 3, reference::Border::Reflect101);
    for (std::size_t i = 0; i < fields[4].pixels.size(); ++i)
        fields[4].pixels[i] = std::hypot(fields[2].pixels[i], fields[3].pixels[i]);
    const auto interpolate = [&](double x, double y) {
        const auto &p = fields[4];
        x = std::clamp(x, 0.0, double(p.width - 1));
        y = std::clamp(y, 0.0, double(p.height - 1));
        const auto xx = static_cast<std::size_t>(x), yy = static_cast<std::size_t>(y);
        double result = 0;
        for (int v = 0; v < 2; ++v)
            for (int u = 0; u < 2; ++u) {
                const auto ix = std::min(xx + u, p.width - 1), iy = std::min(yy + v, p.height - 1);
                result += p.pixels[iy * p.width + ix] * (u ? x - xx : 1 - (x - xx)) * (v ? y - yy : 1 - (y - yy));
            }
        return result;
    };
    for (std::size_t y = 0; y < m.height; ++y)
        for (std::size_t x = 0; x < m.width; ++x) {
            const auto i = y * m.width + x;
            const double mag = fields[4].pixels[i], actual = a.contours.suppressed.pixels()[i];
            require(std::abs(mag - a.contours.magnitude.pixels()[i]) < 3e-7,
                    "Real gradient differs from independent filter oracle");
            if (!x || !y || x + 1 == m.width || y + 1 == m.height) {
                require(actual == 0, "NMS invented an image-border peak");
                continue;
            }
            if (mag < 1e-7)
                continue;
            const double u = fields[2].pixels[i] / mag, v = fields[3].pixels[i] / mag;
            const auto forward = interpolate(x + u, y + v), backward = interpolate(x - u, y - v);
            if (actual > 0)
                require(std::abs(actual - mag) < 3e-7 && mag >= forward - 1e-6 && mag >= backward - 1e-6,
                        "Retained real NMS point is not an independent local maximum");
            else
                require(!(mag > forward + 1e-6 && mag > backward + 1e-6), "NMS lost an unambiguous real local maximum");
        }
    require(a.contours.mask == reference::hysteresis_oracle(a.contours.suppressed.pixels(), m.width, m.height,
                                                            a.contours.low, a.contours.high),
            "Real hysteresis differs from independent oracle");
    std::set<std::pair<std::size_t, std::size_t>> expected, actual;
    std::vector<std::uint8_t> seen(m.width * m.height);
    for (std::size_t i = 0; i < seen.size(); ++i)
        if (a.contours.mask[i]) {
            for (int y = -1; y <= 1; ++y)
                for (int x = -1; x <= 1; ++x) {
                    const auto xx = static_cast<long long>(i % m.width) + x,
                               yy = static_cast<long long>(i / m.width) + y;
                    if ((!x && !y) || xx < 0 || yy < 0 || xx >= static_cast<long long>(m.width) ||
                        yy >= static_cast<long long>(m.height))
                        continue;
                    const auto j = static_cast<std::size_t>(yy) * m.width + static_cast<std::size_t>(xx);
                    if (j <= i || !a.contours.mask[j])
                        continue;
                    if (x && y &&
                        (a.contours.mask[(i / m.width) * m.width + static_cast<std::size_t>(xx)] ||
                         a.contours.mask[static_cast<std::size_t>(yy) * m.width + i % m.width]))
                        continue;
                    expected.emplace(i, j);
                }
        }
    for (const auto &chain : a.contours.chains) {
        require(!chain.pixels.empty(), "Empty real contour chain");
        for (auto i : chain.pixels) {
            require(i < seen.size() && a.contours.mask[i], "Invented contour vertex");
            seen[i] = 1;
        }
        const auto edges = chain.pixels.size() - 1 + std::size_t(chain.closed);
        for (std::size_t i = 0; i < edges; ++i) {
            const auto u = chain.pixels[i], v = chain.pixels[(i + 1) % chain.pixels.size()];
            const auto edge = std::minmax(u, v);
            require(actual.emplace(edge.first, edge.second).second, "Contour graph edge visited twice");
        }
    }
    require(actual == expected && seen == a.contours.mask, "Real contour chain graph is incomplete");
    std::vector<std::size_t> counts(m.regions.size() + 1), perimeter(counts.size());
    for (std::size_t y = 0; y < m.height; ++y)
        for (std::size_t x = 0; x < m.width; ++x) {
            const auto id = m.labels[y * m.width + x];
            require(id > 0 && id < counts.size(), "Real label outside range");
            ++counts[id];
            perimeter[id] += y == 0 || m.labels[(y - 1) * m.width + x] != id;
            perimeter[id] += x == 0 || m.labels[y * m.width + x - 1] != id;
            perimeter[id] += y + 1 == m.height || m.labels[(y + 1) * m.width + x] != id;
            perimeter[id] += x + 1 == m.width || m.labels[y * m.width + x + 1] != id;
        }
    for (std::size_t id = 1; id < counts.size(); ++id) {
        double area = 0;
        std::size_t length = 0;
        for (const auto &r : m.regions[id - 1].rings) {
            double sum = 0;
            length += r.vertices.size();
            for (std::size_t i = 0; i < r.vertices.size(); ++i) {
                const auto p = r.vertices[i], q = r.vertices[(i + 1) % r.vertices.size()];
                require(std::abs(static_cast<long long>(p.x) - q.x) + std::abs(static_cast<long long>(p.y) - q.y) == 1,
                        "Real ring has a jumped gap");
                sum += .5 * (double(p.x) * q.y - double(q.x) * p.y);
            }
            require(sum == r.signed_area, "Real ring signed area incorrect");
            area += sum;
        }
        require(area == counts[id] && counts[id] == m.regions[id - 1].area && length == perimeter[id],
                "Real ring topology/area/perimeter not certified");
    }
}
// Test-only independent original-pixel label lookup; no production region_at/project.
std::uint32_t lookup(const RegionMap &m, double x, double y) {
    if (!std::isfinite(x) || !std::isfinite(y) || x < 0 || y < 0 || x > m.original_width - 1 ||
        y > m.original_height - 1)
        return 0;
    const auto ix = std::min(m.width - 1, static_cast<std::size_t>(std::floor(x + .5)) / m.step),
               iy = std::min(m.height - 1, static_cast<std::size_t>(std::floor(y + .5)) / m.step);
    return m.labels[iy * m.width + ix];
}
std::vector<double> reference_scores(const RegionGuidance &g, const ReferenceHomography &h, long long ox, long long oy,
                                     std::size_t w, std::size_t height) {
    const auto inv = inverse_reference_homography(h);
    std::vector<std::size_t> aa(g.source.map.regions.size() + 1), bb(g.target.map.regions.size() + 1);
    std::map<std::pair<std::uint32_t, std::uint32_t>, std::size_t> pairs;
    for (std::size_t y = 0; y < height; ++y)
        for (std::size_t x = 0; x < w; ++x) {
            const double qx = double(ox) + x, qy = double(oy) + y, z = inv[6] * qx + inv[7] * qy + inv[8];
            const auto a = lookup(g.source.map, (inv[0] * qx + inv[1] * qy + inv[2]) / z,
                                  (inv[3] * qx + inv[4] * qy + inv[5]) / z);
            const auto b = lookup(g.target.map, qx, qy);
            if (!a || !b)
                continue;
            ++aa[a];
            ++bb[b];
            ++pairs[{a, b}];
        }
    std::vector<double> scores;
    for (const auto &m : g.associations)
        if (m.accepted) {
            const auto intersection = pairs[{m.source, m.target}];
            const auto denominator = aa[m.source] + bb[m.target] - intersection;
            scores.push_back(denominator ? double(intersection) / denominator : 0);
        }
    return scores;
}
std::size_t splits(const RegionGuidance &g, const FloatImage &alpha) {
    std::vector<std::uint8_t> used(g.allowed.size());
    for (std::size_t i = 0; i < g.groups.size(); ++i)
        if (g.groups[i])
            used[g.groups[i]] |= alpha.pixels()[i] >= .5 ? 1 : 2;
    return static_cast<std::size_t>(std::count(used.begin(), used.end(), 3));
}
void detail(const fs::path &path, const PairComposition &baseline, const PairComposition &result) {
    const auto &g = *result.region_guidance;
    std::vector<std::uint8_t> used(g.allowed.size());
    for (std::size_t i = 0; i < g.groups.size(); ++i)
        if (g.groups[i])
            used[g.groups[i]] |= baseline.source_weight.pixels()[i] >= .5 ? 1 : 2;
    const auto it = std::find(used.begin(), used.end(), 3);
    if (it == used.end())
        return;
    const auto id = static_cast<std::uint32_t>(it - used.begin());
    const auto w = result.panorama.width, h = result.panorama.height;
    std::size_t x0 = w, y0 = h, x1 = 0, y1 = 0;
    for (std::size_t i = 0; i < g.groups.size(); ++i)
        if (g.groups[i] == id) {
            x0 = std::min(x0, i % w);
            y0 = std::min(y0, i / w);
            x1 = std::max(x1, i % w);
            y1 = std::max(y1, i / w);
        }
    x0 = x0 > 12 ? x0 - 12 : 0;
    y0 = y0 > 12 ? y0 - 12 : 0;
    x1 = std::min(w, x1 + 13);
    y1 = std::min(h, y1 + 13);
    const auto cw = x1 - x0, ch = y1 - y0,
               scale = std::max(std::size_t(1), std::min(std::size_t(4), 600 / std::max(cw, ch)));
    RgbImage out{2 * cw * scale + 20, ch * scale,
                 std::vector<std::uint8_t>((2 * cw * scale + 20) * ch * scale * 3, 22)};
    for (std::size_t y = 0; y < ch * scale; ++y)
        for (std::size_t x = 0; x < cw * scale; ++x) {
            const auto i = (y0 + y / scale) * w + x0 + x / scale;
            for (int side = 0; side < 2; ++side)
                for (std::size_t k = 0; k < 3; ++k) {
                    const auto &image = side ? result.source_map : baseline.source_map;
                    out.pixels[3 * (y * out.width + x + side * (cw * scale + 20)) + k] =
                        g.groups[i] == id ? image.pixels[3 * i + k]
                                          : static_cast<std::uint8_t>(image.pixels[3 * i + k] / 5);
                }
        }
    write_rgb_png(path, out);
}
struct Result {
    std::string id;
    std::size_t matched = 0, protected_regions = 0, pixels = 0, baseline_splits = 0, final_splits = 0, changed = 0,
                rejected = 0;
    double reference_p05 = 0;
    bool fallback = false;
};
Result one(const fs::path &pairs, const fs::path &root, const fs::path &output, std::string id, std::string scene,
           int target) {
    const auto left = pairs / scene / "img1.ppm", right = pairs / scene / ("img" + std::to_string(target) + ".ppm");
    const auto a = read_ppm(left), b = read_ppm(right);
    const auto alignment = align_pair(a, b);
    require(alignment.accepted, "Region real pair alignment refused");
    const auto h = accepted_alignment(alignment);
    CompositionConfig baseline_config;
    baseline_config.region_aware = false;
    const auto baseline = compose_pair(a, b, h, baseline_config);
    const auto result = compose_pair(a, b, h);
    require(result.region_guidance.has_value(), "Region integration missing");
    const auto &g = *result.region_guidance;
    certify(g.source, a);
    certify(g.target, b);
    require(g.matched_regions > 15 && g.protected_regions > 10 && g.protected_pixels > 5000,
            "Real protection vacuously empty");
    require(result.coverage.pixels == baseline.coverage.pixels && result.source_only == baseline.source_only &&
                result.target_only == baseline.target_only,
            "Region constraints changed or cropped observed coverage");
    require(result.conflicting_seam_edges <= baseline.conflicting_seam_edges,
            "Region constraints increased real conflict cuts");
    std::vector<int> selected(g.allowed.size(), -1);
    std::vector<std::size_t> group_counts(g.allowed.size());
    std::size_t changed = 0, protected_pixels = 0;
    for (std::size_t i = 0; i < g.groups.size(); ++i) {
        changed += result.source_weight.pixels()[i] != baseline.source_weight.pixels()[i];
        if (const auto id = g.groups[i]) {
            ++protected_pixels;
            ++group_counts[id];
            const auto alpha = result.source_weight.pixels()[i];
            require(alpha == 0 || alpha == 1, "Real protected domain contains blended pixels");
            const auto label = alpha == 1 ? 1 : 2;
            if (selected[id] < 0)
                selected[id] = label;
            require(selected[id] == label && (g.allowed[id] & label),
                    "Real protected domain split or invalid coverage");
        }
    }
    require(protected_pixels == g.protected_pixels, "Protected pixel count mismatch");
    std::size_t count = 0;
    for (const auto &m : g.associations)
        if (m.group) {
            ++count;
            require(group_counts[m.group] == m.domain_pixels, "Protected association area differs from exported mask");
        }
    require(count == g.protected_regions, "Protected association count mismatch");
    const auto truth = read_reference_homography(pairs / scene / ("H1to" + std::to_string(target) + "p"));
    auto scores =
        reference_scores(g, truth, result.origin_x, result.origin_y, result.panorama.width, result.panorama.height);
    std::sort(scores.begin(), scores.end());
    require(!scores.empty(), "No associations to evaluate");
    const double p05 = scores[(scores.size() - 1) * 5 / 100];
    std::cout << id << " reference region IoU p05=" << p05 << ", minimum=" << scores.front() << '\n';
    require(p05 >= .5, "More than 5% of accepted associations inconsistent with independent published geometry");
    const auto folder = root / id;
    fs::create_directories(folder);
    write_region_guidance(folder / "regions", a, b, result.panorama, g);
    write_rgb_png(folder / "panorama.png", result.panorama);
    write_rgb_png(folder / "seam.png", result.seam_overlay);
    write_rgb_png(folder / "baseline-panorama.png", baseline.panorama);
    write_rgb_png(folder / "baseline-seam.png", baseline.seam_overlay);
    write_rgb_png(folder / "baseline-origins.png", baseline.source_map);
    write_rgb_png(folder / "region-origins.png", result.source_map);
    write_pfm(folder / "source-weight.pfm", result.source_weight);
    write_pfm(folder / "baseline-weight.pfm", baseline.source_weight);
    detail(output / (id + "-region-detail.png"), baseline, result);
    std::ofstream inputs(folder / "inputs.json");
    inputs << "{\"left_sha256\":\"" << file_sha256(left) << "\",\"right_sha256\":\"" << file_sha256(right)
           << "\",\"estimated_homography\":[";
    for (std::size_t i = 0; i < 9; ++i)
        inputs << (i ? "," : "") << std::setprecision(17) << h[i];
    inputs << "],\"reference_geometry_used_in_processing\":false}\n";
    inputs.flush();
    require(bool(inputs), "Cannot write input metadata");
    const std::vector<MatchEvidencePanel> panels{
        {"THIN CONTOURS / CYAN OPEN / GREEN CLOSED / RED ENDPOINTS", folder / "regions/source/contours.png"},
        {"CLOSED REGION BOUNDARIES / INCLUDING HOLES / NOT SEMANTIC OBJECTS", folder / "regions/source/regions.png"}};
    render_region_sheet(output / (id + "-boundaries.png"), panels, "REGION ANALYSIS / " + id,
                        "OWN C++ / CANNY-STYLE CHAINS + GRAPH SEGMENTATION",
                        "A COLOUR REGION CAN BE A PART OF AN OBJECT. OPEN CONTOURS ARE NOT FORCIBLY CLOSED.");
    fs::copy_file(folder / "regions/associations.png", output / (id + "-associations.png"),
                  fs::copy_options::overwrite_existing);
    fs::copy_file(folder / "regions/protected.png", output / (id + "-protected.png"),
                  fs::copy_options::overwrite_existing);
    fs::copy_file(folder / "panorama.png", output / (id + "-panorama.png"), fs::copy_options::overwrite_existing);
    const std::vector<MatchEvidencePanel> cuts{
        {"BASELINE SOURCE SELECTION / BLUE A / ORANGE B / PURPLE BLEND", folder / "baseline-origins.png"},
        {"REGION-AWARE SOURCE SELECTION / PROTECTED DOMAINS ARE NOT BLENDED", folder / "region-origins.png"}};
    render_region_sheet(output / (id + "-selection.png"), cuts, "REGION-AWARE STITCHING / " + id,
                        "SAME ESTIMATED HOMOGRAPHY AND FULL UNION IN BOTH RUNS",
                        "CONFLICT LABELS ARE PRESERVED. INCOMPATIBLE REGION CONSTRAINTS ARE EXPLICITLY REJECTED.");
    Result r{id,
             g.matched_regions,
             g.protected_regions,
             g.protected_pixels,
             splits(g, baseline.source_weight),
             splits(g, result.source_weight),
             changed,
             g.safety_rejected_regions,
             p05,
             g.seam_fallback};
    require(r.final_splits == 0, "Final protected regions are split");
    std::cout << id << ": " << r.matched << " matched, " << r.protected_regions << " protected / " << r.pixels
              << " pixels, splits " << r.baseline_splits << " -> " << r.final_splits << ", changed " << r.changed
              << ", reference IoU p05 " << p05 << ", safety rejects " << r.rejected << '\n';
    return r;
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc != 3)
            throw std::invalid_argument("Usage: panorama_verify_regions PAIR_DATA OUTPUT");
        const auto pairs = fs::canonical(argv[1]), output = fs::weakly_canonical(fs::absolute(argv[2]));
        const auto relative = output.lexically_relative(pairs);
        require(!relative.empty() && *relative.begin() == "..", "Output inside source data");
        fs::create_directories(output);
        const auto root =
            output / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directory(root);
        std::vector<Result> results;
        results.push_back(one(pairs, root, output, "graf-1-2", "graf", 2));
        results.push_back(one(pairs, root, output, "graf-1-4-hard", "graf", 4));
        results.push_back(one(pairs, root, output, "leuven-1-2", "leuven", 2));
        results.push_back(one(pairs, root, output, "wall-1-2", "wall", 2));
        std::size_t changes = 0, improved = 0;
        for (const auto &r : results) {
            changes += r.changed;
            improved += r.baseline_splits > r.final_splits;
        }
        require(changes > 100 && improved > 0,
                "Real integration has no measurable effect on source selection/region splits");
        std::ofstream json(output / "verification.json");
        json << std::setprecision(17) << "{\"status\":\"passed\",\"implementation\":\"C++20\",\"build\":\""
             << PANORAMA_VERIFIER_BUILD << "\",\"compiler\":\"" << PANORAMA_VERIFIER_COMPILER
             << "\",\"run_directory\":\"" << root.filename().string() << "\",\"verifier_sha256\":\""
             << file_sha256(fs::canonical(argv[0])) << "\",\"regions_source_sha256\":\""
             << file_sha256(fs::path(PANORAMA_SOURCE_DIR) / "src/regions.cpp")
             << "\",\"semantic_classes\":false,\"reference_in_processing\":false,\"cases\":[\n";
        for (std::size_t i = 0; i < results.size(); ++i) {
            const auto &r = results[i];
            json << (i ? ",\n" : "") << "{\"id\":\"" << r.id << "\",\"matched_regions\":" << r.matched
                 << ",\"protected_regions\":" << r.protected_regions << ",\"protected_pixels\":" << r.pixels
                 << ",\"baseline_protected_splits\":" << r.baseline_splits
                 << ",\"final_protected_splits\":" << r.final_splits << ",\"changed_selection_pixels\":" << r.changed
                 << ",\"reference_iou_p05\":" << r.reference_p05 << ",\"safety_rejected_regions\":" << r.rejected
                 << ",\"fallback\":" << (r.fallback ? "true" : "false") << '}';
        }
        json << "\n]}\n";
        json.flush();
        require(bool(json), "Cannot write region verification report");
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "Region verifier: " << e.what() << '\n';
        return 1;
    }
}
