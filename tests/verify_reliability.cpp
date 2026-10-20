#include "alignment_cli.hpp"
#include "composition_fixture.hpp"
#include "evidence.hpp"
#include "pair_support.hpp"
#include "panorama/reliability_visualization.hpp"
#include "reference_reliability.hpp"
#include "reliability_fixture.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace {
namespace fs = std::filesystem;
using namespace panorama;
using namespace verification;
void require(bool b, const char *m) {
    if (!b)
        throw std::runtime_error(m);
}
void close(double a, double b, double tolerance = 3e-6) {
    require((std::isinf(a) && std::isinf(b)) || std::abs(a - b) <= tolerance,
            "Independent exported reliability numeric mismatch");
}
using Table = std::vector<std::vector<double>>;
Table csv(const fs::path &path, std::size_t columns) {
    std::ifstream in(path);
    require(bool(in), "Cannot open reliability CSV");
    std::string line;
    std::getline(in, line);
    Table out;
    while (std::getline(in, line)) {
        std::istringstream row(line);
        std::string field;
        std::vector<double> values;
        while (std::getline(row, field, ',')) {
            std::size_t consumed = 0;
            values.push_back(std::stod(field, &consumed));
            require(consumed == field.size(), "Junk in numeric CSV");
        }
        require(values.size() == columns, "Unexpected reliability CSV column count");
        out.push_back(std::move(values));
    }
    return out;
}
std::vector<reference::ReliabilityMatrix> matrices(const fs::path &p) {
    std::vector<reference::ReliabilityMatrix> out;
    for (const auto &row : csv(p, 9)) {
        reference::ReliabilityMatrix h;
        std::copy(row.begin(), row.end(), h.begin());
        out.push_back(h);
    }
    return out;
}
void certify(const fs::path &root, const RgbImage &a, const RgbImage &b, const PairReliability &report,
             const PairAlignment &alignment) {
    const auto model = matrices(root / "model.csv"), models = matrices(root / "bootstrap-models.csv");
    require(model.size() <= 1, "Multiple principal models exported");
    const std::optional<reference::ReliabilityMatrix> h = model.empty() ? std::nullopt : std::optional(model[0]);
    std::vector<reference::ReliabilitySample> points;
    for (const auto &v : csv(root / "points.csv", 6))
        points.push_back({v[0], v[1], v[2], v[3], v[4], v[5] != 0});
    if (h) {
        const auto inverse = inverse_reference_homography(*h);
        for (const auto &p : points)
            close(p.error, reference_transfer_error(*h, inverse, p.ax, p.ay, p.bx, p.by), 1e-8);
    }
    reference::ReliabilitySettings settings{a.width, a.height, b.width, b.height};
    settings.gates = report.mandatory_gates_passed;
    settings.radius = report.support_radius;
    const auto oracle = reference::reliability_oracle(h, models, points, settings);
    const auto cells = csv(root / "cells.csv", 14);
    require(cells.size() == oracle.cells.size(), "Exported cell table length differs");
    const auto level = reference::read_pfm(root / "level.pfm"), index = reference::read_pfm(root / "index.pfm"),
               drift = reference::read_pfm(root / "drift.pfm"), support = reference::read_pfm(root / "support.pfm");
    require(level.width == report.columns && level.height == report.rows && level.pixels.size() == cells.size(),
            "Exported grid dimensions differ");
    for (const auto *field : {&index, &drift, &support})
        require(field->width == level.width && field->height == level.height && field->pixels.size() == cells.size(),
                "Exported measurement grid differs");
    std::array<std::size_t, 4> totals{};
    for (std::size_t i = 0; i < cells.size(); ++i) {
        const auto &v = cells[i];
        const auto &o = oracle.cells[i];
        require(v[0] == i % report.columns && v[1] == i / report.columns, "Cell coordinates reordered");
        close(v[2], o.x);
        close(v[3], o.y);
        close(v[4], o.pixels);
        close(v[5], o.inliers);
        close(v[6], o.outliers);
        close(v[7], o.residual);
        close(v[8], o.drift);
        close(v[9], o.spread);
        close(v[10], o.inside);
        close(v[11], o.conflict);
        close(v[12], o.index);
        close(v[13], o.level);
        close(level.pixels[i], o.level);
        close(index.pixels[i], o.index);
        close(drift.pixels[i], o.drift, 2e-5);
        close(support.pixels[i], o.inliers);
        totals[o.level] += o.pixels;
    }
    require(totals == report.level_pixels && oracle.mask == report.overlap_mask, "Exported state accounting differs");
    const auto coverage = read_rgb8(root / "overlap.png"), overlay = read_rgb8(root / "geometry.png");
    const std::array<std::array<int, 3>, 4> colours{{{145, 150, 160}, {245, 65, 70}, {255, 190, 35}, {35, 215, 110}}};
    for (std::size_t y = 0; y < b.height; ++y)
        for (std::size_t x = 0; x < b.width; ++x) {
            const auto i = y * b.width + x;
            const auto state = oracle.cells[y / 32 * report.columns + x / 32].level;
            for (std::size_t k = 0; k < 3; ++k) {
                require(coverage.pixels[3 * i + k] == (oracle.mask[i] ? 255 : 0),
                        "PNG coverage disagrees with inverse mapping");
                int expected = oracle.mask[i] ? int(.55 * b.pixels[3 * i + k] + .45 * colours[state][k])
                                              : int(.25 * b.pixels[3 * i + k]);
                if (oracle.mask[i] && (x % 32 == 0 || y % 32 == 0))
                    expected = int(expected * .65);
                require(overlay.pixels[3 * i + k] == expected, "PNG colour disagrees with independent state");
            }
        }
    if (report.geometric_index) {
        const auto &g = alignment.stages[alignment.final_stage].geometry;
        std::vector<double> ratio;
        for (const auto &p : alignment.descriptor_matches.matches)
            if (std::isfinite(p.ratio))
                ratio.push_back(p.ratio);
        std::sort(ratio.begin(), ratio.end());
        const auto uniqueness = ratio.empty() ? 0 : std::clamp(1 - ratio[(ratio.size() - 1) / 2], 0., 1.);
        const double expected = .15 * std::min(1., g.inlier_count / 80.) +
                                .20 * std::clamp((g.inlier_ratio - .35) / .65, 0., 1.) +
                                .20 * std::clamp(std::min(g.hull_fraction_left, g.hull_fraction_right) / .35, 0., 1.) +
                                .20 / (1 + std::pow(g.p95_error / 2.5, 2)) +
                                .20 / (1 + std::max(g.support_drift_p95, g.corner_drift_p95 / 3)) + .05 * uniqueness;
        close(*report.geometric_index, expected, 1e-12);
        require(!report.critical_local_conflict || report.level == ReliabilityLevel::Low,
                "Local conflict not reflected globally");
    }
}
RgbImage join(const RgbImage &a, const RgbImage &b) {
    RgbImage out{a.width + b.width + 16, std::max(a.height, b.height),
                 std::vector<std::uint8_t>((a.width + b.width + 16) * std::max(a.height, b.height) * 3, 25)};
    for (const auto [p, offset] : {std::pair{&a, std::size_t(0)}, std::pair{&b, a.width + 16}}) {
        for (std::size_t y = 0; y < p->height; ++y)
            std::copy_n(p->pixels.begin() + y * p->width * 3, p->width * 3,
                        out.pixels.begin() + 3 * (y * out.width + offset));
    }
    return out;
}
struct Result {
    std::string id;
    PairReliability r;
    double reference_p95 = -1;
    std::size_t inliers = 0;
};
Result one(const fs::path &root, const fs::path &output, std::string id, const RgbImage &a, const RgbImage &b,
           const PairAlignment &alignment, const std::optional<ReferenceHomography> &truth = {}) {
    const auto dir = root / id;
    fs::create_directories(dir);
    write_rgb_png(dir / "left.png", a);
    write_rgb_png(dir / "right.png", b);
    if (id.starts_with("controlled"))
        write_pair_reliability(dir / "reliability", a, b, alignment);
    else
        write_alignment(dir, a, b, alignment);
    auto r = assess_pair_reliability(alignment, a.width, a.height, b.width, b.height);
    certify(dir / "reliability", a, b, r, alignment);
    double error = -1;
    std::vector<double> errors;
    if (truth) {
        const auto inverse = inverse_reference_homography(*truth);
        for (const auto &p : r.points)
            if (p.inlier)
                errors.push_back(reference_transfer_error(*truth, inverse, p.points.left.x, p.points.left.y,
                                                          p.points.right.x, p.points.right.y));
        std::sort(errors.begin(), errors.end());
        if (!errors.empty())
            error = errors[(errors.size() - 1) * 95 / 100];
        require(!errors.empty() && error < 3, "Real accepted geometry inconsistent with published reference");
    }
    const auto inputs = join(a, b);
    // Verify layout even when both references alias the very same source image.
    // Pointer identity is not a panel index.
    for (std::size_t y = 0; y < b.height; ++y)
        require(std::equal(b.pixels.begin() + y * b.width * 3, b.pixels.begin() + (y + 1) * b.width * 3,
                           inputs.pixels.begin() + 3 * (y * inputs.width + a.width + 16)),
                "Right input panel lost or overwritten");
    for (std::size_t y = 0; y < a.height; ++y)
        require(std::equal(a.pixels.begin() + y * a.width * 3, a.pixels.begin() + (y + 1) * a.width * 3,
                           inputs.pixels.begin() + 3 * y * inputs.width),
                "Left input panel lost or overwritten");
    write_rgb_png(dir / "inputs.png", inputs);
    write_rgb_png(dir / "evidence.png",
                  join(read_rgb8(dir / "reliability/support.png"), read_rgb8(dir / "reliability/stability.png")));
    const std::vector<MatchEvidencePanel> panels{
        {"INPUTS / SOURCE LEFT - TARGET RIGHT", dir / "inputs.png"},
        {"GEOMETRIC SUPPORT + POINTS / LEFT     SUBSET DRIFT ONLY / RIGHT", dir / "evidence.png"}};
    render_region_sheet(
        output / (id + ".png"), panels, "GEOMETRIC RELIABILITY / " + id,
        "GREEN SUPPORTED / AMBER LIMITED / GREY UNKNOWN / RED COHERENT CONFLICT",
        "CYAN INLIERS / MAGENTA OUTLIERS. DRIFT IS NOT PROOF OF CORRECTNESS. NO QUALITY OR CYCLE CLAIM.");
    std::cout << id << ": " << reliability_name(r.level)
              << " index=" << (r.geometric_index ? std::to_string(*r.geometric_index) : "null")
              << " unknown=" << r.level_pixels[0] << " low=" << r.level_pixels[1] << " medium=" << r.level_pixels[2]
              << " high=" << r.level_pixels[3] << " ref_p95=" << error << '\n';
    return {id, std::move(r), error, alignment.stages[alignment.final_stage].geometry.inlier_count};
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc != 3)
            throw std::invalid_argument("Usage: panorama_verify_reliability PAIR_DATA OUTPUT");
        const auto data = fs::canonical(argv[1]), output = fs::weakly_canonical(fs::absolute(argv[2]));
        const auto relative = output.lexically_relative(data);
        require(!relative.empty() && *relative.begin() == "..", "Output inside source data");
        fs::create_directories(output);
        const auto root =
            output / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directory(root);
        std::vector<Result> results;
        for (const auto &f :
             std::vector<PairFixture>{pair_fixtures[0], pair_fixtures[1], pair_fixtures[2], composition_fixture}) {
            require(file_sha256(data / f.left) == f.left_hash && file_sha256(data / f.right) == f.right_hash &&
                        file_sha256(data / f.homography) == f.homography_hash,
                    "Real fixture hash changed");
            const auto a = read_ppm(data / f.left), b = read_ppm(data / f.right);
            const auto aligned = align_pair(a, b);
            require(aligned.accepted, "Real pair unexpectedly rejected");
            results.push_back(
                one(root, output, std::string(f.id), a, b, aligned, read_reference_homography(data / f.homography)));
        }
        const auto coffee = read_rgb8(fs::path(PANORAMA_SOURCE_DIR) / "data/real/coffee.png"),
                   camera = read_rgb8(fs::path(PANORAMA_SOURCE_DIR) / "data/real/camera.png");
        const auto unrelated = align_pair(coffee, camera);
        require(!unrelated.accepted, "Unrelated photographs accepted");
        results.push_back(one(root, output, "unrelated-photos", coffee, camera, unrelated));
        RgbImage repeated{256, 256, std::vector<std::uint8_t>(256 * 256 * 3)};
        for (std::size_t y = 0; y < 256; ++y)
            for (std::size_t x = 0; x < 256; ++x)
                for (std::size_t k = 0; k < 3; ++k)
                    repeated.pixels[3 * (y * 256 + x) + k] = ((x / 16 + y / 16) % 2) ? 230 : 25;
        const auto ambiguous = align_pair(repeated, repeated);
        require(!ambiguous.accepted, "Ambiguous repeating pattern accepted");
        results.push_back(one(root, output, "repeated-pattern", repeated, repeated, ambiguous));
        auto shifted = coffee;
        const auto cx = coffee.width / 2, cy = coffee.height / 2;
        for (std::size_t y = cy - 20; y <= cy + 20; ++y)
            for (std::size_t x = cx - 20; x <= cx + 20; ++x)
                for (std::size_t k = 0; k < 3; ++k)
                    shifted.pixels[3 * (y * coffee.width + x) + k] = coffee.pixels[3 * (y * coffee.width + x - 10) + k];
        const auto conflict = grid_alignment(coffee.width, coffee.height, 0, false, true);
        results.push_back(one(root, output, "controlled-local-shift", coffee, shifted, conflict));
        require(results.back().r.critical_local_conflict && results.back().r.level == ReliabilityLevel::Low,
                "Controlled local shift missed");
        const auto localized = grid_alignment(coffee.width, coffee.height, 0, true);
        results.push_back(one(root, output, "controlled-localized-support", coffee, coffee, localized));
        require(!results.back().r.mandatory_gates_passed && results.back().r.level_pixels[3] == 0,
                "Localized support became green");
        std::ofstream json(output / "verification.json");
        json << std::setprecision(17) << "{\"status\":\"passed\",\"compiler\":\"" << PANORAMA_VERIFIER_COMPILER
             << "\",\"build\":\"" << PANORAMA_VERIFIER_BUILD << "\",\"run_directory\":\"" << root.filename().string()
             << "\",\"verifier_sha256\":\"" << file_sha256(fs::canonical(argv[0])) << "\",\"source_sha256\":\""
             << file_sha256(fs::path(PANORAMA_SOURCE_DIR) / "src/reliability.cpp")
             << "\",\"reference_in_algorithm\":false,\"training_run\":false,\"controlled_correspondences_are_not_"
                "automatic_matches\":true,\"cases\":[";
        for (std::size_t i = 0; i < results.size(); ++i) {
            const auto &v = results[i];
            json << (i ? "," : "") << "{\"id\":\"" << v.id << "\",\"level\":\"" << reliability_name(v.r.level)
                 << "\",\"index\":";
            if (v.r.geometric_index)
                json << *v.r.geometric_index;
            else
                json << "null";
            json << ",\"inliers\":" << v.inliers << ",\"reference_p95_px\":" << v.reference_p95
                 << ",\"overlap_pixels\":" << v.r.overlap_pixels << ",\"unknown\":" << v.r.level_pixels[0]
                 << ",\"low\":" << v.r.level_pixels[1] << ",\"medium\":" << v.r.level_pixels[2]
                 << ",\"high\":" << v.r.level_pixels[3] << '}';
        }
        json << "]}\n";
        json.flush();
        require(bool(json), "Cannot write verification summary");
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "Reliability verification: " << e.what() << '\n';
        return 1;
    }
}
