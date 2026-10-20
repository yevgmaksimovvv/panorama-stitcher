#include "composition_fixture.hpp"
#include "evidence.hpp"
#include "pair_support.hpp"
#include "panorama/alignment.hpp"
#include "panorama/filters.hpp"
#include "panorama/source_quality_visualization.hpp"
#include "reference_geometry.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
namespace fs = std::filesystem;
using namespace panorama;
using namespace verification;
void require(bool v, const char *m) {
    if (!v)
        throw std::runtime_error(m);
}
RgbImage degraded(const RgbImage &input, bool noise) {
    auto out = input;
    std::mt19937 rng(4209);
    std::normal_distribution<float> normal(0, .04F);
    for (std::size_t k = 0; k < 3; ++k) {
        FloatImage f(input.width, input.height);
        for (std::size_t i = 0; i < f.pixels().size(); ++i)
            f.pixels()[i] = static_cast<float>(srgb_to_linear(input.pixels[3 * i + k] / 255.));
        if (noise) {
            for (auto &v : f.pixels())
                v = std::clamp(v + normal(rng), 0.F, 1.F);
        } else
            f = gaussian_blur(f, 2.4);
        for (std::size_t i = 0; i < f.pixels().size(); ++i)
            out.pixels[3 * i + k] = static_cast<std::uint8_t>(std::lround(255 * linear_to_srgb(f.pixels()[i])));
    }
    return out;
}
RgbImage join(const RgbImage &a, const RgbImage &b) {
    RgbImage out{a.width + b.width + 16, std::max(a.height, b.height),
                 std::vector<std::uint8_t>((a.width + b.width + 16) * std::max(a.height, b.height) * 3, 25)};
    for (const auto [p, offset] : {std::pair{&a, std::size_t(0)}, std::pair{&b, a.width + 16}})
        for (std::size_t y = 0; y < p->height; ++y)
            std::copy_n(p->pixels.begin() + y * p->width * 3, p->width * 3,
                        out.pixels.begin() + 3 * (y * out.width + offset));
    return out;
}
double mse(const RgbImage &a, const RgbImage &b) {
    require(a.width == b.width && a.height == b.height, "MSE dimensions differ");
    double sum = 0;
    for (std::size_t i = 0; i < a.pixels.size(); ++i) {
        const double d = (double(a.pixels[i]) - b.pixels[i]) / 255.;
        sum += d * d;
    }
    return sum / a.pixels.size();
}
std::vector<std::uint8_t> certify(const RgbImage &a, const RgbImage &b, const Homography &h, const PairComposition &r) {
    const reference::Plane alpha{r.source_weight.width(), r.source_weight.height(),
                                 std::vector<float>(r.source_weight.pixels().begin(), r.source_weight.pixels().end())};
    const auto ref = reference::composite_oracle(a.pixels, a.width, a.height, b.pixels, b.width, b.height, h, r.gain,
                                                 r.bias, alpha, r.highlight_endpoint, r.highlight_samples);
    require(ref.width == r.panorama.width && ref.height == r.panorama.height, "Independent union differs");
    for (std::size_t i = 0; i < ref.rgb.size(); ++i) {
        require(std::abs(int(ref.rgb[i]) - r.panorama.pixels[i]) <= 1, "Independent reconstruction differs");
    }
    for (std::size_t i = 0; i < ref.valid.size(); ++i)
        for (std::size_t k = 0; k < 3; ++k)
            require((ref.valid[i] ? 255 : 0) == r.coverage.pixels[3 * i + k], "Quality changed or invented coverage");
    return ref.valid;
}
struct Result {
    std::string id;
    std::size_t changed = 0, source = 0, target = 0, comparable = 0;
    double before = -1, after = -1;
    bool fallback = false;
};
Result one(const fs::path &root, const fs::path &output, const std::string &id, const RgbImage &a, const RgbImage &b,
           const Homography &h, const RgbImage *truth = nullptr) {
    CompositionConfig cfg;
    cfg.region_aware = truth == nullptr;
    auto old = cfg;
    old.quality_aware = false;
    const auto baseline = compose_pair(a, b, h, old), current = compose_pair(a, b, h, cfg);
    const auto valid = certify(a, b, h, current);
    require(current.coverage.pixels == baseline.coverage.pixels && current.source_only == baseline.source_only &&
                current.target_only == baseline.target_only,
            "Quality dropped unique imagery");
    const auto &q = *current.quality_guidance;
    if (id == "coffee-mixed-blur")
        require(q.repair_rounds == 1 && !q.seam_safety_fallback &&
                    q.proposed_unexplained_edges > q.baseline_unexplained_edges &&
                    q.repaired_unexplained_edges <= q.baseline_unexplained_edges && current.source_pixels > 1000 &&
                    current.target_pixels > 1000,
                "Controlled mixed quality did not exercise successful bounded seam repair");
    const auto unexplained = [&](const PairComposition &r) {
        std::size_t count = 0;
        const auto w = r.panorama.width, h = r.panorama.height;
        for (std::size_t i = 0; i < valid.size(); ++i)
            if (valid[i] == 3)
                for (const auto j : {i % w + 1 < w ? i + 1 : valid.size(), i / w + 1 < h ? i + w : valid.size()})
                    if (j < valid.size() && valid[j] == 3 &&
                        (r.source_weight.pixels()[i] > .5) != (r.source_weight.pixels()[j] > .5) &&
                        (current.conflict_map.pixels[3 * i] || current.conflict_map.pixels[3 * j])) {
                        const bool explained = q.source.valid.pixels()[i] && q.target.valid.pixels()[i] &&
                                               q.source.valid.pixels()[j] && q.target.valid.pixels()[j] &&
                                               q.shape_correlation.pixels()[i] >= .97 &&
                                               q.shape_correlation.pixels()[j] >= .97;
                        count += !explained;
                    }
        return count;
    };
    require(unexplained(current) <= unexplained(baseline),
            "Quality introduced more unexplained conflicting seam edges");
    double sa = 0, sb = 0, na = 0, nb = 0, pref = 0;
    for (std::size_t i = 0; i < q.advantage.pixels().size(); ++i)
        if (q.source.valid.pixels()[i] && q.target.valid.pixels()[i]) {
            sa += q.source.score.pixels()[i];
            sb += q.target.score.pixels()[i];
            na += q.source.noise_sigma.pixels()[i];
            nb += q.target.noise_sigma.pixels()[i];
            pref += q.advantage.pixels()[i];
        }
    std::cout << id << " quality means score " << sa / q.comparable_pixels << " / " << sb / q.comparable_pixels
              << " noise " << na / q.comparable_pixels << " / " << nb / q.comparable_pixels
              << " preference=" << pref / q.comparable_pixels << " gain=" << current.gain[0] << '\n';
    std::size_t changed = 0;
    for (std::size_t i = 0; i < current.source_weight.pixels().size(); ++i)
        changed += current.source_weight.pixels()[i] != baseline.source_weight.pixels()[i];
    const auto dir = root / id;
    fs::create_directories(dir);
    write_rgb_png(dir / "left.png", a);
    write_rgb_png(dir / "right.png", b);
    write_rgb_png(dir / "baseline.png", baseline.panorama);
    write_rgb_png(dir / "panorama.png", current.panorama);
    write_rgb_png(dir / "origins.png", current.source_map);
    write_pfm(dir / "source-weight.pfm", current.source_weight);
    write_source_quality(dir / "quality", current, cfg);
    write_rgb_png(dir / "inputs.png", join(a, b));
    write_rgb_png(dir / "comparison.png", join(baseline.panorama, current.panorama));
    write_rgb_png(dir / "diagnostics.png", join(source_quality_overlay(current), current.source_map));
    const std::vector<MatchEvidencePanel> panels{
        {"INPUTS / SOURCE A - TARGET B", dir / "inputs.png"},
        {"BEFORE / RAW-DETAIL PRIOR       AFTER / NOISE-AWARE QUALITY PRIOR", dir / "comparison.png"},
        {"QUALITY PREFERENCE / LEFT       ACTUAL PROVENANCE / RIGHT", dir / "diagnostics.png"}};
    render_region_sheet(output / (id + ".png"), panels, "SOURCE QUALITY / " + id,
                        "BLUE SOURCE A / ORANGE TARGET B / GREY UNAVAILABLE OR NEUTRAL",
                        truth ? "CONTROLLED DEGRADATION OF A REAL PHOTO / KNOWN IDENTITY / NO TRAINING"
                              : "REAL OVERLAPPING PHOTOS / OWN ESTIMATED GEOMETRY / NO REFERENCE INPUT");
    double before = -1, after = -1;
    if (truth) {
        before = mse(baseline.panorama, *truth);
        after = mse(current.panorama, *truth);
        std::cout << id << " CONTROL: source=" << current.source_pixels << " target=" << current.target_pixels
                  << " mse " << before << " -> " << after << '\n';
        require(after < before * .98, "Controlled degradation did not improve independently measured RGB MSE");
    }
    std::cout << id << " changed=" << changed << " comparable=" << q.comparable_pixels << " mse " << before << " -> "
              << after << " conflicts " << baseline.conflicting_seam_edges << " -> " << current.conflicting_seam_edges
              << '\n';
    return {id,     changed, current.source_pixels, current.target_pixels, q.comparable_pixels,
            before, after,   q.seam_safety_fallback};
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc < 3 || argc > 4)
            throw std::invalid_argument("Usage: panorama_verify_source_quality PAIR_DATA OUTPUT [--controlled]");
        const bool controlled = argc == 4;
        if (controlled && std::string_view(argv[3]) != "--controlled")
            throw std::invalid_argument("Unknown verifier mode");
        const auto data = fs::weakly_canonical(fs::absolute(argv[1])),
                   output = fs::weakly_canonical(fs::absolute(argv[2]));
        const auto relative = output.lexically_relative(data);
        require(!relative.empty() && *relative.begin() == "..", "Output inside source data");
        fs::create_directories(output);
        const auto root =
            output / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directory(root);
        std::vector<Result> results;
        for (const auto photo : {"coffee", "camera"}) {
            const auto clean = read_rgb8(fs::path(PANORAMA_SOURCE_DIR) / "data/real" / (std::string(photo) + ".png"));
            const auto noisy = degraded(clean, true);
            results.push_back(
                one(root, output, std::string(photo) + "-noise", clean, noisy, identity_homography, &clean));
            if (std::string_view(photo) == "coffee") {
                const auto blur = degraded(clean, false);
                results.push_back(one(root, output, "coffee-blur", clean, blur, identity_homography, &clean));
                auto a = clean, b = clean;
                for (std::size_t y = 0; y < clean.height; ++y)
                    for (std::size_t x = 0; x < clean.width; ++x)
                        for (std::size_t k = 0; k < 3; ++k) {
                            if (x < clean.width / 2)
                                a.pixels[3 * (y * clean.width + x) + k] = blur.pixels[3 * (y * clean.width + x) + k];
                            else
                                b.pixels[3 * (y * clean.width + x) + k] = blur.pixels[3 * (y * clean.width + x) + k];
                        }
                results.push_back(one(root, output, "coffee-mixed-blur", a, b, identity_homography, &clean));
            }
        }
        if (!controlled)
            for (const auto &f :
                 std::vector<PairFixture>{pair_fixtures[0], pair_fixtures[1], pair_fixtures[2], composition_fixture}) {
                require(file_sha256(data / f.left) == f.left_hash && file_sha256(data / f.right) == f.right_hash,
                        "Pair input hash changed");
                const auto a = read_ppm(data / f.left), b = read_ppm(data / f.right);
                const auto alignment = align_pair(a, b);
                require(alignment.accepted, "Real alignment rejected");
                results.push_back(one(root, output, std::string(f.id), a, b, accepted_alignment(alignment)));
            }
        std::ofstream json(output / "verification.json");
        json << std::setprecision(17)
             << "{\"status\":\"passed\",\"training_run\":false,\"reference_in_real_processing\":false,\"controlled_"
                "tests_have_known_identity\":true,\"run_directory\":\""
             << root.filename().string() << "\",\"verifier_sha256\":\"" << file_sha256(fs::canonical(argv[0]))
             << "\",\"quality_source_sha256\":\"" << file_sha256(fs::path(PANORAMA_SOURCE_DIR) / "src/quality.cpp")
             << "\",\"composition_source_sha256\":\""
             << file_sha256(fs::path(PANORAMA_SOURCE_DIR) / "src/composition.cpp") << "\",\"cases\":[";
        for (std::size_t i = 0; i < results.size(); ++i) {
            const auto &r = results[i];
            json << (i ? "," : "") << "{\"id\":\"" << r.id << "\",\"changed_pixels\":" << r.changed
                 << ",\"source_pixels\":" << r.source << ",\"target_pixels\":" << r.target
                 << ",\"comparable\":" << r.comparable << ",\"mse_before\":" << r.before << ",\"mse_after\":" << r.after
                 << ",\"safety_fallback\":" << (r.fallback ? "true" : "false") << '}';
        }
        json << "]}\n";
        json.flush();
        require(bool(json), "Cannot write source quality report");
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "Source quality verification: " << e.what() << '\n';
        return 1;
    }
}
