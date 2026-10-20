#include "alignment_cli.hpp"
#include "composition_fixture.hpp"
#include "evidence.hpp"
#include "json_root_flag.hpp"
#include "oriented_support.hpp"
#include "pair_support.hpp"
#include "panorama/codecs.hpp"
#include "reference_geometry.hpp"
#include "reference_oriented.hpp"
#include "reference_quality.hpp"
#include "sha256.hpp"
#include "stitch_cli.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <source_location>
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
using Rows = std::vector<std::vector<std::string>>;
Rows csv(const fs::path &p) {
    std::ifstream in(p);
    std::string line;
    require(bool(std::getline(in, line)), "Missing adaptive CSV header");
    Rows out;
    while (std::getline(in, line)) {
        std::istringstream s(line);
        std::string field;
        std::vector<std::string> row;
        while (std::getline(s, field, ','))
            row.push_back(field);
        out.push_back(std::move(row));
        require(out.size() < 30000, "Adaptive CSV budget exceeded");
    }
    return out;
}
double n(const std::string &s) {
    std::size_t used = 0;
    const auto v = std::stod(s, &used);
    require(used == s.size(), "Malformed adaptive numeric field");
    return v;
}
std::string textfile(const fs::path &p) {
    std::ifstream in(p);
    require(bool(in), "Missing adaptive JSON");
    return {std::istreambuf_iterator<char>(in), {}};
}
double json_number(const std::string &s, std::string_view key) {
    const auto begin = s.find('"' + std::string(key) + "\":");
    require(begin != std::string::npos, "Missing adaptive numeric key");
    return std::stod(s.substr(begin + key.size() + 3));
}
bool accepted(const fs::path &p) { return json_root_flag(textfile(p), "accepted"); }
void flag_self_test() {
    require(!json_root_flag(R"({"accepted":false,"stages":[{"accepted":true}]})", "accepted"),
            "A nested stage overrode a root refusal");
    require(json_root_flag(R"({"stages":[{"accepted":false}],"accepted":true})", "accepted"),
            "Root acceptance was confused with a nested refusal");
    require(!json_root_flag(R"({"note":"\"accepted\":true","accepted" : false})", "accepted"),
            "Quoted evidence overrode a root refusal");
    for (const auto text : {R"({"accepted":false,"accepted":true})", R"({"accepted":1})",
                            R"({"accepted":truex})", R"({"stages":[{"accepted":true}]})",
                            R"({"accepted":true)", R"({"accepted":true]})", R"({"accepted":true} false)"}) {
        bool rejected = false;
        try {
            (void)json_root_flag(text, "accepted");
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        require(rejected, "Malformed or ambiguous root boolean was accepted");
    }
}
std::optional<reference::Matrix3> matrix(const fs::path &p) {
    const auto rows = csv(p);
    if (rows.empty())
        return std::nullopt;
    require(rows.size() == 1 && rows[0].size() == 9, "Malformed adaptive model CSV");
    reference::Matrix3 h;
    for (std::size_t i = 0; i < 9; ++i)
        h[i] = n(rows[0][i]);
    return h;
}
void close(double a, double b, double tolerance = 1e-7,
           const std::source_location &where = std::source_location::current()) {
    if (!((std::isinf(a) && a == b) || std::abs(a - b) <= tolerance * std::max(1., std::abs(b))))
        throw std::runtime_error("Independent adaptive numeric mismatch at " + std::to_string(where.line()) +
                                 ": " + std::to_string(a) + " vs " + std::to_string(b));
}
void native_quality_samples(const RgbImage &image, const Rows &anchors) {
    std::size_t checked = 0;
    for (std::size_t row = 0; row < anchors.size() && checked < 3;
         row += std::max(std::size_t(1), anchors.size() / 12)) {
        const auto &p = anchors[row];
        if (n(p[5]) < 0)
            continue;
        const auto x = static_cast<std::size_t>(std::floor(n(p[1]) + .5)),
                   y = static_cast<std::size_t>(std::floor(n(p[2]) + .5));
        if (x < 32 || y < 32 || x + 32 >= image.width || y + 32 >= image.height)
            continue;
        const auto bx = x / 16 * 16, by = y / 16 * 16, x0 = bx - 32, y0 = by - 32,
                   w = std::min(image.width, bx + 48) - x0, h = std::min(image.height, by + 48) - y0;
        RgbImage roi{w, h, std::vector<std::uint8_t>(w * h * 3)};
        for (std::size_t yy = 0; yy < h; ++yy)
            std::copy_n(image.pixels.begin() + 3 * ((y0 + yy) * image.width + x0), 3 * w,
                        roi.pixels.begin() + 3 * yy * w);
        const auto gray = reference::calculate(roi.pixels, w, h, 1, 3, reference::Border::Reflect101)[0];
        std::vector<std::uint8_t> observed(w * h, 1), clipped(w * h);
        for (std::size_t i = 0; i < w * h; ++i)
            clipped[i] =
                std::max({roi.pixels[3 * i], roi.pixels[3 * i + 1], roi.pixels[3 * i + 2]}) >= 250 ? 1 : 0;
        const auto expected = reference::source_quality(gray, observed, clipped);
        const auto i = (y - y0) * w + x - x0;
        close(n(p[4]), expected[3].pixels[i]);
        close(n(p[6]), expected[1].pixels[i], 2e-5);
        close(n(p[7]), expected[2].pixels[i], 2e-5);
        close(n(p[8]), expected[4].pixels[i], 2e-5);
        close(n(p[9]), expected[0].pixels[i], 2e-5);
        ++checked;
    }
    if (!anchors.empty() && n(anchors[0][5]) >= 0)
        require(checked > 0, "No interior native anchor verified independently");
}
std::array<double, 2> warp(const ReferenceHomography &h, double x, double y) {
    const long double z = static_cast<long double>(h[6]) * x + static_cast<long double>(h[7]) * y + h[8];
    return {double((static_cast<long double>(h[0]) * x + static_cast<long double>(h[1]) * y + h[2]) / z),
            double((static_cast<long double>(h[3]) * x + static_cast<long double>(h[4]) * y + h[5]) / z)};
}
double percentile(std::vector<double> v, double q) {
    if (v.empty())
        return -1;
    std::sort(v.begin(), v.end());
    return v[static_cast<std::size_t>(std::floor(q * (v.size() - 1)))];
}
double grid_error(const ReferenceHomography &h, const ReferenceHomography &truth, const RgbImage &a,
                  const RgbImage &b) {
    const auto inv = inverse_reference_homography(h);
    std::vector<double> errors;
    for (std::size_t y = 12; y + 12 < a.height; y += 24)
        for (std::size_t x = 12; x + 12 < a.width; x += 24) {
            const auto q = warp(truth, x, y);
            if (q[0] >= 0 && q[1] >= 0 && q[0] <= b.width - 1 && q[1] <= b.height - 1)
                errors.push_back(reference_transfer_error(h, inv, x, y, q[0], q[1]));
        }
    require(errors.size() > 20, "Too little visible ground-truth evaluation grid");
    return percentile(errors, .95);
}
void verify_export(const fs::path &root, const RgbImage &a, const RgbImage &b) {
    const auto table = csv(root / "adaptive/attempts.csv"), audit = csv(root / "adaptive/common-audit.csv"),
               patches = csv(root / "adaptive/fixed-patches.csv");
    const auto info = textfile(root / "adaptive/metrics.json");
    require(!table.empty() && table.size() <= 3 && audit.size() <= 3000,
            "Adaptive attempt/audit budget exceeded");
    require(json_number(info, "attempt_count") == table.size(),
            "Adaptive attempt count not exported faithfully");
    require(json_number(info, "model_samples") <= json_number(info, "worst_case_model_samples"),
            "Adaptive model work budget exceeded");
    std::vector<reference::PlanarPair> claims;
    for (const auto &r : audit) {
        require(r.size() == 6 + table.size(), "Adaptive audit columns differ");
        require(n(r[1]) > 0 && n(r[1]) < (1U << table.size()), "Adaptive audit profile mask invalid");
        claims.push_back({n(r[2]), n(r[3]), n(r[4]), n(r[5])});
    }
    std::vector<unsigned> justified(audit.size());
    const auto ga = reference::calculate(a.pixels, a.width, a.height, 1, 3, reference::Border::Reflect101),
               gb = reference::calculate(b.pixels, b.width, b.height, 1, 3, reference::Border::Reflect101);
    std::size_t observed_samples = 0;
    for (std::size_t t = 0; t < table.size(); ++t) {
        require(table[t].size() == 16, "Malformed adaptive attempt table");
        const auto dir = root / "adaptive" / ("attempt-" + std::to_string(t));
        const auto decision = csv(dir / "decision.csv");
        require(decision.size() == 1, "Missing adaptive attempt decision");
        const auto stage = static_cast<std::size_t>(n(decision[0][1]));
        const auto h = matrix(dir / ("stage-" + std::to_string(stage) + "-model.csv"));
        const auto expected =
            reference::alignment_audit_oracle(claims, h, a.width, a.height, b.width, b.height);
        close(n(table[t][5]), expected.inliers);
        close(n(table[t][6]), expected.ratio);
        close(n(table[t][7]), expected.hull_left);
        close(n(table[t][8]), expected.hull_right);
        close(n(table[t][9]), expected.p95_error);
        close(n(table[t][10]), expected.conflicts.size());
        for (std::size_t i = 0; i < audit.size(); ++i)
            close(n(audit[i][6 + t]), expected.errors[i]);
        const auto raw = csv(dir / "stage-0.csv");
        for (const auto &r : raw) {
            require(r.size() == 11, "Initial adaptive evidence columns differ");
            bool found = false;
            for (std::size_t i = 0; i < audit.size(); ++i)
                if (std::hypot(n(r[3]) - claims[i].ax, n(r[4]) - claims[i].ay) <= 1e-9 &&
                    std::hypot(n(r[5]) - claims[i].bx, n(r[6]) - claims[i].by) <= 1e-9) {
                    require(static_cast<unsigned>(n(audit[i][1])) & (1U << t),
                            "Audit claim lost profile provenance");
                    justified[i] |= 1U << t;
                    found = true;
                    break;
                }
            require(found, "Common audit hid an original RANSAC-rejected or low-priority claim");
        }
        const auto stops = csv(dir / "sampler-stages.csv");
        for (const auto &r : stops) {
            require(r.size() == 10, "Sampler-stage schema differs");
            const auto count = static_cast<std::size_t>(n(r[2]));
            const auto stage_id = static_cast<std::size_t>(n(r[0]));
            const auto stage_rows = csv(dir / ("stage-" + std::to_string(stage_id) + ".csv"));
            const auto stage_model = matrix(dir / ("stage-" + std::to_string(stage_id) + "-model.csv"));
            std::vector<reference::PlanarPair> stage_points;
            for (const auto &v : stage_rows)
                stage_points.push_back({n(v[3]), n(v[4]), n(v[5]), n(v[6])});
            const auto stage_reference = reference::alignment_audit_oracle(stage_points, stage_model, a.width,
                                                                           a.height, b.width, b.height);
            for (std::size_t k = 0; k < stage_rows.size(); ++k) {
                close(n(stage_rows[k][8]), stage_reference.errors[k]);
                require((n(stage_rows[k][9]) != 0) == (stage_reference.errors[k] <= 2.5),
                        "RANSAC inlier mask not an unweighted all-data threshold");
            }
            observed_samples += count + static_cast<std::size_t>(n(r[8]));
            if (r[1] != "exhaustive")
                require(n(r[3]) + n(r[4]) == count, "Sampler counts do not conserve draws");
            if (n(r[6]) >= 0)
                require((n(r[3]) >= n(r[6])) == (n(r[7]) != 0), "Sampler falsely claimed its uniform quota");
            if (r[1] == "quality_mixed")
                require(std::abs(n(r[3]) - n(r[4])) <= 1 && n(r[4]) > 0,
                        "Quality sampling omitted its uniform escape stream");
            if (r[1] == "exhaustive") {
                const auto size = stage_rows.size();
                const std::uint64_t combinations =
                    std::uint64_t(size) * (size - 1) * (size - 2) * (size - 3) / 24;
                require(count == combinations && n(r[3]) == 0 && n(r[4]) == 0,
                        "Exhaustive estimator did not enumerate every subset");
            }
            if (r[1] == "uniform" || r[1] == "quality_mixed") {
                long double probability = 1;
                for (std::size_t j = 0; j < 4; ++j)
                    probability *=
                        stage_reference.inliers > j
                            ? static_cast<long double>(stage_reference.inliers - j) / (stage_rows.size() - j)
                            : 0;
                if (probability > 0) {
                    const auto target = std::max(
                        128.L,
                        probability >= 1 ? 0.L : std::ceil(std::log(.001L) / std::log1p(-probability)));
                    require(std::abs(n(r[6]) - double(target)) <= 1,
                            "Uniform stopping target differs from exact subset probability");
                }
            }
            require(count <= 5000 && n(r[8]) <= 5000, "Geometric per-model budget exceeded");
        }
        std::vector<double> errors;
        for (const auto &r : patches) {
            require(r.size() == 4 + table.size(), "Fixed patch CSV dimensions differ");
            const bool reverse = n(r[1]) != 0;
            const auto &source = reverse ? gb[1] : ga[1];
            const auto &target = reverse ? ga[1] : gb[1];
            const auto source_patch = reference::canonical_oracle(source, n(r[2]), n(r[3]), 0, 12, .01);
            double expected_error = -1;
            if (h && source_patch) {
                const auto model = reverse ? inverse_reference_homography(*h) : *h;
                const auto predicted = warp(model, n(r[2]), n(r[3]));
                const auto q = reference::projective_patch_oracle(target, model, n(r[2]), n(r[3]),
                                                                  predicted[0], predicted[1], 12, .01);
                if (q) {
                    double squared = 0;
                    for (std::size_t k = 0; k < 81; ++k) {
                        const double d = double(source_patch->values[k]) - (*q)[k];
                        squared += d * d;
                    }
                    expected_error = std::sqrt(squared);
                }
            }
            close(n(r[4 + t]), expected_error, 3e-5);
            if (expected_error >= 0)
                errors.push_back(expected_error);
        }
        close(n(table[t][11]), errors.size());
        close(n(table[t][12]), percentile(errors, .5), 3e-5);
        close(n(table[t][13]), percentile(errors, .95), 3e-5);
        const auto qa = csv(dir / "source-anchors.csv"), qb = csv(dir / "target-anchors.csv"),
                   sampling = csv(dir / "sampling.csv");
        const auto proposals = read_oriented_proposals(dir / "features/matches.csv");
        if (t == 1) {
            native_quality_samples(a, qa);
            native_quality_samples(b, qb);
        }
        for (const auto *r : {&qa, &qb})
            for (const auto &q : *r) {
                require(q.size() == 10, "Anchor quality schema differs");
                if (n(q[5]) < 0)
                    continue;
                const double prior =
                    n(q[8]) >= .5 ? .1 : (n(q[4]) == 0 ? .5 : .1 + .9 * n(q[9]) / (n(q[9]) + .2));
                close(n(q[5]), prior, 1e-12);
            }
        for (const auto &r : sampling) {
            require(r.size() == 12, "Adaptive sampling row schema differs");
            const auto j = static_cast<std::size_t>(n(r[0])), left = static_cast<std::size_t>(n(r[2])),
                       right = static_cast<std::size_t>(n(r[3]));
            double prior = 1;
            const auto inherits = dir / ("stage-" + std::to_string(j) + "-inherits.csv");
            if (fs::exists(inherits)) {
                const auto parent = csv(inherits);
                require(parent.size() == 1 && parent[0].size() == 1 && n(parent[0][0]) < j,
                        "Robust sampling provenance is not an earlier stage");
                const auto found = std::find_if(sampling.begin(), sampling.end(), [&](const auto &old) {
                    return n(old[0]) == n(parent[0][0]) && n(old[1]) == n(r[1]);
                });
                require(found != sampling.end(), "Robust fitting lost its original sampling row");
                for (std::size_t column = 2; column <= 9; ++column)
                    close(n(r[column]), n((*found)[column]), 1e-12);
                continue; // No new RANSAC draw or re-ranked guided observation.
            }
            if (!qa.empty() && !qb.empty() && n(qa[0][5]) >= 0) {
                prior = std::sqrt(n(qa.at(left)[5]) * n(qb.at(right)[5]));
                if (j == 0) {
                    auto found = std::find_if(proposals.begin(), proposals.end(), [&](const auto &p) {
                        return p.query_group == left && p.train_group == right;
                    });
                    require(found != proposals.end(),
                            "Initial sampling priority not traceable to image descriptor proposal");
                    prior *= std::clamp(1 - found->ratio, 0., 1.);
                } else
                    prior *= std::clamp(1 - n(r[8]) / .55, .1, 1.);
            }
            close(n(r[9]), prior, 1e-12);
        }
    }
    require(observed_samples == json_number(info, "model_samples"),
            "Adaptive cost accounting lost secondary or guided work");
    for (std::size_t i = 0; i < audit.size(); ++i)
        require(justified[i] == static_cast<unsigned>(n(audit[i][1])),
                "Audit contains invented evidence/provenance");
}
RgbImage cropped(const RgbImage &image, std::size_t offset, std::size_t width, double contrast) {
    RgbImage out{width, image.height, std::vector<std::uint8_t>(width * image.height * 3)};
    for (std::size_t y = 0; y < image.height; ++y)
        for (std::size_t x = 0; x < width; ++x)
            for (std::size_t k = 0; k < 3; ++k) {
                const double value =
                    .24 +
                    contrast *
                        (srgb_to_linear(image.pixels[3 * (y * image.width + x + offset) + k] / 255.) - .24);
                out.pixels[3 * (y * width + x) + k] =
                    static_cast<std::uint8_t>(std::lround(255 * linear_to_srgb(value)));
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
struct Result {
    std::string id;
    bool baseline = false, adaptive = false;
    std::size_t selected = 0, attempts = 0, claims = 0;
    double before = -1, after = -1;
};
Result one(const fs::path &run, const fs::path &output, const std::string &id, const RgbImage &a,
           const RgbImage &b, const std::optional<ReferenceHomography> &truth, bool must_accept,
           bool must_refuse = false) {
    const auto dir = run / id;
    fs::create_directories(dir);
    write_rgb_png(dir / "left.png", a);
    write_rgb_png(dir / "right.png", b);
    const auto baseline = dir / "legacy", normal = dir / "adaptive-run";
    std::ostringstream out, err;
    const auto invoke = [&](const fs::path &dest, bool legacy) {
        std::vector<std::string> owned{"align", (dir / "left.png").string(), (dir / "right.png").string(),
                                       dest.string()};
        if (legacy)
            owned.push_back("--no-adaptive");
        std::vector<std::string_view> args;
        for (const auto &s : owned)
            args.push_back(s);
        return run_align_pair(args, out, err);
    };
    require(invoke(baseline, true) == 0 && invoke(normal, false) == 0,
            "Adaptive/legacy CLI processing failed");
    verify_export(normal, a, b);
    Result r;
    r.id = id;
    r.baseline = accepted(baseline / "metrics.json");
    r.adaptive = accepted(normal / "metrics.json");
    const auto info = textfile(normal / "adaptive/metrics.json");
    r.selected = static_cast<std::size_t>(json_number(info, "selected_attempt"));
    r.attempts = static_cast<std::size_t>(json_number(info, "attempt_count"));
    r.claims = static_cast<std::size_t>(json_number(info, "common_claims"));
    if (must_accept)
        require(r.adaptive, "Valid real overlapping pair unexpectedly refused");
    if (must_refuse)
        require(!r.adaptive, "Unsupported pair was forced into an accepted geometry");
    if (must_refuse) {
        const auto panorama = dir / "panorama-refusal";
        std::vector<std::string> owned{"stitch", (dir / "left.png").string(), (dir / "right.png").string(),
                                       panorama.string()};
        std::vector<std::string_view> args;
        for (const auto &s : owned)
            args.push_back(s);
        require(run_stitch_pair(args, out, err) == 0 && !accepted(panorama / "metrics.json") &&
                    !fs::exists(panorama / "panorama.png") &&
                    !fs::exists(panorama / "panorama-transparent.png"),
                "Unsupported adaptive pair left a success-looking panorama");
    }
    if (truth) {
        if (r.baseline)
            r.before = grid_error(*matrix(baseline / "model.csv"), *truth, a, b);
        if (r.adaptive)
            r.after = grid_error(*matrix(normal / "model.csv"), *truth, a, b);
        std::cout << id << " independent grid " << r.before << " -> " << r.after << " limit=3" << std::endl;
        if (r.adaptive)
            require(r.after < 3, "Adaptive model failed the independent known-geometry grid");
        if (r.adaptive && r.baseline)
            require(r.after <= r.before + .15,
                    "Adaptive controller degraded reference grid by more than 0.15px");
    }
    const auto pool = csv(normal / "adaptive/common-audit.csv");
    std::vector<CorrespondenceLine> lines;
    if (truth) {
        const auto inverse = inverse_reference_homography(*truth);
        for (const auto &p : pool) {
            const double error =
                reference_transfer_error(*truth, inverse, n(p[2]), n(p[3]), n(p[4]), n(p[5]));
            lines.push_back({std::size_t(std::llround(n(p[2]))), std::size_t(std::llround(n(p[3]))),
                             std::size_t(std::llround(n(p[4]))), std::size_t(std::llround(n(p[5]))),
                             error_assessment(error)});
        }
    }
    write_rgb_png(dir / "common-reference-lines.png",
                  truth ? correspondence_image(a, b, lines) : read_rgb8(normal / "adaptive/audit-lines.png"));
    const auto before = r.baseline ? read_rgb8(baseline / "alignment-checkerboard.png") : b,
               after = r.adaptive ? read_rgb8(normal / "alignment-checkerboard.png") : b;
    write_rgb_png(dir / "comparison.png", join(before, after));
    const std::string registration_caption =
        std::string("LEFT: ") + (r.baseline ? "LEGACY CHECKERBOARD" : "REFUSED / RAW TARGET") +
        " - RIGHT: " + (r.adaptive ? "ADAPTIVE CHECKERBOARD" : "REFUSED / RAW TARGET") + " / NOT A PANORAMA";
    const std::vector<MatchEvidencePanel> panels{
        {truth ? "ALL COMMON CLAIMS / REFERENCE ERROR COLOURS - EVALUATION ONLY"
               : "UNSUPPORTED SCENE / DIAGNOSTIC LINKS ONLY",
         dir / "common-reference-lines.png"},
        {registration_caption, dir / "comparison.png"}};
    render_region_sheet(
        output / (id + ".png"), panels, "ADAPTIVE ALIGNMENT / " + id,
        "SAME HARD GEOMETRIC GATES / AT MOST THREE PROFILES / NO TRAINING",
        truth ? "REFERENCE GREEN <=3 PX / YELLOW <=6 PX / RED >6 PX. REFERENCE NEVER ENTERS PROCESSING."
              : "NO ACCEPTED MODEL IS EXPORTED AS A PANORAMA. ORIGINAL CLAIMS AND EVERY ATTEMPT REMAIN "
                "INSPECTABLE.");
    std::cout << id << " accepted " << r.baseline << " -> " << r.adaptive << " selected=" << r.selected
              << " attempts=" << r.attempts << " grid p95 " << r.before << " -> " << r.after << std::endl;
    return r;
}
} // namespace
int main(int argc, char **argv) {
    try {
        flag_self_test();
        if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
            std::cout << "Adaptive evidence root flag self-check passed\n";
            return 0;
        }
        if (argc < 3 || argc > 4)
            throw std::invalid_argument("Usage: panorama_verify_adaptive PAIR_DATA OUTPUT [--controlled]");
        const bool controlled = argc == 4;
        if (controlled && std::string_view(argv[3]) != "--controlled")
            throw std::invalid_argument("Unknown verifier mode");
        const auto data = fs::weakly_canonical(fs::absolute(argv[1])),
                   output = fs::weakly_canonical(fs::absolute(argv[2]));
        const auto relative = output.lexically_relative(data);
        require(!relative.empty() && *relative.begin() == "..", "Verifier output inside raw data");
        fs::create_directories(output);
        const auto run =
            output / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directory(run);
        std::cout << run.string() << std::endl;
        std::vector<Result> results;
        const auto coffee = read_rgb8(fs::path(PANORAMA_SOURCE_DIR) / "data/real/coffee.png");
        const ReferenceHomography shift{1, 0, -120, 0, 1, 0, 0, 0, 1};
        std::size_t rescued = 0;
        for (const auto [name, factor] :
             {std::pair{"weak-003", .03}, std::pair{"weak-004", .04}, std::pair{"weak-005", .05}}) {
            results.push_back(one(run, output, name, cropped(coffee, 0, 480, factor),
                                  cropped(coffee, 120, 480, factor), shift, false));
            rescued += !results.back().baseline && results.back().adaptive;
        }
        require(
            rescued > 0,
            "Controlled weak-image family has no genuine baseline refusal recovered by adaptive processing");
        results.push_back(one(run, output, "weak-target-003", cropped(coffee, 0, 480, 1),
                              cropped(coffee, 120, 480, .03), shift, false));
        rescued += !results.back().baseline && results.back().adaptive;
        results.push_back(one(run, output, "unrelated", coffee,
                              read_rgb8(fs::path(PANORAMA_SOURCE_DIR) / "data/real/camera.png"), {}, false,
                              true));
        results.push_back(one(run, output, "insufficient-overlap", cropped(coffee, 0, 300, 1),
                              cropped(coffee, 280, 300, 1), {}, false, true));
        if (!controlled)
            for (const auto &f : std::vector<PairFixture>{pair_fixtures[0], pair_fixtures[1],
                                                          pair_fixtures[2], composition_fixture}) {
                require(file_sha256(data / f.left) == f.left_hash &&
                            file_sha256(data / f.right) == f.right_hash &&
                            file_sha256(data / f.homography) == f.homography_hash,
                        "Adaptive benchmark hash changed");
                results.push_back(one(run, output, std::string(f.id), read_ppm(data / f.left),
                                      read_ppm(data / f.right),
                                      read_reference_homography(data / f.homography), true));
            }
        std::ofstream json(output / "verification.json");
        json << std::setprecision(17)
             << "{\"status\":\"passed\",\"training_run\":false,\"reference_in_processing\":false,"
                "\"controlled_crops_"
                "are_not_independent_views\":true,\"run_directory\":\""
             << run.filename().string() << "\",\"verifier_sha256\":\"" << file_sha256(fs::canonical(argv[0]))
             << "\",\"geometry_source_sha256\":\""
             << file_sha256(fs::path(PANORAMA_SOURCE_DIR) / "src/geometry.cpp")
             << "\",\"controller_source_sha256\":\""
             << file_sha256(fs::path(PANORAMA_SOURCE_DIR) / "src/adaptive_alignment.cpp")
             << "\",\"rescued_weak_cases\":" << rescued << ",\"cases\":[";
        for (std::size_t i = 0; i < results.size(); ++i) {
            const auto &r = results[i];
            json << (i ? "," : "") << "{\"id\":\"" << r.id
                 << "\",\"legacy_accepted\":" << (r.baseline ? "true" : "false")
                 << ",\"adaptive_accepted\":" << (r.adaptive ? "true" : "false")
                 << ",\"selected_attempt\":" << r.selected << ",\"attempts\":" << r.attempts
                 << ",\"common_claims\":" << r.claims << ",\"reference_grid_p95_before\":" << r.before
                 << ",\"reference_grid_p95_after\":" << r.after << '}';
        }
        json << "]}\n";
        json.flush();
        require(bool(json), "Cannot write adaptive verification summary");
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "Adaptive verification: " << e.what() << '\n';
        return 1;
    }
}
