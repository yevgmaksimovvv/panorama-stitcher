#include "evidence.hpp"
#include "pair_fixtures.hpp"
#include "pair_support.hpp"
#include "reference_matching.hpp"
#include "sha256.hpp"
#include "step04_cli.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>

namespace {
namespace fs = std::filesystem;
using namespace panorama;
using namespace verification;
void require(bool v, const std::string &s) {
    if (!v)
        throw std::runtime_error(s);
}
struct DescriptorCheck {
    std::vector<PatchDescriptor> descriptors;
    double error = 0;
    std::size_t rejected = 0;
};
DescriptorCheck check_descriptors(const RgbImage &image, const fs::path &folder, std::string_view side) {
    const auto prefix = std::string(side);
    const auto points = read_pair_keypoints(folder / (prefix + "-keypoints.csv"));
    const auto actual = read_pair_descriptors(folder / (prefix + "-descriptors.csv"));
    std::vector<reference::PatchPoint> positions;
    for (const auto &p : points)
        positions.push_back({p.x, p.y});
    const auto gray = reference::harris_luminance(image.pixels, image.width, image.height);
    const auto expected = reference::normalized_patches(gray, positions);
    require(actual.size() == expected.descriptors.size(), "Descriptor extraction count differs from oracle");
    double error = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const auto &a = actual[i];
        const auto &b = expected.descriptors[i];
        require(a.keypoint_index == b.origin && a.keypoint_index < points.size(),
                "Descriptor-to-keypoint index mapping invalid");
        require(a.point == points[a.keypoint_index], "Descriptor coordinates or response changed during export");
        require(std::abs(a.mean - b.mean) <= 2e-6 && std::abs(a.stddev - b.stddev) <= 2e-6,
                "Descriptor mean/stddev mismatch");
        double mean = 0, norm = 0;
        for (std::size_t k = 0; k < 81; ++k) {
            error = std::max(error, std::abs(static_cast<double>(a.values[k]) - b.values[k]));
            mean += a.values[k];
            norm += static_cast<double>(a.values[k]) * a.values[k];
        }
        require(std::abs(mean) <= 4e-6 && std::abs(norm - 1) <= 5e-7,
                "Exported descriptor is not centred/unit normalized");
    }
    require(error <= 2e-6, "Patch values differ from dense-smoothing/bilinear oracle");
    std::ifstream rejected(folder / (prefix + "-rejected.csv"));
    std::string line;
    require(static_cast<bool>(std::getline(rejected, line)) && line == "keypoint_index,reason",
            "Missing rejected-patch header");
    std::size_t count = 0;
    while (std::getline(rejected, line)) {
        require(count < expected.rejected.size(), "Unexpected extra rejected patch");
        require(line == std::to_string(expected.rejected[count].first) + "," + expected.rejected[count].second,
                "Rejected-patch reason/index mismatch");
        ++count;
    }
    require(count == expected.rejected.size() && count + actual.size() == points.size(),
            "Descriptor extraction lost keypoints without a reason");
    return {actual, error, count};
}
struct CaseResult {
    std::string id;
    std::size_t left = 0, right = 0, raw = 0, accepted = 0, good = 0, borderline = 0, bad = 0, raw_good = 0,
                raw_bad = 0;
    std::size_t rejected_patches = 0;
    double descriptor_error = 0, distance_error = 0;
};
std::string caption(std::string_view title, std::size_t count, std::size_t good, std::size_t borderline,
                    std::size_t bad) {
    return std::string(title) + " / LINES " + std::to_string(count) + " / GREEN " + std::to_string(good) +
           " / YELLOW " + std::to_string(borderline) + " / RED " + std::to_string(bad);
}
CaseResult run_case(std::string id, const RgbImage &a, const RgbImage &b, const fs::path &root,
                    const ReferenceHomography *truth, bool known_disjoint = false) {
    const auto inputs = root / "inputs" / id, folder = root / id;
    fs::create_directories(inputs);
    const auto left = inputs / "left.png", right = inputs / "right.png";
    write_rgb_png(left, a);
    write_rgb_png(right, b);
    const std::array<std::string, 4> args{"panorama_step04", left.string(), right.string(), folder.string()};
    const std::array<std::string_view, 4> argv{args[0], args[1], args[2], args[3]};
    std::ostringstream out, err;
    const auto status = run_step04(argv, out, err);
    require(status == 0, "Matching CLI failed: " + err.str());
    const auto da = check_descriptors(a, folder, "left"), db = check_descriptors(b, folder, "right");
    std::vector<std::array<float, 81>> av, bv;
    for (const auto &d : da.descriptors)
        av.push_back(d.values);
    for (const auto &d : db.descriptors)
        bv.push_back(d.values);
    const auto oracle = reference::sorted_match_oracle(av, bv);
    const auto proposals = read_pair_proposals(folder / "proposals.csv"),
               matches = read_pair_proposals(folder / "matches.csv");
    require(proposals.size() == oracle.size(), "Nearest-neighbour proposal count mismatch");
    std::vector<ParsedProposal> expected_accepted;
    double distance_error = 0;
    for (std::size_t i = 0; i < oracle.size(); ++i) {
        const auto &x = proposals[i];
        const auto &y = oracle[i];
        require(x.query == y.query && x.train == y.train && x.decision == y.decision,
                "Matching status/indices disagree with full-sort oracle");
        distance_error = std::max({distance_error, std::abs(x.distance - y.distance), std::abs(x.second - y.second),
                                   std::abs(x.ratio - y.ratio)});
        if (x.decision == "accepted")
            expected_accepted.push_back(x);
    }
    require(distance_error <= 1e-12 && matches.size() == expected_accepted.size(),
            "Match distances/accepted count differ from oracle");
    std::set<std::size_t> used_a, used_b;
    for (std::size_t i = 0; i < matches.size(); ++i) {
        require(matches[i].query == expected_accepted[i].query && matches[i].train == expected_accepted[i].train &&
                    matches[i].decision == "accepted",
                "Accepted CSV differs from actual proposals");
        require(used_a.insert(matches[i].query).second && used_b.insert(matches[i].train).second,
                "Accepted matches are not one-to-one");
    }
    CaseResult result;
    result.id = id;
    result.left = av.size();
    result.right = bv.size();
    result.accepted = matches.size();
    result.rejected_patches = da.rejected + db.rejected;
    result.descriptor_error = std::max(da.error, db.error);
    result.distance_error = distance_error;
    ReferenceHomography inverse{};
    if (truth)
        inverse = inverse_reference_homography(*truth);
    std::vector<CorrespondenceLine> raw_lines, accepted_lines, error_lines;
    std::ofstream errors(folder / "geometric-errors.csv");
    errors << "query,train,decision,symmetric_max_error_px,assessment\n" << std::setprecision(17);
    for (const auto &m : proposals)
        if (m.decision != "no_target") {
            const auto p = da.descriptors.at(m.query).point, q = db.descriptors.at(m.train).point;
            const double error = truth ? reference_transfer_error(*truth, inverse, p.x, p.y, q.x, q.y)
                                       : (known_disjoint ? std::numeric_limits<double>::infinity() : 0);
            const auto assessment = truth || known_disjoint ? error_assessment(error) : LineAssessment::Unknown;
            CorrespondenceLine line{p.x, p.y, q.x, q.y, assessment};
            raw_lines.push_back(line);
            ++result.raw;
            if (assessment == LineAssessment::Consistent)
                ++result.raw_good;
            if (assessment == LineAssessment::Inconsistent)
                ++result.raw_bad;
            errors << m.query << ',' << m.train << ',' << m.decision << ',';
            if (std::isfinite(error))
                errors << error;
            else
                errors << "inf";
            errors << ',' << static_cast<int>(assessment) << '\n';
            if (m.decision == "accepted") {
                accepted_lines.push_back(line);
                if (assessment == LineAssessment::Consistent)
                    ++result.good;
                else if (assessment == LineAssessment::Borderline)
                    ++result.borderline;
                else if (assessment == LineAssessment::Inconsistent)
                    ++result.bad;
                if (assessment == LineAssessment::Borderline || assessment == LineAssessment::Inconsistent)
                    error_lines.push_back(line);
            }
        }
    errors.flush();
    require(static_cast<bool>(errors), "Cannot write geometric diagnostic CSV");
    write_rgb_png(folder / "nearest-reference.png", correspondence_image(a, b, raw_lines));
    write_rgb_png(folder / "matches-reference.png", correspondence_image(a, b, accepted_lines));
    write_rgb_png(folder / "errors-reference.png", correspondence_image(a, b, error_lines));
    const std::string subtitle =
        truth ? "REFERENCE HOMOGRAPHY FOR EVALUATION ONLY / MAX OF FORWARD AND BACKWARD PIXEL ERRORS"
              : (known_disjoint ? "KNOWN DIFFERENT SCENES / ALL CORRESPONDENCES ARE FALSE BY CONSTRUCTION"
                                : "NO REFERENCE GEOMETRY / MATCHES UNVERIFIED");
    const auto accepted_panel =
        MatchEvidencePanel{caption("ACCEPTED", result.accepted, result.good, result.borderline, result.bad),
                           folder / "matches-reference.png"};
    const auto raw_panel = MatchEvidencePanel{caption("NEAREST BEFORE FILTER", result.raw, result.raw_good,
                                                      result.raw - result.raw_good - result.raw_bad, result.raw_bad),
                                              folder / "nearest-reference.png"};
    render_match_sheet(root / (id + "-matches.png"), std::array{accepted_panel}, "STAGE 04 / " + id, subtitle);
    render_match_sheet(root / (id + "-before-after.png"), std::array{raw_panel, accepted_panel},
                       "STAGE 04 / ALL PROPOSALS AND ACCEPTED LINKS", subtitle);
    render_match_sheet(root / (id + "-errors-only.png"),
                       std::array{MatchEvidencePanel{caption("ACCEPTED BORDERLINE AND WRONG", error_lines.size(), 0,
                                                             result.borderline, result.bad),
                                                     folder / "errors-reference.png"}},
                       "STAGE 04 / ERROR-ONLY VIEW / " + id, subtitle);
    std::cout << id << ": " << result.raw << " raw -> " << result.accepted << " accepted; reference green/yellow/red "
              << result.good << '/' << result.borderline << '/' << result.bad << '\n';
    return result;
}
RgbImage crop(const RgbImage &image, std::size_t x0, std::size_t y0, std::size_t w, std::size_t h) {
    require(x0 <= image.width && y0 <= image.height && w <= image.width - x0 && h <= image.height - y0,
            "Controlled crop exceeds source dimensions");
    RgbImage out{w, h, std::vector<std::uint8_t>(3 * w * h)};
    for (std::size_t y = 0; y < h; ++y)
        std::copy_n(image.pixels.begin() + static_cast<std::ptrdiff_t>(3 * ((y + y0) * image.width + x0)), 3 * w,
                    out.pixels.begin() + static_cast<std::ptrdiff_t>(3 * y * w));
    return out;
}
void run(const fs::path &data, const fs::path &pairs, const fs::path &output, bool only_real,
         const fs::path &executable) {
    fs::create_directories(output);
    {
        std::ofstream initial(output / "verification.json");
        initial << "{\"status\":\"running\",\"stage\":4}\n";
    }
    std::vector<CaseResult> cases;
    if (!only_real) {
        const auto coffee = read_rgb8(data / "coffee.png");
        auto a = crop(coffee, 0, 0, 460, 380), b = crop(coffee, 120, 20, 460, 380);
        const ReferenceHomography shift{1, 0, -120, 0, 1, -20, 0, 0, 1};
        auto base = run_case("controlled-overlap", a, b, output, &shift);
        require(base.accepted >= 10 && base.good >= 0.9 * base.accepted, "Known-overlap matching regression");
        cases.push_back(base);
        for (auto &v : b.pixels)
            v = static_cast<std::uint8_t>(std::lround(255 * linear_to_srgb(0.6 * srgb_to_linear(v / 255.0) + 0.04)));
        auto exposure = run_case("controlled-exposure", a, b, output, &shift);
        require(exposure.accepted >= 10 && exposure.good >= 0.9 * exposure.accepted,
                "Brightness-normalized patch matching regression");
        cases.push_back(exposure);
        RgbImage checker{192, 192, std::vector<std::uint8_t>(192 * 192 * 3)};
        for (std::size_t y = 0; y < 192; ++y)
            for (std::size_t x = 0; x < 192; ++x)
                for (std::size_t c = 0; c < 3; ++c)
                    checker.pixels[3 * (y * 192 + x) + c] = (x / 32 + y / 32) % 2 ? 220 : 32;
        const ReferenceHomography identity{1, 0, 0, 0, 1, 0, 0, 0, 1};
        auto ambiguous = run_case("repeated-pattern", checker, checker, output, &identity);
        require(ambiguous.accepted == 0, "Identical repeated patches were falsely declared unique");
        cases.push_back(ambiguous);
        cases.push_back(run_case("unrelated-scenes", coffee, read_rgb8(data / "camera.png"), output, nullptr, true));
    }
    if (!pairs.empty())
        for (const auto &pair : pair_fixtures) {
            require(file_sha256(pairs / pair.left) == pair.left_hash &&
                        file_sha256(pairs / pair.right) == pair.right_hash &&
                        file_sha256(pairs / pair.homography) == pair.homography_hash,
                    "Real pair source checksum mismatch");
            const auto h = read_reference_homography(pairs / pair.homography);
            auto result =
                run_case(std::string(pair.id), read_ppm(pairs / pair.left), read_ppm(pairs / pair.right), output, &h);
            if (pair.id == "leuven-1-2")
                require(result.accepted >= 20 && result.good >= 15,
                        "Insufficient verified matches on illumination benchmark");
            if (pair.id == "graf-1-2")
                require(result.accepted >= 5 && result.good >= 4,
                        "Insufficient verified matches on moderate-viewpoint benchmark");
            cases.push_back(std::move(result));
        }
    require(!cases.empty(), "No matching verification cases selected");
    std::ofstream json(output / "verification.json");
    json << std::setprecision(17) << "{\n  \"status\":\"passed\",\"stage\":4,\"implementation\":\"C++20\",\n"
         << "  \"compiler\":\"" << PANORAMA_VERIFIER_COMPILER << "\",\"build\":\"" << PANORAMA_VERIFIER_BUILD << "\",\n"
         << "  \"patch_radius\":12,\"patch_sigma\":1,\"minimum_stddev\":0.01,\"ratio\":0.8,\"maximum_l2\":0.8,\n"
         << "  "
            "\"descriptor_absolute_tolerance\":2e-6,\"match_distance_tolerance\":1e-12,\"matching_decisions_and_"
            "indices\":\"exact\",\n"
         << "  \"geometry\":\"evaluation only; maximum forward/backward reference transfer error; green <=3px, yellow "
            "<=6px, red >6px\",\n"
         << "  \"reference_geometry_used_for_matching\":false,\"real_pair_cases\":"
         << (pairs.empty() ? 0 : pair_fixtures.size()) << ",\n"
         << "  \"verification_executable_sha256\":\"" << file_sha256(executable) << "\",\n  \"cases\":[\n";
    for (std::size_t i = 0; i < cases.size(); ++i) {
        const auto &r = cases[i];
        json << (i ? ",\n" : "") << "    {\"id\":\"" << r.id << "\",\"left_descriptors\":" << r.left
             << ",\"right_descriptors\":" << r.right << ",\"nearest_proposals\":" << r.raw
             << ",\"accepted\":" << r.accepted << ",\"reference_good_3px\":" << r.good
             << ",\"reference_borderline_6px\":" << r.borderline << ",\"reference_bad_over_6px\":" << r.bad
             << ",\"raw_reference_good\":" << r.raw_good << ",\"raw_reference_bad\":" << r.raw_bad
             << ",\"rejected_patches\":" << r.rejected_patches << ",\"maximum_descriptor_error\":" << r.descriptor_error
             << ",\"maximum_distance_ratio_error\":" << r.distance_error << '}';
    }
    json << "\n  ],\n  \"dataset_manifest\":" << pair_manifest << "}\n";
    json.flush();
    require(static_cast<bool>(json), "Cannot write matching report");
    std::cout << "Stage 04 PASSED: " << cases.size() << " full matching cases; no GT-based filtering\n";
}
} // namespace
int main(int argc, char **argv) {
    try {
        fs::path data, pairs, output;
        bool only_real = false;
        for (int i = 1; i < argc; ++i) {
            const std::string_view option = argv[i];
            if (option == "--only-real") {
                only_real = true;
                continue;
            }
            if (i + 1 >= argc)
                throw std::invalid_argument("Missing verifier option value");
            if (option == "--data")
                data = argv[++i];
            else if (option == "--pairs")
                pairs = argv[++i];
            else if (option == "--output")
                output = argv[++i];
            else
                throw std::invalid_argument("Unknown verifier option");
        }
        if (output.empty() || (!only_real && data.empty()) || (only_real && pairs.empty()))
            throw std::invalid_argument(
                "Usage: panorama_verify_step04 --data REAL_DIR [--pairs PAIR_DIR] --output RESULT_DIR [--only-real]");
        output = fs::weakly_canonical(fs::absolute(output));
        for (const auto &source : {data, pairs})
            if (!source.empty()) {
                const auto relative = output.lexically_relative(fs::canonical(source));
                if (relative.empty() || *relative.begin() != "..")
                    throw std::invalid_argument("Verification output must be outside input data directories");
            }
        run(data, pairs, output, only_real, fs::canonical(argv[0]));
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "panorama_verify_step04: " << e.what() << '\n';
        return 1;
    }
}
