#include "evidence.hpp"
#include "fixtures.hpp"
#include "oriented_support.hpp"
#include "pair_fixtures.hpp"
#include "reference_matching.hpp"
#include "reference_oriented.hpp"
#include "sha256.hpp"
#include "step04_cli.hpp"
#include "step04_oriented_cli.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <set>
#include <sstream>

namespace {
namespace fs = std::filesystem;
using namespace panorama;
using namespace verification;
void require(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}
struct NumericalCheck {
    double pyramid = 0, descriptor = 0, orientation = 0, distance = 0;
    std::size_t variants = 0, proposals = 0;
};
double angular_error(double a, double b) { return std::abs(std::remainder(a - b, 2 * std::numbers::pi)); }
void check_features(const RgbImage &image, const OrientedFeatures &features, NumericalCheck &check) {
    const auto gray = to_grayscale(image);
    const auto reference_gray = reference::harris_luminance(image.pixels, image.width, image.height);
    require(features.pyramid.size() == 3, "Default pyramid must contain three levels");
    std::vector<bool> descriptor_seen(features.descriptors.size()), rejection_seen(features.rejected.size());
    std::size_t detections = 0, descriptors = 0;
    for (std::size_t level = 0; level < features.pyramid.size(); ++level) {
        const auto &stats = features.pyramid[level];
        const auto actual_level = oriented_pyramid_level(gray, stats.scale);
        const auto expected_level = reference::pyramid_oracle(reference_gray, stats.scale);
        require(actual_level.width() == stats.width && actual_level.height() == stats.height,
                "Exported pyramid dimensions differ");
        const reference::Plane actual_plane{
            actual_level.width(), actual_level.height(),
            std::vector<float>(actual_level.pixels().begin(), actual_level.pixels().end())};
        check.pyramid = std::max(check.pyramid, reference::maximum_error(actual_plane, expected_level));
        const auto smooth = gaussian_blur(actual_level, 1);
        const auto gradient = sobel(smooth);
        const auto expected_smooth = reference::oriented_gaussian(expected_level, 1);
        std::size_t level_detections = 0, level_descriptors = 0;
        for (std::size_t id = 0; id < features.detections.size(); ++id) {
            const auto &detection = features.detections[id];
            if (detection.level != level)
                continue;
            ++level_detections;
            require(detection.group < features.groups.size() && detection.scale == stats.scale,
                    "Detection level/group mapping invalid");
            require(detection.x == (detection.level_x + .5) * stats.scale - .5 &&
                        detection.y == (detection.level_y + .5) * stats.scale - .5,
                    "Pixel-centre coordinate mapping invalid");
            const auto angles = reference::orientation_oracle(gradient.x.pixels(), gradient.y.pixels(), stats.width,
                                                              stats.height, detection.level_x, detection.level_y);
            std::vector<std::size_t> descriptor_ids, rejection_ids;
            for (std::size_t i = 0; i < features.descriptors.size(); ++i)
                if (features.descriptors[i].detection == id)
                    descriptor_ids.push_back(i);
            for (std::size_t i = 0; i < features.rejected.size(); ++i)
                if (features.rejected[i].detection == id)
                    rejection_ids.push_back(i);
            if (angles.empty()) {
                require(descriptor_ids.empty() && rejection_ids.size() == 1 &&
                            features.rejected[rejection_ids[0]].reason == "no_orientation",
                        "Missing orientation rejection");
                rejection_seen[rejection_ids[0]] = true;
                continue;
            }
            require(descriptor_ids.size() + rejection_ids.size() == angles.size(), "Orientation variant was lost");
            std::size_t accepted_index = 0, rejected_index = 0;
            for (const auto angle : angles) {
                const auto canonical =
                    reference::canonical_oracle(expected_smooth, detection.level_x, detection.level_y, angle);
                if (!canonical) {
                    require(rejected_index < rejection_ids.size(), "Missing rejected canonical patch");
                    const auto rid = rejection_ids[rejected_index++];
                    const auto &rejected = features.rejected[rid];
                    require(rejected.reason == "low_contrast_or_boundary", "Wrong canonical rejection reason");
                    check.orientation = std::max(check.orientation, angular_error(angle, rejected.angle));
                    rejection_seen[rid] = true;
                    continue;
                }
                require(accepted_index < descriptor_ids.size(), "Missing canonical patch");
                const auto did = descriptor_ids[accepted_index++];
                const auto &d = features.descriptors[did];
                require(d.group == detection.group && d.x == detection.x && d.y == detection.y &&
                            d.scale == detection.scale,
                        "Descriptor-to-detection mapping invalid");
                check.orientation = std::max(check.orientation, angular_error(angle, d.angle));
                // Evaluate sample/normalization independently at the EXPORTED angle. The
                // histogram itself is checked separately on the exact same gradient input.
                const auto sampled =
                    reference::canonical_oracle(expected_smooth, detection.level_x, detection.level_y, d.angle);
                require(sampled.has_value(), "Exported canonical patch should have been rejected");
                require(std::abs(d.patch.mean - sampled->mean) <= 2e-6 &&
                            std::abs(d.patch.stddev - sampled->stddev) <= 2e-6,
                        "Canonical mean/stddev differs");
                double sum = 0, norm = 0;
                for (std::size_t k = 0; k < 81; ++k) {
                    check.descriptor =
                        std::max(check.descriptor, std::abs(double(d.patch.values[k]) - sampled->values[k]));
                    sum += d.patch.values[k];
                    norm += double(d.patch.values[k]) * d.patch.values[k];
                }
                require(std::abs(sum) <= 4e-6 && std::abs(norm - 1) <= 5e-7, "Canonical patch is not centred/unit L2");
                descriptor_seen[did] = true;
                ++level_descriptors;
            }
        }
        require(level_detections == stats.detections && level_descriptors == stats.descriptors,
                "Pyramid statistics differ");
        detections += level_detections;
        descriptors += level_descriptors;
    }
    require(detections == features.detections.size() && descriptors == features.descriptors.size() &&
                std::ranges::all_of(descriptor_seen, [](bool v) { return v; }) &&
                std::ranges::all_of(rejection_seen, [](bool v) { return v; }),
            "Unaccounted descriptor/detection/rejection");
    require(check.pyramid <= 3e-7 && check.descriptor <= 5e-6 && check.orientation <= 1e-8,
            "Oriented extraction differs from independent formula evaluation");
    check.variants += features.descriptors.size();
}
void check_matching(const OrientedFeatures &a, const OrientedFeatures &b,
                    const std::vector<OrientedProposal> &proposals, const std::vector<OrientedProposal> &matches,
                    NumericalCheck &check) {
    std::vector<reference::GroupVector> av, bv;
    for (const auto &d : a.descriptors)
        av.push_back({d.group, d.patch.values});
    for (const auto &d : b.descriptors)
        bv.push_back({d.group, d.patch.values});
    const auto expected = reference::group_matching_oracle(a.groups.size(), av, b.groups.size(), bv);
    require(expected.size() == proposals.size(), "Grouped proposal count differs from full-sort oracle");
    std::size_t accepted = 0;
    std::set<std::size_t> used_a, used_b;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const auto &x = proposals[i];
        const auto &y = expected[i];
        require(x.query_group == y.query && x.train_group == y.train && x.left_descriptor == y.left &&
                    x.right_descriptor == y.right && match_decision_name(x.decision) == y.decision,
                "Grouped match IDs/decisions differ from independent full-sort oracle");
        check.distance = std::max({check.distance, std::abs(x.distance - y.distance),
                                   std::abs(x.second_distance - y.second), std::abs(x.ratio - y.ratio)});
        if (x.decision == MatchDecision::Accepted) {
            require(accepted < matches.size(), "Missing accepted match CSV row");
            const auto &m = matches[accepted++];
            require(m.query_group == x.query_group && m.train_group == x.train_group &&
                        m.left_descriptor == x.left_descriptor && m.right_descriptor == x.right_descriptor &&
                        m.distance == x.distance && m.second_distance == x.second_distance && m.ratio == x.ratio &&
                        m.decision == x.decision,
                    "Accepted CSV differs from proposals");
            require(used_a.insert(x.query_group).second && used_b.insert(x.train_group).second,
                    "Accepted matches are not one-to-one physical groups");
        }
    }
    require(accepted == matches.size() && check.distance <= 1e-12, "Grouped distances/acceptance differ from oracle");
    check.proposals += proposals.size();
}
struct Counts {
    std::size_t green = 0, yellow = 0, red = 0;
};
struct CaseResult {
    std::string id;
    Counts baseline, updated;
    Repeatability base_repeat, repeat;
    std::size_t groups_a = 0, groups_b = 0, variants_a = 0, variants_b = 0;
    NumericalCheck numerical;
};
std::string caption(std::string_view name, const Counts &c) {
    return std::string(name) + " / GREEN " + std::to_string(c.green) + " / YELLOW " + std::to_string(c.yellow) +
           " / RED " + std::to_string(c.red);
}
void count(Counts &c, LineAssessment assessment) {
    if (assessment == LineAssessment::Consistent)
        ++c.green;
    else if (assessment == LineAssessment::Borderline)
        ++c.yellow;
    else if (assessment == LineAssessment::Inconsistent)
        ++c.red;
}
CaseResult run_case(std::string id, const RgbImage &a, const RgbImage &b, const fs::path &output,
                    const ReferenceHomography *truth, bool disjoint = false) {
    const auto inputs = output / "inputs" / id, base = output / id / "baseline", updated = output / id / "oriented";
    fs::create_directories(inputs);
    const auto ap = inputs / "left.png", bp = inputs / "right.png";
    write_rgb_png(ap, a);
    write_rgb_png(bp, b);
    for (bool advanced : {false, true}) {
        const std::array<std::string, 4> strings{"verifier", ap.string(), bp.string(),
                                                 (advanced ? updated : base).string()};
        const std::array<std::string_view, 4> args{strings[0], strings[1], strings[2], strings[3]};
        std::ostringstream out, err;
        const int status = advanced ? run_step04_oriented(args, out, err) : run_step04(args, out, err);
        require(status == 0, "Production CLI failed: " + err.str());
    }
    // Neither production CLI accepts reference geometry. It enters only here,
    // after both algorithms have exported all decisions.
    const auto af = read_oriented_features(updated, "left"), bf = read_oriented_features(updated, "right");
    const auto proposals = read_oriented_proposals(updated / "proposals.csv");
    const auto matches = read_oriented_proposals(updated / "matches.csv");
    CaseResult result;
    result.id = id;
    check_features(a, af, result.numerical);
    check_features(b, bf, result.numerical);
    check_matching(af, bf, proposals, matches, result.numerical);
    result.groups_a = af.groups.size();
    result.groups_b = bf.groups.size();
    result.variants_a = af.descriptors.size();
    result.variants_b = bf.descriptors.size();
    const auto base_a = read_pair_descriptors(base / "left-descriptors.csv");
    const auto base_b = read_pair_descriptors(base / "right-descriptors.csv");
    const auto base_matches = read_pair_proposals(base / "matches.csv");
    ReferenceHomography inverse{};
    if (truth)
        inverse = inverse_reference_homography(*truth);
    const auto assess = [&](double x, double y, double u, double v) {
        return truth ? error_assessment(reference_transfer_error(*truth, inverse, x, y, u, v))
                     : (disjoint ? LineAssessment::Inconsistent : LineAssessment::Unknown);
    };
    std::vector<CorrespondenceLine> old_lines, new_lines, raw_lines, error_lines;
    for (const auto &m : base_matches) {
        const auto p = base_a.at(m.query).point, q = base_b.at(m.train).point;
        const auto quality = assess(p.x, p.y, q.x, q.y);
        count(result.baseline, quality);
        old_lines.push_back({p.x, p.y, q.x, q.y, quality});
    }
    std::ofstream errors(updated / "geometric-errors.csv");
    errors << std::setprecision(17)
           << "query_group,train_group,left_descriptor,right_descriptor,decision,symmetric_error_px,assessment\n";
    for (const auto &m : proposals)
        if (m.decision != MatchDecision::NoTarget) {
            const auto &p = af.descriptors.at(m.left_descriptor);
            const auto &q = bf.descriptors.at(m.right_descriptor);
            const auto quality = assess(p.x, p.y, q.x, q.y);
            const CorrespondenceLine line{
                static_cast<std::size_t>(std::lround(p.x)), static_cast<std::size_t>(std::lround(p.y)),
                static_cast<std::size_t>(std::lround(q.x)), static_cast<std::size_t>(std::lround(q.y)), quality};
            raw_lines.push_back(line);
            errors << m.query_group << ',' << m.train_group << ',' << m.left_descriptor << ',' << m.right_descriptor
                   << ',' << match_decision_name(m.decision) << ',';
            if (truth)
                errors << reference_transfer_error(*truth, inverse, p.x, p.y, q.x, q.y);
            else
                errors << "inf";
            errors << ',' << static_cast<int>(quality) << '\n';
            if (m.decision == MatchDecision::Accepted) {
                new_lines.push_back(line);
                count(result.updated, quality);
                if (quality == LineAssessment::Borderline || quality == LineAssessment::Inconsistent)
                    error_lines.push_back(line);
            }
        }
    errors.flush();
    require(bool(errors), "Cannot write reference diagnostics");
    if (truth) {
        std::vector<PhysicalFeature> pa, pb;
        for (const auto &p : read_pair_keypoints(base / "left-keypoints.csv"))
            pa.push_back({double(p.x), double(p.y), 1, p.response});
        for (const auto &p : read_pair_keypoints(base / "right-keypoints.csv"))
            pb.push_back({double(p.x), double(p.y), 1, p.response});
        result.base_repeat = centre_repeatability(pa, pb, *truth, a.width, a.height, b.width, b.height);
        result.repeat = centre_repeatability(af.groups, bf.groups, *truth, a.width, a.height, b.width, b.height);
    }
    const auto old_path = base / "matches-reference.png", new_path = updated / "matches-reference.png";
    const auto raw_path = updated / "nearest-reference.png", error_path = updated / "errors-reference.png";
    write_rgb_png(old_path, correspondence_image(a, b, old_lines));
    write_rgb_png(new_path, correspondence_image(a, b, new_lines));
    write_rgb_png(raw_path, correspondence_image(a, b, raw_lines));
    write_rgb_png(error_path, correspondence_image(a, b, error_lines));
    const std::string subtitle = truth ? "REFERENCE GEOMETRY: EVALUATION ONLY / SAME RATIO 0.8 AND MAX L2 0.8"
                                       : "KNOWN DIFFERENT SCENES / ALL LINKS ARE FALSE BY CONSTRUCTION";
    constexpr std::string_view method = "ORIENTED SCALE-SPACE PATCHES / NO AFFINE NORMALIZATION / NO RANSAC";
    const MatchEvidencePanel newer{caption("ORIENTED MULTISCALE", result.updated), new_path};
    render_match_sheet(
        output / (id + "-comparison.png"),
        std::array{MatchEvidencePanel{caption("BASELINE AXIS-ALIGNED", result.baseline), old_path}, newer},
        "STAGE 04 FIX / " + id, subtitle, method);
    render_match_sheet(output / (id + "-matches.png"), std::array{newer}, "ORIENTED MULTISCALE / " + id, subtitle,
                       method);
    render_match_sheet(
        output / (id + "-errors-only.png"),
        std::array{MatchEvidencePanel{"ALL ACCEPTED BORDERLINE AND WRONG / LINES " + std::to_string(error_lines.size()),
                                      error_path}},
        "ORIENTED ERROR-ONLY / " + id, subtitle, method);
    render_match_sheet(
        output / (id + "-before-after.png"),
        std::array{MatchEvidencePanel{"ALL NEAREST GROUPS BEFORE FILTER / LINES " + std::to_string(raw_lines.size()),
                                      raw_path},
                   newer},
        "ORIENTED / ALL PROPOSALS AND ALL ACCEPTED LINKS / " + id, subtitle, method);
    std::cout << id << ": baseline " << result.baseline.green << '/' << result.baseline.yellow << '/'
              << result.baseline.red << " -> oriented " << result.updated.green << '/' << result.updated.yellow << '/'
              << result.updated.red << "; centre repeatability " << result.base_repeat.fraction << " -> "
              << result.repeat.fraction << std::endl;
    return result;
}
RgbImage crop(const RgbImage &image, std::size_t x0, std::size_t y0, std::size_t w, std::size_t h) {
    require(x0 + w <= image.width && y0 + h <= image.height, "Crop exceeds source");
    RgbImage out{w, h, std::vector<std::uint8_t>(3 * w * h)};
    for (std::size_t y = 0; y < h; ++y)
        std::copy_n(image.pixels.begin() + 3 * ((y + y0) * image.width + x0), 3 * w, out.pixels.begin() + 3 * y * w);
    return out;
}
RgbImage rotate_clockwise(const RgbImage &image) {
    RgbImage out{image.height, image.width, std::vector<std::uint8_t>(image.pixels.size())};
    for (std::size_t y = 0; y < image.height; ++y)
        for (std::size_t x = 0; x < image.width; ++x)
            for (std::size_t c = 0; c < 3; ++c)
                out.pixels[3 * (x * out.width + image.height - 1 - y) + c] =
                    image.pixels[3 * (y * image.width + x) + c];
    return out;
}
RgbImage half_scale(const RgbImage &image) {
    RgbImage out{image.width / 2, image.height / 2,
                 std::vector<std::uint8_t>(3 * (image.width / 2) * (image.height / 2))};
    for (std::size_t c = 0; c < 3; ++c) {
        FloatImage plane{image.width, image.height};
        for (std::size_t i = 0; i < plane.pixels().size(); ++i)
            plane.pixels()[i] = srgb_to_linear(image.pixels[3 * i + c] / 255.0);
        const auto small = oriented_pyramid_level(plane, 2);
        for (std::size_t i = 0; i < small.pixels().size(); ++i)
            out.pixels[3 * i + c] = static_cast<std::uint8_t>(std::lround(255 * linear_to_srgb(small.pixels()[i])));
    }
    return out;
}
void counts_json(std::ostream &out, const Counts &c) {
    out << "{\"green_3px\":" << c.green << ",\"yellow_6px\":" << c.yellow << ",\"red_over_6px\":" << c.red << '}';
}
void repeat_json(std::ostream &out, const Repeatability &r) {
    out << "{\"visible_left\":" << r.visible_left << ",\"visible_right\":" << r.visible_right
        << ",\"unique_pairs\":" << r.unique_pairs << ",\"fraction\":";
    if (r.defined)
        out << r.fraction;
    else
        out << "null";
    out << '}';
}
void run(const fs::path &data, const fs::path &pairs, const fs::path &output, bool only_real,
         const fs::path &executable) {
    fs::create_directories(output);
    {
        std::ofstream initial(output / "verification.json");
        initial << "{\"status\":\"running\"}\n";
    }
    std::vector<CaseResult> results;
    if (!only_real) {
        for (const auto &fixture : fixtures)
            require(file_sha256(data / fixture.name) == fixture.sha256, "Real photo checksum differs");
        const auto coffee = read_rgb8(data / "coffee.png");
        const auto a = crop(coffee, 0, 0, 460, 380);
        auto b = crop(coffee, 120, 20, 460, 380);
        const ReferenceHomography shift{1, 0, -120, 0, 1, -20, 0, 0, 1}, identity{1, 0, 0, 0, 1, 0, 0, 0, 1};
        results.push_back(run_case("controlled-overlap", a, b, output, &shift));
        require(results.back().updated.green >= 20, "Controlled overlap regression");
        for (auto &v : b.pixels)
            v = static_cast<std::uint8_t>(std::lround(255 * linear_to_srgb(.6 * srgb_to_linear(v / 255.0) + .04)));
        results.push_back(run_case("controlled-exposure", a, b, output, &shift));
        require(results.back().updated.green >= 20, "Exposure-normalization regression");
        RgbImage checker{192, 192, std::vector<std::uint8_t>(192 * 192 * 3)};
        for (std::size_t y = 0; y < 192; ++y)
            for (std::size_t x = 0; x < 192; ++x)
                for (std::size_t c = 0; c < 3; ++c)
                    checker.pixels[3 * (y * 192 + x) + c] = (x / 32 + y / 32) % 2 ? 220 : 32;
        results.push_back(run_case("repeated-pattern", checker, checker, output, &identity));
        results.push_back(run_case("unrelated-scenes", coffee, read_rgb8(data / "camera.png"), output, nullptr, true));
        const ReferenceHomography rotation{0, -1, double(coffee.height - 1), 1, 0, 0, 0, 0, 1};
        results.push_back(run_case("controlled-rotation-90", coffee, rotate_clockwise(coffee), output, &rotation));
        require(results.back().updated.green >= 20, "Right-angle orientation-normalization regression");
        const ReferenceHomography scale{.5, 0, -.25, 0, .5, -.25, 0, 0, 1};
        results.push_back(run_case("controlled-scale-half", coffee, half_scale(coffee), output, &scale));
        require(results.back().updated.green >= 8, "Multiscale correspondence regression");
    }
    if (!pairs.empty())
        for (const auto &pair : pair_fixtures) {
            require(file_sha256(pairs / pair.left) == pair.left_hash &&
                        file_sha256(pairs / pair.right) == pair.right_hash &&
                        file_sha256(pairs / pair.homography) == pair.homography_hash,
                    "Real pair checksum differs");
            const auto h = read_reference_homography(pairs / pair.homography);
            results.push_back(
                run_case(std::string(pair.id), read_ppm(pairs / pair.left), read_ppm(pairs / pair.right), output, &h));
            const auto good = results.back().updated.green;
            if (pair.id == "graf-1-2")
                require(good >= 50, "Moderate viewpoint matching regression");
            if (pair.id == "graf-1-4-hard")
                require(good >= 6, "Difficult viewpoint matching regression");
            if (pair.id == "leuven-1-2")
                require(good >= 20, "Illumination matching regression");
        }
    require(!results.empty(), "No verification cases selected");
    std::ofstream json(output / "verification.json");
    json
        << std::setprecision(17) << "{\n\"status\":\"passed\",\"implementation\":\"C++20\",\"stage\":\"04-oriented\",\n"
        << "\"compiler\":\"" << PANORAMA_VERIFIER_COMPILER << "\",\"build\":\"" << PANORAMA_VERIFIER_BUILD << "\",\n"
        << "\"verification_executable_sha256\":\"" << file_sha256(executable) << "\",\n"
        << "\"oriented_source_sha256\":\"" << file_sha256(fs::path(PANORAMA_SOURCE_DIR) / "src/oriented_matching.cpp")
        << "\",\n"
        << "\"configuration\":{\"scales\":[1,1.4142135623730951,2],\"maximum_detections\":600,"
           "\"patch_samples\":81,\"radius_level_pixels\":12,\"minimum_stddev\":0.01,\"group_radius_original_pixels\":3,"
           "\"maximum_orientations\":2,\"orientation_bins\":36,\"orientation_secondary_peak_ratio\":0.8,"
           "\"ratio\":0.8,\"max_l2\":0.8,\"per_pair_tuning\":false},\n"
        << "\"reference_checks\":{\"pyramid_dense_2d_tolerance\":3e-7,\"canonical_values_tolerance\":5e-6,"
           "\"histogram_same_gradient_input_angle_tolerance\":1e-8,\"distance_ratio_tolerance\":1e-12,"
           "\"group_ids_variant_ids_and_decisions\":\"exact\"},\n"
        << "\"geometry_used_for_matching\":false,\"ransac\":false,\"affine_normalization\":false,\n"
        << "\"repeatability_definition\":\"centre diagnostic only: 20px common-view interior; <=3px maximum "
           "forward/backward transfer; greedy one-to-one sorted by error; denominator min visible centres. "
           "Not the formal region-overlap benchmark; group representative can differ from chosen descriptor "
           "centre.\",\n"
        << "\"cases\":[\n";
    for (std::size_t i = 0; i < results.size(); ++i) {
        const auto &r = results[i];
        json << (i ? ",\n" : "") << "{\"id\":\"" << r.id << "\",\"baseline\":";
        counts_json(json, r.baseline);
        json << ",\"oriented\":";
        counts_json(json, r.updated);
        json << ",\"baseline_centre_repeatability\":";
        repeat_json(json, r.base_repeat);
        json << ",\"oriented_centre_repeatability\":";
        repeat_json(json, r.repeat);
        json << ",\"groups_left\":" << r.groups_a << ",\"groups_right\":" << r.groups_b
             << ",\"variants_left\":" << r.variants_a << ",\"variants_right\":" << r.variants_b
             << ",\"checked_variants\":" << r.numerical.variants << ",\"checked_proposals\":" << r.numerical.proposals
             << ",\"maximum_pyramid_error\":" << r.numerical.pyramid
             << ",\"maximum_descriptor_error\":" << r.numerical.descriptor
             << ",\"maximum_orientation_error\":" << r.numerical.orientation
             << ",\"maximum_distance_ratio_error\":" << r.numerical.distance << '}';
    }
    json << "\n],\n\"dataset_manifest\":" << pair_manifest << "}\n";
    json.flush();
    require(bool(json), "Cannot write oriented verification report");
    std::cout << "Oriented verification PASSED: " << results.size() << " full exported-file cases\n";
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
                "Usage: panorama_verify_oriented --data REAL_DIR [--pairs PAIR_DIR] --output DIR [--only-real]");
        output = fs::weakly_canonical(fs::absolute(output));
        for (const auto &source : {data, pairs})
            if (!source.empty()) {
                const auto relative = output.lexically_relative(fs::canonical(source));
                require(!relative.empty() && *relative.begin() == "..",
                        "Output must be outside source data directories");
            }
        run(data, pairs, output, only_real, fs::canonical(argv[0]));
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "panorama_verify_oriented: " << e.what() << '\n';
        return 1;
    }
}
