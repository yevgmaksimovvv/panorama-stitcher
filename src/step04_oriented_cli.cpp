#include "step04_oriented_cli.hpp"
#include "panorama/codecs.hpp"
#include "panorama/match_visualization.hpp"
#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <ostream>
#include <stdexcept>

namespace panorama {
namespace {
template <class T> T number(std::string_view s) {
    T v{};
    const auto [p, e] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (e != std::errc{} || p != s.data() + s.size())
        throw std::invalid_argument("Invalid numeric option");
    return v;
}
void finish(std::ofstream &out) {
    out.flush();
    if (!out)
        throw std::runtime_error("Cannot write oriented output");
}
void export_features(const std::filesystem::path &root, std::string_view name, const OrientedFeatures &f) {
    const auto file = [&](std::string_view suffix) { return root / (std::string(name) + std::string(suffix)); };
    std::ofstream groups(file("-groups.csv"));
    groups << "group,x,y,scale,response\n" << std::setprecision(17);
    for (std::size_t i = 0; i < f.groups.size(); ++i) {
        const auto &g = f.groups[i];
        groups << i << ',' << g.x << ',' << g.y << ',' << g.scale << ',' << g.response << '\n';
    }
    finish(groups);
    std::ofstream detections(file("-detections.csv"));
    detections << "detection,group,level,level_x,level_y,x,y,scale,response\n" << std::setprecision(17);
    for (std::size_t i = 0; i < f.detections.size(); ++i) {
        const auto &d = f.detections[i];
        detections << i << ',' << d.group << ',' << d.level << ',' << d.level_x << ',' << d.level_y << ',' << d.x << ','
                   << d.y << ',' << d.scale << ',' << d.response << '\n';
    }
    finish(detections);
    std::ofstream descriptors(file("-descriptors.csv"));
    descriptors << "descriptor,group,detection,x,y,scale,angle,mean,stddev";
    for (std::size_t k = 0; k < 81; ++k)
        descriptors << ",v" << k;
    descriptors << '\n' << std::setprecision(17);
    for (std::size_t i = 0; i < f.descriptors.size(); ++i) {
        const auto &d = f.descriptors[i];
        descriptors << i << ',' << d.group << ',' << d.detection << ',' << d.x << ',' << d.y << ',' << d.scale << ','
                    << d.angle << ',' << d.patch.mean << ',' << d.patch.stddev;
        for (auto v : d.patch.values)
            descriptors << ',' << v;
        descriptors << '\n';
    }
    finish(descriptors);
    std::ofstream rejected(file("-rejected.csv"));
    rejected << "detection,angle,reason\n" << std::setprecision(17);
    for (const auto &r : f.rejected)
        rejected << r.detection << ',' << r.angle << ',' << r.reason << '\n';
    finish(rejected);
    std::ofstream pyramid(file("-pyramid.csv"));
    pyramid << "scale,width,height,detections,descriptors\n" << std::setprecision(17);
    for (const auto &p : f.pyramid)
        pyramid << p.scale << ',' << p.width << ',' << p.height << ',' << p.detections << ',' << p.descriptors << '\n';
    finish(pyramid);
}
void export_matches(const std::filesystem::path &path, std::span<const OrientedProposal> proposals) {
    std::ofstream out(path);
    out << "query_group,train_group,left_descriptor,right_descriptor,distance,second_distance,ratio,decision\n"
        << std::setprecision(17);
    for (const auto &m : proposals)
        out << m.query_group << ',' << m.train_group << ',' << m.left_descriptor << ',' << m.right_descriptor << ','
            << m.distance << ',' << m.second_distance << ',' << m.ratio << ',' << match_decision_name(m.decision)
            << '\n';
    finish(out);
}
void usage(std::ostream &out) {
    out << "Usage: panorama_step04_oriented LEFT.png RIGHT.png OUTPUT_DIR [--ratio 0.8] [--max-distance 0.8] "
           "[--max-detections 600] [--radius 12] [--single-scale] [--no-orientation]\nOwn C++ multiscale Harris, "
           "dominant orientations, normalized rotated 9x9 patches.\nRatio is computed between DIFFERENT physical "
           "feature groups. Cyan links have NO geometric verification.\n";
}
} // namespace
OrientedPair analyze_oriented_pair(const RgbImage &a, const RgbImage &b, const OrientedConfig &config,
                                   const MatchConfig &matching) {
    validate_oriented_config(config);
    validate_match_config(matching);
    if (checked_area(a.width, a.height) > harris_pixel_budget || checked_area(b.width, b.height) > harris_pixel_budget)
        throw std::invalid_argument("Oriented pair exceeds pixel budget");
    auto left = extract_oriented_features(to_grayscale(a), config),
         right = extract_oriented_features(to_grayscale(b), config);
    auto matches = match_oriented_features(left, right, matching);
    return {std::move(left), std::move(right), std::move(matches)};
}
void write_oriented_pair(const std::filesystem::path &root, const RgbImage &a, const RgbImage &b,
                         const OrientedPair &result, const OrientedConfig &config, const MatchConfig &matching) {
    std::filesystem::create_directories(root);
    write_rgb_png(root / "left.png", a);
    write_rgb_png(root / "right.png", b);
    export_features(root, "left", result.left);
    export_features(root, "right", result.right);
    export_matches(root / "proposals.csv", result.matching.proposals);
    export_matches(root / "matches.csv", result.matching.matches);
    std::vector<CorrespondenceLine> nearest, accepted, rejected;
    for (const auto &m : result.matching.proposals)
        if (m.decision != MatchDecision::NoTarget) {
            const auto &p = result.left.descriptors.at(m.left_descriptor);
            const auto &q = result.right.descriptors.at(m.right_descriptor);
            const CorrespondenceLine line{static_cast<std::size_t>(std::lround(p.x)),
                                          static_cast<std::size_t>(std::lround(p.y)),
                                          static_cast<std::size_t>(std::lround(q.x)),
                                          static_cast<std::size_t>(std::lround(q.y)), LineAssessment::Unknown};
            nearest.push_back(line);
            if (m.decision == MatchDecision::Accepted)
                accepted.push_back(line);
            else
                rejected.push_back(line);
        }
    write_rgb_png(root / "nearest-unverified.png", correspondence_image(a, b, nearest));
    write_rgb_png(root / "matches-unverified.png", correspondence_image(a, b, accepted));
    write_rgb_png(root / "rejected-unverified.png", correspondence_image(a, b, rejected));
    std::ofstream json(root / "metrics.json");
    json << std::setprecision(17) << "{\n\"mode\":\"own_oriented_multiscale_patches\",\"implementation\":\"C++20\",\n"
         << "\"ratio\":" << matching.ratio << ",\"maximum_l2\":" << matching.maximum_distance
         << ",\"patch_radius\":" << config.patch_radius << ",\"maximum_detections\":" << config.maximum_detections
         << ",\"grouping_radius\":" << config.grouping_radius << ",\"minimum_stddev\":" << config.minimum_stddev
         << ",\"descriptor_sigma\":1,\"orientation_bins\":36,\"orientation_sigma_radius_fraction\":0.5,\"orientation_"
            "peak_fraction\":0.8,\"maximum_orientations\":"
         << config.maximum_orientations
         << ",\"histogram_smoothing_passes\":2,\"antialias_sigma_coefficient\":0.7,\"nms_radius\":5,\"harris_k\":0.04"
         << ",\"orientation_normalized\":" << (config.normalize_orientation ? "true" : "false") << ",\"scales\":[";
    for (std::size_t i = 0; i < config.scales.size(); ++i)
        json << (i ? "," : "") << config.scales[i];
    json << "],\n\"left_groups\":" << result.left.groups.size() << ",\"right_groups\":" << result.right.groups.size()
         << ",\"left_variants\":" << result.left.descriptors.size()
         << ",\"right_variants\":" << result.right.descriptors.size()
         << ",\"accepted\":" << result.matching.matches.size() << ",\n"
         << "\"coordinate_mapping\":\"original=(level+0.5)*scale-0.5\",\n"
         << "\"warning\":\"Cyan links are unverified. No ground truth, homography fitting, RANSAC, affine "
            "normalization or full projective invariance.\"\n}\n";
    finish(json);
}
int run_step04_oriented(std::span<const std::string_view> argv, std::ostream &out, std::ostream &err) {
    try {
        if (argv.size() == 2 && argv[1] == "--help") {
            usage(out);
            return 0;
        }
        if (argv.size() < 4) {
            usage(out);
            return 2;
        }
        OrientedConfig config;
        MatchConfig matching;
        const std::filesystem::path left = argv[1], right = argv[2], root = argv[3];
        for (std::size_t i = 4; i < argv.size(); ++i) {
            const auto option = argv[i];
            if (option == "--single-scale") {
                config.scales = {1};
                continue;
            }
            if (option == "--no-orientation") {
                config.normalize_orientation = false;
                continue;
            }
            if (i + 1 >= argv.size())
                throw std::invalid_argument("Missing option value");
            const auto value = argv[++i];
            if (option == "--ratio")
                matching.ratio = number<double>(value);
            else if (option == "--max-distance")
                matching.maximum_distance = number<double>(value);
            else if (option == "--max-detections")
                config.maximum_detections = number<std::size_t>(value);
            else if (option == "--radius")
                config.patch_radius = number<std::size_t>(value);
            else
                throw std::invalid_argument("Unknown oriented option");
        }
        validate_oriented_config(config);
        validate_match_config(matching);
        const auto canonical = std::filesystem::weakly_canonical(root);
        if (canonical == std::filesystem::weakly_canonical(left).parent_path() ||
            canonical == std::filesystem::weakly_canonical(right).parent_path())
            throw std::invalid_argument("Output must not be either source directory");
        const auto a = read_rgb8(left, harris_pixel_budget), b = read_rgb8(right, harris_pixel_budget);
        const auto result = analyze_oriented_pair(a, b, config, matching);
        write_oriented_pair(root, a, b, result, config, matching);
        out << "Oriented matching: " << result.left.groups.size() << " x " << result.right.groups.size()
            << " physical groups, " << result.matching.matches.size() << " accepted\n";
        return 0;
    } catch (const std::exception &e) {
        err << "panorama_step04_oriented: " << e.what() << '\n';
        return 2;
    }
}
} // namespace panorama
