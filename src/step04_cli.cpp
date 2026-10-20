#include "step04_cli.hpp"
#include "panorama/codecs.hpp"
#include "panorama/match_visualization.hpp"
#include "panorama/matching.hpp"
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <ostream>
#include <stdexcept>

namespace {
using namespace panorama;
template <class T> T number(std::string_view s) {
    T v{};
    const auto [p, e] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (e != std::errc{} || p != s.data() + s.size())
        throw std::invalid_argument("Invalid numeric option");
    return v;
}
void usage(std::ostream &out) {
    out << "Usage: panorama_step04 LEFT.png RIGHT.png OUTPUT_DIR [--ratio 0.8] [--max-distance 0.8] [--max-points 600] "
           "[--patch-radius 12] [--patch-sigma 1] [--min-contrast 0.01]\nOwn C++ normalized 9x9 patches, exact L2, "
           "bidirectional ratio and mutual nearest neighbours.\nCyan lines are UNVERIFIED: no homography or geometry "
           "estimation in this stage.\n";
}
struct Features {
    std::vector<Keypoint> points;
    PatchSet patches;
};
Features features(const RgbImage &image, std::size_t maximum, const PatchConfig &pc) {
    const auto gray = to_grayscale(image);
    const auto maps = harris_response(gray);
    NmsConfig nc;
    nc.maximum_points = maximum;
    auto points = suppress_nonmaxima(maps.response, nc).points;
    auto patches = describe_patches(gray, points, pc);
    return {std::move(points), std::move(patches)};
}
void save_features(const std::filesystem::path &output, std::string_view name, const Features &f) {
    std::ofstream keypoints(output / (std::string(name) + "-keypoints.csv"));
    keypoints << "x,y,response\n" << std::setprecision(9);
    for (const auto &p : f.points)
        keypoints << p.x << ',' << p.y << ',' << p.response << '\n';
    keypoints.flush();
    if (!keypoints)
        throw std::runtime_error("Cannot write keypoint table");
    std::ofstream descriptors(output / (std::string(name) + "-descriptors.csv"));
    descriptors << "keypoint_index,x,y,response,mean,stddev";
    for (std::size_t i = 0; i < patch_dimensions; ++i)
        descriptors << ",v" << i;
    descriptors << '\n' << std::setprecision(17);
    for (const auto &d : f.patches.descriptors) {
        descriptors << d.keypoint_index << ',' << d.point.x << ',' << d.point.y << ',' << d.point.response << ','
                    << d.mean << ',' << d.stddev;
        for (auto v : d.values)
            descriptors << ',' << v;
        descriptors << '\n';
    }
    descriptors.flush();
    if (!descriptors)
        throw std::runtime_error("Cannot write descriptor table");
    std::ofstream rejected(output / (std::string(name) + "-rejected.csv"));
    rejected << "keypoint_index,reason\n";
    for (const auto &p : f.patches.rejected)
        rejected << p.keypoint_index << ',' << (p.reason == PatchRejection::Boundary ? "boundary" : "low_contrast")
                 << '\n';
    rejected.flush();
    if (!rejected)
        throw std::runtime_error("Cannot write rejected-patch table");
}
void save_matches(const std::filesystem::path &path, std::span<const MatchProposal> matches) {
    std::ofstream out(path);
    out << "query,train,distance,second_distance,ratio,decision\n" << std::setprecision(17);
    for (const auto &m : matches)
        out << m.query << ',' << m.train << ',' << m.distance << ',' << m.second_distance << ',' << m.ratio << ','
            << match_decision_name(m.decision) << '\n';
    out.flush();
    if (!out)
        throw std::runtime_error("Cannot write match table");
}
} // namespace
int panorama::run_step04(std::span<const std::string_view> argv, std::ostream &out, std::ostream &err) {
    try {
        if (argv.size() == 2 && argv[1] == "--help") {
            usage(out);
            return 0;
        }
        if (argv.size() < 4) {
            usage(out);
            return 2;
        }
        const std::filesystem::path left = argv[1], right = argv[2], output = argv[3];
        PatchConfig pc;
        MatchConfig mc;
        std::size_t maximum = 600;
        for (std::size_t i = 4; i < argv.size(); ++i) {
            const auto option = argv[i];
            if (i + 1 >= argv.size())
                throw std::invalid_argument("Missing option value");
            const auto value = argv[++i];
            if (option == "--ratio")
                mc.ratio = number<double>(value);
            else if (option == "--max-distance")
                mc.maximum_distance = number<double>(value);
            else if (option == "--max-points")
                maximum = number<std::size_t>(value);
            else if (option == "--patch-radius")
                pc.radius = number<std::size_t>(value);
            else if (option == "--patch-sigma")
                pc.pre_sigma = number<double>(value);
            else if (option == "--min-contrast")
                pc.minimum_stddev = number<double>(value);
            else
                throw std::invalid_argument("Unknown option");
        }
        validate_patch_config(pc);
        validate_match_config(mc);
        if (maximum < 1 || maximum > 2000)
            throw std::invalid_argument("CLI max-points must be in [1,2000]");
        const auto canonical = std::filesystem::weakly_canonical(output);
        if (canonical == std::filesystem::weakly_canonical(left).parent_path() ||
            canonical == std::filesystem::weakly_canonical(right).parent_path())
            throw std::invalid_argument("Output must not be either source image directory");
        const auto a = read_rgb8(left, harris_pixel_budget), b = read_rgb8(right, harris_pixel_budget);
        const auto fa = features(a, maximum, pc), fb = features(b, maximum, pc);
        const auto matches = match_patches(fa.patches.descriptors, fb.patches.descriptors, mc);
        std::filesystem::create_directories(output);
        write_rgb_png(output / "left.png", a);
        write_rgb_png(output / "right.png", b);
        save_features(output, "left", fa);
        save_features(output, "right", fb);
        save_matches(output / "proposals.csv", matches.proposals);
        save_matches(output / "matches.csv", matches.matches);
        std::vector<CorrespondenceLine> raw, accepted, rejected;
        for (const auto &m : matches.proposals)
            if (m.decision != MatchDecision::NoTarget) {
                const auto &p = fa.patches.descriptors[m.query].point;
                const auto &q = fb.patches.descriptors[m.train].point;
                const CorrespondenceLine line{p.x, p.y, q.x, q.y, LineAssessment::Unknown};
                raw.push_back(line);
                if (m.decision == MatchDecision::Accepted)
                    accepted.push_back(line);
                else
                    rejected.push_back(line);
            }
        write_rgb_png(output / "nearest-unverified.png", correspondence_image(a, b, raw));
        write_rgb_png(output / "matches-unverified.png", correspondence_image(a, b, accepted));
        write_rgb_png(output / "rejected-unverified.png", correspondence_image(a, b, rejected));
        std::ofstream json(output / "metrics.json");
        json << std::setprecision(17) << "{\n  \"stage\":4,\"implementation\":\"C++20\",\n"
             << "  \"descriptor\":\"9x9 axis-aligned bilinear samples, zero mean, unit L2\",\n"
             << "  \"patch_radius\":" << pc.radius << ",\"patch_sigma\":" << pc.pre_sigma
             << ",\"minimum_stddev\":" << pc.minimum_stddev << ",\n"
             << "  \"ratio\":" << mc.ratio << ",\"maximum_distance\":" << mc.maximum_distance
             << ",\"maximum_keypoints\":" << maximum << ",\n"
             << "  \"left_keypoints\":" << fa.points.size() << ",\"left_descriptors\":" << fa.patches.descriptors.size()
             << ",\"left_rejected\":" << fa.patches.rejected.size() << ",\n"
             << "  \"right_keypoints\":" << fb.points.size()
             << ",\"right_descriptors\":" << fb.patches.descriptors.size()
             << ",\"right_rejected\":" << fb.patches.rejected.size() << ",\n"
             << "  \"nearest_proposals\":" << raw.size() << ",\"accepted\":" << matches.matches.size() << ",\n"
             << "  \"filters\":\"strict L2 ratio in both directions, maximum distance, mutual nearest neighbour\",\n"
             << "  \"warning\":\"All cyan links are geometrically unverified. No rotation/scale invariance, RANSAC, "
                "homography fitting or stitching. Reference geometry is never an input to matching.\"\n}\n";
        json.flush();
        if (!json)
            throw std::runtime_error("Cannot write pair metadata");
        out << "Patch matching: " << fa.patches.descriptors.size() << " x " << fb.patches.descriptors.size()
            << " descriptors; " << raw.size() << " proposals -> " << matches.matches.size() << " accepted\n";
        return 0;
    } catch (const std::exception &e) {
        err << "panorama_step04: " << e.what() << '\n';
        return 2;
    }
}
