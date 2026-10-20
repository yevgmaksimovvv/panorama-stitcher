#include "alignment_cli.hpp"
#include "json_root_flag.hpp"
#include "pair_fixtures.hpp"
#include "pair_support.hpp"
#include "panorama/codecs.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stb_image.h>
#include <stdexcept>
namespace {
using namespace panorama;
namespace fs = std::filesystem;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
std::string read(const fs::path &p) {
    std::ifstream s(p);
    require(bool(s), "Missing regional CLI artifact");
    return {std::istreambuf_iterator<char>(s), {}};
}
std::vector<std::string> fields(const std::string &line) {
    std::vector<std::string> out;
    std::istringstream s(line);
    std::string v;
    while (std::getline(s, v, ','))
        out.push_back(v);
    return out;
}
double value(const std::string &s) {
    std::size_t consumed = 0;
    const double v = std::stod(s, &consumed);
    require(consumed == s.size(), "Invalid numeric CSV token");
    return v;
}
std::size_t count_field(const std::string &json, std::string_view key) {
    const std::string token = "\"" + std::string(key) + "\":";
    const auto at = json.find(token);
    require(at != std::string::npos && json.find(token, at + token.size()) == std::string::npos,
            "Missing or repeated full-union count");
    const auto begin = at + token.size(), end = json.find_first_of(",}", begin);
    require(end != std::string::npos, "Malformed full-union count");
    const auto text = json.substr(begin, end - begin);
    require(!text.empty() && std::all_of(text.begin(), text.end(), [](auto c) { return c >= '0' && c <= '9'; }),
            "Full-union count is not an integer");
    return std::stoull(text);
}
void alpha_matches(const fs::path &path, const RgbImage &rgb, const RgbImage &mask) {
    int w = 0, h = 0, channels = 0;
    require(stbi_info(path.string().c_str(), &w, &h, &channels) && channels == 4 && w == int(rgb.width) &&
                h == int(rgb.height),
            "Full-union RGBA header differs from RGB/mask");
    using Buffer = std::unique_ptr<stbi_uc, decltype(&stbi_image_free)>;
    Buffer pixels(stbi_load(path.string().c_str(), &w, &h, &channels, 4), stbi_image_free);
    require(bool(pixels), "Cannot decode full-union alpha export");
    for (std::size_t i = 0; i < rgb.width * rgb.height; ++i) {
        require(pixels.get()[4 * i + 3] == mask.pixels[3 * i], "Exported alpha invented or hid an observation");
        for (std::size_t c = 0; c < 3; ++c)
            require(pixels.get()[4 * i + c] == rgb.pixels[3 * i + c], "Alpha export replaced RGB observations");
    }
}
struct Case {
    verification::PairFixture fixture;
    fs::path output;
    std::vector<PointPair> points;
    std::vector<std::uint8_t> primary;
    std::vector<std::pair<fs::path, std::string>> frozen;
    bool local = false;
};
Case process(const fs::path &data, const fs::path &root, const verification::PairFixture &fixture) {
    Case c;
    c.fixture = fixture;
    c.output = root / std::string(fixture.id);
    fs::create_directory(c.output);
    require(verification::file_sha256(data / fixture.left) == fixture.left_hash &&
                verification::file_sha256(data / fixture.right) == fixture.right_hash,
            "Pinned regional runtime photo changed");
    const auto a = verification::read_ppm(data / fixture.left), b = verification::read_ppm(data / fixture.right);
    const auto input = c.output / "input";
    fs::create_directory(input);
    write_rgb_png(input / "left.png", a);
    write_rgb_png(input / "right.png", b);
    const std::vector<std::string> args{"panorama_align_pair", (input / "left.png").string(),
                                        (input / "right.png").string(), (c.output / "result").string(), "--regional"};
    std::vector<std::string_view> views;
    for (const auto &v : args)
        views.push_back(v);
    std::ostringstream stdout_stream, stderr_stream;
    require(run_align_pair(views, stdout_stream, stderr_stream) == 0, "Normal regional RGB CLI failed");
    std::cout << stdout_stream.str();
    const auto result = c.output / "result";
    const auto json = read(result / "geometry.json");
    require(verification::json_root_flag(json, "geometry_supported") &&
                !verification::json_root_flag(json, "final_panorama_written") &&
                !verification::json_root_flag(json, "reference_matrices_loaded") &&
                !verification::json_root_flag(json, "training_run"),
            "Runtime confused supported geometry with final panorama or used reference input");
    c.local = json.find("\"selected_model_kind\":\"regional\"") != std::string::npos;
    require(!c.local || !verification::json_root_flag(json, "single_homography_composition_available"),
            "Multiple motions leaked as one compositor H");
    require(!fs::exists(result / "model.csv") && !fs::exists(result / "panorama.png"),
            "Regional mode exported a misleading single H or final panorama");
    const auto registered = read_rgb8(result / "registration-checkerboard.png");
    require(registered.width == b.width && registered.height == b.height,
            "Native target registration was cropped or resized");
    require(fs::exists(result / "global-baseline" / "model.csv") &&
                fs::exists(result / "global-adaptive" / "attempts.csv"),
            "Runtime deleted global or profile evidence");
    const auto union_root = result / "full-union";
    const auto union_json = read(union_root / "metrics.json");
    require(verification::json_root_flag(json, "full_union_layers_available") &&
                verification::json_root_flag(union_json, "available") &&
                verification::json_root_flag(union_json, "source_domain_complete") &&
                !verification::json_root_flag(union_json, "final_panorama_written"),
            "Normal regional runtime did not retain the complete source union");
    const auto checker = read_rgb8(union_root / "checkerboard.png"),
               observed = read_rgb8(union_root / "observed-coverage.png"),
               ambiguous = read_rgb8(union_root / "ambiguous-source.png");
    const auto domain = read_rgb8(union_root / "source-domain-state.png");
    require(domain.width == a.width && domain.height == a.height, "Source domain mask cropped original source");
    for (std::size_t i = 0; i < a.width * a.height; ++i)
        require(domain.pixels[3 * i] == 35 && domain.pixels[3 * i + 1] == 205 && domain.pixels[3 * i + 2] == 95,
                "A complete source domain has an unassigned or ambiguous native pixel");
    std::array<RgbImage, 3> masks;
    for (std::size_t layer = 0; layer < 3; ++layer) {
        const auto stem = "layer-" + std::to_string(layer);
        masks[layer] = read_rgb8(union_root / (stem + "-mask.png"));
        const auto pixels = read_rgb8(union_root / (stem + ".png"));
        require(pixels.width == checker.width && pixels.height == checker.height &&
                    masks[layer].width == checker.width && masks[layer].height == checker.height,
                "Full-union layer dimensions differ");
        alpha_matches(union_root / (stem + "-covered.png"), pixels, masks[layer]);
    }
    alpha_matches(union_root / "covered-rgb.png", checker, observed);
    require(observed.width == checker.width && observed.height == checker.height && ambiguous.width == checker.width &&
                ambiguous.height == checker.height,
            "Full-union masks differ in dimensions");
    std::size_t target_pixels = 0, covered = 0, source_only = 0, target_only = 0, ambiguous_pixels = 0;
    for (std::size_t i = 0; i < checker.width * checker.height; ++i) {
        for (const auto &mask : masks)
            require(mask.pixels[3 * i] == 0 || mask.pixels[3 * i] == 255, "Nonbinary layer availability");
        const bool from_source = masks[0].pixels[3 * i] || masks[1].pixels[3 * i], from_target = masks[2].pixels[3 * i];
        require(bool(observed.pixels[3 * i]) == (from_source || from_target),
                "Combined coverage hid a branch or fabricated data");
        if (ambiguous.pixels[3 * i])
            require(masks[0].pixels[3 * i] && masks[1].pixels[3 * i],
                    "Ambiguity without two retained source observations");
        target_pixels += from_target;
        covered += from_source || from_target;
        source_only += from_source && !from_target;
        target_only += !from_source && from_target;
        ambiguous_pixels += ambiguous.pixels[3 * i] != 0;
    }
    require(target_pixels == b.width * b.height && covered == count_field(union_json, "covered_pixels") &&
                source_only == count_field(union_json, "source_only_pixels") &&
                target_only == count_field(union_json, "target_only_pixels") &&
                ambiguous_pixels == count_field(union_json, "ambiguous_inverse_pixels"),
            "Full-union counters disagree with actual exported masks or target was cropped");
    if (c.local)
        require(source_only > 0 && ambiguous_pixels > 0,
                "Graf union lost the source-only extension or its unresolved inverse branches");
    for (const auto &entry : fs::directory_iterator(union_root))
        if (entry.is_regular_file())
            c.frozen.push_back({entry.path(), verification::file_sha256(entry.path())});
    std::ifstream input_points(result / "input-observations.csv");
    std::string line;
    std::getline(input_points, line);
    while (std::getline(input_points, line)) {
        const auto p = fields(line);
        require(p.size() == 6, "Invalid runtime observation schema");
        c.points.push_back({{value(p[1]), value(p[2])}, {value(p[3]), value(p[4])}});
    }
    c.primary.assign(c.points.size(), 0);
    std::optional<std::size_t> chosen;
    std::ifstream candidates(result / "candidates.csv");
    std::getline(candidates, line);
    while (std::getline(candidates, line)) {
        const auto p = fields(line);
        require(p.size() == 24, "Invalid runtime candidate schema");
        if (value(p[4]) == 1) {
            require(!chosen && value(p[3]) == 1, "Duplicate/unsupported runtime selection");
            chosen = std::size_t(value(p[0]));
        }
    }
    require(bool(chosen) == c.local, "CSV and JSON selected motion differ");
    std::ifstream native(result / "candidate-observations.csv");
    std::getline(native, line);
    while (std::getline(native, line)) {
        const auto p = fields(line);
        require(p.size() == 4, "Invalid native candidate evidence");
        if (chosen && std::size_t(value(p[0])) == *chosen) {
            const auto k = std::size_t(value(p[1]));
            require(k < c.primary.size(), "Native support index outside retained observations");
            c.primary[k] = value(p[2]) == 1;
        }
    }
    for (const auto name :
         {"geometry.json", "input-observations.csv", "raw-common.csv", "candidates.csv", "candidate-observations.csv",
          "comparison-models.csv", "crossfit.csv", "crossfit-points.csv", "fixed-image-locations.csv",
          "candidate-common-errors.csv", "registration-checkerboard.png", "registration-comparison.png"})
        c.frozen.push_back({result / name, verification::file_sha256(result / name)});
    return c;
}
void evaluate(const fs::path &data, const Case &c) {
    // First reference file access is after EVERY normal CLI call has finished.
    require(verification::file_sha256(data / c.fixture.homography) == c.fixture.homography_hash,
            "Pinned reference annotation changed");
    const auto h = verification::read_reference_homography(data / c.fixture.homography),
               inverse = verification::inverse_reference_homography(h);
    std::vector<double> errors;
    for (std::size_t i = 0; i < c.points.size(); ++i)
        if (c.primary[i]) {
            const auto &p = c.points[i];
            errors.push_back(
                verification::reference_transfer_error(h, inverse, p.left.x, p.left.y, p.right.x, p.right.y));
        }
    std::sort(errors.begin(), errors.end());
    const double p95 = errors.empty() ? -1 : errors[(errors.size() - 1) * 95 / 100];
    std::ofstream out(c.output / "posthoc-reference.json");
    out << std::setprecision(17)
        << "{\"processing_finished_and_frozen_before_reference\":true,\"reference_used_in_cli\":false,\"multiple_"
           "motion_selected\":"
        << (c.local ? "true" : "false") << ",\"primary_support_points\":" << errors.size()
        << ",\"primary_support_p95_px\":" << p95
        << ",\"limit_px\":3,\"all_observation_coordinates_improved\":false,\"final_panorama_written\":false}\n";
    out.flush();
    require(bool(out), "Cannot retain posthoc runtime evaluation");
    if (c.local)
        require(errors.size() >= 8 && p95 < 3, "Runtime selected primary support fails unchanged 3px reference gate");
    for (const auto &[path, hash] : c.frozen)
        require(verification::file_sha256(path) == hash, "Reference evaluation changed frozen runtime processing");
    std::cout << c.fixture.id << " normal CLI regional=" << c.local << " primary support p95=" << p95
              << " n=" << errors.size() << '\n';
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 3, "Usage: panorama_verify_regional_runtime DATA OUTPUT_ROOT");
        const fs::path data = argv[1];
        const auto root =
            fs::path(argv[2]) / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        require(fs::create_directories(root), "Runtime test output already exists");
        std::cout << root << std::endl;
        std::vector<Case> cases;
        for (const auto &fixture : verification::pair_fixtures)
            cases.push_back(process(data, root, fixture));
        for (const auto &c : cases)
            evaluate(data, c);
        require(cases.front().local, "Graf runtime did not select a fully guarded typed motion");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
