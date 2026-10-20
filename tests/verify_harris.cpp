#include "evidence.hpp"
#include "fixtures.hpp"
#include "panorama/codecs.hpp"
#include "panorama/filters.hpp"
#include "panorama/harris.hpp"
#include "reference_harris.hpp"
#include "sha256.hpp"
#include "step03_cli.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
namespace fs = std::filesystem;
void require(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}
std::string number(double v) {
    std::ostringstream out;
    out << std::setprecision(17) << v;
    return out.str();
}
struct Case {
    std::string photo, variant;
    fs::path folder;
    reference::Plane response{};
    std::vector<reference::InterestPoint> points{};
    std::array<double, 7> errors{};
    std::size_t candidates = 0, maxima = 0;
    double peak = 0, threshold = 0, response_relative_error = 0;
    reference::NmsSettings config{};
};
std::vector<reference::InterestPoint> read_points(const fs::path &path) {
    std::ifstream in(path);
    std::string line;
    require(static_cast<bool>(std::getline(in, line)) && line == "x,y,response", "Invalid keypoint CSV header");
    std::vector<reference::InterestPoint> result;
    while (std::getline(in, line)) {
        reference::InterestPoint p{};
        char a = 0, b = 0;
        std::istringstream row(line);
        require(static_cast<bool>(row >> p.x >> a >> p.y >> b >> p.response) && a == ',' && b == ',' &&
                    (row >> std::ws).eof() && std::isfinite(p.response),
                "Malformed keypoint CSV record");
        result.push_back(p);
        require(result.size() <= 100'000, "Keypoint CSV exceeded expected bound");
    }
    require(in.eof(), "Cannot finish reading keypoint CSV");
    return result;
}
Case verify(const panorama::RgbImage &image, const fs::path &path, const fs::path &folder, std::string photo,
            std::string variant, reference::NmsSettings config = {5, 9, 10000, 0.01, 1e-12}) {
    const std::vector<std::string> arguments{"panorama_step03",
                                             path.string(),
                                             folder.string(),
                                             "--nms-radius",
                                             std::to_string(config.radius),
                                             "--max-points",
                                             std::to_string(config.maximum_points),
                                             "--relative-threshold",
                                             number(config.relative_threshold),
                                             "--absolute-threshold",
                                             number(config.absolute_threshold)};
    std::vector<std::string_view> argv;
    for (const auto &a : arguments)
        argv.push_back(a);
    std::ostringstream out, err;
    const int status = panorama::run_step03(argv, out, err);
    require(status == 0, "Harris CLI failed: " + err.str());
    const auto expected = reference::harris(reference::harris_luminance(image.pixels, image.width, image.height));
    Case result{std::move(photo), std::move(variant), folder};
    result.config = config;
    for (std::size_t field = 0; field < expected.size(); ++field) {
        auto actual = reference::read_pfm(folder / (std::string(panorama::harris_names[field]) + ".pfm"));
        double scale = 0;
        for (auto v : expected[field].pixels)
            scale = std::max(scale, std::abs(static_cast<double>(v)));
        result.errors[field] = reference::maximum_error(actual, expected[field]);
        const auto tolerance = field == 4 ? 1e-12 + scale * 3e-6 : (field == 0 ? 3e-7 : 2e-8);
        require(result.errors[field] <= tolerance, result.photo + "/" + result.variant + "/" +
                                                       std::string(panorama::harris_names[field]) +
                                                       " reference mismatch");
        if (field == 4) {
            result.response_relative_error = scale > 0 ? result.errors[field] / scale : 0;
            result.response = std::move(actual);
        }
    }
    // NMS oracle consumes the exported response: isolate selection errors from floating-point filter differences.
    const auto suppression = reference::brute_nms(result.response, config);
    const auto candidates = reference::read_pfm(folder / "candidate_mask.pfm"),
               maxima = reference::read_pfm(folder / "maxima_mask.pfm");
    result.errors[5] = reference::maximum_error(candidates, suppression.candidates);
    result.errors[6] = reference::maximum_error(maxima, suppression.maxima);
    require(result.errors[5] == 0 && result.errors[6] == 0, "NMS masks differ from direct-neighbourhood oracle");
    result.points = read_points(folder / "keypoints.csv");
    require(result.points.size() == suppression.points.size(), "NMS exported point count is incorrect");
    const auto overlay = panorama::read_rgb8(folder / "selected_overlay.png");
    for (std::size_t i = 0; i < result.points.size(); ++i) {
        const auto &p = result.points[i];
        const auto &e = suppression.points[i];
        require(p.x == e.x && p.y == e.y && p.response == e.response,
                "NMS coordinates, score or deterministic order differ from oracle");
        require(p.x >= config.border && p.x < image.width - config.border && p.y >= config.border &&
                    p.y < image.height - config.border,
                "NMS point in excluded border");
        const auto offset = 3 * (p.y * image.width + p.x);
        require(overlay.pixels[offset] == 40 && overlay.pixels[offset + 1] == 255 && overlay.pixels[offset + 2] == 130,
                "Selected point is missing from result PNG");
        for (std::size_t j = 0; j < i; ++j) {
            const auto dx = std::abs(static_cast<long long>(p.x) - static_cast<long long>(result.points[j].x));
            const auto dy = std::abs(static_cast<long long>(p.y) - static_cast<long long>(result.points[j].y));
            require(std::max(dx, dy) > static_cast<long long>(config.radius),
                    "Selected NMS points violate square minimum separation");
        }
    }
    const auto decoded = panorama::read_rgb8(folder / "input.png");
    require(decoded.width == image.width && decoded.height == image.height && decoded.pixels == image.pixels,
            "Input photo changed during PNG export");
    result.candidates = suppression.candidate_count;
    result.maxima = suppression.maximum_count;
    result.peak = suppression.peak;
    result.threshold = suppression.threshold;
    std::cout << result.photo << " / " << result.variant << ": " << result.candidates << " -> " << result.maxima
              << " -> " << result.points.size() << "; 7 fields passed\n";
    return result;
}
verification::HarrisEvidenceRow row(const Case &c) {
    const auto x = c.points.empty() ? c.response.width / 2 : c.points.front().x;
    const auto y = c.points.empty() ? c.response.height / 2 : c.points.front().y;
    return {c.photo + " / " + c.variant, c.folder, c.candidates, c.maxima, c.points.size(), x, y};
}
panorama::RgbImage translate(const panorama::RgbImage &input) {
    panorama::RgbImage out{input.width + 16, input.height + 12,
                           std::vector<std::uint8_t>(3 * (input.width + 16) * (input.height + 12))};
    for (std::size_t y = 0; y < input.height; ++y)
        for (std::size_t x = 0; x < input.width; ++x)
            for (std::size_t c = 0; c < 3; ++c)
                out.pixels[3 * ((y + 6) * out.width + x + 8) + c] = input.pixels[3 * (y * input.width + x) + c];
    return out;
}
panorama::RgbImage blur(const panorama::RgbImage &input) {
    auto out = input;
    for (std::size_t c = 0; c < 3; ++c) {
        panorama::FloatImage channel(input.width, input.height);
        for (std::size_t i = 0; i < channel.pixels().size(); ++i)
            channel.pixels()[i] = static_cast<float>(panorama::srgb_to_linear(input.pixels[3 * i + c] / 255.0));
        const auto filtered = panorama::gaussian_blur(channel, 2.0);
        for (std::size_t i = 0; i < channel.pixels().size(); ++i)
            out.pixels[3 * i + c] = static_cast<std::uint8_t>(std::lround(
                255 * panorama::linear_to_srgb(std::clamp(static_cast<double>(filtered.pixels()[i]), 0.0, 1.0))));
    }
    return out;
}
struct Geometry {
    std::string photo;
    std::size_t tested = 0, matched = 0;
    double blur_peak_ratio = 0;
};
Geometry check_geometry(const Case &a, const Case &shifted, const Case &blurred) {
    const auto inside = [&](std::size_t x, std::size_t y) {
        return x >= 14 && y >= 14 && x + 14 < a.response.width && y + 14 < a.response.height;
    };
    using Coordinate = std::pair<std::size_t, std::size_t>;
    std::set<Coordinate> original, translated;
    for (const auto &p : a.points)
        if (inside(p.x, p.y))
            original.emplace(p.x, p.y);
    for (const auto &p : shifted.points)
        if (p.x >= 8 && p.y >= 6 && inside(p.x - 8, p.y - 6))
            translated.emplace(p.x - 8, p.y - 6);
    require(original.size() >= 8, "Insufficient real corners for the known-translation control");
    require(original == translated, "Known integer translation failed exact corner repeatability in common interior");
    require(blurred.peak < a.peak * 0.8, "Controlled blur did not lower Harris peak on the fixture");
    return {a.photo, original.size(), translated.size(), blurred.peak / a.peak};
}
panorama::RgbImage synthetic(std::string_view name) {
    panorama::RgbImage image{160, 160, std::vector<std::uint8_t>(3 * 160 * 160, 32)};
    for (std::size_t y = 0; y < 160; ++y)
        for (std::size_t x = 0; x < 160; ++x) {
            const bool high =
                name == "square"
                    ? (x >= 48 && x < 112 && y >= 48 && y < 112)
                    : (name == "edge" ? x >= 80 : (name == "checkerboard" ? (x / 32 + y / 32) % 2 != 0 : false));
            if (high)
                for (std::size_t c = 0; c < 3; ++c)
                    image.pixels[3 * (y * 160 + x) + c] = 224;
        }
    return image;
}
void run(const fs::path &data, const fs::path &output, const fs::path &executable) {
    fs::create_directories(output / "controlled-inputs");
    {
        std::ofstream progress(output / "verification.json");
        progress << "{\"status\":\"running\",\"stage\":3}\n";
    }
    verification::hash_self_test();
    verification::evidence_self_test();
    std::vector<Case> cases;
    std::vector<Geometry> geometry;
    std::vector<verification::HarrisEvidenceRow> originals;
    for (const auto &fixture : verification::fixtures) {
        require(verification::file_sha256(data / fixture.name) == fixture.sha256, "Photo checksum mismatch");
        const auto name = fs::path(fixture.name).stem().string();
        const auto photo = panorama::read_rgb8(data / fixture.name);
        auto original = verify(photo, data / fixture.name, output / name / "original", name, "original");
        const auto shifted_image = translate(photo), blurred_image = blur(photo);
        const auto shifted_path = output / "controlled-inputs" / (name + "-translated.png"),
                   blurred_path = output / "controlled-inputs" / (name + "-blurred.png");
        panorama::write_rgb_png(shifted_path, shifted_image);
        panorama::write_rgb_png(blurred_path, blurred_image);
        const reference::NmsSettings fixed{5, 9, 10000, 0, original.threshold};
        auto shifted = verify(shifted_image, shifted_path, output / name / "translated", name, "shift 8 6", fixed);
        auto blurred = verify(blurred_image, blurred_path, output / name / "blurred", name, "blur sigma 2");
        geometry.push_back(check_geometry(original, shifted, blurred));
        originals.push_back(row(original));
        const std::array changes{row(original), row(shifted), row(blurred)};
        verification::render_harris_sheet(output / (name + "-controls.png"), changes,
                                          "STAGE 03 / CONTROLLED GEOMETRY AND BLUR");
        if (name == "coffee") {
            auto small = verify(photo, data / fixture.name, output / name / "radius-1", name, "NMS RADIUS 1",
                                {1, 9, 10000, 0.01, 1e-12});
            auto large = verify(photo, data / fixture.name, output / name / "radius-9", name, "NMS RADIUS 9",
                                {9, 9, 10000, 0.01, 1e-12});
            require(small.candidates == original.candidates && large.candidates == original.candidates,
                    "NMS radius altered pre-NMS candidates");
            require(small.maxima >= original.maxima && original.maxima >= large.maxima,
                    "Increasing NMS radius increased maximum count");
            require(reference::maximum_error(small.response, original.response) == 0 &&
                        reference::maximum_error(large.response, original.response) == 0,
                    "NMS radius altered Harris response");
            const std::array radii{row(small), row(original), row(large)};
            verification::render_harris_sheet(output / "nms-radius-comparison.png", radii,
                                              "STAGE 03 / NMS RADIUS COMPARISON");
            cases.push_back(std::move(small));
            cases.push_back(std::move(large));
        }
        cases.push_back(std::move(original));
        cases.push_back(std::move(shifted));
        cases.push_back(std::move(blurred));
    }
    verification::render_harris_sheet(output / "harris-overview.png", originals,
                                      "STAGE 03 / OWN HARRIS AND NONMAX SUPPRESSION");
    std::vector<verification::HarrisEvidenceRow> synthetic_rows;
    std::size_t control_index = 0;
    constexpr std::array<std::size_t, 4> expected_counts{0, 0, 4, 16};
    for (const auto name : {"flat", "edge", "square", "checkerboard"}) {
        const auto image = synthetic(name);
        const auto path = output / "controlled-inputs" / (std::string(name) + ".png");
        panorama::write_rgb_png(path, image);
        auto test = verify(image, path, output / "synthetic" / name, name, "analytic control");
        require(test.points.size() == expected_counts[control_index++], "Synthetic analytic corner count failed");
        synthetic_rows.push_back(row(test));
        cases.push_back(std::move(test));
    }
    verification::render_harris_sheet(output / "synthetic-controls.png", synthetic_rows,
                                      "STAGE 03 / ANALYTIC CORNER CONTROLS");
    std::ofstream report(output / "verification.json");
    report
        << std::setprecision(17) << "{\n  \"status\": \"passed\",\n  \"stage\": 3,\n  \"implementation\": \"C++20\",\n"
        << "  \"reference\": \"dense 2D Gaussian, explicit 2x2 eigenvalues; NMS direct-neighbourhood oracle on "
           "exported R\",\n"
        << "  \"compiler\": \"" << PANORAMA_VERIFIER_COMPILER << "\", \"build\": \"" << PANORAMA_VERIFIER_BUILD
        << "\",\n"
        << "  \"field_order\": "
           "[\"smoothed\",\"tensor_xx\",\"tensor_xy\",\"tensor_yy\",\"response\",\"candidate_mask\",\"maxima_mask\"],\n"
        << "  \"case_count\": " << cases.size() << ", \"real_photo_case_count\": " << cases.size() - 4
        << ", \"fields_compared\": " << cases.size() * 7 << ",\n"
        << "  \"pre_sigma\": 1, \"tensor_sigma\": 1.6, \"k\": 0.04, \"border\": 9,\n"
        << "  \"smoothed_absolute_tolerance\": 3e-7, \"tensor_absolute_tolerance\": 2e-8,\n"
        << "  \"response_absolute_tolerance_formula\": \"1e-12 + max(abs(reference R))*3e-6\",\n"
        << "  \"mask_and_point_comparison\": \"exact; CSV float32 round-trip, coordinates and deterministic order\",\n"
        << "  \"verification_executable_sha256\": \"" << verification::file_sha256(executable) << "\",\n"
        << "  \"limitations\": \"Three scenes, controlled integer shifts and blur only. Not a general matching, "
           "rotation/scale invariance or stitching-quality benchmark. No quality-map weighting yet.\",\n"
        << "  \"cases\": [\n";
    for (std::size_t n = 0; n < cases.size(); ++n) {
        const auto &c = cases[n];
        report << (n ? ",\n" : "") << "    {\"photo\": \"" << c.photo << "\", \"variant\": \"" << c.variant
               << "\", \"candidates\": " << c.candidates << ", \"local_maxima\": " << c.maxima
               << ", \"selected\": " << c.points.size() << ", \"peak\": " << c.peak
               << ", \"threshold\": " << c.threshold << ", \"nms_radius\": " << c.config.radius
               << ", \"maximum_points\": " << c.config.maximum_points
               << ", \"relative_threshold\": " << c.config.relative_threshold
               << ", \"absolute_threshold\": " << c.config.absolute_threshold
               << ", \"response_error_relative_to_reference_abs_peak\": " << c.response_relative_error
               << ", \"maximum_absolute_errors\": [";
        for (std::size_t i = 0; i < c.errors.size(); ++i)
            report << (i ? ", " : "") << c.errors[i];
        report << "]}";
    }
    report << "\n  ],\n  \"translation_controls\": [\n";
    for (std::size_t i = 0; i < geometry.size(); ++i) {
        const auto &g = geometry[i];
        report << (i ? ",\n" : "") << "    {\"photo\": \"" << g.photo
               << "\", \"dx\": 8, \"dy\": 6, \"common_interior_margin\": 14, \"tested\": " << g.tested
               << ", \"matched_at_exact_shift\": " << g.matched
               << ", \"repeatability\": 1, \"blur_positive_peak_ratio\": " << g.blur_peak_ratio << '}';
    }
    report << "\n  ],\n  \"source_manifest\": " << verification::fixture_manifest << "}\n";
    report.flush();
    require(static_cast<bool>(report), "Cannot write Harris verification report");
    std::cout << "Stage 03 PASSED: " << cases.size() << " cases, " << cases.size() * 7
              << " full-field comparisons, exact NMS and translation controls\n";
}
} // namespace
int main(int argc, char **argv) {
    try {
        fs::path data, output;
        for (int i = 1; i < argc; ++i) {
            const std::string_view option = argv[i];
            if (i + 1 >= argc)
                throw std::invalid_argument("Missing verifier option value");
            if (option == "--data")
                data = argv[++i];
            else if (option == "--output")
                output = argv[++i];
            else
                throw std::invalid_argument("Unknown verifier option");
        }
        if (data.empty() || output.empty())
            throw std::invalid_argument("Usage: panorama_verify_step03 --data DATA_DIR --output RESULT_DIR");
        data = fs::canonical(data);
        output = fs::weakly_canonical(fs::absolute(output));
        const auto relative = output.lexically_relative(data);
        if (relative.empty() || *relative.begin() != "..")
            throw std::invalid_argument("Harris verifier output must be outside fixture directory");
        run(data, output, fs::canonical(argv[0]));
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "panorama_verify_step03: " << e.what() << '\n';
        return 1;
    }
}
