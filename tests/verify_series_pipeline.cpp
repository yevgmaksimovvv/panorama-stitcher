#include "json_root_flag.hpp"
#include "pair_support.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/filters.hpp"
#include "panorama/geometry.hpp"
#include "series_cli.hpp"
#include "series_fixtures.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
namespace {
using namespace panorama;
using namespace verification;
void require(bool v, const char *m) {
    if (!v)
        throw std::runtime_error(m);
}
std::string read(const std::filesystem::path &p) {
    std::ifstream in(p);
    require(bool(in), "Missing pipeline output");
    return {std::istreambuf_iterator<char>(in), {}};
}
ReferenceHomography multiply(const ReferenceHomography &a, const ReferenceHomography &b) {
    std::array<long double, 9> v{};
    long double scale = 0;
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j) {
            for (std::size_t k = 0; k < 3; ++k)
                v[3 * i + j] += static_cast<long double>(a[3 * i + k]) * b[3 * k + j];
            scale = std::max(scale, std::abs(v[3 * i + j]));
        }
    require(scale > 0, "Invalid reference product");
    ReferenceHomography out;
    for (std::size_t i = 0; i < 9; ++i)
        out[i] = double(v[i] / scale);
    return out;
}
Point2d projection(const ReferenceHomography &h, Point2d p) {
    const long double w = static_cast<long double>(h[6]) * p.x + static_cast<long double>(h[7]) * p.y + h[8];
    require(std::abs(w) > 1e-18L, "Unbounded evaluation point");
    return {double((static_cast<long double>(h[0]) * p.x + static_cast<long double>(h[1]) * p.y + h[2]) / w),
            double((static_cast<long double>(h[3]) * p.x + static_cast<long double>(h[4]) * p.y + h[5]) / w)};
}
std::vector<ReferenceHomography> poses(const std::filesystem::path &path, std::size_t count) {
    std::ifstream in(path);
    std::string line;
    require(bool(std::getline(in, line)) && line == "frame,h0,h1,h2,h3,h4,h5,h6,h7,h8",
            "Unexpected normal pose schema");
    std::vector<ReferenceHomography> result;
    while (std::getline(in, line)) {
        std::istringstream row(line);
        std::string cell;
        std::vector<double> values;
        while (std::getline(row, cell, ',')) {
            std::size_t end = 0;
            const double value = std::stod(cell, &end);
            require(end == cell.size() && std::isfinite(value), "Invalid normal pose value");
            values.push_back(value);
        }
        require(values.size() == 10 && values[0] == result.size(), "Normal CLI lost/reordered pose rows");
        ReferenceHomography h;
        std::copy_n(values.begin() + 1, 9, h.begin());
        result.push_back(h);
    }
    require(in.eof() && result.size() == count, "Normal CLI did not retain every frame");
    return result;
}
} // namespace
int main(int argc, char **argv) {
    namespace fs = std::filesystem;
    try {
        require(argc == 3 ||
                    (argc == 4 && (std::string_view(argv[3]) == "--graf" || std::string_view(argv[3]) == "--degraded")),
                "Usage: panorama_verify_series_pipeline DATA OUTPUT [--graf|--degraded]");
        const bool graf = argc == 4 && std::string_view(argv[3]) == "--graf";
        const bool degraded = argc == 4 && std::string_view(argv[3]) == "--degraded";
        const auto root =
            fs::path(argv[2]) / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(root / "input");
        std::vector<RgbImage> images;
        std::vector<std::size_t> order;
        if (graf) {
            order = {3, 0, 5, 1, 4, 2};
            for (auto i : order) {
                require(file_sha256(fs::path(argv[1]) / series_fixtures[i].file) == series_fixtures[i].sha256,
                        "Series RGB fixture hash changed");
                images.push_back(read_ppm(fs::path(argv[1]) / series_fixtures[i].file));
            }
        } else {
            const auto photo = fs::path(argv[1]) / "coffee.png";
            require(file_sha256(photo) == SERIES_PIPELINE_COFFEE_SHA, "Normal pipeline photo hash changed");
            const auto original = read_rgb8(photo);
            require(original.width >= 544 && original.height >= 360, "Control photo dimensions changed");
            order = {3, 0, 4, 1, 2};
            for (auto i : order) {
                RgbImage image{384, 320, std::vector<std::uint8_t>(384 * 320 * 3)};
                for (std::size_t y = 0; y < 320; ++y)
                    std::copy_n(original.pixels.begin() + 3 * ((y + 40) * original.width + 40 * i), 3 * 384,
                                image.pixels.begin() + 3 * y * 384);
                images.push_back(std::move(image));
            }
        }
        if (degraded) {
            for (std::size_t slot : {2, 3}) {
                auto &image = images[slot];
                for (std::size_t channel = 0; channel < 3; ++channel) {
                    FloatImage linear(image.width, image.height);
                    for (std::size_t k = 0; k < linear.pixels().size(); ++k)
                        linear.pixels()[k] = float(srgb_to_linear(image.pixels[3 * k + channel] / 255.));
                    if (slot == 2)
                        linear = gaussian_blur(linear, 1.2);
                    for (std::size_t k = 0; k < linear.pixels().size(); ++k) {
                        double value = linear.pixels()[k];
                        if (slot == 3) {
                            const double noise = (double((k * 73 + channel * 19) % 101) / 100 - .5) * .004;
                            value = .6 * value + .01 + noise;
                        }
                        image.pixels[3 * k + channel] =
                            std::uint8_t(std::lround(255 * linear_to_srgb(std::clamp(value, 0., 1.))));
                    }
                }
            }
        }
        std::vector<std::string> storage{"panorama_align_series", (root / "result").string()};
        for (std::size_t i = 0; i < images.size(); ++i) {
            const auto path = root / "input" / ("F" + std::to_string(i) + (i == 1 ? "-quoted\".png" : ".png"));
            write_rgb_png(path, images[i]);
            storage.push_back(path.string());
        }
        if (graf)
            storage.push_back("--direct");
        std::vector<std::string_view> args;
        for (const auto &s : storage)
            args.push_back(s);
        std::ostringstream out, err;
        const int code = run_align_series(args, out, err);
        {
            std::ofstream log(root / "cli.log");
            log << out.str() << err.str();
        }
        require(code == 0, "Ordinary RGB-only series CLI failed");
        const auto json = read(root / "result" / "geometry.json");
        require(!json_root_flag(json, "reference_matrices_loaded") &&
                    !json_root_flag(json, "series_reliability_assessed") &&
                    !json_root_flag(json, "final_panorama_written"),
                "Normal geometry stage overclaimed reference use/reliability/final panorama");
        require(json_root_flag(json, "geometry_preview_written") &&
                    fs::exists(root / "result" / "diagnostic-canvas.png"),
                "Supported control geometry did not produce an explicit diagnostic preview");
        const auto rgb_preview = read_rgb8(root / "result" / "diagnostic-checkerboard.png");
        const auto coverage = read_rgb8(root / "result" / "diagnostic-coverage.png");
        const auto source_map = read_rgb8(root / "result" / "diagnostic-sources.png");
        require(rgb_preview.width == coverage.width && rgb_preview.height == coverage.height &&
                    source_map.width == coverage.width && source_map.height == coverage.height,
                "Preview maps disagree about the full union dimensions");
        for (std::size_t i = 0; i < coverage.pixels.size(); i += 3) {
            const auto value = coverage.pixels[i];
            require((value == 0 || value == 255) && coverage.pixels[i + 1] == value && coverage.pixels[i + 2] == value,
                    "Diagnostic coverage is not an explicit binary observation mask");
            const bool observed = source_map.pixels[i] || source_map.pixels[i + 1] || source_map.pixels[i + 2];
            require(observed == (value == 255), "Preview source selection invented or lost coverage");
        }
        const auto estimated = poses(root / "result" / "diagnostic-poses.csv", images.size());
        std::optional<std::size_t> reference;
        for (std::size_t i = 0; i < estimated.size(); ++i) {
            double difference = 0;
            for (std::size_t k = 0; k < 9; ++k)
                difference = std::max(difference, std::abs(estimated[i][k] - identity_homography[k]));
            if (difference < 1e-9) {
                require(!reference, "Multiple identity frames in a nonduplicate control");
                reference = i;
            }
        }
        require(bool(reference), "No fixed reference pose");
        for (std::size_t i = 0; i < images.size(); ++i) {
            const auto copy = read_rgb8(root / "result" / ("F" + std::to_string(i) + ".png"));
            require(copy.pixels == images[i].pixels && copy.width == images[i].width && copy.height == images[i].height,
                    "Normal CLI altered an input RGB copy");
        }
        // Evaluation information is first used AFTER the ordinary CLI returns.
        std::array<ReferenceHomography, 6> truth;
        if (graf) {
            truth[0] = identity_homography;
            for (std::size_t i = 1; i < 6; ++i) {
                require(file_sha256(fs::path(argv[1]) / series_fixtures[i].from_first) ==
                            series_fixtures[i].from_first_sha256,
                        "Series reference fixture hash changed");
                truth[i] = read_reference_homography(fs::path(argv[1]) / series_fixtures[i].from_first);
            }
        }
        std::ofstream metrics(root / "reference-evaluation.csv");
        metrics << std::setprecision(17) << "frame,points,max_error,p95_error\n";
        std::vector<double> p95s;
        double largest = 0;
        RgbImage worst_map;
        std::size_t worst_frame = 0;
        for (std::size_t i = 0; i < images.size(); ++i) {
            const ReferenceHomography expected =
                graf ? multiply(truth[order[*reference]], inverse_reference_homography(truth[order[i]]))
                     : ReferenceHomography{1, 0, 40 * (double(order[i]) - order[*reference]), 0, 1, 0, 0, 0, 1};
            const auto inverse = inverse_reference_homography(estimated[i]);
            std::vector<double> errors;
            auto overlay = images[i];
            for (auto &v : overlay.pixels)
                v = std::uint8_t(.45 * v + .55 * 110);
            for (std::size_t y = 16; y + 16 < images[i].height; y += 32)
                for (std::size_t x = 16; x + 16 < images[i].width; x += 32) {
                    const auto q = projection(expected, {double(x), double(y)});
                    if (graf && (q.x < 0 || q.y < 0 || q.x > images[*reference].width - 1 ||
                                 q.y > images[*reference].height - 1))
                        continue;
                    const double e = reference_transfer_error(estimated[i], inverse, x, y, q.x, q.y);
                    errors.push_back(e);
                    const auto colour = e <= 3   ? std::array<double, 3>{30, 190, 90}
                                        : e <= 6 ? std::array<double, 3>{235, 185, 30}
                                                 : std::array<double, 3>{235, 50, 45};
                    for (std::size_t yy = y - 16; yy < y + 16; ++yy)
                        for (std::size_t xx = x - 16; xx < x + 16; ++xx)
                            for (std::size_t c = 0; c < 3; ++c)
                                overlay.pixels[3 * (yy * images[i].width + xx) + c] = std::uint8_t(
                                    .45 * images[i].pixels[3 * (yy * images[i].width + xx) + c] + .55 * colour[c]);
                }
            require(errors.size() >= 8, "Insufficient full CLI reference-grid coverage");
            std::sort(errors.begin(), errors.end());
            const double p95 = errors[std::size_t(.95 * (errors.size() - 1))];
            p95s.push_back(p95);
            largest = std::max(largest, errors.back());
            metrics << i << ',' << errors.size() << ',' << errors.back() << ',' << p95 << '\n';
            write_rgb_png(root / ("F" + std::to_string(i) + "-reference-error.png"), overlay);
            if (i == 0 || p95 > p95s[worst_frame]) {
                worst_frame = i;
                worst_map = std::move(overlay);
            }
        }
        const bool tail_metric = graf || degraded;
        const double worst = *std::max_element(p95s.begin(), p95s.end()), limit = graf ? 6 : degraded ? 3 : .5;
        const bool accuracy_passed = tail_metric ? worst < limit : largest < limit;
        const bool geometry_supported = json_root_flag(json, "geometry_supported");
        const bool passed = accuracy_passed && geometry_supported;
        using namespace detail::raster;
        Canvas sheet(1680, 120 + worst_map.height + 118);
        sheet.rectangle(0, 0, 1680, 120, ink);
        sheet.text(24, 20, "NORMAL CLI / REFERENCE EVALUATION AFTER PROCESSING", 3, white);
        sheet.text(24, 70, "GREEN <=3 PX / YELLOW <=6 PX / RED >6 PX / GREY NO COMMON REFERENCE AREA", 2, white);
        sheet.text(24, 142, "WORST FRAME F" + std::to_string(worst_frame) + " / NO REFERENCE INPUT TO CLI", 2);
        sheet.fit(worst_map, 24, 176, 1632, worst_map.height);
        sheet.save(root / "reference-error.png");
        std::ofstream report(root / "verification.json");
        report
            << std::setprecision(17) << "{\"status\":\""
            << (passed             ? "passed"
                : !accuracy_passed ? "failed_accuracy"
                                   : "rejected_geometry")
            << "\",\"normal_rgb_only_cli\":true,\"precomputed_pose_input\":false,\"reference_in_app\":false,\"frames\":"
            << images.size() << ",\"reference\":" << *reference
            << ",\"independent_camera_captures\":" << (graf ? "true" : "false")
            << ",\"held_out_scene\":false,\"accuracy_limit_px\":" << limit << ",\"metric\":\""
            << (tail_metric ? "worst_frame_p95" : "maximum_grid_error")
            << "\",\"measured\":" << (tail_metric ? worst : largest)
            << ",\"controlled_quality_degradation\":" << (degraded ? "true" : "false")
            << ",\"geometry_supported\":" << (geometry_supported ? "true" : "false")
            << ",\"accuracy_passed\":" << (accuracy_passed ? "true" : "false")
            << ",\"final_panorama_written\":false}\n";
        metrics.flush();
        report.flush();
        require(bool(metrics) && bool(report), "Cannot save normal pipeline evaluation");
        std::cout << root << " accuracy " << (tail_metric ? worst : largest) << " / " << limit << " ref=" << *reference
                  << std::endl;
        require(graf || json_root_flag(json, "geometry_supported"), "Known controlled RGB sequence was refused");
        require(passed, "Normal series pipeline exceeds unchanged reference accuracy limit");
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
