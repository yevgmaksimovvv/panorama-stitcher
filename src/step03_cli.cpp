#include "step03_cli.hpp"
#include "panorama/codecs.hpp"
#include "panorama/harris.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <ostream>
#include <stdexcept>

namespace {
template <class T> T number(std::string_view value) {
    T result{};
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), result);
    if (error != std::errc{} || end != value.data() + value.size())
        throw std::invalid_argument("Invalid numeric argument");
    return result;
}
void marker(panorama::RgbImage &image, std::size_t x, std::size_t y, std::array<std::uint8_t, 3> colour) {
    for (int dy = -5; dy <= 5; ++dy)
        for (int dx = -5; dx <= 5; ++dx) {
            const auto px = static_cast<long long>(x) + dx, py = static_cast<long long>(y) + dy;
            if (px < 0 || py < 0 || px >= static_cast<long long>(image.width) ||
                py >= static_cast<long long>(image.height))
                continue;
            const int d = dx * dx + dy * dy;
            if (d > 25 || (d < 12 && !(dx == 0 && std::abs(dy) <= 1) && !(dy == 0 && std::abs(dx) <= 1)))
                continue;
            const auto value = d >= 21 ? std::array<std::uint8_t, 3>{0, 0, 0} : colour;
            const auto index = 3 * (static_cast<std::size_t>(py) * image.width + static_cast<std::size_t>(px));
            std::copy(value.begin(), value.end(), image.pixels.begin() + static_cast<std::ptrdiff_t>(index));
        }
}
panorama::RgbImage positive_response(const panorama::FloatImage &field, double peak) {
    panorama::RgbImage image{field.width(), field.height(), std::vector<std::uint8_t>(3 * field.pixels().size())};
    for (std::size_t i = 0; i < field.pixels().size(); ++i) {
        const double v =
            peak > 0 ? std::log1p(1000 * std::clamp(field.pixels()[i] / peak, 0.0, 1.0)) / std::log(1001.0) : 0;
        image.pixels[3 * i] = static_cast<std::uint8_t>(std::lround(255 * v));
        image.pixels[3 * i + 1] = static_cast<std::uint8_t>(std::lround(255 * v * v));
        image.pixels[3 * i + 2] = static_cast<std::uint8_t>(std::lround(100 * v * v * v));
    }
    return image;
}
void usage(std::ostream &out) {
    out << "Usage: panorama_step03 INPUT.png OUTPUT_DIR [--relative-threshold 0.01] [--absolute-threshold 1e-12] "
           "[--nms-radius 5] [--max-points 400] [--pre-sigma 1] [--tensor-sigma 1.6] [--k 0.04]\n"
           "Own C++ Harris + square local NMS. Integer coordinates, not descriptors or image matching.\n"
           "8-bit sRGB PNG/JPEG, up to 8 million pixels. Source directory is protected.\n";
}
} // namespace
int panorama::run_step03(std::span<const std::string_view> argv, std::ostream &out, std::ostream &err) {
    try {
        if (argv.size() == 2 && argv[1] == "--help") {
            usage(out);
            return 0;
        }
        if (argv.size() < 3) {
            usage(out);
            return 2;
        }
        const std::filesystem::path input = argv[1], output = argv[2];
        HarrisConfig hc;
        NmsConfig nc;
        for (std::size_t i = 3; i < argv.size(); ++i) {
            const auto option = argv[i];
            if (i + 1 >= argv.size())
                throw std::invalid_argument("Missing option value");
            const auto value = argv[++i];
            if (option == "--relative-threshold")
                nc.relative_threshold = number<double>(value);
            else if (option == "--absolute-threshold")
                nc.absolute_threshold = number<double>(value);
            else if (option == "--nms-radius")
                nc.radius = number<std::size_t>(value);
            else if (option == "--max-points")
                nc.maximum_points = number<std::size_t>(value);
            else if (option == "--pre-sigma")
                hc.pre_sigma = number<double>(value);
            else if (option == "--tensor-sigma")
                hc.tensor_sigma = number<double>(value);
            else if (option == "--k")
                hc.k = number<double>(value);
            else
                throw std::invalid_argument("Unknown option");
        }
        nc.border = harris_support_border(hc);
        validate_nms_config(nc);
        if (std::filesystem::weakly_canonical(input).parent_path() == std::filesystem::weakly_canonical(output))
            throw std::invalid_argument("Output must not be the source image directory");
        const auto rgb = read_rgb8(input, harris_pixel_budget);
        const auto maps = harris_response(to_grayscale(rgb), hc);
        const auto selected = suppress_nonmaxima(maps.response, nc);
        std::filesystem::create_directories(output);
        write_rgb_png(output / "input.png", rgb);
        const auto fields = harris_fields(maps);
        for (std::size_t i = 0; i < fields.size(); ++i)
            write_pfm(output / (std::string(harris_names[i]) + ".pfm"), *fields[i]);
        write_pfm(output / "candidate_mask.pfm", selected.candidates);
        write_pfm(output / "maxima_mask.pfm", selected.local_maxima);
        write_rgb_png(output / "positive_response.png", positive_response(maps.response, selected.positive_peak));
        const auto stats = statistics(maps.response);
        write_rgb_png(output / "signed_response.png",
                      display_signed(maps.response, std::max(std::abs(stats.minimum), std::abs(stats.maximum))));
        write_rgb_png(output / "candidate_mask.png", display_unsigned(selected.candidates, 1));
        write_rgb_png(output / "maxima_mask.png", display_unsigned(selected.local_maxima, 1));
        auto candidates = rgb, local = rgb, kept = rgb;
        for (std::size_t y = 0; y < rgb.height; ++y)
            for (std::size_t x = 0; x < rgb.width; ++x) {
                const auto i = y * rgb.width + x;
                if (selected.candidates.pixels()[i] > 0) {
                    constexpr std::array<int, 3> yellow{255, 210, 20};
                    for (std::size_t c = 0; c < 3; ++c)
                        candidates.pixels[3 * i + c] =
                            static_cast<std::uint8_t>((rgb.pixels[3 * i + c] + 2 * yellow[c]) / 3);
                }
                if (selected.local_maxima.pixels()[i] > 0)
                    marker(local, x, y, {255, 150, 30});
            }
        for (const auto &p : selected.points)
            marker(kept, p.x, p.y, {40, 255, 130});
        // Neighbouring marker outlines must not erase another point's centre.
        for (const auto &p : selected.points) {
            const auto i = 3 * (p.y * rgb.width + p.x);
            kept.pixels[i] = 40;
            kept.pixels[i + 1] = 255;
            kept.pixels[i + 2] = 130;
        }
        write_rgb_png(output / "candidate_overlay.png", candidates);
        write_rgb_png(output / "local_maxima_overlay.png", local);
        write_rgb_png(output / "selected_overlay.png", kept);
        std::ofstream csv(output / "keypoints.csv");
        csv << "x,y,response\n" << std::setprecision(std::numeric_limits<float>::max_digits10);
        for (const auto &p : selected.points)
            csv << p.x << ',' << p.y << ',' << p.response << '\n';
        csv.flush();
        if (!csv)
            throw std::runtime_error("Cannot write keypoints.csv");
        std::ofstream json(output / "metrics.json");
        json
            << std::setprecision(17) << "{\n  \"stage\": 3, \"implementation\": \"C++20\",\n"
            << "  \"width\": " << rgb.width << ", \"height\": " << rgb.height << ",\n"
            << "  \"pre_sigma\": " << hc.pre_sigma << ", \"tensor_sigma\": " << hc.tensor_sigma << ", \"k\": " << hc.k
            << ",\n"
            << "  \"nms_radius\": " << nc.radius << ", \"border\": " << nc.border
            << ", \"maximum_points\": " << nc.maximum_points << ",\n"
            << "  \"relative_threshold\": " << nc.relative_threshold
            << ", \"absolute_threshold\": " << nc.absolute_threshold << ",\n"
            << "  \"positive_peak\": " << selected.positive_peak << ", \"effective_threshold\": " << selected.threshold
            << ",\n"
            << "  \"candidate_count\": " << selected.candidate_count
            << ", \"local_maximum_count\": " << selected.local_maximum_count
            << ", \"selected_count\": " << selected.points.size() << ",\n"
            << "  \"tie_rule\": \"response descending, then y ascending, then x ascending\",\n"
            << "  \"positive_display\": \"log1p(1000*clamp(R/positive_peak,0,1))/log(1001); raw signed R is in PFM\",\n"
            << "  \"warning\": \"Single-scale integer-coordinate detector. No descriptors, matching, subpixel "
               "refinement or calibrated stitching confidence. Quality weighting is not enabled in this baseline.\",\n"
            << "  \"keypoints\": [";
        for (std::size_t i = 0; i < selected.points.size(); ++i) {
            const auto &p = selected.points[i];
            json << (i ? "," : "") << "{\"x\":" << p.x << ",\"y\":" << p.y << ",\"response\":" << p.response << '}';
        }
        json << "]\n}\n";
        json.flush();
        if (!json)
            throw std::runtime_error("Cannot write Harris metrics");
        out << "Harris: " << selected.candidate_count << " candidates -> " << selected.local_maximum_count
            << " maxima -> " << selected.points.size() << " points; " << output.string() << '\n';
        return 0;
    } catch (const std::exception &e) {
        err << "panorama_step03: " << e.what() << '\n';
        return 2;
    }
}
