#include "step02_cli.hpp"
#include "panorama/codecs.hpp"
#include "panorama/quality.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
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
panorama::RgbImage heatmap(const panorama::FloatImage &field, double scale,
                           const panorama::FloatImage *valid = nullptr) {
    constexpr std::array<std::array<double, 3>, 5> stops{
        {{12, 24, 52}, {25, 87, 160}, {30, 174, 183}, {248, 215, 78}, {218, 49, 42}}};
    panorama::RgbImage result{field.width(), field.height(), std::vector<std::uint8_t>(3 * field.pixels().size())};
    for (std::size_t i = 0; i < field.pixels().size(); ++i) {
        if (valid && valid->pixels()[i] == 0) {
            std::fill_n(result.pixels.begin() + static_cast<std::ptrdiff_t>(3 * i), 3, 104);
            continue;
        }
        const double value = std::clamp(field.pixels()[i] / scale, 0.0, 1.0) * 4;
        const auto index = std::min<std::size_t>(3, static_cast<std::size_t>(value));
        const double blend = value - index;
        for (std::size_t c = 0; c < 3; ++c)
            result.pixels[3 * i + c] =
                static_cast<std::uint8_t>(std::lround(stops[index][c] * (1 - blend) + stops[index + 1][c] * blend));
    }
    return result;
}
void usage(std::ostream &out) {
    out << "Usage: panorama_step02 INPUT.png OUTPUT_DIR [--radius 7] [--contrast-floor 0.015]\n"
           "C++ local diagnostics, not a calibrated image-quality or stitching-reliability score.\n"
           "8-bit sRGB PNG/JPEG, up to 8 million pixels; output must not be the source directory.\n";
}
} // namespace

int panorama::run_step02(std::span<const std::string_view> argv, std::ostream &out, std::ostream &err) {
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
        QualityConfig config;
        for (std::size_t i = 3; i < argv.size(); ++i) {
            const auto option = argv[i];
            if (i + 1 >= argv.size())
                throw std::invalid_argument("Missing option value");
            const auto value = argv[++i];
            if (option == "--radius")
                config.radius = number<std::size_t>(value);
            else if (option == "--contrast-floor")
                config.contrast_floor = number<double>(value);
            else
                throw std::invalid_argument("Unknown option");
        }
        validate_quality_config(config);
        if (std::filesystem::weakly_canonical(input).parent_path() == std::filesystem::weakly_canonical(output))
            throw std::invalid_argument("Output must not be the source image directory");
        const auto rgb = read_rgb8(input, quality_pixel_budget);
        const auto maps = analyze_quality(rgb, config);
        const auto fields = quality_fields(maps);
        constexpr std::array<double, 10> scales{1, 0.25, 0.02, 0.2, 2, 1, 1, 1, 1, 0.08};
        std::filesystem::create_directories(output);
        write_rgb_png(output / "input.png", rgb);
        for (std::size_t i = 0; i < fields.size(); ++i) {
            const std::string name(quality_names[i]);
            write_pfm(output / (name + ".pfm"), *fields[i]);
            const auto visual = i == 0
                                    ? display_luminance(*fields[i])
                                    : (i == 5 ? display_unsigned(*fields[i], 1)
                                              : heatmap(*fields[i], scales[i], i == 4 ? &maps.focus_valid : nullptr));
            write_rgb_png(output / (name + ".png"), visual);
        }
        std::ofstream metrics(output / "metrics.json");
        metrics << std::setprecision(17) << "{\n  \"stage\": 2,\n  \"width\": " << rgb.width
                << ", \"height\": " << rgb.height << ",\n  \"radius\": " << config.radius
                << ",\n  \"window\": \"truncated to real image pixels\",\n"
                << "  \"contrast_floor\": " << config.contrast_floor
                << ",\n  \"variance_regularizer\": " << config.variance_regularizer << ",\n"
                << "  \"shadow_threshold_all_channels_le\": " << static_cast<int>(config.shadow_threshold) << ",\n"
                << "  \"white_threshold_all_channels_ge\": " << static_cast<int>(config.white_threshold) << ",\n"
                << "  \"channel_clip_threshold_any_channel_ge\": " << static_cast<int>(config.channel_clip_threshold)
                << ",\n"
                << "  \"maximum_clipped_fraction_for_focus\": " << config.maximum_clipped_fraction << ",\n"
                << "  \"warning\": \"Focus is undefined where focus_valid=0. HF residual includes texture and noise. "
                   "Fractions indicate digital levels, not proven exposure defects. No calibrated blur/noise "
                   "probability or stitching reliability.\",\n"
                << "  \"fields\": {\n";
        for (std::size_t i = 0; i < fields.size(); ++i) {
            const auto s = statistics(*fields[i]);
            metrics << (i ? ",\n" : "") << "    \"" << quality_names[i] << "\": {\"minimum\": " << s.minimum
                    << ", \"maximum\": " << s.maximum << ", \"mean\": " << s.mean
                    << ", \"display_maximum\": " << scales[i] << '}';
        }
        std::size_t supported = 0;
        double focus_sum = 0;
        for (std::size_t i = 0; i < maps.focus_valid.pixels().size(); ++i)
            if (maps.focus_valid.pixels()[i] > 0) {
                ++supported;
                focus_sum += maps.focus_response.pixels()[i];
            }
        metrics << "\n  },\n  \"valid_focus_fraction\": "
                << static_cast<double>(supported) / maps.focus_valid.pixels().size()
                << ",\n  \"mean_focus_on_supported_pixels\": ";
        if (supported)
            metrics << focus_sum / static_cast<double>(supported);
        else
            metrics << "null";
        metrics << "\n}\n";
        metrics.flush();
        if (!metrics)
            throw std::runtime_error("Cannot write quality metrics");
        out << "Quality maps: " << rgb.width << 'x' << rgb.height << " -> " << output.string() << '\n';
        return 0;
    } catch (const std::exception &error) {
        err << "panorama_step02: " << error.what() << '\n';
        return 2;
    }
}
