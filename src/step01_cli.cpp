#include "step01_cli.hpp"
#include "panorama/codecs.hpp"
#include "panorama/filters.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
template <class T> T number(std::string_view value) {
    T result{};
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), result);
    if (error != std::errc{} || end != value.data() + value.size())
        throw std::invalid_argument("Invalid numeric argument");
    return result;
}

std::string json_string(std::string_view value) {
    std::string out = "\"";
    constexpr char hex[] = "0123456789abcdef";
    for (const unsigned char c : value) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += static_cast<char>(c);
        } else if (c < 32) {
            out += "\\u00";
            out += hex[c >> 4];
            out += hex[c & 15];
        } else
            out += static_cast<char>(c);
    }
    return out + '"';
}

double absolute_max(const panorama::FloatImage &image) {
    const auto s = panorama::statistics(image);
    return std::max(std::abs(s.minimum), std::abs(s.maximum));
}

void usage(std::ostream &out) {
    out << "Usage: panorama_step01 INPUT.png OUTPUT_DIR [--sigma 1.6] [--radius 0] "
           "[--border reflect101|replicate]\n"
           "PNG/JPEG RGB8/grayscale8, assumed sRGB. All filters run on linear luminance.\n"
           "Radius 0 means ceil(3*sigma). Output directory must differ from input directory.\n";
}
} // namespace

int panorama::run_step01(std::span<const std::string_view> argv, std::ostream &out, std::ostream &err) {
    try {
        const auto argc = argv.size();
        if (argc == 2 && argv[1] == "--help") {
            usage(out);
            return 0;
        }
        if (argc < 3) {
            usage(out);
            return 2;
        }
        const std::filesystem::path input = argv[1];
        const std::filesystem::path output = argv[2];
        double sigma = 1.6;
        std::size_t radius = 0;
        auto border = panorama::BorderMode::Reflect101;
        std::string border_name = "reflect101";
        for (std::size_t i = 3; i < argc; ++i) {
            const std::string_view option = argv[i];
            if (i + 1 >= argc)
                throw std::invalid_argument("Missing option value");
            const std::string_view value = argv[++i];
            if (option == "--sigma")
                sigma = number<double>(value);
            else if (option == "--radius")
                radius = number<std::size_t>(value);
            else if (option == "--border") {
                border_name = value;
                if (value == "reflect101")
                    border = panorama::BorderMode::Reflect101;
                else if (value == "replicate")
                    border = panorama::BorderMode::Replicate;
                else
                    throw std::invalid_argument("Unknown border mode");
            } else
                throw std::invalid_argument("Unknown command-line option");
        }
        const auto kernel = panorama::gaussian_kernel_1d(sigma, radius);
        if (std::filesystem::weakly_canonical(input).parent_path() == std::filesystem::weakly_canonical(output)) {
            throw std::invalid_argument("Output must not be the source image directory");
        }
        const auto start = std::chrono::steady_clock::now();
        const auto rgb = panorama::read_rgb8(input);
        const auto compute_start = std::chrono::steady_clock::now();
        const auto gray = panorama::to_grayscale(rgb);
        const auto blurred = panorama::gaussian_blur(gray, sigma, radius, border);
        const auto gradient = panorama::sobel(gray, border);
        const auto laplace = panorama::laplacian(gray, border);
        const auto compute_stop = std::chrono::steady_clock::now();

        std::filesystem::create_directories(output);
        panorama::write_rgb_png(output / "input.png", rgb);
        panorama::write_rgb_png(output / "gray.png", panorama::display_luminance(gray));
        panorama::write_rgb_png(output / "gaussian.png", panorama::display_luminance(blurred));
        panorama::write_rgb_png(output / "sobel_x.png", panorama::display_signed(gradient.x, absolute_max(gradient.x)));
        panorama::write_rgb_png(output / "sobel_y.png", panorama::display_signed(gradient.y, absolute_max(gradient.y)));
        const auto magnitude_max = panorama::statistics(gradient.magnitude).maximum;
        panorama::write_rgb_png(output / "sobel_magnitude.png",
                                panorama::display_unsigned(gradient.magnitude, magnitude_max));
        panorama::write_rgb_png(output / "sobel_direction.png", panorama::display_direction(gradient, magnitude_max));
        panorama::write_rgb_png(output / "laplacian.png", panorama::display_signed(laplace, absolute_max(laplace)));

        struct Field {
            const char *name;
            const panorama::FloatImage *image;
        };
        const Field fields[] = {{"gray", &gray},
                                {"gaussian", &blurred},
                                {"sobel_x", &gradient.x},
                                {"sobel_y", &gradient.y},
                                {"sobel_magnitude", &gradient.magnitude},
                                {"sobel_direction", &gradient.direction},
                                {"laplacian", &laplace}};
        for (const auto &field : fields)
            panorama::write_pfm(output / (std::string(field.name) + ".pfm"), *field.image);
        std::ofstream metrics(output / "metrics.json");
        metrics << std::setprecision(17) << "{\n  \"input\": " << json_string(input.string())
                << ",\n  \"width\": " << rgb.width << ",\n  \"height\": " << rgb.height
                << ",\n  \"colour_contract\": \"RGB8 sRGB -> linear Rec.709 luminance\""
                << ",\n  \"derivative_source\": \"gray (not implicitly blurred)\""
                << ",\n  \"border\": " << json_string(border_name) << ",\n  \"sigma\": " << sigma
                << ",\n  \"radius\": " << kernel.size() / 2 << ",\n  \"sobel_scale\": 0.125"
                << ",\n  \"compute_milliseconds\": "
                << std::chrono::duration<double, std::milli>(compute_stop - compute_start).count()
                << ",\n  \"pipeline_milliseconds_before_json\": "
                << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count()
                << ",\n  \"fields\": {\n";
        bool first = true;
        for (const auto &field : fields) {
            if (!first)
                metrics << ",\n";
            first = false;
            const auto s = panorama::statistics(*field.image);
            metrics << "    " << json_string(field.name) << ": {\"minimum\": " << s.minimum
                    << ", \"maximum\": " << s.maximum << ", \"mean\": " << s.mean
                    << ", \"standard_deviation\": " << s.standard_deviation << '}';
        }
        metrics << "\n  }\n}\n";
        metrics.flush();
        if (!metrics)
            throw std::runtime_error("Cannot write metrics.json");
        out << "Processed " << rgb.width << 'x' << rgb.height << " -> " << output.string() << '\n';
        return 0;
    } catch (const std::exception &error) {
        err << "panorama_step01: " << error.what() << '\n';
        return 2;
    }
}
