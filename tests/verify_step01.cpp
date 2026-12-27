#include "evidence.hpp"
#include "fixtures.hpp"
#include "panorama/codecs.hpp"
#include "reference.hpp"
#include "sha256.hpp"
#include "step01_cli.hpp"
#include "step_cli_numbers.hpp"

#include <stb_image_write.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace verification {
namespace {
namespace fs = std::filesystem;
void require(bool condition, const std::string &message) {
    if (!condition)
        throw std::runtime_error(message);
}
template <class F> void expect_failure(F &&action) {
    bool caught = false;
    try {
        action();
    } catch (const std::exception &) {
        caught = true;
    }
    require(caught, "Expected rejection did not occur");
}
struct TemporaryDirectory {
    fs::path path;
    TemporaryDirectory() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        for (int attempt = 0; attempt < 100; ++attempt) {
            auto candidate = fs::temp_directory_path() /
                             ("panorama-cpp-verifier-" + std::to_string(stamp) + "-" + std::to_string(attempt));
            if (fs::create_directory(candidate)) {
                path = std::move(candidate);
                return;
            }
        }
        throw std::runtime_error("Cannot create unique verifier temporary directory");
    }
    TemporaryDirectory(const TemporaryDirectory &) = delete;
    TemporaryDirectory &operator=(const TemporaryDirectory &) = delete;
    ~TemporaryDirectory() {
        if (!path.empty()) {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    }
};
struct Invocation {
    int status;
    std::string out, err;
};
Invocation invoke(const std::vector<std::string> &arguments) {
    std::vector<std::string_view> argv{"panorama_step01"};
    for (const auto &a : arguments)
        argv.push_back(a);
    std::ostringstream out, err;
    const int status = panorama::run_step01(argv, out, err);
    return {status, out.str(), err.str()};
}
void success(const std::vector<std::string> &arguments) {
    const auto result = invoke(arguments);
    require(result.status == 0, "C++ pipeline failed: " + result.err);
}
std::string quoted(std::string_view text) {
    std::string result = "\"";
    constexpr char hex[] = "0123456789abcdef";
    for (unsigned char c : text) {
        if (c == '"' || c == '\\') {
            result += '\\';
            result += static_cast<char>(c);
        } else if (c < 32) {
            result += "\\u00";
            result += hex[c >> 4];
            result += hex[c & 15];
        } else
            result += static_cast<char>(c);
    }
    return result + '"';
}
void write_text(const fs::path &path, std::string_view content) {
    std::ofstream out(path, std::ios::binary);
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    out.flush();
    require(static_cast<bool>(out), "Cannot write verifier output: " + path.string());
}
void write_bytes(const fs::path &path, std::span<const std::uint8_t> bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    out.flush();
    require(static_cast<bool>(out), "Cannot write fixture: " + path.string());
}
void append_be(std::vector<std::uint8_t> &bytes, std::uint32_t v) {
    for (int shift = 24; shift >= 0; shift -= 8)
        bytes.push_back(static_cast<std::uint8_t>(v >> shift));
}
void png_chunk(std::vector<std::uint8_t> &png, std::string_view type, std::span<const std::uint8_t> data) {
    append_be(png, static_cast<std::uint32_t>(data.size()));
    const auto start = png.size();
    png.insert(png.end(), type.begin(), type.end());
    png.insert(png.end(), data.begin(), data.end());
    std::uint32_t crc = 0xffffffff;
    for (std::size_t i = start; i < png.size(); ++i) {
        crc ^= png[i];
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ (0xedb88320U & static_cast<std::uint32_t>(-static_cast<std::int32_t>(crc & 1)));
    }
    append_be(png, ~crc);
}
void write_gray16(const fs::path &path) {
    // Valid 1x1 16-bit grayscale PNG. Stored DEFLATE block, no image library needed.
    std::vector<std::uint8_t> png{137, 80, 78, 71, 13, 10, 26, 10};
    const std::array<std::uint8_t, 13> ihdr{0, 0, 0, 1, 0, 0, 0, 1, 16, 0, 0, 0, 0};
    const std::array<std::uint8_t, 14> idat{0x78, 0x01, 0x01, 0x03, 0x00, 0xfc, 0xff,
                                            0x00, 0x80, 0x00, 0x01, 0x03, 0x00, 0x81};
    png_chunk(png, "IHDR", ihdr);
    png_chunk(png, "IDAT", idat);
    png_chunk(png, "IEND", {});
    write_bytes(path, png);
}

std::size_t check_io(const fs::path &data, const fs::path &output) {
    constexpr auto sigma_error = "Gaussian sigma must be finite and in (0, 1024]";
    const auto number_cases = step_cli_test::check_numbers(
        panorama::run_step01,
        {"panorama_step01", "input/photo.png", "input"},
        "Invalid numeric argument",
        "Output must not be the source image directory",
        {{"--sigma", ".01", "1024", sigma_error},
         {"--radius", "0", "4096"}});
    fs::create_directories(output);
    TemporaryDirectory temporary;
    const auto photo = data / "coffee.png";
    const auto alpha = temporary.path / "alpha.png", sixteen = temporary.path / "sixteen.png";
    const std::array<unsigned char, 4> rgba{255, 0, 0, 100};
    require(stbi_write_png(alpha.string().c_str(), 1, 1, 4, rgba.data(), 4) != 0, "Cannot write alpha test PNG");
    write_gray16(sixteen);
    const std::vector<std::vector<std::string>> failures{
        {photo.string(), (output / "bad-sigma").string(), "--sigma", "0"},
        {photo.string(), (output / "bad-nan").string(), "--sigma", "nan"},
        {photo.string(), (output / "bad-inf").string(), "--sigma", "inf"},
        {photo.string(), (output / "bad-radius").string(), "--radius", "-1"},
        {photo.string(), (output / "bad-border").string(), "--border", "bogus"},
        {photo.string(), (output / "bad-option").string(), "--wrong", "1"},
        {photo.string(), (output / "missing-value").string(), "--sigma"},
        {photo.string(), data.string()},
        {(temporary.path / "not-existing.png").string(), (output / "bad-input").string()},
        {alpha.string(), (output / "bad-alpha").string()},
        {sixteen.string(), (output / "bad-sixteen").string()}};
    for (const auto &arguments : failures) {
        const auto result = invoke(arguments);
        require(result.status == 2 && result.err.starts_with("panorama_step01:"),
                "Input not clearly rejected: " + result.err);
    }
    const auto help = invoke({"--help"}), missing = invoke({});
    require(help.status == 0 && help.out.starts_with("Usage:"), "CLI help failed");
    require(missing.status == 2 && missing.out.starts_with("Usage:"), "CLI missing-arguments contract failed");
    const auto rgb = panorama::read_rgb8(photo);
    const auto jpeg = temporary.path / "photo.jpg";
    require(stbi_write_jpg(jpeg.string().c_str(), static_cast<int>(rgb.width), static_cast<int>(rgb.height), 3,
                           rgb.pixels.data(), 95) != 0,
            "Cannot write JPEG smoke-test image");
    success({jpeg.string(), (output / "jpeg-smoke").string()});
    const auto jpeg_result = reference::read_pfm(output / "jpeg-smoke" / "gray.pfm");
    require(jpeg_result.width == rgb.width && jpeg_result.height == rgb.height, "JPEG dimensions changed");
    return number_cases + failures.size() + 3;
}

void pfm_self_test() {
    TemporaryDirectory temporary;
    for (bool little : {false, true}) {
        std::string header = std::string("Pf\n2 2\n") + (little ? "-1.0\n" : "1.0\n");
        std::vector<std::uint8_t> bytes(header.begin(), header.end());
        for (float value : {3.0F, 4.0F, -1.0F, 2.0F}) {
            auto bits = std::bit_cast<std::uint32_t>(value);
            if (little)
                for (int shift = 0; shift < 32; shift += 8)
                    bytes.push_back(static_cast<std::uint8_t>(bits >> shift));
            else
                append_be(bytes, bits);
        }
        const auto path = temporary.path / "endianness.pfm";
        write_bytes(path, bytes);
        require(reference::read_pfm(path).pixels == std::vector<float>{-1, 2, 3, 4},
                "Independent PFM reader lost sign/endianness/orientation");
        bytes.pop_back();
        write_bytes(path, bytes);
        expect_failure([&] { (void)reference::read_pfm(path); });
    }
    const auto path = temporary.path / "invalid.pfm";
    for (std::string_view content : {"PF\n1 1\n-1\n", "Pf\n0 2\n-1\n", "Pf\n1 1\n0\n", "Pf\n-1 2\n-1\n"}) {
        write_text(path, content);
        expect_failure([&] { (void)reference::read_pfm(path); });
    }
    // Non-finite input and malformed dimensions must not silently pass the comparator.
    const reference::Plane zero{1, 1, {0}}, nan{1, 1, {std::numeric_limits<float>::quiet_NaN()}}, wide{2, 1, {0, 0}};
    expect_failure([&] { (void)reference::maximum_error(nan, zero); });
    expect_failure([&] { (void)reference::maximum_error(wide, zero); });
}

void synthetic_self_test() {
    TemporaryDirectory temporary;
    for (auto [w, h] : {std::pair{1U, 1U}, {1U, 7U}, {7U, 1U}, {2U, 3U}, {9U, 7U}}) {
        panorama::RgbImage input{w, h, std::vector<std::uint8_t>(3 * w * h)};
        for (std::size_t i = 0; i < input.pixels.size(); ++i)
            input.pixels[i] = static_cast<std::uint8_t>((i * 73 + 19) % 256);
        const auto source = temporary.path / "source.png", output = temporary.path / "results";
        panorama::write_rgb_png(source, input);
        for (auto border : {reference::Border::Reflect101, reference::Border::Replicate}) {
            const auto name = border == reference::Border::Reflect101 ? "reflect101" : "replicate";
            success({source.string(), output.string(), "--border", name});
            const auto expected = reference::calculate(input.pixels, w, h, 1.6, 5, border);
            for (std::size_t field = 0; field < expected.size(); ++field) {
                const auto actual = reference::read_pfm(output / (std::string(reference::names[field]) + ".pfm"));
                const auto error =
                    reference::maximum_error(actual, expected[field], field == 5 ? &expected[4] : nullptr);
                require(error <= (field == 5 ? reference::angle_tolerance : reference::field_tolerance),
                        "Synthetic independent reference mismatch");
            }
        }
    }
}

struct Case {
    std::string photo, border;
    std::size_t width, height;
    std::array<double, 7> errors{};
    double pipeline_ms;
};

Case compare_case(const fs::path &data, const fs::path &output, const Fixture &fixture, reference::Border border) {
    const std::string photo = fs::path(fixture.name).stem().string();
    const std::string mode = border == reference::Border::Reflect101 ? "reflect101" : "replicate";
    const auto source = data / fixture.name, folder = output / mode / photo;
    const auto start = std::chrono::steady_clock::now();
    success({source.string(), folder.string(), "--sigma", "1.6", "--border", mode});
    const double elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    const auto input = panorama::read_rgb8(source), decoded = panorama::read_rgb8(folder / "input.png");
    require(decoded.width == input.width && decoded.height == input.height && decoded.pixels == input.pixels,
            "Input PNG round-trip changed the decoded photograph");
    const auto expected = reference::calculate(input.pixels, input.width, input.height, 1.6, 5, border);
    Case result{std::string(fixture.name), mode, input.width, input.height, {}, elapsed};
    reference::Plane gaussian;
    for (std::size_t field = 0; field < expected.size(); ++field) {
        const auto actual = reference::read_pfm(folder / (std::string(reference::names[field]) + ".pfm"));
        const auto error = reference::maximum_error(actual, expected[field], field == 5 ? &expected[4] : nullptr);
        const auto tolerance = field == 5 ? reference::angle_tolerance : reference::field_tolerance;
        require(error <= tolerance,
                photo + "/" + mode + "/" + std::string(reference::names[field]) + ": error " + std::to_string(error));
        result.errors[field] = error;
        if (field == 1)
            gaussian = actual;
        if (field == 6) {
            const auto [lo, hi] = std::minmax_element(actual.pixels.begin(), actual.pixels.end());
            require(*lo < 0 && *hi > 0, "Signed Laplacian response was lost");
        }
    }
    if (border == reference::Border::Reflect101)
        render_photo(output, photo, gaussian, expected[1], result.errors[1]);
    std::cout << photo << " / " << mode << ": 7 complete fields passed\n";
    return result;
}

void verify(const fs::path &data, const fs::path &output, const fs::path &executable) {
    fs::create_directories(output);
    write_text(output / "verification.json", "{\"status\":\"running\",\"implementation\":\"C++20\"}\n");
    hash_self_test();
    for (const auto &fixture : fixtures)
        require(file_sha256(data / fixture.name) == fixture.sha256,
                "Photo SHA-256 mismatch: " + std::string(fixture.name));
    std::vector<Case> cases;
    for (auto border : {reference::Border::Reflect101, reference::Border::Replicate})
        for (const auto &fixture : fixtures)
            cases.push_back(compare_case(data, output, fixture, border));
    const auto io_cases = check_io(data, output / "io-checks");
    double maximum = 0, angle_maximum = 0;
    for (const auto &c : cases)
        for (std::size_t i = 0; i < c.errors.size(); ++i) {
            if (i == 5)
                angle_maximum = std::max(angle_maximum, c.errors[i]);
            else
                maximum = std::max(maximum, c.errors[i]);
        }
    std::vector<std::string> photos;
    for (const auto &fixture : fixtures)
        photos.push_back(fs::path(fixture.name).stem().string());
    render_overview(output, photos, maximum);
    std::ostringstream report;
    report << std::setprecision(17) << "{\n  \"status\": \"passed\",\n  \"implementation\": \"C++20\",\n"
           << "  \"oracle\": \"independent dense 2-D C++ reference; own padding and colour conversion\",\n"
           << "  \"renderer\": \"C++ RGB canvas and built-in bitmap font; stb PNG codec only\",\n"
           << "  \"compiler\": " << quoted(PANORAMA_VERIFIER_COMPILER) << ",\n"
           << "  \"reference_accumulator_mantissa_bits\": " << std::numeric_limits<long double>::digits << ",\n"
           << "  \"verification_executable_sha256\": " << quoted(file_sha256(executable)) << ",\n"
           << "  \"ordinary_field_absolute_tolerance\": " << reference::field_tolerance << ",\n"
           << "  \"direction_circular_tolerance_radians\": " << reference::angle_tolerance << ",\n"
           << "  \"real_photo_border_cases\": " << cases.size() << ",\n  \"fields_compared\": " << cases.size() * 7
           << ",\n"
           << "  \"io_cli_cases\": " << io_cases << ",\n  \"maximum_ordinary_field_error\": " << maximum << ",\n"
           << "  \"maximum_direction_circular_error\": " << angle_maximum << ",\n  \"cases\": [\n";
    bool first = true;
    for (const auto &c : cases) {
        if (!first)
            report << ",\n";
        first = false;
        report << "    {\"photo\": " << quoted(c.photo) << ", \"border\": " << quoted(c.border) << ", \"dimensions\": ["
               << c.width << ", " << c.height << "], \"pipeline_milliseconds\": " << c.pipeline_ms
               << ", \"maximum_absolute_errors\": {";
        for (std::size_t i = 0; i < c.errors.size(); ++i) {
            if (i)
                report << ", ";
            report << quoted(reference::names[i]) << ": " << c.errors[i];
        }
        report << "}}";
    }
    report << "\n  ],\n  \"source_manifest\": " << fixture_manifest << "}\n";
    write_text(output / "verification.json", report.str());
    std::cout << "C++ verification PASSED: " << cases.size() * 7 << " fields, " << io_cases
              << " IO/CLI cases, maximum error " << std::scientific << maximum << "; results: " << output.string()
              << '\n';
}
} // namespace
} // namespace verification

int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
            reference::self_test();
            verification::hash_self_test();
            verification::evidence_self_test();
            verification::pfm_self_test();
            verification::synthetic_self_test();
            std::cout << "Oracle, SHA-256, PFM, renderer, injected-error and 70 synthetic field comparisons passed\n";
            return 0;
        }
        std::filesystem::path data, output;
        bool io_only = false;
        for (int i = 1; i < argc; ++i) {
            const std::string_view option = argv[i];
            if (option == "--io-test") {
                io_only = true;
                continue;
            }
            if (i + 1 >= argc)
                throw std::invalid_argument("Missing verifier option value");
            const std::filesystem::path value = argv[++i];
            if (option == "--data")
                data = value;
            else if (option == "--output")
                output = value;
            else
                throw std::invalid_argument("Unknown verifier option");
        }
        if (data.empty() || output.empty())
            throw std::invalid_argument(
                "Usage: panorama_verify_step01 --data DATA_DIR --output RESULT_DIR [--io-test] | --self-test");
        data = std::filesystem::canonical(data);
        output = std::filesystem::absolute(output).lexically_normal();
        // Protect fixtures from a mistaken verifier output path as well as the production CLI.
        const auto relative = std::filesystem::weakly_canonical(output).lexically_relative(data);
        if (relative.empty() || *relative.begin() != "..")
            throw std::invalid_argument("Verifier output must be outside the fixture directory");
        if (io_only)
            std::cout << verification::check_io(data, output) << " C++ IO/CLI checks passed\n";
        else
            verification::verify(data, output, std::filesystem::canonical(argv[0]));
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "panorama_verify_step01: " << error.what() << '\n';
        return 1;
    }
}
