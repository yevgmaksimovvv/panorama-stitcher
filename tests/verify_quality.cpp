#include "evidence.hpp"
#include "fixtures.hpp"
#include "panorama/codecs.hpp"
#include "panorama/filters.hpp"
#include "panorama/quality.hpp"
#include "reference_quality.hpp"
#include "sha256.hpp"
#include "step02_cli.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
namespace fs = std::filesystem;
void require(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}
double mean(const reference::Plane &field) {
    return std::accumulate(field.pixels.begin(), field.pixels.end(), 0.0) / static_cast<double>(field.pixels.size());
}
double supported_focus(const reference::QualityFields &fields) {
    double sum = 0;
    std::size_t count = 0;
    for (std::size_t i = 0; i < fields[4].pixels.size(); ++i)
        if (fields[5].pixels[i] > 0) {
            sum += fields[4].pixels[i];
            ++count;
        }
    return count ? sum / static_cast<double>(count) : 0;
}
void process(const fs::path &input, const fs::path &output) {
    const std::array<std::string, 3> args{"panorama_step02", input.string(), output.string()};
    const std::array<std::string_view, 3> argv{args[0], args[1], args[2]};
    std::ostringstream out, err;
    const int status = panorama::run_step02(argv, out, err);
    require(status == 0, "Quality pipeline failed: " + err.str());
}
// Reproducible Box-Muller perturbations; seed and linear-light scale are recorded below.
double uniform(std::uint32_t &state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return (static_cast<double>(state) + 0.5) / 4294967296.0;
}
panorama::RgbImage variant(const panorama::RgbImage &input, std::string_view mode) {
    if (mode == "original")
        return input;
    if (mode == "mixed") {
        auto result = input;
        const auto blurred = variant(input, "blur"), dark = variant(input, "dark");
        for (std::size_t y = 0; y < input.height; ++y)
            for (std::size_t x = input.width / 3; x < input.width; ++x) {
                const auto &source = x < 2 * input.width / 3 ? blurred : dark;
                for (std::size_t c = 0; c < 3; ++c)
                    result.pixels[3 * (y * input.width + x) + c] = source.pixels[3 * (y * input.width + x) + c];
            }
        return result;
    }
    auto result = input;
    std::uint32_t seed = 0x51a7c0de;
    for (std::size_t channel = 0; channel < 3; ++channel) {
        panorama::FloatImage linear(input.width, input.height);
        for (std::size_t i = 0; i < linear.pixels().size(); ++i)
            linear.pixels()[i] = static_cast<float>(panorama::srgb_to_linear(input.pixels[3 * i + channel] / 255.0));
        if (mode == "blur")
            linear = panorama::gaussian_blur(linear, 3.0);
        for (std::size_t i = 0; i < linear.pixels().size(); ++i) {
            double value = linear.pixels()[i];
            if (mode == "dark")
                value *= 0.03;
            else if (mode == "bright")
                value *= 4;
            else if (mode == "noise") {
                const double u1 = uniform(seed), u2 = uniform(seed);
                value += 0.03 * std::sqrt(-2 * std::log(u1)) * std::cos(2 * std::numbers::pi * u2);
            }
            const auto code = panorama::linear_to_srgb(std::clamp(value, 0.0, 1.0));
            result.pixels[3 * i + channel] = static_cast<std::uint8_t>(std::lround(code * 255));
        }
    }
    return result;
}
reference::QualityFields load(const fs::path &folder) {
    reference::QualityFields result;
    for (std::size_t i = 0; i < result.size(); ++i)
        result[i] = reference::read_pfm(folder / (std::string(panorama::quality_names[i]) + ".pfm"));
    return result;
}
struct Result {
    std::string photo, mode;
    std::array<double, 10> errors{};
    std::array<double, 10> means{};
    double focus = 0;
};
Result verify_case(const panorama::RgbImage &input, const fs::path &path, const fs::path &output, std::string photo,
                   std::string mode) {
    process(path, output);
    const auto actual = load(output);
    const auto expected = reference::quality(input.pixels, input.width, input.height);
    Result result{std::move(photo), std::move(mode)};
    for (std::size_t i = 0; i < actual.size(); ++i) {
        result.errors[i] = reference::maximum_error(actual[i], expected[i]);
        const double tolerance = i == 4 ? 1e-4 : (i == 5 ? 0 : 2e-6);
        require(result.errors[i] <= tolerance, result.photo + "/" + result.mode + "/" +
                                                   std::string(panorama::quality_names[i]) +
                                                   " oracle mismatch: " + std::to_string(result.errors[i]));
        result.means[i] = mean(actual[i]);
    }
    const auto roundtrip = panorama::read_rgb8(output / "input.png");
    require(roundtrip.width == input.width && roundtrip.height == input.height && roundtrip.pixels == input.pixels,
            "Quality input PNG changed pixels");
    result.focus = supported_focus(actual);
    std::cout << result.photo << " / " << result.mode << ": 10 complete fields passed\n";
    return result;
}
void check_degradations(const std::array<Result, 6> &cases) {
    const auto &original = cases[0];
    const auto &blur = cases[1];
    const auto &dark = cases[2];
    const auto &bright = cases[3];
    const auto &noise = cases[4];
    require(blur.means[3] < original.means[3] * 0.35, original.photo + ": blur failed Laplacian-variance reduction");
    require(blur.means[9] < original.means[9] * 0.65, original.photo + ": blur failed HF-residual reduction");
    require(dark.means[0] < original.means[0] * 0.12, original.photo + ": darkened mean did not decrease");
    require(dark.means[6] > original.means[6] + 0.01, original.photo + ": dark fraction did not increase");
    require(bright.means[7] > original.means[7] + 0.01, original.photo + ": white fraction did not increase");
    require(noise.means[9] > original.means[9] + 0.003, original.photo + ": noise residual did not increase");
}
struct LocalCheck {
    std::string photo;
    double blur_ratio, unchanged_error, dark_delta;
};
LocalCheck check_local(const fs::path &root, std::string photo) {
    const auto original = load(root / "original"), mixed = load(root / "mixed");
    const auto w = original[0].width, h = original[0].height;
    double before = 0, after = 0, unchanged = 0, dark_before = 0, dark_after = 0;
    std::size_t dark_count = 0;
    for (std::size_t y = 0; y < h; ++y)
        for (std::size_t x = 0; x < w; ++x) {
            const auto i = y * w + x;
            if (x + 11 < w / 3)
                for (std::size_t f = 0; f < original.size(); ++f)
                    unchanged =
                        std::max(unchanged, std::abs(static_cast<double>(original[f].pixels[i]) - mixed[f].pixels[i]));
            if (x > w / 3 + 11 && x + 11 < 2 * w / 3) {
                before += original[3].pixels[i];
                after += mixed[3].pixels[i];
            }
            if (x > 2 * w / 3 + 11) {
                dark_before += original[6].pixels[i];
                dark_after += mixed[6].pixels[i];
                ++dark_count;
            }
        }
    require(before > 0 && after < before * 0.35, photo + ": local blur was not detected inside the altered stripe");
    require(unchanged <= 2e-6, photo + ": unchanged region was affected by a distant degradation");
    require(dark_count > 0 && dark_after > dark_before, photo + ": local dark fraction did not rise");
    return {std::move(photo), after / before, unchanged, (dark_after - dark_before) / static_cast<double>(dark_count)};
}
void run(const fs::path &data, const fs::path &output, const fs::path &executable) {
    fs::create_directories(output);
    {
        std::ofstream running(output / "verification.json");
        running << "{\"status\":\"running\",\"stage\":2}\n";
    }
    reference::quality_self_test();
    verification::hash_self_test();
    verification::evidence_self_test();
    std::vector<Result> all;
    std::vector<LocalCheck> local_checks;
    std::vector<verification::QualityEvidenceRow> overview;
    constexpr std::array<std::string_view, 6> modes{"original", "blur", "dark", "bright", "noise", "mixed"};
    constexpr std::array<std::string_view, 6> captions{"ORIGINAL",    "BLUR SIGMA 3", "EXPOSURE X0.03",
                                                       "EXPOSURE X4", "NOISE SD0.03", "LOCAL: ORIGINAL / BLUR / DARK"};
    for (const auto &fixture : verification::fixtures) {
        require(verification::file_sha256(data / fixture.name) == fixture.sha256, "Photo checksum changed");
        const auto photo = fs::path(fixture.name).stem().string();
        const auto source = panorama::read_rgb8(data / fixture.name);
        std::array<Result, 6> cases;
        std::vector<verification::QualityEvidenceRow> rows;
        for (std::size_t i = 0; i < modes.size(); ++i) {
            const auto image = variant(source, modes[i]);
            const auto folder = output / photo / modes[i];
            const auto input_folder = output / "controlled-inputs" / photo;
            fs::create_directories(input_folder);
            const auto path = input_folder / (std::string(modes[i]) + ".png");
            panorama::write_rgb_png(path, image);
            cases[i] = verify_case(image, path, folder, photo, std::string(modes[i]));
            all.push_back(cases[i]);
            rows.push_back({photo + " / " + std::string(captions[i]), folder, cases[i].focus, cases[i].means[9]});
        }
        check_degradations(cases);
        local_checks.push_back(check_local(output / photo, photo));
        overview.push_back(rows[0]);
        verification::render_quality_sheet(output / (photo + "-experiments.png"), rows,
                                           "STAGE 02 / CONTROLLED PHOTO DEGRADATIONS");
        const std::array local_rows{rows.front(), rows.back()};
        verification::render_quality_sheet(output / (photo + "-local.png"), local_rows,
                                           "STAGE 02 / LOCAL DEGRADATION CONTROL");
    }
    verification::render_quality_sheet(output / "quality-overview.png", overview,
                                       "STAGE 02 / LOCAL QUALITY DIAGNOSTICS");
    std::ofstream report(output / "verification.json");
    report << std::setprecision(17)
           << "{\n  \"status\": \"passed\",\n  \"stage\": 2,\n  \"implementation\": \"C++20\",\n"
           << "  \"oracle\": \"independent sliding-window moments and dense filter reference; no production quality "
              "calls\",\n"
           << "  \"photo_variant_cases\": " << all.size() << ",\n  \"fields_compared\": " << all.size() * 10 << ",\n"
           << "  \"ordinary_absolute_tolerance\": 2e-6,\n  \"normalized_focus_absolute_tolerance\": 1e-4,\n"
           << "  \"validity_mask_tolerance\": 0,\n  \"degradation_assertions\": " << verification::fixtures.size() * 9
           << ",\n"
           << "  \"window_radius\": 7,\n  \"noise_seed_hex\": \"51a7c0de\",\n  \"noise_sigma_linear_rgb\": 0.03,\n"
           << "  \"verification_executable_sha256\": \"" << verification::file_sha256(executable) << "\",\n"
           << "  \"limitations\": \"Controlled perturbations of three photographs, not held-out scene validation. "
              "Focus is content/noise dependent. Unsupported focus is unknown, not zero quality. No stitch reliability "
              "score.\",\n"
           << "  \"cases\": [\n";
    for (std::size_t n = 0; n < all.size(); ++n) {
        const auto &c = all[n];
        report << (n ? ",\n" : "") << "    {\"photo\": \"" << c.photo << "\", \"variant\": \"" << c.mode
               << "\", \"mean_supported_focus\": " << c.focus << ", \"fields\": {";
        for (std::size_t i = 0; i < c.errors.size(); ++i)
            report << (i ? ", " : "") << '"' << panorama::quality_names[i]
                   << "\": {\"maximum_absolute_error\": " << c.errors[i] << ", \"mean\": " << c.means[i] << '}';
        report << "}}";
    }
    report << "\n  ],\n  \"local_checks\": [\n";
    for (std::size_t i = 0; i < local_checks.size(); ++i) {
        const auto &c = local_checks[i];
        report << (i ? ",\n" : "") << "    {\"photo\": \"" << c.photo
               << "\", \"blurred_stripe_laplacian_variance_ratio\": " << c.blur_ratio
               << ", \"unaltered_stripe_maximum_absolute_error\": " << c.unchanged_error
               << ", \"dark_stripe_shadow_fraction_increase\": " << c.dark_delta << '}';
    }
    report << "\n  ],\n  \"source_manifest\": " << verification::fixture_manifest << "}\n";
    report.flush();
    require(static_cast<bool>(report), "Cannot write stage 02 verification report");
    std::cout << "Stage 02 PASSED: " << all.size() * 10 << " fields, " << verification::fixtures.size() * 9
              << " controlled degradation assertions\n";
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
            throw std::invalid_argument("Usage: panorama_verify_step02 --data DATA_DIR --output RESULT_DIR");
        data = fs::canonical(data);
        output = fs::weakly_canonical(fs::absolute(output));
        const auto relative = output.lexically_relative(data);
        if (relative.empty() || *relative.begin() != "..")
            throw std::invalid_argument("Quality verifier output must be outside fixture directory");
        run(data, output, fs::canonical(argv[0]));
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "panorama_verify_step02: " << e.what() << '\n';
        return 1;
    }
}
