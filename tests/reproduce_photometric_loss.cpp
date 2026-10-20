#include "evidence.hpp"
#include "panorama/codecs.hpp"
#include "panorama/composition.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using namespace panorama;
namespace fs = std::filesystem;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
RgbImage crop(const RgbImage &image, std::size_t offset, double contrast) {
    RgbImage result{480, image.height, std::vector<std::uint8_t>(480 * image.height * 3)};
    for (std::size_t y = 0; y < image.height; ++y)
        for (std::size_t x = 0; x < 480; ++x)
            for (std::size_t c = 0; c < 3; ++c) {
                const auto raw = image.pixels[3 * (y * image.width + x + offset) + c];
                result.pixels[3 * (y * 480 + x) + c] = static_cast<std::uint8_t>(
                    std::lround(255 * linear_to_srgb(.24 + contrast * (srgb_to_linear(raw / 255.) - .24))));
            }
    return result;
}
RgbImage joined(const RgbImage &a, const RgbImage &b) {
    RgbImage result{a.width + b.width + 16, std::max(a.height, b.height),
                    std::vector<std::uint8_t>((a.width + b.width + 16) * std::max(a.height, b.height) * 3, 25)};
    for (const auto [input, offset] : {std::pair{&a, std::size_t(0)}, std::pair{&b, a.width + 16}})
        for (std::size_t y = 0; y < input->height; ++y)
            std::copy_n(input->pixels.begin() + 3 * y * input->width, 3 * input->width,
                        result.pixels.begin() + 3 * (y * result.width + offset));
    return result;
}
double mse(const RgbImage &actual, const RgbImage &clean, std::size_t begin, std::size_t end) {
    require(actual.width == clean.width && actual.height == clean.height && begin < end && end <= clean.width,
            "MSE domain differs from the explicit clean canvas");
    long double squared = 0;
    for (std::size_t y = 0; y < clean.height; ++y)
        for (std::size_t x = begin; x < end; ++x)
            for (std::size_t c = 0; c < 3; ++c) {
                const long double delta = (int(actual.pixels[3 * (y * clean.width + x) + c]) -
                                           int(clean.pixels[3 * (y * clean.width + x) + c])) /
                                          255.L;
                squared += delta * delta;
            }
    return double(squared / (3 * (end - begin) * clean.height));
}
void parameters(std::ostream &out, const PairComposition &p) {
    out << "{\"gain\":[" << p.gain[0] << ',' << p.gain[1] << ',' << p.gain[2] << "],\"bias\":[" << p.bias[0] << ','
        << p.bias[1] << ',' << p.bias[2] << "]}";
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 3, "Usage: panorama_reproduce_photometric_loss COFFEE.png NEW_OUTPUT_DIR");
        const fs::path root = argv[2];
        require(!fs::exists(root) || (fs::is_directory(root) && fs::is_empty(root)),
                "Photometric probe output must be new or empty");
        const auto clean = read_rgb8(argv[1]);
        require(clean.width == 600 && clean.height == 400,
                "This controlled reproduction needs the 600x400 coffee fixture");
        const auto good = crop(clean, 0, 1), weak = crop(clean, 120, .03);
        const Homography forward{1, 0, -120, 0, 1, 0, 0, 0, 1}, backward{1, 0, 120, 0, 1, 0, 0, 0, 1};
        // Deliberately supplied geometry isolates photometry. This is NOT an alignment test.
        CompositionConfig legacy;
        legacy.adaptive_photometry = false; // this executable deliberately reproduces the old defect
        const auto direct = compose_pair(good, weak, forward, legacy),
                   reverse = compose_pair(weak, good, backward, legacy);
        for (const auto *p : {&direct, &reverse})
            require(p->panorama.width == 600 && p->panorama.height == 400 && p->covered_pixels == 240000 &&
                        p->overlap_pixels == 144000 && p->source_only == 48000 && p->target_only == 48000,
                    "Exact supplied translation lost coverage or changed the expected canvas");
        require(direct.origin_x == -120 && reverse.origin_x == 0 && direct.origin_y == 0 && reverse.origin_y == 0,
                "Input reversal was compared in inconsistent canvas coordinates");
        const double good_unique = mse(direct.panorama, clean, 0, 120), overlap = mse(direct.panorama, clean, 120, 480),
                     reverse_unique = mse(reverse.panorama, clean, 0, 120),
                     reverse_overlap = mse(reverse.panorama, clean, 120, 480);
        require(good_unique > .005 && overlap > .005,
                "The known photometric loss no longer reproduces; turn this probe into a non-regression check");
        fs::create_directories(root);
        write_rgb_png(root / "clean-reference.png", clean);
        write_rgb_png(root / "good-source.png", good);
        write_rgb_png(root / "weak-target.png", weak);
        write_rgb_png(root / "good-source-weak-target.png", direct.panorama);
        write_rgb_png(root / "weak-source-good-target.png", reverse.panorama);
        write_rgb_png(root / "input-orders.png", joined(direct.panorama, reverse.panorama));
        write_rgb_png(root / "inputs.png", joined(good, weak));
        const std::vector<verification::MatchEvidencePanel> panels{
            {"CLEAN REFERENCE / EVALUATION ONLY", root / "clean-reference.png"},
            {"LEFT: GOOD SOURCE - WEAK TARGET / RIGHT: REVERSED INPUTS / SAME PHYSICAL CANVAS",
             root / "input-orders.png"}};
        verification::render_region_sheet(root / "photometric-loss.png", panels,
                                          "KNOWN PHOTOMETRIC DEFECT / BOTH INPUT ORDERS",
                                          "EXACT SUPPLIED TRANSLATION / NO ALIGNMENT ERROR / NO TRAINING",
                                          "THIS REPRODUCES A DEFECT, NOT A QUALITY PASS. FULL COVERAGE IS RETAINED.");
        std::ofstream report(root / "reproduction.json");
        report << std::setprecision(17)
               << "{\"status\":\"reproduced_known_defect\",\"fixed\":false,\"implementation\":\"C++20\","
                  "\"known_geometry_supplied_to_isolate_photometry\":true,\"automatic_alignment_test\":false,"
                  "\"training_run\":false,\"coverage_each\":240000,\"input_contrast\":0.03,"
                  "\"mse_units\":\"squared sRGB8 difference after division by 255\",\"mse_good_unique\":"
               << good_unique << ",\"mse_overlap\":" << overlap << ",\"mse_reversed_good_unique\":" << reverse_unique
               << ",\"mse_reversed_overlap\":" << reverse_overlap << ",\"direct\":";
        parameters(report, direct);
        report << ",\"reversed\":";
        parameters(report, reverse);
        report << "}\n";
        report.flush();
        require(bool(report), "Cannot save photometric defect evidence");
        std::cout << "Known defect reproduced, NOT fixed. Good unique MSE=" << good_unique
                  << ", overlap MSE=" << overlap << "; reversed order " << reverse_unique << ", " << reverse_overlap
                  << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "Photometric defect reproduction: " << error.what() << '\n';
        return 1;
    }
}
