#include "panorama/radiometry.hpp"
#include "panorama/codecs.hpp"
#include "sha256.hpp"
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {
using namespace panorama;
namespace fs = std::filesystem;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
double quantized(double value) {
    const auto code = std::lround(255 * linear_to_srgb(.24 + .03 * (value - .24)));
    return srgb_to_linear(code / 255.);
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 3, "Usage: radiometric_photo_tests COFFEE.png OUTPUT");
        require(verification::file_sha256(argv[1]) == RADIOMETRY_COFFEE_SHA,
                "The real-photo fixture differs from the pinned manifest");
        const auto photo = read_rgb8(argv[1]);
        require(photo.width == 600 && photo.height == 400, "Unexpected coffee fixture dimensions");
        const auto run =
            fs::path(argv[2]) / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(run);
        std::ofstream report(run / "verification.json"), csv(run / "all-observations.csv");
        report << std::setprecision(17)
               << "{\"status\":\"passed_prototype_component\",\"integrated_into_composition\":false,"
                  "\"known_geometry_supplied\":true,\"automatic_alignment_test\":false,\"training_run\":false,"
                  "\"holdout\":\"disjoint 32px image cells, not independent statistical observations\",\"channels\":[";
        csv << std::setprecision(17) << "channel,x,y,validation,source,target,source_error,target_error\n";
        for (std::size_t c = 0; c < 3; ++c) {
            std::vector<radiometry::Sample> points;
            for (std::size_t y = 0; y < 400; y += 4)
                for (std::size_t x = 120; x < 480; x += 4) {
                    const auto value = srgb_to_linear(photo.pixels[3 * (y * 600 + x) + c] / 255.);
                    points.push_back({value, quantized(value), (x / 32 + y / 32) % 4 == 0});
                }
            const auto fit = radiometry::fit_relation(points);
            require(fit.supported, "Controlled real-photo relation was not supported by held-out image cells");
            require(fit.gain > .02 && fit.gain < .04 && fit.validation_median_source > .005,
                    "The low-contrast relation was clamped or inverse quantization error was hidden");
            auto reversed = points;
            for (auto &s : reversed)
                std::swap(s.source, s.target);
            const auto inverse = radiometry::fit_relation(reversed);
            require(inverse.supported && std::abs(fit.gain * inverse.gain - 1) < 1e-12 &&
                        std::abs(fit.bias * inverse.gain + inverse.bias) < 1e-12,
                    "Canonical real-photo fit changed when the inputs were reversed");
            std::size_t i = 0;
            for (std::size_t y = 0; y < 400; y += 4)
                for (std::size_t x = 120; x < 480; x += 4, ++i) {
                    const auto &p = points[i];
                    csv << c << ',' << x << ',' << y << ',' << p.validation << ',' << p.source << ',' << p.target << ','
                        << fit.source_residuals[i] << ',' << fit.target_residuals[i] << '\n';
                }
            report << (c ? "," : "") << "{\"gain\":" << fit.gain << ",\"bias\":" << fit.bias
                   << ",\"training\":" << fit.training << ",\"validation\":" << fit.validation
                   << ",\"validation_correlation\":" << fit.validation_correlation
                   << ",\"inverse_validation_median\":" << fit.validation_median_source
                   << ",\"inverse_validation_p95\":" << fit.validation_p95_source
                   << ",\"training_residual_scale\":" << fit.training_residual_scale
                   << ",\"validation_median_limit\":" << fit.validation_median_limit
                   << ",\"validation_p95_limit\":" << fit.validation_p95_limit << '}';
        }
        report << "]}\n";
        report.flush();
        csv.flush();
        require(bool(report) && bool(csv), "Cannot save radiometric prototype evidence");
        std::cout << "Real-photo prototype: all three channels, held-out cells and reciprocal input orders passed. "
                     "All observations retained. NOT a compositor repair yet. "
                  << run << '\n';
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
