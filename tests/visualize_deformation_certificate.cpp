#include "panorama/codecs.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/local_deformation.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string_view>

namespace {
void require(bool ok, const char *message) { if (!ok) throw std::runtime_error(message); }
// Independent one-dimensional polynomial and bracketed inverse. No production
// field evaluation, derivative, contraction solver or sampling routine is used.
double forward_x(double x, double y) {
    double result = x;
    for (double centre : {.2, .8}) {
        const auto r = std::hypot(x - centre, y - .5) / .1;
        if (r < 1) result += .03 * std::pow(1 - r, 4) * (1 + 4 * r);
    }
    return result;
}
double inverse_x(double target, double y) {
    double low = target - .06, high = target + .06;
    require(forward_x(low, y) <= target && forward_x(high, y) >= target,
            "Independent inverse lost the proven bracket");
    for (int i = 0; i < 80; ++i) {
        const auto middle = (low + high) / 2;
        if (forward_x(middle, y) < target) low = middle; else high = middle;
    }
    return (low + high) / 2;
}
std::string number(double x) { std::ostringstream s; s << std::setprecision(7) << x; return s.str(); }
} // namespace
int main(int argc, char **argv) {
    using namespace panorama;
    namespace fs = std::filesystem;
    try {
        require(argc == 3, "Usage: panorama_visualize_local_certificate REAL_PHOTO NEW_OUTPUT | --check REAL_PHOTO");
        const bool check_only = std::string_view(argv[1]) == "--check";
        const fs::path input = fs::canonical(argv[check_only ? 2 : 1]);
        const fs::path output = check_only ? fs::path{} : fs::weakly_canonical(argv[2]);
        require(check_only || !fs::exists(output), "Certificate control output must be new");
        const auto source_sha = verification::file_sha256(input);
        const auto original = read_rgb8(input, 1'000'000);
        LocalDeformation field;
        field.radius = .1; field.centres = {{.2, .5}, {.8, .5}};
        field.coefficients = {{.03, 0}, {.03, 0}};
        const auto old_bound = 2 * .03 * 2.109375 / .1;
        require(old_bound > 1 && certify_local_deformation(field) && field.lipschitz_bound < 1,
                "Disjoint analytic control did not distinguish the two certificates");
        RgbImage warped{original.width, original.height, std::vector<std::uint8_t>(original.pixels.size())};
        double maximum_error = 0;
        for (std::size_t y = 0; y < original.height; ++y)
            for (std::size_t x = 0; x < original.width; ++x) {
                const auto p = undeform_image_coordinate(&field, original.width, original.height,
                                                         {double(x), double(y)});
                require(bool(p), "Production inverse exhausted a certified map");
                const double ux = (x + .5) / original.width, uy = (y + .5) / original.height,
                             exact_x = inverse_x(ux, uy) * original.width - .5;
                maximum_error = std::max(maximum_error, std::hypot(p->x - exact_x, p->y - y));
                const auto xx = std::size_t(std::clamp(std::llround(p->x), 0LL,
                                                      static_cast<long long>(original.width - 1))),
                           yy = std::size_t(std::clamp(std::llround(p->y), 0LL,
                                                      static_cast<long long>(original.height - 1)));
                for (std::size_t c = 0; c < 3; ++c)
                    warped.pixels[3 * (y * original.width + x) + c] = original.pixels[3 * (yy * original.width + xx) + c];
            }
        const double allowed = 1e-10 * std::max(original.width, original.height) +
                                32 * std::numeric_limits<double>::epsilon() * std::max(original.width, original.height);
        require(maximum_error <= allowed, "Independent bisection found an understated inverse error");
        require(verification::file_sha256(input) == source_sha, "Original photograph changed");
        if (check_only) {
            std::cout << original.width * original.height << " independent inverse checks; max error "
                      << maximum_error << " px; no result files written\n";
            return 0;
        }
        detail::raster::Canvas sheet(1260, 700);
        sheet.rectangle(0, 0, 1260, 100, detail::raster::ink);
        sheet.text(20, 16, "LOCAL GEOMETRY / DISJOINT SUPPORTS / ANALYTIC CONTROL", 3, detail::raster::white);
        sheet.text(20, 66, "NO IMAGE FITTING / SAME RULE FOR EVERY PHOTOGRAPH", 2, detail::raster::white);
        sheet.text(20, 120, "REAL ORIGINAL PHOTO", 2);
        sheet.text(660, 120, "KNOWN ARTIFICIAL WARP", 2);
        sheet.fit(original, 20, 152, 580, 400, true);
        sheet.fit(warped, 660, 152, 580, 400, true);
        sheet.text(20, 576, "OLD GLOBAL SUM " + number(old_bound) + " / COMPONENT MAX " + number(field.lipschitz_bound), 2);
        sheet.text(20, 610, "EVERY PIXEL INVERSE CHECKED BY INDEPENDENT BISECTION", 2);
        sheet.text(20, 644, "NOT INDEPENDENT VIEWS / NOT A PANORAMA / NEAREST RGB DISPLAY", 2);
        fs::create_directories(output);
        sheet.save(output / "geometry-control.png");
        std::ofstream report(output / "verification.json");
        report << std::setprecision(17) << "{\"source_sha256\":\"" << source_sha
               << "\",\"pixels_checked\":" << original.width * original.height
               << ",\"old_sum_bound\":" << old_bound << ",\"component_bound\":" << field.lipschitz_bound
               << ",\"maximum_inverse_pixel_error\":" << maximum_error
               << ",\"allowed_inverse_pixel_error\":" << allowed
               << ",\"independent_bracketed_inverse\":true,\"known_artificial_geometry\":true,"
                  "\"image_fitting_used\":false,\"independent_scene_accuracy\":false,"
                  "\"final_panorama_certified\":false}\n";
        report.close(); require(bool(report), "Cannot write certificate-control report");
        std::cout << original.width * original.height << " independent inverse checks; max error "
                  << maximum_error << " px; output " << output << '\n';
        return 0;
    } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
