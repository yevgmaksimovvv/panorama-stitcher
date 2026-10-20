#include "panorama/codecs.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/guided_matching.hpp"
#include "panorama/match_visualization.hpp"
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
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
} // namespace
int main(int argc, char **argv) {
    namespace fs = std::filesystem;
    try {
        const bool fractional = argc == 4 && std::string_view(argv[3]) == "--fractional";
        require(argc == 3 || fractional,
                "Usage: panorama_verify_guided_refinement COFFEE_PNG OUTPUT_ROOT [--fractional]");
        require(verification::file_sha256(argv[1]) == GUIDED_COFFEE_SHA, "Guided control photo hash changed");
        const auto rgb = read_rgb8(argv[1]);
        const auto image = to_grayscale(rgb);
        std::vector<PhysicalFeature> source, observed;
        for (std::size_t y = 64; y + 64 < rgb.height; y += 64)
            for (std::size_t x = 64; x + 64 < rgb.width; x += 80) {
                source.push_back({double(x), double(y), 1, 1});
                observed.push_back(
                    {double(x) + (fractional ? 3.37 : 3), double(y) - (fractional ? 2.41 : 2.5), 1, 1});
            }
        GuidedConfig config;
        config.maximum_refinement = 4;
        // Deliberately wrong prediction. The true correspondence must come from
        // the image, not from snapping to this estimated translation.
        const Homography estimate{1, 0, 1.25, 0, 1, -1, 0, 0, 1};
        const auto actual = guided_patch_matches(image, image, source, observed, estimate, config);
        auto lattice_config = config;
        lattice_config.continuous_refinement = false;
        const auto lattice = guided_patch_matches(image, image, source, observed, estimate, lattice_config);
        const auto root =
            fs::path(argv[2]) /
            ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(root);
        std::ofstream table(root / "matches.csv");
        table << std::setprecision(17)
              << "query,train,ax,ay,observed_x,observed_y,bx,by,image_distance,known_error_px\n";
        double maximum_error = 0, lattice_maximum_error = 0;
        const double limit = fractional ? 1e-5 : .18;
        for (const auto &m : lattice)
            lattice_maximum_error =
                std::max(lattice_maximum_error,
                         std::hypot(m.points.right.x - m.points.left.x, m.points.right.y - m.points.left.y));
        std::vector<CorrespondenceLine> lines;
        std::size_t good = 0;
        for (const auto &m : actual) {
            const auto p = m.points.left, q = m.points.right;
            const auto original = observed.at(m.right_group);
            const double error = std::hypot(q.x - p.x, q.y - p.y);
            maximum_error = std::max(maximum_error, error);
            good += error <= limit;
            table << m.left_group << ',' << m.right_group << ',' << p.x << ',' << p.y << ',' << original.x
                  << ',' << original.y << ',' << q.x << ',' << q.y << ',' << m.distance << ',' << error
                  << '\n';
            require(m.left_group == m.right_group, "Separated control features were mismatched");
            require(std::abs(q.x - original.x) <= 4 && std::abs(q.y - original.y) <= 4,
                    "Guided search escaped its observed-feature bound");
            require(m.roundtrip >= 0 && m.roundtrip <= config.maximum_roundtrip && m.backward_distance >= 0 &&
                        m.backward_distance <= config.maximum_distance,
                    "Guided match skipped the independent reverse image check");
            lines.push_back({std::size_t(p.x), std::size_t(p.y), std::size_t(std::lround(q.x)),
                             std::size_t(std::lround(q.y)),
                             error <= limit ? LineAssessment::Consistent : LineAssessment::Inconsistent});
        }
        const auto matches = correspondence_image(rgb, rgb, lines);
        using namespace detail::raster;
        Canvas sheet(1680, matches.height + 260);
        sheet.rectangle(0, 0, 1680, 120, ink);
        sheet.text(24, 20, "GUIDED CENTRE SEARCH / REAL PHOTO CONTROL", 3, white);
        sheet.text(24, 70,
                   fractional ? "SAME PHOTO / OFFSET (3.37, -2.41) PX / CONTINUOUS VS 1/8 PX LATTICE"
                              : "SAME PHOTO / OFFSET (3, -2.5) PX / NO INDEPENDENT CAMERA CAPTURES",
                   2, white);
        std::ostringstream accuracy;
        accuracy << std::fixed << std::setprecision(8) << "MAX ERROR PX / LATTICE " << lattice_maximum_error
                 << " / CONTINUOUS " << maximum_error;
        sheet.text(24, 144, accuracy.str(), 2);
        sheet.fit(matches, 24, 178, 1632, matches.height);
        sheet.text(24, matches.height + 218,
                   "WRONG GUIDING TRANSLATION (1.25, -1) PX / IMAGE CONTENT MUST CORRECT IT", 2, muted);
        sheet.save(root / "matches.png");
        for (double bound : {0., .5}) {
            config.maximum_refinement = bound;
            const auto bounded = guided_patch_matches(image, image, source, observed, estimate, config);
            for (const auto &m : bounded) {
                const auto q = observed.at(m.right_group);
                require(std::abs(m.points.right.x - q.x) <= bound &&
                            std::abs(m.points.right.y - q.y) <= bound,
                        "Guided search ignored disabled or reduced displacement bound");
            }
        }
        std::ofstream report(root / "verification.json");
        const bool passed = actual.size() >= 12 && maximum_error <= limit;
        report << std::setprecision(17) << "{\"passed\":" << (passed ? "true" : "false")
               << ",\"real_photo\":true,\"independent_camera_captures\":false,\"proposed_features\":"
               << source.size() << ",\"accepted_matches\":" << actual.size() << ",\"good_matches\":" << good
               << ",\"maximum_known_error_px\":" << maximum_error << ",\"limit_px\":" << limit
               << ",\"wrong_guiding_prediction\":true"
               << ",\"fractional_observed_centres\":" << (fractional ? "true" : "false")
               << ",\"lattice_accepted_matches\":" << lattice.size()
               << ",\"lattice_maximum_known_error_px\":" << lattice_maximum_error << ",\"input_sha256\":\""
               << verification::file_sha256(argv[1]) << "\"}\n";
        table.flush();
        report.flush();
        require(bool(table) && bool(report), "Cannot save guided search control evidence");
        std::cout << root << " accepted=" << actual.size() << " good=" << good
                  << " maximum_error=" << maximum_error << " limit=" << limit
                  << " lattice_max=" << lattice_maximum_error << std::endl;
        require(passed,
                "Guided refinement cannot reach a valid image minimum within its advertised search bound");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
