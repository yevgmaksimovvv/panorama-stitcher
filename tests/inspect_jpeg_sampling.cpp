#include "panorama/codecs.hpp"
#include "panorama/native_image_geometry.hpp"
#include "panorama/native_image_geometry_io.hpp"
#include <stb_image_write.h>
#include <filesystem>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
using namespace panorama;
int main(int argc, char **argv) {
    namespace fs = std::filesystem;
    try {
        if (argc != 3 && argc != 4) throw std::invalid_argument("Expected real-photo directory and NEW evidence output [--gaussian-grid|--harris-gaussian|--harris-gaussian-shifted|--harris-only]");
        auto profile = argc == 4 ? std::string_view(argv[3]) : std::string_view{};
        const bool test_run = profile == "--test-harris-gaussian" || profile == "--test-harris-gaussian-shifted";
        if (profile == "--test-harris-gaussian") profile = "--harris-gaussian";
        if (profile == "--test-harris-gaussian-shifted") profile = "--harris-gaussian-shifted";
        if (!profile.empty() && profile != "--gaussian-grid" && profile != "--harris-gaussian" && profile != "--harris-gaussian-shifted" && profile != "--harris-only") throw std::invalid_argument("Unknown descriptor profile");
        auto root = fs::weakly_canonical(argv[2]);
        if (test_run) root /= "run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        if (fs::exists(root)) throw std::invalid_argument("JPEG evidence output must be new");
        fs::create_directories(root);
        std::ofstream table(root / "known-identity-jpeg.csv");
        const auto header = "photo,jpeg_quality,eligible,matched,match_fraction,median,p95,largest_unknown_or_bad_cluster,supported\n";
        table << header << std::setprecision(17); std::cout << header;
        for (auto name : {"coffee", "camera", "astronaut"}) {
            const auto photo = read_rgb8(fs::path(argv[1]) / (std::string(name) + ".png"));
            for (int quality : {95, 70, 40, 10}) {
                const auto path = root / "temporary-codec-input.jpg";
                if (!stbi_write_jpg(path.string().c_str(), int(photo.width), int(photo.height), 3,
                                     photo.pixels.data(), quality))
                    throw std::runtime_error("Cannot write controlled JPEG");
                const auto decoded = read_rgb8(path);
                fs::remove(path);
                const std::array<RgbImage, 2> images{photo, decoded};
                const std::array<Homography, 2> known{identity_homography, identity_homography};
                auto measured_poses = known;
                if (profile == "--harris-gaussian-shifted") measured_poses[1][2] = 3.25;
                const std::array<NativeGeometryPair, 1> pairs{{{0, 1, true}}};
                NativeImageGeometryConfig config;
                config.sampling = NativePatchSampling::common_footprint;
                if (!profile.empty() && profile != "--harris-only") config.descriptor = NativePatchDescriptor::gaussian_grid;
                if (profile == "--harris-gaussian" || profile == "--harris-gaussian-shifted" || profile == "--harris-only")
                    config.query_placement = NativeQueryPlacement::source_harris;
                const auto audit = audit_native_image_geometry(images, measured_poses, pairs, config, {}, {}, {}, known);
                const auto &r = audit.pairs.front();
                if (profile == "--harris-gaussian-shifted" && r.supported)
                    throw std::runtime_error("Known wrong native displacement was accepted under JPEG corruption");
                if (profile == "--harris-gaussian" && !r.supported)
                    throw std::runtime_error(std::string("Known correct JPEG geometry refused: ") + name + " quality " + std::to_string(quality));
                for (auto *stream : {static_cast<std::ostream *>(&table), &std::cout})
                    *stream << name << ',' << quality << ',' << r.eligible << ',' << r.matched << ','
                            << r.match_fraction << ',' << r.median_drift << ',' << r.p95_drift << ','
                            << r.largest_failure_cluster << ',' << r.supported << '\n';
                if (quality == 10 && !test_run)
                    write_native_image_geometry(root / (std::string(name) + "-q10"), images, measured_poses, audit, config);
            }
        }
        table.flush();
        if (!table) throw std::runtime_error("Cannot save controlled JPEG observations");
    } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
