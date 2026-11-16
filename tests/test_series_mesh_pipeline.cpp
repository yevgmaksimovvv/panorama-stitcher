#include "json_root_flag.hpp"
#include "native_probe_io.hpp"
#include "panorama/codecs.hpp"
#include "panorama/geometry.hpp"
#include "series_cli.hpp"
#include <algorithm>
#include <chrono>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
namespace fs = std::filesystem;
void require(bool value, const char *message) { if (!value) throw std::runtime_error(message); }
std::string read(const fs::path &p) {
    std::ifstream in(p);
    require(bool(in), "Missing ordinary native-pipeline evidence");
    return {std::istreambuf_iterator<char>(in), {}};
}
std::size_t check_original_crop_geometry(const fs::path &result) {
    using verification::native_io::csv;
    using verification::native_io::index;
    using verification::native_io::number;
    const auto poses = csv(result / "native-geometry/poses.csv", 10);
    std::size_t reference = poses.size();
    for (std::size_t f = 0; f < poses.size(); ++f) {
        bool identity = true;
        for (unsigned k = 0; k < 9; ++k)
            identity &= std::abs(number(poses[f][k + 1]) - panorama::identity_homography[k]) < 1e-10;
        if (identity) reference = f;
    }
    require(reference < 5, "Ordinary source chart has no original-frame reference");
    double maximum = 0;
    std::size_t checked = 0;
    const auto check = [&](std::size_t f, double px, double py, double qx, double qy) {
        const double tx = px + 8 * (double(f) - reference);
        const double ty = py + 8 * (double(f % 2) - reference % 2);
        maximum = std::max(maximum, std::hypot(qx - tx, qy - ty));
        ++checked;
    };
    if (fs::exists(result / "native-geometry/source-mesh/frames.csv")) {
      const auto frames = csv(result / "native-geometry/source-mesh/frames.csv", 8);
      const auto vertices = csv(result / "native-geometry/source-mesh/vertices.csv", 5);
      require(frames.size() == 5 && !vertices.empty(), "Ordinary mesh lost original source slots");
      for (const auto &row : vertices) {
        const auto f = index(row[0]), x = index(row[1]), y = index(row[2]);
        require(f < 5 && frames[f].size() == 8, "Ordinary mesh vertex has wrong original frame");
        const auto nx = index(frames[f][3]), ny = index(frames[f][4]);
        const double px = -.5 + double(x) / (nx - 1) * 320;
        const double py = -.5 + double(y) / (ny - 1) * 256;
        check(f, px, py, number(row[3]), number(row[4]));
      }
    } else {
      require(poses.size() == 5, "Global source map lost original frame slots");
      for (std::size_t f = 0; f < 5; ++f) {
        std::array<long double, 9> h{};
        for (unsigned k = 0; k < 9; ++k) h[k] = number(poses[f][k + 1]);
        for (unsigned y = 0; y <= 16; ++y)
          for (unsigned x = 0; x <= 20; ++x) {
            const long double px = -.5L + 16 * x, py = -.5L + 16 * y;
            const auto z = h[6] * px + h[7] * py + h[8];
            require(z != 0, "Global original boundary crosses a projective pole");
            check(f, double(px), double(py), double((h[0] * px + h[1] * py + h[2]) / z),
                  double((h[3] * px + h[4] * py + h[5]) / z));
          }
      }
    }
    std::cout << "Independent original crop coordinates: " << checked
              << " source positions checked, maximum " << maximum << " native px\n";
    require(maximum < .25, "Ordinary RGB-only source map disagrees with independent known crop coordinates");
    return reference;
}
void check_original_crop_coverage(const fs::path &result, std::size_t reference) {
    const auto metrics = read(result / "composition/metrics.json");
    const auto integer = [&](std::string_view name) {
        const auto key = '"' + std::string(name) + "\":";
        const auto position = metrics.find(key);
        require(position != std::string::npos, "Missing composition canvas coordinate");
        long long value = 0;
        const auto *first = metrics.data() + position + key.size();
        const auto [end, error] = std::from_chars(first, metrics.data() + metrics.size(), value);
        require(error == std::errc{} && end != first, "Invalid composition canvas coordinate");
        return value;
    };
    const auto ox = integer("origin_x"), oy = integer("origin_y");
    const auto coverage = panorama::read_rgb8(result / "composition/coverage.png");
    std::size_t checked = 0, acquired = 0;
    for (std::size_t y = 0; y < coverage.height; ++y)
        for (std::size_t x = 0; x < coverage.width; ++x) {
            bool expected = false;
            for (std::size_t f = 0; f < 5; ++f) {
                const auto px = ox + static_cast<long long>(x) - 8 * (static_cast<long long>(f) - static_cast<long long>(reference));
                const auto py = oy + static_cast<long long>(y) - 8 * (static_cast<long long>(f % 2) - static_cast<long long>(reference % 2));
                expected |= px >= 0 && px < 320 && py >= 0 && py < 256;
            }
            const auto index = 3 * (y * coverage.width + x);
            const bool observed = coverage.pixels[index] || coverage.pixels[index + 1] || coverage.pixels[index + 2];
            require(observed == expected, "Original pixel-area union was clipped, jittered or filled outside acquired data");
            acquired += expected;
            ++checked;
        }
    require(acquired == 92800, "Ordinary canvas lost part of the independently known original union");
    std::cout << "Independent full pixel-area coverage: " << checked << " canvas positions checked, "
              << acquired << " acquired positions retained, no added pixels\n";
}
int main(int argc, char **argv) {
    try {
        if (argc == 3 && std::string_view(argv[1]) == "--verify-existing") {
            check_original_crop_geometry(argv[2]); return 0;
        }
        if (argc == 3 && std::string_view(argv[1]) == "--verify-complete-existing") {
            const auto reference = check_original_crop_geometry(argv[2]);
            check_original_crop_coverage(argv[2], reference); return 0;
        }
        const bool area_mode=argc==4&&std::string_view(argv[1])=="--area";
        require(argc==3||area_mode,"Expected real photo and evidence root, optionally --area");
        const auto photo = panorama::read_rgb8(argv[area_mode?2:1]);
        require(photo.width >= 352 && photo.height >= 272, "Real crop control photograph too small");
        const auto root = fs::path(argv[area_mode?3:2]) / ("run-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(root / "input");
        std::vector<std::string> args{"panorama_align_series", (root / "result").string()};
        constexpr std::size_t width = 320, height = 256;
        for (std::size_t f = 0; f < 5; ++f) {
            panorama::RgbImage crop{width, height, std::vector<std::uint8_t>(3 * width * height)};
            const auto x0 = (photo.width - 352) / 2 + 8 * f;
            const auto y0 = (photo.height - 272) / 2 + 8 * (f % 2);
            for (std::size_t y = 0; y < height; ++y)
                std::copy_n(photo.pixels.begin() + std::ptrdiff_t(3 * ((y0 + y) * photo.width + x0)),
                            3 * width, crop.pixels.begin() + std::ptrdiff_t(3 * y * width));
            const auto path = root / "input" / ("F" + std::to_string(f) + ".png");
            panorama::write_rgb_png(path, crop);
            args.push_back(path.string());
        }
        if(area_mode)args.insert(args.end(),{"--native-common-global","--native-area-borders","--attempts","0"});
        else args.insert(args.end(), {"--native-mesh", "--attempts", "0", "--compose"});
        std::vector<std::string_view> views;
        for (const auto &arg : args) views.push_back(arg);
        std::ostringstream out, err;
        const auto code = panorama::run_align_series(views, out, err);
        std::ofstream(root / "console.txt") << out.str() << err.str();
        std::cout << "Ordinary RGB-only pipeline: " << root << '\n' << out.str() << err.str();
        require(code == 0, "Ordinary native source-mesh pipeline returned a CLI error");
        const auto state = read(root / "result/native-mesh.json");
        require(verification::json_root_flag(state, "processing_completed") &&
                    verification::json_root_flag(state, "geometry_supported") &&
                    !verification::json_root_flag(state, "reference_files_loaded"),
                "Real-photo RGB-only initialization/matching/mesh/native audit did not complete");
        require(state.find("\"selected_geometry_model\":\"global_homographies\"") != std::string::npos ||
                    verification::json_root_flag(state, "source_mesh_complete"),
                "Ordinary native registration did not name a complete selected source model");
        const auto composition = read(root / "result/composition/metrics.json");
        require(verification::json_root_flag(composition, "native_geometry_checked") &&
                    verification::json_root_flag(composition, "native_geometry_supported") &&
                    !verification::json_root_flag(composition, "native_geometry_review") &&
                    verification::json_root_flag(composition, "candidate_written"),
                "Ordinary composition did not bind its actual native geometry evidence");
        const auto reference = check_original_crop_geometry(root / "result");
        check_original_crop_coverage(root / "result", reference);
        if(area_mode){const auto area=read(root/"result/area-border-review/metrics.json");require(verification::json_root_flag(area,"completed")&&verification::json_root_flag(area,"review_available")&&verification::json_root_flag(area,"complete_area_export_certified")&&!verification::json_root_flag(area,"publication_permitted")&&area.find("\"source_model_kind\":\"exact_homography\"")!=std::string::npos&&fs::exists(root/"result/composition/source-poses.csv")&&!fs::exists(root/"result/area-border-review/source-mesh"),"Ordinary native RGB pipeline did not render exact projective acquired area with owned poses");}
        // This is a controlled crop of a real photograph, not an independently
        // captured scene or a spherical-coverage/whole-project acceptance test.
    } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
