#include "panorama/adaptive_nonmaxima.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/oriented_matching.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <stdexcept>

using namespace panorama;
namespace fs = std::filesystem;
namespace {
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
std::vector<Keypoint> all_maxima(const HarrisMaps &maps, const NmsResult &nms) {
    std::vector<Keypoint> out;
    for (std::size_t y = 0; y < maps.response.height(); ++y)
        for (std::size_t x = 0; x < maps.response.width(); ++x)
            if (nms.local_maxima.at(x, y) > 0)
                out.push_back({x, y, maps.response.at(x, y)});
    return out;
}
std::size_t occupied(std::span<const Keypoint> points, std::size_t w, std::size_t h) {
    std::set<std::size_t> cells;
    for (const auto &p : points)
        cells.insert(std::min<std::size_t>(5, 6 * p.y / h) * 8 + std::min<std::size_t>(7, 8 * p.x / w));
    return cells.size();
}
void dots(detail::raster::Canvas &sheet, const RgbImage &image, std::span<const Keypoint> points,
          std::size_t left, detail::raster::Colour colour) {
    const auto ratio = std::min(800. / image.width, 600. / image.height);
    const auto dw = std::max<std::size_t>(1, std::size_t(image.width * ratio)),
               dh = std::max<std::size_t>(1, std::size_t(image.height * ratio));
    const auto x0 = left + (800 - dw) / 2, y0 = 130 + (600 - dh) / 2;
    sheet.fit(image, left, 130, 800, 600);
    for (const auto &p : points) {
        const auto x = std::llround(x0 + (p.x + .5) * dw / image.width - .5),
                   y = std::llround(y0 + (p.y + .5) * dh / image.height - .5);
        for (int d = -2; d <= 2; ++d)
            for (const auto &[xx, yy] : {std::pair{x + d, y}, std::pair{x, y + d}})
                if (xx >= 0 && yy >= 0 && xx < (long long)sheet.image.width &&
                    yy < (long long)sheet.image.height)
                    for (unsigned c = 0; c < 3; ++c)
                        sheet.image.pixels[3 * (std::size_t(yy) * sheet.image.width + std::size_t(xx)) + c] =
                            colour[c];
    }
}
} // namespace
void spatial_picture(const fs::path &root, std::size_t frame, const RgbImage &image,
                     std::span<const Keypoint> legacy, std::span<const Keypoint> selected) {
    detail::raster::Canvas sheet(1680, 850);
    sheet.text(20, 20, "HARRIS SOURCE PROPOSALS / STRONGEST AND SPATIAL", 2);
    sheet.text(20, 62, "RAW HARRIS R / SAME ABSOLUTE FLOOR AND POINT BUDGET / FIXED ANMS 9 OVER 10", 1);
    sheet.text(20, 100, "LEGACY / " + std::to_string(legacy.size()) + " POINTS", 2);
    sheet.text(860, 100, "ANMS / " + std::to_string(selected.size()) + " POINTS", 2);
    dots(sheet, image, legacy, 20, {40, 140, 250});
    dots(sheet, image, selected, 860, {30, 200, 80});
    sheet.text(20, 765, "LEVEL ZERO / SOURCE-ONLY SELECTION / DESCRIPTOR AND GEOMETRY GATES ARE SEPARATE", 1);
    sheet.text(20, 805, "NO POSE, MATCH, EVALUATION MATRIX OR CAMERA MODEL ENTERS POINT SELECTION", 1);
    sheet.save(root / ("F" + std::to_string(frame) + "-anms.png"));
}
int main(int argc, char **argv) {
    try {
        require(argc >= 3 && argc <= 17, "Supply new output directory and 1..15 original images");
        const fs::path root = argv[1];
        require(!fs::exists(root), "Feature selection evidence directory must be new");
        fs::create_directories(root);
        std::ofstream stats(root / "nms-counts.csv"), sources(root / "sources.csv");
        stats << std::setprecision(17)
              << "frame,level,scale,width,height,global_peak,legacy_threshold,absolute_floor,legacy_"
                 "candidates,legacy_maxima,legacy_selected,legacy_occupied_8x6,all_positive_candidates,all_"
                 "positive_maxima,all_positive_occupied_8x6\n";
        sources << "frame,sha256,path\n";
        const OrientedConfig config;
        std::ofstream spatial(root / "spatial-counts.csv"), features(root / "feature-counts.csv");
        spatial << "frame,level,selected,occupied_8x6,node_visits,infinite_radius_candidates,completed\n";
        features << "frame,policy,groups,detections,descriptors,rejected\n";
        const auto margin = std::size_t(std::ceil(std::sqrt(2.) * config.patch_radius)) + 3;
        for (int arg = 2; arg < argc; ++arg) {
            const auto frame = std::size_t(arg - 2);
            const fs::path source = argv[arg];
            const auto image = read_rgb8(source, 8'000'000);
            const auto gray = to_grayscale(image);
            for (auto mode : {OrientedSelection::strongest_response, OrientedSelection::adaptive_spatial}) {
                auto c = config;
                c.descriptor = OrientedDescriptor::gradient_histogram;
                c.selection = mode;
                const auto f = extract_oriented_features(gray, c);
                features << frame << ',' << (mode == OrientedSelection::adaptive_spatial ? "anms" : "legacy")
                         << ',' << f.groups.size() << ',' << f.detections.size() << ','
                         << f.descriptors.size() << ',' << f.rejected.size() << '\n';
            }
            sources << frame << ',' << verification::file_sha256(source) << ','
                    << std::quoted(source.string()) << '\n';
            for (std::size_t level = 0; level < config.scales.size(); ++level) {
                const auto scale = config.scales[level];
                const auto plane = oriented_pyramid_level(gray, scale);
                const auto maps = harris_response(plane);
                NmsConfig limits;
                limits.border = margin;
                limits.maximum_points = config.maximum_detections / config.scales.size() +
                                        (level < config.maximum_detections % config.scales.size() ? 1 : 0);
                const auto legacy = suppress_nonmaxima(maps.response, limits);
                auto complete = limits;
                // Diagnostic enumeration of ALL positive raw local maxima at
                // the unchanged absolute floor, before any global peak fraction.
                complete.relative_threshold = 0;
                complete.maximum_points = 1;
                const auto raw = suppress_nonmaxima(maps.response, complete);
                const auto maxima = all_maxima(maps, raw);
                AdaptiveNonmaxConfig spatial_config;
                spatial_config.maximum_points = limits.maximum_points;
                const auto selected = select_adaptive_nonmaxima(maxima, spatial_config);
                require(selected.completed, "Spatial source diagnostic exceeded its work budget");
                spatial << frame << ',' << level << ',' << selected.points.size() << ','
                        << occupied(selected.points, plane.width(), plane.height()) << ','
                        << selected.node_visits << ','
                        << std::count_if(selected.radius_squared.begin(), selected.radius_squared.end(),
                                         [](double r) { return std::isinf(r); })
                        << ',' << selected.completed << '\n';
                if (level == 0)
                    spatial_picture(root, frame, image, legacy.points, selected.points);
                stats << frame << ',' << level << ',' << scale << ',' << plane.width() << ','
                      << plane.height() << ',' << legacy.positive_peak << ',' << legacy.threshold << ','
                      << limits.absolute_threshold << ',' << legacy.candidate_count << ','
                      << legacy.local_maximum_count << ',' << legacy.points.size() << ','
                      << occupied(legacy.points, plane.width(), plane.height()) << ',' << raw.candidate_count
                      << ',' << raw.local_maximum_count << ','
                      << occupied(maxima, plane.width(), plane.height()) << '\n';
                if (level == 0) {
                    detail::raster::Canvas sheet(1680, 850);
                    sheet.text(20, 20, "SOURCE HARRIS / BEFORE SPATIAL SELECTION", 2);
                    sheet.text(20, 62,
                               "SAME RAW HARRIS RESPONSE / SAME ABSOLUTE FLOOR / NO POSE OR MATCH INPUT", 1);
                    sheet.text(20, 100,
                               "LEGACY PEAK FRACTION / " + std::to_string(legacy.points.size()) + " SELECTED",
                               2);
                    sheet.text(860, 100, "ALL POSITIVE LOCAL MAXIMA / " + std::to_string(maxima.size()), 2);
                    dots(sheet, image, legacy.points, 20, {40, 140, 250});
                    dots(sheet, image, maxima, 860, {240, 120, 30});
                    sheet.text(20, 765,
                               "CORNERS ARE UNVERIFIED PROPOSALS / THIS IS NOT A GEOMETRY ACCEPTANCE TEST",
                               1);
                    sheet.text(20, 805,
                               "GRID OCCUPANCY IS DIAGNOSTIC ONLY / NO IMAGE RESIZING USED FOR ESTIMATION",
                               1);
                    sheet.save(root / ("F" + std::to_string(frame) + "-candidates.png"));
                }
            }
            std::cout << "Source feature diagnostics " << frame + 1 << '/' << argc - 2 << '\n';
        }
        spatial.flush();
        features.flush();
        require(bool(spatial) && bool(features), "Cannot save spatial feature evidence");
        stats.flush();
        sources.flush();
        require(bool(stats) && bool(sources), "Cannot save feature diagnostics");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
