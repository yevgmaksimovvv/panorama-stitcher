#include "pair_fixtures.hpp"
#include "pair_support.hpp"
#include "panorama/alignment.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/reliability.hpp"
#include "panorama/spatial_geometry.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
namespace {
using namespace panorama;
namespace fs = std::filesystem;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
std::string_view kind(SpatialOmission value) {
    if (value == SpatialOmission::row)
        return "row";
    if (value == SpatialOmission::column)
        return "column";
    return "cell";
}
void cross(RgbImage &image, Point2d p, detail::raster::Colour colour) {
    const int x = std::lround(p.x), y = std::lround(p.y);
    for (int yy = std::max(0, y - 5); yy <= std::min(int(image.height) - 1, y + 5); ++yy)
        for (int xx = std::max(0, x - 5); xx <= std::min(int(image.width) - 1, x + 5); ++xx)
            if (xx == x || yy == y)
                std::copy(colour.begin(), colour.end(),
                          image.pixels.begin() + 3 * (std::size_t(yy) * image.width + std::size_t(xx)));
}
void save_models(std::ostream &out, long long fold, const std::optional<Homography> &model) {
    out << fold << ',' << bool(model);
    for (std::size_t i = 0; i < 9; ++i)
        out << ',' << (model ? (*model)[i] : 0);
    out << '\n';
}
void one(const fs::path &data, const fs::path &root, const verification::PairFixture &fixture) {
    const auto path = root / std::string(fixture.id);
    fs::create_directory(path);
    require(verification::file_sha256(data / fixture.left) == fixture.left_hash &&
                verification::file_sha256(data / fixture.right) == fixture.right_hash,
            "Spatial audit input RGB hash changed");
    // No homography filename, hash or contents are read or passed to processing.
    const auto a = verification::read_ppm(data / fixture.left), b = verification::read_ppm(data / fixture.right);
    const auto alignment = align_pair(a, b);
    require(!alignment.stages.empty() && alignment.final_stage < alignment.stages.size(),
            "Missing own alignment diagnostics");
    const auto &stage = alignment.stages[alignment.final_stage];
    require(stage.matches.size() == stage.geometry.inliers.size() &&
                stage.matches.size() == stage.geometry.errors.size(),
            "Original support evidence dimensions differ");
    // Use exactly the owner reliability pool, including initial descriptor
    // claims retained as non-inliers after guided matching. Do not silently
    // narrow the diagnostic CSV to selected final-stage matches.
    const auto reliability = assess_pair_reliability(alignment, a.width, a.height, b.width, b.height);
    std::vector<PointPair> points;
    std::vector<std::uint8_t> support;
    std::vector<double> original_errors;
    for (const auto &p : reliability.points) {
        points.push_back(p.points);
        support.push_back(p.inlier);
        original_errors.push_back(p.error);
    }
    const SpatialGeometryConfig config;
    const auto audit = audit_spatial_geometry(points, support, a.width, a.height, b.width, b.height, config);
    require(audit.measured && audit.folds.size() == 48 &&
                audit.selected_points == std::size_t(std::count(support.begin(), support.end(), std::uint8_t(1))),
            "Pinned real pair lacks an evaluable spatial audit");
    std::ofstream folds(path / "folds.csv"), values(path / "heldout-observations.csv"), models(path / "models.csv"),
        original(path / "input-points.csv"), table(path / "point-sensitivity.csv");
    for (auto *f : {&folds, &values, &models, &original, &table})
        *f << std::setprecision(17);
    folds << "fold,target_partition,kind,partition,status,training,heldout,hull_source,hull_target,training_p95,full_"
             "heldout_p95,fit_heldout_p95,drift_p95,extrapolated\n";
    values << "fold,point,full_error,fit_error,model_drift,outside_training_bbox\n";
    models << "fold,model_available,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
    original << "ax,ay,bx,by,symmetric_error,inlier\n";
    table << "point,source_inlier,measured_folds,maximum_model_drift\n";
    save_models(models, -1, audit.full_model);
    std::vector<std::size_t> observed(points.size());
    std::size_t worst = 0;
    for (std::size_t k = 0; k < audit.folds.size(); ++k) {
        const auto &f = audit.folds[k];
        const auto extra = std::count(f.outside_training_bbox.begin(), f.outside_training_bbox.end(), std::uint8_t(1));
        folds << k << ',' << f.target_partition << ',' << kind(f.omission) << ',' << f.partition << ',' << f.status
              << ',' << f.training_indices.size() << ',' << f.heldout_indices.size() << ',' << f.training_hull_source
              << ',' << f.training_hull_target << ',' << f.training_p95 << ',' << f.heldout_full_p95 << ','
              << f.heldout_fit_p95 << ',' << f.drift_p95 << ',' << extra << '\n';
        save_models(models, static_cast<long long>(k), f.model);
        std::vector<std::uint8_t> membership(points.size());
        for (auto i : f.training_indices) {
            require(i < points.size() && support[i] && !membership[i], "Spatial training duplicated input");
            membership[i] = 1;
        }
        for (auto i : f.heldout_indices) {
            require(i < points.size() && support[i] && !membership[i], "Held-out point leaked into training");
            membership[i] = 1;
        }
        require(membership == support, "Spatial audit lost or silently pruned an original support point");
        if (!f.measured)
            continue;
        require(f.heldout_indices.size() == f.heldout_model_drift.size() &&
                    f.heldout_indices.size() == f.heldout_fit_error.size() &&
                    f.heldout_indices.size() == f.heldout_full_error.size() &&
                    f.heldout_indices.size() == f.outside_training_bbox.size(),
                "Held-out evidence shape differs");
        if (!audit.folds[worst].measured || f.drift_p95 > audit.folds[worst].drift_p95)
            worst = k;
        for (std::size_t j = 0; j < f.heldout_indices.size(); ++j) {
            const auto i = f.heldout_indices[j];
            require(std::isfinite(f.heldout_model_drift[j]) && f.heldout_model_drift[j] >= 0,
                    "Measured spatial drift is unavailable/nonfinite");
            ++observed[i];
            values << k << ',' << i << ',' << f.heldout_full_error[j] << ',' << f.heldout_fit_error[j] << ','
                   << f.heldout_model_drift[j] << ',' << unsigned(f.outside_training_bbox[j]) << '\n';
        }
    }
    require(observed == audit.point_measurements, "Point measurement counters differ from omission membership");
    auto source = a, target = b;
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto &p = points[i];
        original << p.left.x << ',' << p.left.y << ',' << p.right.x << ',' << p.right.y << ',' << original_errors[i]
                 << ',' << unsigned(support[i]) << '\n';
        table << i << ',' << unsigned(support[i]) << ',' << audit.point_measurements[i] << ','
              << audit.point_maximum_drift[i] << '\n';
        const auto d = audit.point_maximum_drift[i];
        const detail::raster::Colour colour = d < 0   ? detail::raster::Colour{150, 155, 165}
                                              : d > 2 ? detail::raster::Colour{245, 45, 45}
                                              : d > 1 ? detail::raster::Colour{240, 180, 35}
                                                      : detail::raster::Colour{35, 210, 100};
        cross(source, p.left, colour);
        cross(target, p.right, colour);
    }
    using namespace detail::raster;
    const auto height = std::max(a.height, b.height);
    Canvas sheet(1680, height + 280);
    sheet.rectangle(0, 0, 1680, 120, ink);
    sheet.text(24, 20, "SPATIAL SUPPORT / RELATIVE MODEL DRIFT / NO REFERENCE H", 3, white);
    sheet.text(24, 70, "GREEN <=1 PX / YELLOW 1-2 PX / RED >2 PX / GREY UNAVAILABLE / THESE ARE NOT QUALITY LEVELS", 2,
               white);
    sheet.text(24, 146, std::string(fixture.id) + " / SOURCE", 2);
    sheet.text(864, 146, "TARGET / SAME POINTS / NO AUTOMATIC REJECTION", 2);
    sheet.fit(source, 24, 180, 792, height, true);
    sheet.fit(target, 864, 180, 792, height, true);
    sheet.text(24, height + 216,
               "48 PLANNED OMISSIONS / MEASURED " + std::to_string(audit.measured_fits) + " / SELECTED SUPPORT " +
                   std::to_string(audit.selected_points),
               2);
    sheet.text(24, height + 252,
               "SENSITIVITY IS NOT INDEPENDENT ERROR / NO PLANE OR OBJECT LABEL / NOT A FINAL PANORAMA", 2, muted);
    sheet.save(path / "spatial-sensitivity.png");
    const auto render_fold = [&](const SpatialGeometryFold &f, const fs::path &filename, std::string_view title) {
        auto marked = a;
        for (std::size_t i = 0; i < points.size(); ++i)
            if (!support[i])
                cross(marked, points[i].left, {150, 155, 165});
        for (auto i : f.training_indices)
            cross(marked, points[i].left, {35, 210, 100});
        for (auto i : f.heldout_indices)
            cross(marked, points[i].left, {245, 145, 25});
        Canvas omitted(1680, a.height + 246);
        omitted.rectangle(0, 0, 1680, 120, ink);
        omitted.text(24, 20, title, 3, white);
        omitted.text(24, 70, "GREEN TRAINING / ORANGE OMITTED / FITTING AND HELD-OUT POINTS ARE DISJOINT", 2, white);
        omitted.fit(marked, 24, 144, 800, a.height, true);
        const auto label = [&](std::size_t y, std::string text) { omitted.text(864, y, text, 2); };
        label(160, std::string(f.target_partition ? "TARGET " : "SOURCE ") + std::string(kind(f.omission)) + " " +
                       std::to_string(f.partition));
        label(204, "TRAINING " + std::to_string(f.training_indices.size()) + " / OMITTED " +
                       std::to_string(f.heldout_indices.size()));
        const auto number = [](double v) {
            std::ostringstream out;
            out << std::fixed << std::setprecision(6) << v;
            return out.str();
        };
        label(260, "DRIFT P95 " + number(f.drift_p95) + " PX");
        label(304, "FULL FIT OMITTED P95 " + number(f.heldout_full_p95));
        label(348, "OMISSION FIT OMITTED P95 " + number(f.heldout_fit_p95));
        label(392, "TRAINING P95 " + number(f.training_p95));
        label(436,
              "OUTSIDE TRAINING BOX " + std::to_string(std::count(f.outside_training_bbox.begin(),
                                                                  f.outside_training_bbox.end(), std::uint8_t(1))));
        omitted.text(24, a.height + 184,
                     "OUTSIDE A TRAINING BOX IMPLIES EXTRAPOLATION / INSIDE DOES NOT PROVE CONVEX-HULL INTERPOLATION",
                     2, muted);
        omitted.text(24, a.height + 216, "NO ALTERNATIVE MODEL IS ADOPTED / ORIGINAL SUPPORT AND RGB ARE RETAINED", 2,
                     muted);
        omitted.save(filename);
    };
    render_fold(audit.folds[worst], path / "largest-fold.png", "LARGEST MEASURED FOLD / DIAGNOSTIC ONLY");
    const auto bottom = std::find_if(audit.folds.begin(), audit.folds.end(), [&](const auto &f) {
        return !f.target_partition && f.omission == SpatialOmission::row && f.partition == config.rows - 1;
    });
    const bool bottom_written = bottom != audit.folds.end() && bottom->measured;
    if (bottom_written)
        render_fold(*bottom, path / "bottom-row.png", "SOURCE BOTTOM ROW / FIXED OMISSION / NO REFERENCE H");
    for (auto *file : {&folds, &values, &models, &original, &table}) {
        file->flush();
        require(bool(*file), "Cannot save spatial audit evidence");
    }
    write_rgb_png(path / "left.png", a);
    write_rgb_png(path / "right.png", b);
    std::ofstream report(path / "summary.json");
    report << std::setprecision(17) << "{\"status\":\"" << audit.status
           << "\",\"implementation\":\"own_cpp20\",\"fresh_rgb_matching\":true,"
           << "\"reference_files_loaded\":false,\"accuracy_assessed\":false,\"automatic_model_selection\":false,"
           << "\"support_pruned\":false,\"pool\":\"legacy_reliability_including_retained_initial_outliers\","
           << "\"final_panorama_written\":false,\"alignment_accepted\":" << (alignment.accepted ? "true" : "false")
           << ",\"input_matches\":" << points.size() << ",\"selected_points\":" << audit.selected_points
           << ",\"planned_folds\":" << audit.folds.size() << ",\"measured_folds\":" << audit.measured_fits
           << ",\"full_fit_p95\":" << audit.full_fit_p95
           << ",\"worst_heldout_drift_p95\":" << audit.worst_heldout_drift_p95 << ",\"largest_fold\":" << worst
           << ",\"quantile_index\":\"floor(0.95*(N-1))\",\"bottom_row_image_written\":"
           << (bottom_written ? "true" : "false") << ",\"point_pool_sha256\":\""
           << verification::file_sha256(path / "input-points.csv") << "\",\"source_rgb_sha256\":\"" << fixture.left_hash
           << "\",\"target_rgb_sha256\":\"" << fixture.right_hash << "\"}\n";
    report.flush();
    require(bool(report), "Cannot save spatial summary");
    std::cout << fixture.id << " measured=" << audit.measured_fits << " / " << audit.folds.size()
              << " full_p95=" << audit.full_fit_p95 << " worst_spatial_drift=" << audit.worst_heldout_drift_p95
              << std::endl;
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 3, "Usage: panorama_verify_spatial_geometry PAIR_DATA NEW_OUTPUT_ROOT");
        const fs::path data = argv[1];
        const auto root =
            fs::path(argv[2]) / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        require(fs::create_directories(root), "Spatial output already exists");
        std::cout << root << std::endl;
        for (const auto &fixture : verification::pair_fixtures)
            one(data, root, fixture);
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
