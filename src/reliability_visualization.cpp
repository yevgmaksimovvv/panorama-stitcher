#include "panorama/reliability_visualization.hpp"
#include "panorama/codecs.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>
namespace panorama {
namespace {
using Colour = std::array<std::uint8_t, 3>;
Colour colour(ReliabilityLevel level) {
    switch (level) {
    case ReliabilityLevel::Unknown:
        return {145, 150, 160};
    case ReliabilityLevel::Low:
        return {245, 65, 70};
    case ReliabilityLevel::Medium:
        return {255, 190, 35};
    case ReliabilityLevel::High:
        return {35, 215, 110};
    }
    throw std::invalid_argument("Unknown reliability colour");
}
void validate(const RgbImage &image, const PairReliability &r) {
    if (image.width != r.width || image.height != r.height ||
        image.pixels.size() != 3 * checked_area(image.width, image.height) || !r.cell_size ||
        r.columns != (r.width + r.cell_size - 1) / r.cell_size ||
        r.rows != (r.height + r.cell_size - 1) / r.cell_size || r.cells.size() != r.columns * r.rows ||
        r.overlap_mask.size() != r.width * r.height)
        throw std::invalid_argument("Invalid reliability rendering dimensions");
}
void point(RgbImage &out, Point2d p, Colour c) {
    const auto x = std::llround(p.x), y = std::llround(p.y);
    for (int d = -3; d <= 3; ++d)
        for (auto [xx, yy] : {std::pair{x + d, y}, std::pair{x, y + d}})
            if (xx >= 0 && yy >= 0 && xx < static_cast<long long>(out.width) && yy < static_cast<long long>(out.height))
                for (std::size_t k = 0; k < 3; ++k)
                    out.pixels[3 * (static_cast<std::size_t>(yy) * out.width + static_cast<std::size_t>(xx)) + k] =
                        c[k];
}
void finish(std::ofstream &file) {
    file.flush();
    if (!file)
        throw std::runtime_error("Cannot write reliability evidence");
}
} // namespace
RgbImage reliability_overlay(const RgbImage &target, const PairReliability &r, bool show_points) {
    validate(target, r);
    auto out = target;
    for (std::size_t y = 0; y < r.height; ++y)
        for (std::size_t x = 0; x < r.width; ++x) {
            const auto i = y * r.width + x;
            const auto &cell = r.cells[(y / r.cell_size) * r.columns + x / r.cell_size];
            const auto c = colour(cell.level);
            for (std::size_t k = 0; k < 3; ++k)
                out.pixels[3 * i + k] = r.overlap_mask[i]
                                            ? static_cast<std::uint8_t>(.55 * target.pixels[3 * i + k] + .45 * c[k])
                                            : static_cast<std::uint8_t>(.25 * target.pixels[3 * i + k]);
            if ((x % r.cell_size == 0 || y % r.cell_size == 0) && r.overlap_mask[i])
                for (std::size_t k = 0; k < 3; ++k)
                    out.pixels[3 * i + k] = static_cast<std::uint8_t>(out.pixels[3 * i + k] * .65);
        }
    if (show_points)
        for (const auto &p : r.points)
            point(out, p.points.right, p.inlier ? Colour{20, 245, 255} : Colour{255, 30, 220});
    return out;
}
RgbImage reliability_stability_overlay(const RgbImage &target, const PairReliability &r) {
    validate(target, r);
    auto out = target;
    for (std::size_t y = 0; y < r.height; ++y)
        for (std::size_t x = 0; x < r.width; ++x) {
            const auto i = y * r.width + x;
            const auto &cell = r.cells[(y / r.cell_size) * r.columns + x / r.cell_size];
            Colour c{145, 150, 160};
            if (r.mandatory_gates_passed && cell.drift_p95 >= 0) {
                const double t = std::clamp(cell.drift_p95 / 3., 0., 1.);
                c = {static_cast<std::uint8_t>(40 + 210 * std::min(1., 2 * t)),
                     static_cast<std::uint8_t>(220 - 180 * std::max(0., 2 * t - 1)), 40};
            }
            for (std::size_t k = 0; k < 3; ++k)
                out.pixels[3 * i + k] = r.overlap_mask[i]
                                            ? static_cast<std::uint8_t>(.55 * target.pixels[3 * i + k] + .45 * c[k])
                                            : static_cast<std::uint8_t>(.25 * target.pixels[3 * i + k]);
        }
    return out;
}
void write_pair_reliability(const std::filesystem::path &root, const RgbImage &source, const RgbImage &target,
                            const PairAlignment &alignment, const AlignmentConfig &ac, const ReliabilityConfig &c) {
    const auto r = assess_pair_reliability(alignment, source.width, source.height, target.width, target.height, ac, c);
    std::filesystem::create_directories(root);
    write_rgb_png(root / "geometry.png", reliability_overlay(target, r));
    write_rgb_png(root / "support.png", reliability_overlay(target, r, true));
    write_rgb_png(root / "stability.png", reliability_stability_overlay(target, r));
    RgbImage coverage{r.width, r.height, std::vector<std::uint8_t>(3 * r.width * r.height)};
    for (std::size_t i = 0; i < r.overlap_mask.size(); ++i)
        for (std::size_t k = 0; k < 3; ++k)
            coverage.pixels[3 * i + k] = r.overlap_mask[i] ? 255 : 0;
    write_rgb_png(root / "overlap.png", coverage);
    FloatImage state(r.columns, r.rows), index(r.columns, r.rows, -1), drift(r.columns, r.rows, -1),
        support(r.columns, r.rows);
    std::ofstream cells(root / "cells.csv");
    cells << std::setprecision(17)
          << "column,row,query_x,query_y,overlap_pixels,inliers,outliers,residual_p95,drift_p95,spread,inside_support,"
             "coherent_conflict,index,level\n";
    for (std::size_t i = 0; i < r.cells.size(); ++i) {
        const auto &cell = r.cells[i];
        state.pixels()[i] = static_cast<float>(cell.level);
        index.pixels()[i] = static_cast<float>(cell.index);
        drift.pixels()[i] = static_cast<float>(cell.drift_p95);
        support.pixels()[i] = static_cast<float>(cell.inliers);
        cells << i % r.columns << ',' << i / r.columns << ',' << cell.query.x << ',' << cell.query.y << ','
              << cell.overlap_pixels << ',' << cell.inliers << ',' << cell.outliers << ',' << cell.residual_p95 << ','
              << cell.drift_p95 << ',' << cell.spread << ',' << cell.inside_support << ',' << cell.coherent_conflict
              << ',' << cell.index << ',' << static_cast<unsigned>(cell.level) << '\n';
    }
    finish(cells);
    write_pfm(root / "level.pfm", state);
    write_pfm(root / "index.pfm", index);
    write_pfm(root / "drift.pfm", drift);
    write_pfm(root / "support.pfm", support);
    std::ofstream points(root / "points.csv");
    points << std::setprecision(17) << "ax,ay,bx,by,symmetric_error,inlier\n";
    for (const auto &p : r.points)
        points << p.points.left.x << ',' << p.points.left.y << ',' << p.points.right.x << ',' << p.points.right.y << ','
               << p.error << ',' << p.inlier << '\n';
    finish(points);
    std::ofstream models(root / "bootstrap-models.csv");
    models << std::setprecision(17) << "h00,h01,h02,h10,h11,h12,h20,h21,h22\n";
    for (const auto &h : r.bootstrap_models) {
        for (std::size_t k = 0; k < 9; ++k)
            models << (k ? "," : "") << h[k];
        models << '\n';
    }
    finish(models);
    std::ofstream model(root / "model.csv");
    model << std::setprecision(17) << "h00,h01,h02,h10,h11,h12,h20,h21,h22\n";
    if (r.model) {
        for (std::size_t k = 0; k < 9; ++k)
            model << (k ? "," : "") << (*r.model)[k];
        model << '\n';
    }
    finish(model);
    std::ofstream json(root / "metrics.json");
    json << std::setprecision(17) << "{\"implementation\":\"own C++ geometric evidence\",\"level\":\""
         << reliability_name(r.level)
         << "\",\"mandatory_gates_passed\":" << (r.mandatory_gates_passed ? "true" : "false")
         << ",\"critical_local_conflict\":" << (r.critical_local_conflict ? "true" : "false")
         << ",\"geometric_index\":";
    if (r.geometric_index)
        json << *r.geometric_index;
    else
        json << "null";
    json << ",\"index_is_probability\":false,\"source_quality_used\":false,\"graph_cycles_available\":false,"
            "\"reference_geometry_used\":false,\"overlap_pixels\":"
         << r.overlap_pixels << ",\"unknown_pixels\":" << r.level_pixels[0] << ",\"low_pixels\":" << r.level_pixels[1]
         << ",\"medium_pixels\":" << r.level_pixels[2] << ",\"high_pixels\":" << r.level_pixels[3]
         << ",\"bootstrap_models\":" << r.bootstrap_models.size() << ",\"support_radius_px\":" << r.support_radius
         << ",\"metrics\":[";
    for (std::size_t i = 0; i < 6; ++i)
        json << (i ? "," : "") << r.metrics[i];
    json << "],\"weights\":[";
    for (std::size_t i = 0; i < 6; ++i)
        json << (i ? "," : "") << r.weights[i];
    json << "],\"metric_order\":[\"support_count\",\"inlier_ratio\",\"hull_coverage\",\"inlier_residual\",\"subset_"
            "stability\",\"initial_descriptor_uniqueness\"],\"reasons\":[";
    for (std::size_t i = 0; i < r.reasons.size(); ++i)
        json << (i ? "," : "") << '"' << r.reasons[i] << '"';
    json << "],\"configuration\":{\"cell_size\":" << c.cell_size << ",\"bootstrap_trials\":" << c.bootstrap_trials
         << ",\"minimum_models\":" << c.minimum_bootstrap_models
         << ",\"minimum_local_support\":" << c.minimum_local_support
         << ",\"high_local_support\":" << c.high_local_support
         << ",\"support_radius_fraction\":" << c.support_radius_fraction << ",\"high_error_px\":" << c.high_error_px
         << ",\"high_drift_px\":" << c.high_drift_px << ",\"maximum_drift_px\":" << c.maximum_drift_px
         << ",\"high_index\":" << c.high_index << ",\"medium_index\":" << c.medium_index
         << ",\"inlier_threshold_px\":" << ac.geometry.inlier_threshold << ",\"seed\":" << c.seed
         << "},\"scope\":\"Pair and local geometric evidence only; engineering thresholds, not calibrated probability "
            "or proof of correctness at every pixel. A stable wrong model can remain stable. No image-quality or "
            "multi-frame reliability claim.\"}\n";
    finish(json);
}
} // namespace panorama
