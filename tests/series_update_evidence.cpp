#include "series_update_evidence.hpp"
#include "evidence.hpp"
#include "panorama/codecs.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <tuple>
namespace verification {
namespace {
using namespace panorama;
RgbImage overlay(const RgbImage &input, std::span<const SeriesPatchChange> changes, std::size_t columns,
                 std::size_t rows, bool reverse) {
    auto image = input;
    if (changes.size() != 2 * columns * rows)
        return image;
    for (std::size_t y = 0; y < rows; ++y)
        for (std::size_t x = 0; x < columns; ++x) {
            const auto tag = changes[(reverse ? columns * rows : 0) + y * columns + x];
            const auto colour = tag == SeriesPatchChange::regressed        ? std::array<double, 3>{235, 45, 40}
                                : tag == SeriesPatchChange::lost           ? std::array<double, 3>{180, 45, 220}
                                : tag == SeriesPatchChange::improved       ? std::array<double, 3>{30, 200, 90}
                                : tag == SeriesPatchChange::newly_observed ? std::array<double, 3>{40, 140, 230}
                                : tag == SeriesPatchChange::stable         ? std::array<double, 3>{230, 190, 60}
                                                                           : std::array<double, 3>{110, 110, 110};
            const auto cx = std::size_t(std::lround(double(x + 1) * (image.width - 1) / (columns + 1)));
            const auto cy = std::size_t(std::lround(double(y + 1) * (image.height - 1) / (rows + 1)));
            for (std::size_t yy = cy > 10 ? cy - 10 : 0; yy <= std::min(image.height - 1, cy + 10); ++yy)
                for (std::size_t xx = cx > 10 ? cx - 10 : 0; xx <= std::min(image.width - 1, cx + 10); ++xx)
                    for (std::size_t c = 0; c < 3; ++c)
                        image.pixels[3 * (yy * image.width + xx) + c] =
                            std::uint8_t(.35 * input.pixels[3 * (yy * image.width + xx) + c] + .65 * colour[c]);
        }
    return image;
}
RgbImage joined(const RgbImage &a, const RgbImage &b) {
    RgbImage out{a.width + b.width + 24, std::max(a.height, b.height), {}};
    out.pixels.assign(3 * out.width * out.height, 235);
    for (std::size_t y = 0; y < a.height; ++y)
        std::copy_n(a.pixels.begin() + 3 * y * a.width, 3 * a.width, out.pixels.begin() + 3 * y * out.width);
    for (std::size_t y = 0; y < b.height; ++y)
        std::copy_n(b.pixels.begin() + 3 * y * b.width, 3 * b.width,
                    out.pixels.begin() + 3 * (y * out.width + a.width + 24));
    return out;
}
void ring(RgbImage &image, Point2d centre) {
    for (int y = std::max(0, int(std::floor(centre.y)) - 18);
         y <= std::min(int(image.height) - 1, int(std::ceil(centre.y)) + 18); ++y)
        for (int x = std::max(0, int(std::floor(centre.x)) - 18);
             x <= std::min(int(image.width) - 1, int(std::ceil(centre.x)) + 18); ++x) {
            const double radius = std::hypot(x - centre.x, y - centre.y);
            if (radius < 14 || radius > 17)
                continue;
            const auto p = 3 * (std::size_t(y) * image.width + std::size_t(x));
            image.pixels[p] = 255;
            image.pixels[p + 1] = 20;
            image.pixels[p + 2] = 20;
        }
}
} // namespace
void save_series_update_evidence(const std::filesystem::path &output, std::span<const panorama::RgbImage> images,
                                 std::span<const panorama::SeriesEdge> edges,
                                 const panorama::SeriesImageEvidence &pixels,
                                 const panorama::SeriesUpdateGuard &guard) {
    if (guard.edges.size() != edges.size() || pixels.hypotheses.size() != 2)
        throw std::invalid_argument("Invalid guard evidence dimensions");
    std::ofstream report(output / "guard-decision.json"), table(output / "guard-edges.csv"),
        cells(output / "guard-locations.csv"), conflicts(output / "guard-new-raw-conflicts.csv");
    conflicts << std::setprecision(17) << "edge,target,x,y\n";
    report << "{\"status\":\"" << guard.status << "\",\"safe_update\":" << (guard.safe_update ? "true" : "false")
           << ",\"material_gain\":" << (guard.material_gain ? "true" : "false")
           << ",\"adoptable_update\":" << (guard.adoptable_update ? "true" : "false")
           << ",\"reference_used\":false,\"final_panorama_permission\":false,\"reasons\":[";
    for (std::size_t i = 0; i < guard.rejection_reasons.size(); ++i) {
        if (i)
            report << ',';
        report << '"' << guard.rejection_reasons[i] << '"';
    }
    report << "],\"edges\":[";
    table << std::setprecision(17)
          << "edge,source,target,old_inliers,new_inliers,old_fixed_p95,new_fixed_p95,model_drift,old_paired_median,new_"
             "paired_median,old_paired_p95,new_paired_p95,lost_patches,regression_cluster,lost_cluster,reasons\n";
    cells << std::setprecision(17) << "edge,direction,location,before,after,change\n";
    std::size_t worst = 0;
    for (std::size_t i = 0; i < edges.size(); ++i) {
        const auto &r = guard.edges[i];
        if (i)
            report << ',';
        report << "{\"edge\":" << i << ",\"new_raw_conflict_cells\":" << r.new_conflict_centres.size()
               << ",\"reasons\":[";
        for (std::size_t j = 0; j < r.rejection_reasons.size(); ++j) {
            if (j)
                report << ',';
            report << '"' << r.rejection_reasons[j] << '"';
        }
        report << "]}";
        table << i << ',' << edges[i].source << ',' << edges[i].target << ',' << r.before.inliers << ','
              << r.after.inliers << ',' << r.old_support_p95_before << ',' << r.old_support_p95_after << ','
              << r.model_drift_p95 << ',' << r.patch_median_before << ',' << r.patch_median_after << ','
              << r.patch_p95_before << ',' << r.patch_p95_after << ',' << r.lost_patches << ','
              << r.largest_regression_cluster << ',' << r.largest_lost_cluster << ',';
        for (auto reason : r.rejection_reasons)
            table << reason << ';';
        table << '\n';
        for (auto p : r.new_conflict_centres)
            conflicts << i << ',' << edges[i].target << ',' << p.x << ',' << p.y << '\n';
        const auto n = guard.columns * guard.rows;
        for (std::size_t k = 0; k < r.patch_changes.size(); ++k)
            cells << i << ',' << (k >= n) << ',' << k % n << ',' << pixels.hypotheses[0][i].errors[k] << ','
                  << pixels.hypotheses[1][i].errors[k] << ',' << unsigned(r.patch_changes[k]) << '\n';
        if (std::tuple{!r.rejection_reasons.empty(), r.new_conflict_centres.size(), r.largest_regression_cluster,
                       r.largest_lost_cluster} >
            std::tuple{!guard.edges[worst].rejection_reasons.empty(), guard.edges[worst].new_conflict_centres.size(),
                       guard.edges[worst].largest_regression_cluster, guard.edges[worst].largest_lost_cluster})
            worst = i;
    }
    report << "]}\n";
    report.flush();
    table.flush();
    cells.flush();
    conflicts.flush();
    if (!report || !table || !cells || !conflicts)
        throw std::runtime_error("Cannot save update guard evidence");
    if (edges.empty())
        return;
    const auto &e = edges[worst];
    const auto a = overlay(images[e.source], guard.edges[worst].patch_changes, guard.columns, guard.rows, false);
    auto b = overlay(images[e.target], guard.edges[worst].patch_changes, guard.columns, guard.rows, true);
    for (auto centre : guard.edges[worst].new_conflict_centres)
        ring(b, centre);
    write_rgb_png(output / "guard-check-locations.png", joined(a, b));
    const std::vector<MatchEvidencePanel> panel{{"EDGE " + std::to_string(worst) + " / F" + std::to_string(e.source) +
                                                     " FORWARD LEFT / F" + std::to_string(e.target) + " REVERSE RIGHT",
                                                 output / "guard-check-locations.png"}};
    std::string label(guard.status);
    std::replace(label.begin(), label.end(), '_', ' ');
    render_region_sheet(output / "guard-regions.png", panel, "LOCAL UPDATE GUARD / " + label,
                        "GREEN IMPROVED / RED REGRESSED / PURPLE LOST / GREY UNKNOWN / YELLOW STABLE / BLUE NEW",
                        "RED RINGS = NEW RAW CONFLICT CELLS / NO REFERENCE INPUT / THIS OVERLAY IS NOT A PANORAMA.");
}
} // namespace verification
