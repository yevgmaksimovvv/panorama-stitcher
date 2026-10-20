#include "panorama/native_image_geometry_io.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <optional>
#include <stdexcept>

namespace panorama {
namespace {
using Colour = detail::raster::Colour;
constexpr Colour green{20, 180, 70}, amber{235, 170, 0}, red{235, 40, 40}, purple{180, 40, 210},
    gray{145, 150, 155};
void finish(std::ofstream &out) {
    out.flush();
    if (!out)
        throw std::runtime_error("Cannot save native geometry evidence");
}
Colour colour(const NativeGeometryObservation &o) {
    if (!o.eligible)
        return gray;
    if (!o.match_valid)
        return purple;
    return o.symmetric_drift <= 1 ? green : o.symmetric_drift <= 2 ? amber : red;
}
void dot(detail::raster::Canvas &canvas, int x, int y, Colour c) {
    for (int dy = -2; dy <= 2; ++dy)
        for (int dx = -2; dx <= 2; ++dx) {
            const auto xx = x + dx, yy = y + dy;
            if (xx >= 0 && yy >= 0 && xx < int(canvas.image.width) && yy < int(canvas.image.height)) {
                const auto p = 3 * (std::size_t(yy) * canvas.image.width + std::size_t(xx));
                for (std::size_t k = 0; k < 3; ++k)
                    canvas.image.pixels[p + k] = c[k];
            }
        }
}
void line(detail::raster::Canvas &canvas, int x0, int y0, int x1, int y1, Colour c) {
    const auto dx = std::abs(x1 - x0), sx = x0 < x1 ? 1 : -1, dy = -std::abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
    auto error = dx + dy;
    for (std::size_t work = 0; work < 4096; ++work) {
        if (x0 >= 0 && y0 >= 0 && x0 < int(canvas.image.width) && y0 < int(canvas.image.height)) {
            const auto p = 3 * (std::size_t(y0) * canvas.image.width + std::size_t(x0));
            for (std::size_t k = 0; k < 3; ++k)
                canvas.image.pixels[p + k] = c[k];
        }
        if (x0 == x1 && y0 == y1)
            return;
        const auto e = 2 * error;
        if (e >= dy) {
            error += dy;
            x0 += sx;
        }
        if (e <= dx) {
            error += dx;
            y0 += sy;
        }
    }
    throw std::runtime_error("Native geometry diagnostic line escaped drawing budget");
}
struct Fit {
    double x, y, sx, sy;
};
Fit fitted(const RgbImage &image, std::size_t x, std::size_t y, std::size_t width, std::size_t height) {
    const auto ratio = std::min(double(width) / image.width, double(height) / image.height);
    const auto w = std::max<std::size_t>(1, std::size_t(image.width * ratio)),
               h = std::max<std::size_t>(1, std::size_t(image.height * ratio));
    return {double(x + (width - w) / 2), double(y + (height - h) / 2), double(w) / image.width,
            double(h) / image.height};
}
std::pair<int, int> display_point(Fit fit, Point2d p) {
    return {int(std::lround(fit.x + (p.x + .5) * fit.sx - .5)),
            int(std::lround(fit.y + (p.y + .5) * fit.sy - .5))};
}
std::optional<std::array<std::uint8_t, 3>> sample(const RgbImage &image, Point2d p) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || p.x < 0 || p.y < 0 || p.x > image.width - 1 ||
        p.y > image.height - 1)
        return {};
    const auto x = std::size_t(p.x), y = std::size_t(p.y);
    const auto u = p.x - x, v = p.y - y;
    std::array<double, 3> rgb{};
    for (std::size_t dy = 0; dy < 2; ++dy)
        for (std::size_t dx = 0; dx < 2; ++dx) {
            const auto w = (dx ? u : 1 - u) * (dy ? v : 1 - v);
            if (!w)
                continue;
            const auto q =
                std::min(y + dy, image.height - 1) * image.width + std::min(x + dx, image.width - 1);
            for (std::size_t c = 0; c < 3; ++c)
                rgb[c] += w * srgb_to_linear(image.pixels[3 * q + c] / 255.);
        }
    std::array<std::uint8_t, 3> out;
    for (std::size_t c = 0; c < 3; ++c)
        out[c] = std::uint8_t(std::lround(255 * linear_to_srgb(std::clamp(rgb[c], 0., 1.))));
    return out;
}
RgbImage crop(const RgbImage &image, Point2d centre, const std::optional<Homography> &h = {}) {
    RgbImage out{61, 61, std::vector<std::uint8_t>(61 * 61 * 3)};
    for (std::size_t y = 0; y < 61; ++y)
        for (std::size_t x = 0; x < 61; ++x) {
            const Point2d p{centre.x + double(x) - 30, centre.y + double(y) - 30};
            const auto q = h ? project(*h, p) : std::optional{p};
            const auto rgb = q ? sample(image, *q) : std::nullopt;
            const auto value = rgb.value_or(Colour{238, 242, 246});
            for (std::size_t c = 0; c < 3; ++c)
                out.pixels[3 * (y * 61 + x) + c] = value[c];
        }
    return out;
}
} // namespace
void write_native_image_geometry(const std::filesystem::path &root, std::span<const RgbImage> images,
                                 std::span<const Homography> poses, const NativeImageGeometryAudit &audit,
                                 const NativeImageGeometryConfig &c) {
    namespace fs = std::filesystem;
    if (fs::exists(root) || !audit.processing_completed || poses.size() != images.size() ||
        audit.configuration != c || audit.original_poses.size() != poses.size() ||
        !std::equal(poses.begin(), poses.end(), audit.original_poses.begin()) ||
        audit.original_fingerprints.size() != images.size() || audit.columns != c.columns ||
        audit.rows != c.rows || audit.observations.size() != audit.pairs.size() * 2 * c.columns * c.rows)
        throw std::invalid_argument("Incomplete or existing native image-geometry output");
    for (std::size_t i = 0; i < images.size(); ++i)
        if (rgb8_fingerprint(images[i]) != audit.original_fingerprints[i])
            throw std::invalid_argument("Native geometry export original RGB changed");
    fs::create_directories(root);
    std::ofstream config(root / "config.csv"), data(root / "observations.csv"), pairs(root / "pairs.csv"),
        matrices(root / "poses.csv"), sources(root / "sources.csv");
    config << std::setprecision(17)
           << "columns,rows,patch_radius,search_radius,minimum_matches,maximum_failure_cluster,minimum_"
              "stddev,minimum_corner_fraction,maximum_patch_distance,uniqueness_ratio,maximum_roundtrip,"
              "maximum_median_drift,maximum_p95_drift,minimum_match_fraction,minimum_hull_fraction\n"
           << c.columns << ',' << c.rows << ',' << c.patch_radius << ',' << c.search_radius << ','
           << c.minimum_matches << ',' << c.maximum_failure_cluster << ',' << c.minimum_stddev << ','
           << c.minimum_corner_fraction << ',' << c.maximum_patch_distance << ',' << c.uniqueness_ratio << ','
           << c.maximum_roundtrip << ',' << c.maximum_median_drift << ',' << c.maximum_p95_drift << ','
           << c.minimum_match_fraction << ',' << c.minimum_hull_fraction << '\n';
    data << std::setprecision(17)
         << "pair,reverse,cell,source,target,sx,sy,px,py,mx,my,rx,ry,source_std,corner,predicted_distance,"
            "best_distance,second_distance,backward_distance,roundtrip,forward_drift,backward_drift,"
            "symmetric_drift,eligible,match_valid,status\n";
    for (const auto &o : audit.observations)
        data << o.pair << ',' << unsigned(o.reverse) << ',' << o.cell << ',' << o.source << ',' << o.target
             << ',' << o.source_point.x << ',' << o.source_point.y << ',' << o.predicted.x << ','
             << o.predicted.y << ',' << o.matched.x << ',' << o.matched.y << ',' << o.returned.x << ','
             << o.returned.y << ',' << o.source_stddev << ',' << o.corner_fraction << ','
             << o.predicted_distance << ',' << o.best_distance << ',' << o.second_distance << ','
             << o.backward_distance << ',' << o.roundtrip << ',' << o.forward_drift << ',' << o.backward_drift
             << ',' << o.symmetric_drift << ',' << unsigned(o.eligible) << ',' << unsigned(o.match_valid)
             << ',' << o.status << '\n';
    pairs << std::setprecision(17)
          << "pair,first,second,required,assessable,supported,planned,eligible,matched,match_fraction,median_"
             "drift,p95_drift,drift_exceeded,largest_failure_cluster,hull_first,hull_second,reasons\n";
    std::size_t supported = 0, required = 0;
    for (std::size_t i = 0; i < audit.pairs.size(); ++i) {
        const auto &p = audit.pairs[i];
        supported += p.supported;
        required += p.required;
        pairs << i << ',' << p.first << ',' << p.second << ',' << unsigned(p.required) << ','
              << unsigned(p.assessable) << ',' << unsigned(p.supported) << ',' << p.planned << ','
              << p.eligible << ',' << p.matched << ',' << p.match_fraction << ',' << p.median_drift << ','
              << p.p95_drift << ',' << p.drift_exceeded << ',' << p.largest_failure_cluster << ','
              << p.hull_fraction[0] << ',' << p.hull_fraction[1] << ',';
        for (std::size_t j = 0; j < p.reasons.size(); ++j) {
            if (j)
                pairs << '|';
            pairs << p.reasons[j];
        }
        pairs << '\n';
        using namespace detail::raster;
        Canvas sheet(1680, 1080);
        sheet.rectangle(0, 0, 1680, 100, ink);
        sheet.text(24, 20, "NATIVE IMAGE GEOMETRY / ORIGINAL RGB ONLY", 3, white);
        sheet.text(24, 68, "FIXED GRID / LOCAL SHIFT MEASURED - NO POSE UPDATES / BOTH DIRECTIONS IN CSV", 2,
                   white);
        sheet.fit(images[p.first], 24, 125, 800, 450, true);
        sheet.fit(images[p.second], 856, 125, 800, 450, true);
        const auto left = fitted(images[p.first], 24, 125, 800, 450),
                   right = fitted(images[p.second], 856, 125, 800, 450);
        const NativeGeometryObservation *selected = nullptr;
        for (const auto &o : audit.observations)
            if (o.pair == i) {
                const auto fit = o.reverse ? right : left;
                const auto [x, y] = display_point(fit, o.source_point);
                dot(sheet, x, y, colour(o));
                if (!o.reverse && o.eligible && o.best_distance >= 0) {
                    const auto [tx, ty] = display_point(right, o.matched);
                    line(sheet, x, y, tx, ty, colour(o));
                    dot(sheet, tx, ty, colour(o));
                }
                if (o.match_valid && (!selected || o.symmetric_drift > selected->symmetric_drift))
                    selected = &o;
            }
        sheet.text(24, 596, "GREEN <= 1 PX / YELLOW 1-2 / RED > 2 / PURPLE UNRESOLVED / GREY UNOBSERVABLE",
                   2);
        sheet.text(24, 626,
                   "PAIR F" + std::to_string(p.first) + "-F" + std::to_string(p.second) + " / MATCHED " +
                       std::to_string(p.matched) + " OF " + std::to_string(p.eligible) + " / P95 " +
                       std::to_string(p.p95_drift) + " NATIVE PX",
                   2);
        if (selected) {
            const auto back = invert_homography(poses[selected->target]);
            const auto h = back ? multiply_homographies(*back, poses[selected->source]) : std::nullopt;
            if (!h)
                throw std::logic_error("Native geometry crop pose unavailable");
            const auto a = crop(images[selected->source], selected->source_point),
                       b = crop(images[selected->target], selected->source_point, h);
            auto checker = a;
            for (std::size_t y = 0; y < 61; ++y)
                for (std::size_t x = 0; x < 61; ++x)
                    if ((x / 8 + y / 8) % 2)
                        for (std::size_t k = 0; k < 3; ++k)
                            checker.pixels[3 * (y * 61 + x) + k] = b.pixels[3 * (y * 61 + x) + k];
            sheet.fit(a, 24, 675, 520, 280, true);
            sheet.fit(b, 580, 675, 520, 280, true);
            sheet.fit(checker, 1136, 675, 520, 280, true);
            sheet.text(24, 974, "SOURCE ORIGINAL", 2);
            sheet.text(580, 974, "TARGET WARPED WITH H ONLY", 2);
            sheet.text(1136, 974, "UNCORRECTED CHECKER", 2);
            sheet.text(24, 1010, "61 X 61 NATIVE PATCH / MAX MEASURED DRIFT / MEASURED SHIFT NEVER APPLIED",
                       2, muted);
        } else
            sheet.text(24, 760, "NO UNIQUE BIDIRECTIONAL NATIVE MATCH / UNKNOWN IS NOT ZERO ERROR", 2, muted);
        sheet.text(24, 1052,
                   p.supported ? "PAIR IMAGE EVIDENCE SUPPORTED - NOT CAMERA OR FINAL PANORAMA CERTIFICATION"
                               : "PAIR IMAGE EVIDENCE REFUSED - ALL FAILED GRID ATTEMPTS RETAINED",
                   2, muted);
        sheet.save(root / ("pair-F" + std::to_string(p.first) + "-F" + std::to_string(p.second) + ".png"));
    }
    matrices << std::setprecision(17) << "frame,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
    sources << "frame,width,height,rgb_key\n";
    for (std::size_t i = 0; i < images.size(); ++i) {
        matrices << i;
        for (auto value : poses[i])
            matrices << ',' << value;
        matrices << '\n';
        sources << i << ',' << images[i].width << ',' << images[i].height << ','
                << audit.original_fingerprints[i] << '\n';
    }
    finish(config);
    finish(data);
    finish(pairs);
    finish(matrices);
    finish(sources);
    std::ofstream json(root / "metrics.json");
    json << std::setprecision(17)
         << "{\"processing_completed\":true,\"own_cpp_original_image_audit\":true,\"original_rgb_only\":true,"
            "\"working_or_panorama_rgb_used\":false,\"pose_updates_applied\":false,\"all_fixed_grid_attempts_"
            "retained\":true,\"required_graph_connected\":"
         << (audit.required_graph_connected ? "true" : "false")
         << ",\"native_image_alignment_supported\":" << (audit.image_alignment_supported ? "true" : "false")
         << ",\"frames\":" << images.size() << ",\"original_pixels\":" << audit.original_pixels
         << ",\"planned_observations\":" << audit.observations.size() << ",\"pairs\":" << audit.pairs.size()
         << ",\"required_pairs\":" << required << ",\"supported_pairs\":" << supported
         << ",\"native_p95_drift_limit\":" << c.maximum_p95_drift
         << ",\"native_roundtrip_limit\":" << c.maximum_roundtrip
         << ",\"scene_independent\":false,\"native_geometry_certified\":false,\"native_photometry_"
            "validated\":false,\"native_quality_certified\":false,\"final_panorama_written\":false,"
            "\"training_run\":false}\n";
    finish(json);
}
} // namespace panorama
