#include "pair_support.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/guided_matching.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
namespace {
std::vector<std::vector<double>> csv(const std::filesystem::path &path, std::size_t columns) {
    std::ifstream in(path);
    std::string line;
    if (!std::getline(in, line))
        throw std::runtime_error("Cannot read diagnostic CSV");
    std::vector<std::vector<double>> rows;
    while (std::getline(in, line)) {
        std::istringstream row(line);
        std::string item;
        std::vector<double> values;
        while (std::getline(row, item, ',')) {
            std::size_t consumed = 0;
            const auto value = std::stod(item, &consumed);
            if (consumed != item.size() || !std::isfinite(value))
                throw std::runtime_error("Invalid diagnostic numeric cell");
            values.push_back(value);
        }
        if (values.size() != columns)
            throw std::runtime_error("Unexpected diagnostic CSV schema");
        rows.push_back(values);
    }
    return rows;
}
double tensor(const panorama::CanonicalPatch &p) {
    double xx = 0, xy = 0, yy = 0;
    for (std::size_t y = 1; y < 8; ++y)
        for (std::size_t x = 1; x < 8; ++x) {
            const double gx = double(p.values[9 * y + x + 1]) - p.values[9 * y + x - 1],
                         gy = double(p.values[9 * (y + 1) + x]) - p.values[9 * (y - 1) + x];
            xx += gx * gx;
            xy += gx * gy;
            yy += gy * gy;
        }
    const double d = std::hypot(xx - yy, 2 * xy), maximum = xx + yy + d;
    return maximum > 1e-15 ? std::max(0., (xx + yy - d) / maximum) : 0;
}
std::optional<double> sample(const panorama::FloatImage &f, panorama::Point2d p) {
    if (p.x < 0 || p.y < 0 || p.x > f.width() - 1 || p.y > f.height() - 1)
        return std::nullopt;
    const auto x = std::size_t(p.x), y = std::size_t(p.y), xx = std::min(x + 1, f.width() - 1),
               yy = std::min(y + 1, f.height() - 1);
    const double u = p.x - x, v = p.y - y;
    return (1 - u) * (1 - v) * f.at(x, y) + u * (1 - v) * f.at(xx, y) + (1 - u) * v * f.at(x, yy) +
           u * v * f.at(xx, yy);
}
double dense_distance(const panorama::FloatImage &a, const panorama::FloatImage &b, const panorama::Homography &h,
                      panorama::Point2d p, panorama::Point2d q) {
    const auto centre = panorama::project(h, p);
    if (!centre)
        return -1;
    std::vector<double> source, target;
    double am = 0, bm = 0;
    for (int y = -12; y <= 12; ++y)
        for (int x = -12; x <= 12; ++x) {
            const auto v = sample(a, {p.x + x, p.y + y});
            const auto predicted = panorama::project(h, {p.x + x, p.y + y});
            const auto w =
                predicted ? sample(b, {predicted->x + q.x - centre->x, predicted->y + q.y - centre->y}) : std::nullopt;
            if (!v || !w)
                return -1;
            source.push_back(*v);
            target.push_back(*w);
            am += *v;
            bm += *w;
        }
    am /= source.size();
    bm /= target.size();
    double as = 0, bs = 0;
    for (std::size_t i = 0; i < source.size(); ++i) {
        as += (source[i] - am) * (source[i] - am);
        bs += (target[i] - bm) * (target[i] - bm);
    }
    if (as < 1e-12 || bs < 1e-12)
        return -1;
    double squared = 0;
    for (std::size_t i = 0; i < source.size(); ++i) {
        const double d = (source[i] - am) / std::sqrt(as) - (target[i] - bm) / std::sqrt(bs);
        squared += d * d;
    }
    return std::sqrt(squared);
}
void write_diagnostic(const std::filesystem::path &output, const panorama::RgbImage &rgb,
                      const std::vector<std::array<double, 7>> &rows) {
    if (rows.empty() || (std::filesystem::exists(output) && !std::filesystem::is_empty(output)))
        throw std::runtime_error("Diagnostic output must be new or empty and have measured points");
    std::filesystem::create_directories(output);
    std::ofstream file(output / "support.csv");
    file << std::setprecision(17)
         << "truth_error,source_tensor_ratio,target_tensor_ratio,ax,ay,dense_actual,dense_reference_position\n";
    auto overlay = rgb;
    for (const auto &r : rows) {
        for (std::size_t i = 0; i < r.size(); ++i)
            file << (i ? "," : "") << r[i];
        file << '\n';
        if (r[3] < 0 || r[4] < 0 || r[3] > rgb.width - 1 || r[4] > rgb.height - 1)
            throw std::runtime_error("Diagnostic source coordinate outside image");
        const int cx = std::lround(r[3]), cy = std::lround(r[4]);
        const std::array<std::uint8_t, 3> colour =
            r[0] > 3 ? std::array<std::uint8_t, 3>{245, 35, 35} : std::array<std::uint8_t, 3>{40, 210, 90};
        for (int y = std::max(0, cy - 5); y <= std::min(int(rgb.height) - 1, cy + 5); ++y)
            for (int x = std::max(0, cx - 5); x <= std::min(int(rgb.width) - 1, cx + 5); ++x)
                if (x == cx || y == cy)
                    std::copy(colour.begin(), colour.end(),
                              overlay.pixels.begin() + 3 * (std::size_t(y) * rgb.width + std::size_t(x)));
    }
    file.flush();
    if (!file)
        throw std::runtime_error("Cannot save support diagnostic CSV");
    using namespace panorama::detail::raster;
    Canvas sheet(1680, rgb.height + 246);
    sheet.rectangle(0, 0, 1680, 120, ink);
    sheet.text(24, 20, "ACCEPTED SUPPORT / REFERENCE DISAGREEMENT", 3, white);
    sheet.text(24, 70, "RED >3 PX / GREEN <=3 PX / DIAGNOSTIC ONLY / REFERENCE NEVER ENTERS THE ESTIMATOR", 2, white);
    sheet.fit(overlay, 24, 144, 800, rgb.height, true);
    sheet.text(864, 150, "INLIERS " + std::to_string(rows.size()), 2);
    std::ostringstream label;
    label << std::fixed << std::setprecision(6) << "REFERENCE P95 " << rows[std::size_t(.95 * (rows.size() - 1))][0]
          << " PX";
    sheet.text(864, 190, label.str(), 2);
    sheet.text(864, 250, "ERROR PX / SOURCE X / SOURCE Y", 2);
    for (std::size_t j = 0; j < std::min<std::size_t>(12, rows.size()); ++j) {
        const auto &r = rows[rows.size() - 1 - j];
        std::ostringstream text;
        text << std::fixed << std::setprecision(3) << r[0] << " / " << r[3] << " / " << r[4];
        sheet.text(864, 286 + 28 * j, text.str(), 2);
    }
    sheet.text(24, rgb.height + 184, "COHERENT IMAGE PATCHES CAN DISAGREE WITH A SINGLE REFERENCE HOMOGRAPHY", 2,
               muted);
    sheet.text(24, rgb.height + 216, "CAUSE NOT PROVEN / NO AUTOMATIC REGION LABEL / THE 3 PX TEST REMAINS FAILED", 2,
               muted);
    sheet.save(output / "support.png");
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc == 4 && std::string_view(argv[1]) == "--stages") {
            const std::filesystem::path root(argv[2]);
            const auto h = verification::read_reference_homography(argv[3]);
            const auto inverse = verification::inverse_reference_homography(h);
            const auto groups = csv(root / "features/right-groups.csv", 5);
            std::cout << std::setprecision(17)
                      << "stage,inliers,reference_p95,reference_rms,native_p95,mean_patch_distance,boundary_points,"
                         "boundary_bad_reference\n";
            for (std::size_t stage = 0; stage < 4; ++stage) {
                const auto file = root / ("stage-" + std::to_string(stage) + ".csv");
                if (!std::filesystem::exists(file))
                    break;
                std::vector<double> errors, native;
                double squared = 0, distance = 0;
                std::size_t boundary = 0, boundary_bad = 0;
                for (const auto &row : csv(file, 11))
                    if (row[9] == 1) {
                        const auto error =
                            verification::reference_transfer_error(h, inverse, row[3], row[4], row[5], row[6]);
                        errors.push_back(error);
                        native.push_back(row[8]);
                        squared += error * error;
                        distance += row[7];
                        const auto group = std::size_t(row[2]);
                        if (group >= groups.size() || groups[group][0] != group)
                            throw std::runtime_error("Stage lost physical target group");
                        if (stage && (std::abs(row[5] - groups[group][1]) >= 2 - 1e-9 ||
                                      std::abs(row[6] - groups[group][2]) >= 2 - 1e-9)) {
                            ++boundary;
                            boundary_bad += error > 3;
                        }
                    }
                if (errors.empty())
                    throw std::runtime_error("Stage has no accepted native correspondences");
                std::sort(errors.begin(), errors.end());
                std::sort(native.begin(), native.end());
                const auto i = (errors.size() - 1) * 95 / 100;
                std::cout << stage << ',' << errors.size() << ',' << errors[i] << ','
                          << std::sqrt(squared / errors.size()) << ',' << native[i] << ',' << distance / errors.size()
                          << ',' << boundary << ',' << boundary_bad << '\n';
            }
            return 0;
        }
        if (argc != 3 && argc != 4)
            throw std::runtime_error("Usage: diagnostic CASE_DIR REFERENCE_H [NEW_OUTPUT_DIR] (evaluation only)");
        const std::filesystem::path root = argv[1];
        const auto a = panorama::gaussian_blur(panorama::to_grayscale(panorama::read_rgb8(root / "left.png")), 1),
                   b = panorama::gaussian_blur(panorama::to_grayscale(panorama::read_rgb8(root / "right.png")), 1);
        const auto h = verification::read_reference_homography(argv[2]);
        const auto inverse = verification::inverse_reference_homography(h);
        const auto matrix = csv(root / "stage-0-model.csv", 9);
        if (matrix.size() != 1)
            throw std::runtime_error("Expected one guiding matrix");
        panorama::Homography estimated;
        std::copy_n(matrix[0].begin(), 9, estimated.begin());
        std::vector<std::array<double, 7>> rows;
        for (const auto &r : csv(root / "reliability/points.csv", 6)) {
            if (r[5] != 1)
                continue;
            const double error = verification::reference_transfer_error(h, inverse, r[0], r[1], r[2], r[3]);
            const auto left = panorama::sample_canonical_patch(a, r[0], r[1], 0),
                       right = panorama::sample_canonical_patch(b, r[2], r[3], 0);
            const auto expected = panorama::project(h, {r[0], r[1]});
            rows.push_back({error, left ? tensor(*left) : -1, right ? tensor(*right) : -1, r[0], r[1],
                            dense_distance(a, b, estimated, {r[0], r[1]}, {r[2], r[3]}),
                            expected ? dense_distance(a, b, estimated, {r[0], r[1]}, *expected) : -1});
        }
        std::sort(rows.begin(), rows.end());
        if (argc == 4)
            write_diagnostic(argv[3], panorama::read_rgb8(root / "left.png"), rows);
        std::cout
            << std::setprecision(17)
            << "truth_error,source_tensor_ratio,target_tensor_ratio,ax,ay,dense_actual,dense_reference_position\n";
        for (auto row : rows) {
            for (std::size_t i = 0; i < row.size(); ++i)
                std::cout << (i ? "," : "") << row[i];
            std::cout << '\n';
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
