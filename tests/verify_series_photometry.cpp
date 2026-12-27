#include "fixtures.hpp"
#include "json_root_flag.hpp"
#include "pair_support.hpp"
#include "panorama/codecs.hpp"
#include "panorama/resampling.hpp"
#include "reference_colour_descriptor.hpp"
#include "reference_low_band.hpp"
#include "series_cli.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
namespace {
using namespace panorama;
namespace fs = std::filesystem;
using Matrix = std::array<long double, 9>;
using Point = std::array<long double, 2>;
using Colour = std::array<long double, 3>;
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
std::string read(const fs::path &path) {
    std::ifstream in(path);
    require(bool(in), "Missing photometric evidence");
    return {std::istreambuf_iterator<char>(in), {}};
}
using Table = std::vector<std::vector<std::string>>;
Table table(const fs::path &path, std::size_t columns) {
    std::istringstream in(read(path));
    std::string line;
    std::getline(in, line);
    Table rows;
    while (std::getline(in, line)) {
        std::istringstream row(line);
        std::string field;
        std::vector<std::string> values;
        while (std::getline(row, field, ','))
            values.push_back(field);
        require(values.size() == columns, "Unexpected photometry CSV schema");
        rows.push_back(std::move(values));
    }
    return rows;
}
long double number(const std::string &text) {
    std::size_t used = 0;
    const auto value = std::stold(text, &used);
    require(used == text.size() && std::isfinite(value), "Nonfinite or malformed numeric photometry evidence");
    return value;
}
std::vector<std::array<float, 3>> read_rgb_pfm(const fs::path &path, std::size_t expected_width,
                                               std::size_t expected_height) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    std::ifstream in(path, std::ios::binary);
    std::string magic;
    std::size_t width = 0, height = 0;
    double scale = 0;
    in >> magic >> width >> height >> scale;
    require(bool(in) && magic == "PF" && width == expected_width && height == expected_height && std::abs(scale) == 1 &&
                in.get() == '\n',
            "Malformed floating RGB header/extent/scale");
    require(width * height <= 8000000, "Floating RGB verification budget exceeded");
    std::vector<std::array<float, 3>> result(width * height);
    for (std::size_t y = height; y-- > 0;)
        for (std::size_t x = 0; x < width; ++x)
            for (std::size_t c = 0; c < 3; ++c) {
                std::array<unsigned char, 4> bytes{};
                in.read(reinterpret_cast<char *>(bytes.data()), 4);
                require(bool(in), "Truncated floating RGB data");
                std::uint32_t bits = 0;
                for (std::size_t b = 0; b < 4; ++b)
                    bits |= std::uint32_t(bytes[scale < 0 ? b : 3 - b]) << (8 * b);
                const auto value = std::bit_cast<float>(bits);
                require(std::isfinite(value), "Nonfinite floating RGB payload");
                result[y * width + x][c] = value;
            }
    require(in.peek() == std::char_traits<char>::eof(), "Floating RGB payload has extra samples");
    return result;
}
std::size_t integer(const std::string &text) {
    const auto value = number(text);
    require(value >= 0 && value == std::floor(value) && value <= 100000000, "Invalid photometry index");
    return std::size_t(value);
}
Matrix inverse(const Matrix &h) {
    return {h[4] * h[8] - h[5] * h[7], h[2] * h[7] - h[1] * h[8], h[1] * h[5] - h[2] * h[4],
            h[5] * h[6] - h[3] * h[8], h[0] * h[8] - h[2] * h[6], h[2] * h[3] - h[0] * h[5],
            h[3] * h[7] - h[4] * h[6], h[1] * h[6] - h[0] * h[7], h[0] * h[4] - h[1] * h[3]};
}
Point project(const Matrix &h, Point p) {
    const auto w = h[6] * p[0] + h[7] * p[1] + h[8];
    require(std::abs(w) > 1e-18L, "Independent photometry projection has a pole");
    return {(h[0] * p[0] + h[1] * p[1] + h[2]) / w, (h[3] * p[0] + h[4] * p[1] + h[5]) / w};
}
long double decode(unsigned code) {
    const auto value = code / 255.L;
    return value <= .04045L ? value / 12.92L : std::pow((value + .055L) / 1.055L, 2.4L);
}
int encode(long double value) {
    value = std::clamp(value, 0.L, 1.L);
    return int(std::llround(255 * (value <= .0031308L ? 12.92L * value : 1.055L * std::pow(value, 1 / 2.4L) - .055L)));
}
Colour sample(const RgbImage &image, Point point, bool cached_float) {
    require(point[0] >= -1e-8L && point[1] >= -1e-8L && point[0] <= image.width - 1 + 1e-8L &&
                point[1] <= image.height - 1 + 1e-8L,
            "Published source is independently unavailable");
    point[0] = std::clamp(point[0], 0.L, (long double)image.width - 1);
    point[1] = std::clamp(point[1], 0.L, (long double)image.height - 1);
    const auto x = std::size_t(point[0]);
    const auto y = std::size_t(point[1]);
    const auto u = point[0] - x;
    const auto v = point[1] - y;
    Colour colour{};
    for (std::size_t c = 0; c < 3; ++c) {
        for (std::size_t dy = 0; dy < 2; ++dy)
            for (std::size_t dx = 0; dx < 2; ++dx) {
                const auto code = image.pixels[3 * (std::min(y + dy, image.height - 1) * image.width +
                                                    std::min(x + dx, image.width - 1)) +
                                               c];
                const auto value = cached_float ? (long double)float(decode(code)) : decode(code);
                colour[c] += (dx ? u : 1 - u) * (dy ? v : 1 - v) * value;
            }
        if (cached_float)
            colour[c] = float(colour[c]);
    }
    return colour;
}
struct Map {
    Colour gain{}, bias{};
};
struct Oracle {
    std::size_t mean_channels = 0, rgb_channels = 0;
    int max_rgb_error = 0;
    long double max_mean_error = 0;
    long double composed_clean_mse = -1, checker_clean_mse = -1;
    std::size_t seam_edges = 0;
    long double maximum_seam_excess = 0, maximum_actual_excess = 0;
    long double maximum_float_error = 0;
    std::size_t float_channels = 0, framed_pixels = 0;
};
std::string metric_token(const std::string &json, std::string_view name) {
    const auto key = "\"" + std::string(name) + "\":";
    const auto at = json.find(key);
    require(at != std::string::npos && json.find(key, at + key.size()) == std::string::npos,
            "Missing or duplicate evidence metric");
    const auto first = at + key.size(), end = json.find_first_of(",}", first);
    require(end != std::string::npos, "Unterminated evidence metric");
    return json.substr(first, end - first);
}
long double metric_number(const std::string &json, std::string_view name) {
    return number(metric_token(json, name));
}
void verify_frame(const fs::path &folder, const RgbImage &full, const RgbImage &coverage, long double ox,
                  long double oy, const RgbImage *range, Oracle &result) {
    const auto rows = table(folder / "frame.csv", 9);
    require(rows.size() == 1, "Missing exact framing coordinates");
    const auto &row = rows[0];
    const auto x0 = integer(row[0]), y0 = integer(row[1]), width = integer(row[2]), height = integer(row[3]);
    require(width && height && x0 < full.width && y0 < full.height && width <= full.width - x0 &&
                height <= full.height - y0 && integer(row[4]) == full.width && integer(row[5]) == full.height &&
                number(row[6]) == ox + x0 && number(row[7]) == oy + y0,
            "Framing changed the projection chart or lost its native pixel offset");
    const auto framed = read_rgb8(folder / "panorama-framed.png");
    require(framed.width == width && framed.height == height, "Framed output dimensions disagree with its exact crop");
    RgbImage framed_range{0, 0, {}};
    if (range) {
        framed_range = read_rgb8(folder / "panorama-framed-range-preserved.png");
        require(framed_range.width == width && framed_range.height == height,
                "Range-preserved frame has a different rectangle");
    }
    std::size_t covered = 0;
    for (std::size_t p = 0; p < full.width * full.height; ++p)
        covered += coverage.pixels[3 * p] != 0;
    require(integer(row[8]) == covered - width * height, "Framing concealed discarded observed pixels");
    for (std::size_t y = 0; y < height; ++y)
        for (std::size_t x = 0; x < width; ++x) {
            const auto parent = (y + y0) * full.width + x + x0;
            for (std::size_t c = 0; c < 3; ++c) {
                require(coverage.pixels[3 * parent + c] == 255 &&
                            framed.pixels[3 * (y * width + x) + c] == full.pixels[3 * parent + c],
                        "Framed pixels contain holes, synthesis, resampling or incorrect coordinates");
                if (range)
                    require(framed_range.pixels[3 * (y * width + x) + c] == range->pixels[3 * parent + c],
                            "Framing changed the range-preserved preview");
            }
        }
    // Independent optimum proof: enumerate row bands and their longest fully
    // observed horizontal runs. The supplied valid rectangle is only a lower
    // bound for pruning; the production monotone-stack routine is never called.
    const auto pixels = width * height, min_height = (pixels + full.width - 1) / full.width;
    const auto count = full.height - min_height + 1;
    require(std::uint64_t(count) * (count + 1) / 2 * full.width <= 300000000ULL,
            "Independent frame optimum proof exceeds its work budget");
    std::vector<std::uint32_t> missing((full.height + 1) * full.width);
    for (std::size_t y = 0; y < full.height; ++y)
        for (std::size_t x = 0; x < full.width; ++x)
            missing[(y + 1) * full.width + x] =
                missing[y * full.width + x] + (coverage.pixels[3 * (y * full.width + x)] == 0);
    for (std::size_t top = 0; top + min_height <= full.height; ++top)
        for (auto bottom = top + min_height; bottom <= full.height; ++bottom) {
            std::size_t run = 0;
            for (std::size_t x = 0; x < full.width; ++x) {
                run = missing[bottom * full.width + x] == missing[top * full.width + x] ? run + 1 : 0;
                const auto area = run * (bottom - top), left = x + 1 - run;
                require(area < pixels || (area == pixels &&
                                          (run < width || (run == width && (top > y0 || (top == y0 && left >= x0))))),
                        "An independently enumerated observed rectangle is larger or wins the framing tie-break");
            }
        }
    result.framed_pixels = pixels;
}
void framing_verifier_self_test(const fs::path &requested) {
    const auto root =
        requested / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    require(fs::create_directories(root), "Framing verifier output already exists");
    RgbImage full{7, 5, std::vector<std::uint8_t>(7 * 5 * 3)},
        coverage{7, 5, std::vector<std::uint8_t>(7 * 5 * 3, 255)};
    for (std::size_t p = 0; p < full.pixels.size(); ++p)
        full.pixels[p] = std::uint8_t(p * 17 % 256);
    full.pixels[0] = full.pixels[1] = full.pixels[2] = 0;
    for (const auto p : {std::size_t(6), std::size_t(34)})
        for (std::size_t c = 0; c < 3; ++c)
            coverage.pixels[3 * p + c] = 0;
    const auto make = [&](std::string_view name, std::size_t x0, std::size_t width, bool corrupt, bool wrong_origin) {
        const auto folder = root / std::string(name);
        fs::create_directory(folder);
        RgbImage copy{width, 5, std::vector<std::uint8_t>(width * 5 * 3)};
        for (std::size_t y = 0; y < 5; ++y)
            for (std::size_t x = 0; x < width; ++x)
                for (std::size_t c = 0; c < 3; ++c)
                    copy.pixels[3 * (y * width + x) + c] = full.pixels[3 * (y * 7 + x + x0) + c];
        if (corrupt)
            copy.pixels[0] ^= 1;
        write_rgb_png(folder / "panorama-framed.png", copy);
        std::ofstream frame(folder / "frame.csv");
        frame << "x,y,width,height,full_width,full_height,surface_origin_x,surface_origin_y,discarded_observed_pixels\n"
              << x0 << ",0," << width << ",5,7,5," << -11 + std::ptrdiff_t(x0) + (wrong_origin ? 1 : 0) << ",3,"
              << 33 - width * 5 << '\n';
        frame.close();
        require(bool(frame), "Cannot save framing verifier control");
        return folder;
    };
    Oracle valid;
    verify_frame(make("valid", 0, 6, false, false), full, coverage, -11, 3, nullptr, valid);
    require(valid.framed_pixels == 30, "Correct framing verifier control did not pass");
    const std::array<fs::path, 4> bad{
        make("smaller_but_observed", 0, 5, false, false), make("crosses_missing_pixels", 1, 6, false, false),
        make("altered_pixel", 0, 6, true, false), make("wrong_projection_origin", 0, 6, false, true)};
    for (const auto &folder : bad) {
        bool rejected = false;
        try {
            Oracle r;
            verify_frame(folder, full, coverage, -11, 3, nullptr, r);
        } catch (const std::exception &) {
            rejected = true;
        }
        require(rejected, "Independent verifier accepted an invalid/lossy/nonmaximal presentation frame");
    }
    std::cout << "PASS framing verifier: valid black content, nonmaximal crop, missing coverage, altered RGB, "
                 "projection origin\n";
}
struct CorrespondencePolicy {
    std::size_t radius = 0;
    bool training_colour = false;
};
CorrespondencePolicy correspondence_policy(const std::string &metadata, std::size_t patch_radius) {
    const auto descriptor = metric_token(metadata, "correspondence_descriptor");
    const auto radius = integer(metric_token(metadata, "correspondence_window_radius"));
    const auto selection = metric_token(metadata, "cohort_selection");
    require((descriptor == "\"pixel_values\"" && radius == 0) ||
                (descriptor == "\"colour_window_means_v1\"" && radius >= 1 && radius <= 4 && radius == patch_radius),
            "Unknown or inconsistent colour correspondence descriptor/radius");
    require(selection == "\"training_colour_consistency_v2\"" || selection == "\"geometry_only_v1\"",
            "Unknown colour cohort policy");
    return {radius, selection == "\"training_colour_consistency_v2\""};
}
template <class Mapper>
void verify_distance(const std::vector<std::string> &row, const RgbImage &source, const RgbImage &target,
                     Point centre, std::size_t channel, const Mapper &map, const Matrix &h, std::size_t radius) {
    using namespace verification::reference_deformation;
    const auto recorded = number(row[10]);
    if (recorded == -1 && !integer(row[8])) return;
    require(integer(row[8]) == 1, "Native distance lacks a search footprint");
    const auto distance = radius ? window_distance(source, target, centre, channel, map, h, radius)
                                 : patch_distance(source, target, centre, channel, map);
    if (!distance && recorded == -1) return;
    require(distance && std::abs(*distance - recorded) < 2e-6L,
            "Native colour-cohort distance differs from independent original-RGB patch sums");
}
struct Cohort {
    bool colour_supported = false, contrary = false, displacement = false;
    void observe(const std::vector<std::string> &row, bool verified_any) {
        if (verified_any || integer(row[5]) || !integer(row[6]) ||
            row[15] == "native_sampling_work_or_metric_unproved" || row[15] == "native_nonlinear_mapping_unproved")
            return;
        displacement |= integer(row[9]) && number(row[14]) > 2;
        contrary |= number(row[10]) > .35L || displacement;
    }
    bool admits(const std::vector<std::string> &row, bool verified_any) const {
        if (verified_any) return true;
        if (!colour_supported) return !contrary;
        return !displacement || !integer(row[9]) || number(row[14]) <= 2;
    }
};
// Rebuild the inner split without any final holdout rows. Only the complete
// training model may explain appearance failures, never measured motion.
bool check_proposal(const std::vector<std::string> &proposal, const std::vector<Point> &samples,
                    std::size_t minimum_training, std::size_t minimum_validation, long double minimum_correlation) {
    const auto held_out = (samples.size() + 3) / 4, training = samples.size() - held_out;
    require(integer(proposal[3]) == training && integer(proposal[4]) == held_out,
            "Training colour proposal changed its inner split");
    const auto &reason = proposal[10];
    const bool supported = reason == "supported_affine_relation";
    require(integer(proposal[2]) == std::size_t(supported), "Inconsistent training colour proposal");
    if (training < minimum_training || held_out < minimum_validation) {
        require(reason == "insufficient_observations" || (samples.empty() && reason == "not_evaluated"),
                "Insufficient training data were used as a colour model");
        return false;
    }
    if (reason == "insufficient_variation" || reason == "unsupported_gain") return false;
    // Evaluate the reported affine proposal on every fourth training window.
    // Residual limits are expressed in the narrower training range.
    const auto range = [&](int c) {
        std::vector<long double> v;
        for (std::size_t i = 0; i < samples.size(); ++i)
            if (i % 4) v.push_back(samples[i][c]);
        std::sort(v.begin(), v.end());
        return v[9 * (training - 1) / 10] - v[(training - 1) / 10];
    };
    const auto gain = number(proposal[5]), bias = number(proposal[6]);
    require(gain > 0, "Invalid training colour gain");
    const auto scale = range(0) >= range(1) ? 1.L : 1 / gain;
    std::vector<long double> errors;
    long double sx = 0, sy = 0, xx = 0, yy = 0, xy = 0;
    for (std::size_t i = 0; i < samples.size(); i += 4) {
        const auto [x, y] = samples[i];
        errors.push_back(std::abs(gain * x + bias - y) * scale);
        sx += x;
        sy += y;
    }
    for (std::size_t i = 0; i < samples.size(); i += 4) {
        const auto x = samples[i][0] - sx / held_out, y = samples[i][1] - sy / held_out;
        xx += x * x;
        yy += y * y;
        xy += x * y;
    }
    std::sort(errors.begin(), errors.end());
    const auto correlation = xx > 0 && yy > 0 ? xy / std::sqrt(xx * yy) : 0;
    const bool excessive = errors[(held_out - 1) / 2] > number(proposal[8]) ||
                           errors[19 * (held_out - 1) / 20] > number(proposal[9]);
    const auto expected = correlation < minimum_correlation ? "weak_validation_correlation"
                          : excessive ? "contradictory_validation_residual" : "supported_affine_relation";
    require(reason == expected && std::abs(number(proposal[7]) - correlation) < 1e-8L,
            "Reported colour proposal disagrees with training-only holdout");
    return supported;
}
void correspondence_self_test() {
    const auto rejects = [](auto check) {
        try {
            check();
        } catch (const std::runtime_error &) {
            return;
        }
        throw std::runtime_error("Independent verifier accepted invalid colour evidence");
    };
    const auto policy = [](std::string descriptor, int radius) {
        return correspondence_policy("{\"correspondence_descriptor\":\"" + descriptor +
                                     "\",\"correspondence_window_radius\":" + std::to_string(radius) +
                                     ",\"cohort_selection\":\"geometry_only_v1\"}", 3);
    };
    rejects([&] { policy("unknown", 3); });
    rejects([&] { policy("pixel_values", 3); });
    rejects([&] { policy("colour_window_means_v1", 2); });
    rejects([&] { policy("colour_window_means_v1", 0); });

    // Unit impulses one pixel apart. For pixels the squared distance is
    // 2*121/120. The 7x7 box with aperture [1,6,1]/8 has 1D weights
    // [1,7,8,8,8,8,8,7,1]/56, squared sum 420/56² and lag-one dot 382/56².
    RgbImage a{33, 33, std::vector<std::uint8_t>(33 * 33 * 3)}, b = a;
    a.pixels[3 * (16 * 33 + 16)] = b.pixels[3 * (16 * 33 + 17)] = 255;
    std::vector<std::string> row(16, "0");
    row[6] = row[8] = "1";
    const auto test = [&](CorrespondencePolicy config, std::string expected) {
        const auto check = [&] {
            verify_distance(row, a, b, {16, 16}, 0, [](Point p) { return p; },
                            Matrix{1, 0, 0, 0, 1, 0, 0, 0, 1}, config.radius);
        };
        row[10] = expected;
        check();
        row[10] = std::to_string(number(expected) + .000003L);
        rejects(check);
        row[10] = "-1";
        rejects(check);
    };
    test(policy("pixel_values", 0), "1.420093893609386");
    test(policy("colour_window_means_v1", 3), "0.579279655002299");

    row[10] = "0.5";
    Cohort supported{true}, sparse;
    row[15] = "native_sampling_work_or_metric_unproved";
    sparse.observe(row, false);
    require(sparse.admits(row, false), "Unknown geometry was treated as a measured contradiction");
    row[15] = "patch_mismatch_or_low_target_texture";
    row[5] = "1";
    sparse.observe(row, false);
    require(sparse.admits(row, false), "Outer holdout changed training admission");
    row[5] = "0";
    sparse.observe(row, false);
    supported.observe(row, false);
    require(supported.admits(row, false) && !sparse.admits(row, false) && sparse.admits(row, true),
            "Colour support or RGB agreement lost in cohort selection");
    row[9] = "1";
    row[14] = "3";
    row[15] = "native_drift_exceeded";
    supported.observe(row, false);
    require(!supported.admits(row, false), "Colour model concealed measured displacement");
    row[9] = "0";
    require(supported.admits(row, false), "Displacement removed unrelated observations");
    std::vector<std::string> proposal{"0", "0", "0", "3", "1", "1", "0", "0", "0", "0", "insufficient_observations"};
    require(!check_proposal(proposal, std::vector<Point>(4), 128, 32, .94L), "Sparse training gained colour support");
    proposal[2] = "1";
    proposal[10] = "supported_affine_relation";
    rejects([&] { check_proposal(proposal, std::vector<Point>(4), 128, 32, .94L); });
    std::cout << "PASS independent colour descriptors, corrupt distances and training cohort controls\n";
}
Oracle verify(const fs::path &root, const std::vector<RgbImage> &images, bool accepted) {
    const auto folder = root / "photometry";
    const auto edges = table(folder / "edges.csv", 11);
    const auto channel_rows = table(folder / "channels.csv", 16);
    const auto observations = table(folder / "observations.csv", 17);
    const auto models = table(folder / "sampling-models.csv", 10);
    const auto fields = verification::reference_deformation::read(folder, images.size());
    const auto metadata = read(folder / "metrics.json");
    const bool has_correspondence_policy = metadata.find("\"correspondence_policy\"") != std::string::npos;
    const bool qualified = has_correspondence_policy &&
                           verification::json_root_flag(metadata, "native_correspondences_required");
    require(qualified || !fs::exists(folder / "correspondence-geometry.csv"),
            "Legacy photometry metadata cannot hide a correspondence cohort");
    std::vector<std::vector<std::uint8_t>> geometry_masks(edges.size()), geometry_seen(edges.size());
    Table correspondence_rows;
    const auto radius = integer(metric_token(metadata, "patch_radius"));
    require(radius >= 1 && radius <= 4, "Invalid photometry patch radius");
    const auto policy = qualified ? correspondence_policy(metadata, radius) : CorrespondencePolicy{};
    std::vector<std::array<Cohort, 3>> cohorts(edges.size());
    std::vector<std::vector<bool>> verified_any(edges.size());
    std::vector<std::vector<std::array<std::size_t, 3>>> correspondence_index(edges.size());
    for (std::size_t e = 0; e < edges.size(); ++e) {
        const auto count = integer(edges[e][9]);
        geometry_masks[e].assign(count, qualified ? 0 : 7);
        geometry_seen[e].assign(count, 0);
        verified_any[e].assign(count, false);
        correspondence_index[e].resize(count);
    }
    if (qualified) {
        correspondence_rows = table(folder / "correspondence-geometry.csv", 16);
        require(correspondence_rows.size() == observations.size(),
                "Native colour cohorts lost measured channel attempts");
        for (std::size_t i = 0; i < correspondence_rows.size(); ++i) {
            const auto &r = correspondence_rows[i];
            const auto e = integer(r[0]), k = integer(r[1]), c = integer(r[2]);
            require(e < edges.size() && k < geometry_masks[e].size() && c < 3 &&
                        !(geometry_seen[e][k] & (1U << c)),
                    "Duplicate or invalid colour correspondence row");
            verified_any[e][k] =
                verified_any[e][k] || (integer(r[9]) && number(r[10]) >= 0 && number(r[10]) <= .35L &&
                                       number(r[14]) >= 0 && number(r[14]) <= 2);
            require(!integer(r[9]) || integer(r[8]), "A native match lacks an observable search footprint");
            geometry_seen[e][k] |= std::uint8_t(1U << c);
            correspondence_index[e][k][c] = i;
        }
        if (policy.training_colour) {
            const auto proposals = table(folder / "training-colour-proposals.csv", 11);
            require(proposals.size() == 3 * edges.size(), "Missing training colour proposal");
            const auto train = integer(metric_token(metadata, "minimum_training"));
            const auto validation = integer(metric_token(metadata, "minimum_validation"));
            const auto correlation = metric_number(metadata, "minimum_correlation");
            require(train >= 16 && validation >= 8 && correlation > 0 && correlation < 1, "Invalid colour gates");
            std::vector<std::array<std::vector<Point>, 3>> training(edges.size());
            std::vector<std::array<std::size_t, 3>> next(edges.size());
            for (const auto &row : observations) {
                const auto e = integer(row[0]), c = integer(row[7]);
                require(e < edges.size() && c < 3 && integer(row[1]) == next[e][c]++,
                        "Training colour windows lost their order");
                if (!integer(row[2]) && integer(row[16]))
                    training[e][c].push_back({number(row[8]), number(row[9])});
            }
            for (std::size_t i = 0; i < proposals.size(); ++i) {
                const auto e = i / 3, c = i % 3;
                require(integer(proposals[i][0]) == e && integer(proposals[i][1]) == c,
                        "Training colour proposal lost edge/channel identity");
                cohorts[e][c].colour_supported =
                    check_proposal(proposals[i], training[e][c], train, validation, correlation);
            }
        }
        for (const auto &r : correspondence_rows) {
            const auto e = integer(r[0]), k = integer(r[1]), c = integer(r[2]);
            cohorts[e][c].observe(r, verified_any[e][k]);
        }
        for (const auto &r : correspondence_rows) {
            const auto e = integer(r[0]), k = integer(r[1]), c = integer(r[2]);
            const bool expected = cohorts[e][c].admits(r, verified_any[e][k]);
            require(integer(r[7]) == std::size_t(expected),
                    "Exported calibration cohort changed the pre-fit geometry decision");
            geometry_masks[e][k] |= std::uint8_t(expected ? (1U << c) : 0);
        }
    }
    std::vector<Matrix> geometry(edges.size());
    std::vector<bool> defined(edges.size());
    for (const auto &row : models) {
        const auto e = integer(row[0]);
        require(e < edges.size(), "Unknown sampling model");
        for (std::size_t k = 0; k < 9; ++k)
            geometry[e][k] = number(row[k + 1]);
        defined[e] = true;
    }
    Oracle result;
    for (const auto &row : observations) {
        const auto e = integer(row[0]);
        const auto c = integer(row[7]);
        require(e < edges.size() && c < 3 && defined[e], "Observation has no geometry");
        const auto k = integer(row[1]);
        require(k < geometry_masks[e].size(), "Photometric observation lost its original index");
        if (qualified) {
            require(geometry_seen[e][k] == 7, "Calibration cohort omitted a colour channel");
            const auto &r = correspondence_rows[correspondence_index[e][k][c]];
            require(integer(r[3]) == integer(row[5]) && integer(r[4]) == integer(row[6]) &&
                        integer(r[5]) == integer(row[2]) && integer(r[6]) == integer(row[16]),
                    "Calibration cohort changed coordinates, holdout phase or clipping");
        }
        const auto source = integer(edges[e][2]);
        const auto target = integer(edges[e][3]);
        require(source < images.size() && target < images.size(), "Unknown observation frame");
        const auto x = integer(row[5]);
        const auto y = integer(row[6]);
        require(x >= radius && y >= radius && (x - radius) / 32 == (x + radius) / 32 &&
                    (y - radius) / 32 == (y + radius) / 32 && integer(row[2]) == std::size_t((x / 32 + y / 32) % 4 == 0),
                "Normal photometry observation crossed its fixed validation block");
        const auto map_point = [&](Point p) {
            const auto q = verification::reference_deformation::forward(fields[target], images[target].width,
                                                                        images[target].height, p);
            return verification::reference_deformation::inverse(
                fields[source], images[source].width, images[source].height, project(geometry[e], q));
        };
        const auto centre = map_point({(long double)x, (long double)y});
        if (qualified) {
            const auto &native = correspondence_rows[correspondence_index[e][k][c]];
            verify_distance(native, images[target], images[source], {(long double)x, (long double)y}, c,
                            map_point, geometry[e], policy.radius);
        }
        require(std::abs(centre[0] - number(row[3])) < 1e-7 && std::abs(centre[1] - number(row[4])) < 1e-7,
                "CSV source coordinate differs from independent projective arithmetic");
        long double a = 0, b = 0;
        bool channel_valid = true;
        for (int dy = -int(radius); dy <= int(radius); ++dy)
            for (int dx = -int(radius); dx <= int(radius); ++dx) {
                const Point p{(long double)x + dx, (long double)y + dy};
                const auto source_value = sample(images[source], map_point(p), true)[c];
                const auto target_value = sample(images[target], p, true)[c];
                channel_valid &=
                    source_value >= .01L && source_value <= .99L && target_value >= .01L && target_value <= .99L;
                a += source_value;
                b += target_value;
            }
        const auto area = (2 * radius + 1) * (2 * radius + 1);
        a = float(a / area);
        b = float(b / area);
        result.max_mean_error =
            std::max({result.max_mean_error, std::abs(a - number(row[8])), std::abs(b - number(row[9]))});
        require(result.max_mean_error < 3e-7L, "Normal patch means differ from independent original-RGB sampling");
        require(integer(row[16]) == std::size_t(channel_valid),
                "Exported channel eligibility differs from original RGB window");
        const auto raw = sample(images[source], centre, true);
        const auto other = sample(images[target], {(long double)x, (long double)y}, true);
        require(std::abs(raw[c] - number(row[10])) < 3e-7L && std::abs(other[c] - number(row[11])) < 3e-7L,
                "Normal paired raw samples differ from original RGB");
        result.mean_channels += 2;
    }
    if (!accepted) {
        require(!fs::exists(folder / "maps.csv") && !fs::exists(folder / "after-colour-checkerboard.png"),
                "A refusal exported accepted-looking photometric maps or a corrected checkerboard");
        for (std::size_t i = 0; i < images.size(); ++i)
            require(!fs::exists(folder / ("corrected-native-F" + std::to_string(i) + ".png")),
                    "A refusal wrote corrected original frames");
        return result;
    }
    const auto map_rows = table(folder / "maps.csv", 7);
    require(map_rows.size() == images.size(), "Photometry lost an original frame");
    std::vector<Map> maps(images.size());
    for (std::size_t i = 0; i < maps.size(); ++i) {
        require(integer(map_rows[i][0]) == i, "Colour maps lost frame order");
        for (std::size_t c = 0; c < 3; ++c) {
            maps[i].gain[c] = number(map_rows[i][c + 1]);
            maps[i].bias[c] = number(map_rows[i][c + 4]);
        }
        const auto corrected = read_rgb8(folder / ("corrected-native-F" + std::to_string(i) + ".png"));
        require(corrected.width == images[i].width && corrected.height == images[i].height,
                "Native correction changed dimensions");
        for (std::size_t k = 0; k < corrected.pixels.size(); ++k) {
            const auto c = k % 3;
            const auto expected = encode(maps[i].gain[c] * decode(images[i].pixels[k]) + maps[i].bias[c]);
            result.max_rgb_error = std::max(result.max_rgb_error, std::abs(expected - int(corrected.pixels[k])));
            ++result.rgb_channels;
        }
    }
    require(channel_rows.size() == edges.size() * 3, "Channel evidence was lost");
    std::vector<std::array<std::vector<long double>, 3>> residuals(edges.size());
    for (const auto &row : observations)
        if (integer(row[2]) && integer(row[16]) &&
            (geometry_masks[integer(row[0])][integer(row[1])] & (1U << integer(row[7])))) {
            const auto e = integer(row[0]);
            if (!integer(edges[e][4]))
                continue;
            const auto c = integer(row[7]);
            const auto a = integer(edges[e][2]);
            const auto b = integer(edges[e][3]);
            const auto gain = maps[a].gain[c] / maps[b].gain[c];
            const auto bias = (maps[a].bias[c] - maps[b].bias[c]) / maps[b].gain[c];
            auto error = std::abs(gain * number(row[8]) + bias - number(row[9]));
            if (!integer(channel_rows[3 * e + c][4]))
                error /= gain;
            residuals[e][c].push_back(error);
        }
    for (std::size_t e = 0; e < edges.size(); ++e)
        if (integer(edges[e][4]))
            for (std::size_t c = 0; c < 3; ++c) {
                auto values = residuals[e][c];
                std::sort(values.begin(), values.end());
                require(values.size() >= 32, "Joint colour validation lost independent observations");
                const auto median = values[(values.size() - 1) / 2];
                const auto p95 = values[std::size_t(.95L * (values.size() - 1))];
                const auto &row = channel_rows[3 * e + c];
                require(integer(row[0]) == e && integer(row[1]) == c,
                        "Channel validation rows lost edge/channel identity");
                require(std::abs(median - number(row[12])) < 1e-8L && std::abs(p95 - number(row[13])) < 1e-8L &&
                            median <= number(row[10]) + 1e-10L && p95 <= number(row[11]) + 1e-10L,
                        "An individual edge failed independent unweighted held-out validation");
            }
    if (!fs::exists(folder / "canvas.csv")) {
        const auto state = read(folder / "metrics.json");
        require(!verification::json_root_flag(state, "corrected_checkerboard_written") &&
                    state.find("\"preview_status\":\"rejected_preview_canvas_budget\"") != std::string::npos,
                "Colour canvas disappeared without an explicit finite canvas budget refusal");
        return result;
    }
    const auto canvas = table(folder / "canvas.csv", 7);
    require(canvas.size() == 1, "Missing colour canvas coordinates");
    const auto ox = number(canvas[0][2]);
    const auto oy = number(canvas[0][3]);
    const auto rgb = read_rgb8(folder / "after-colour-checkerboard.png");
    const auto index = read_rgb8(folder / "source-index.png");
    const auto coverage = read_rgb8(folder / "coverage.png");
    const auto pose_rows = table(fs::exists(folder / "sampling-poses.csv") ? folder / "sampling-poses.csv"
                                                                           : root / "diagnostic-poses.csv",
                                 10);
    std::vector<Matrix> inverses;
    for (const auto &row : pose_rows) {
        Matrix h;
        for (std::size_t k = 0; k < 9; ++k)
            h[k] = number(row[k + 1]);
        inverses.push_back(inverse(h));
    }
    require(inverses.size() == images.size() && rgb.width == index.width && rgb.height == index.height &&
                rgb.width == coverage.width && rgb.height == coverage.height,
            "Colour preview changed full canvas shape");
    for (std::size_t y = 0; y < rgb.height; ++y)
        for (std::size_t x = 0; x < rgb.width; ++x) {
            const auto i = y * rgb.width + x;
            const auto source = index.pixels[3 * i];
            require(bool(coverage.pixels[3 * i]) == (source != 255), "Source provenance and coverage disagree");
            if (source == 255)
                continue;
            require(source < images.size(), "Preview uses unknown frame");
            const auto position = verification::reference_deformation::inverse(
                fields[source], images[source].width, images[source].height,
                project(inverses[source], {ox + x, oy + y}));
            const auto original = sample(images[source], position, false);
            for (std::size_t c = 0; c < 3; ++c) {
                const auto expected = encode(maps[source].gain[c] * original[c] + maps[source].bias[c]);
                result.max_rgb_error = std::max(result.max_rgb_error, std::abs(expected - int(rgb.pixels[3 * i + c])));
                ++result.rgb_channels;
            }
        }
    require(result.max_rgb_error <= 1, "Actual native/warped RGB differs from independent original-RGB oracle");
    return result;
}
Oracle verify_composition(const fs::path &root, const std::vector<RgbImage> &images, bool must_support,
                          const RgbImage *original = nullptr, std::span<const std::size_t> original_order = {},
                          const fs::path &explicit_folder = {}) {
    const auto folder = explicit_folder.empty() ? root / "composition" : explicit_folder;
    const auto json = read(folder / "metrics.json");
    const bool planar = verification::json_root_flag(json, "planar_candidate_written");
    const bool cylindrical = verification::json_root_flag(json, "cylindrical_candidate_written");
    const bool supported = planar || cylindrical;
    if (must_support)
        require(supported, "Normal RGB composition was refused");
    for (const auto flag : {"final_panorama_written", "holes_filled", "rgb8_intermediate_warped", "training_run",
                            "spherical_coverage_assessed", "series_reliability_calibrated"})
        require(!verification::json_root_flag(json, flag),
                "Planar composition claimed unsupported final/synthetic capabilities");
    Oracle result;
    if (!supported) {
        require(!fs::exists(folder / "planar-panorama.png") && !fs::exists(folder / "cylindrical-panorama.png"),
                "Refused composition wrote a publishable-looking panorama");
        return result;
    }
    require(verification::json_root_flag(json, "completed") && verification::json_root_flag(json, "seam_supported") &&
                verification::json_root_flag(json, "graph_converged") &&
                verification::json_root_flag(json, "original_rgb_warped_once"),
            "Composition publication lacks mandatory gates");
    require(planar != cylindrical, "Composition claims two contradictory projection outputs");
    const auto panorama = read_rgb8(folder / (planar ? "planar-panorama.png" : "cylindrical-panorama.png")),
               slots = read_rgb8(folder / "source-slots.png"), coverage = read_rgb8(folder / "coverage.png");
    const auto canvas = table(folder / "surface.csv", 8);
    require(canvas.size() == 1 && (canvas[0][0] == "planar") == planar && panorama.width == integer(canvas[0][6]) &&
                panorama.height == integer(canvas[0][7]) && slots.width == panorama.width &&
                slots.height == panorama.height && coverage.width == panorama.width &&
                coverage.height == panorama.height,
            "Composition cropped observations, changed full union or filled a hole");
    if (planar) {
        const auto original_coverage = read_rgb8(root / "photometry/coverage.png");
        require(coverage.pixels == original_coverage.pixels, "Planar composition changed original full coverage");
    }
    const auto ox = number(canvas[0][4]), oy = number(canvas[0][5]);
    const auto focal = number(canvas[0][1]), cx = number(canvas[0][2]), cy = number(canvas[0][3]);
    const bool floating = verification::json_root_flag(json, "floating_computed_rgb_preserved");
    const auto linear =
        floating ? read_rgb_pfm(folder / (planar ? "planar-panorama-linear.pfm" : "cylindrical-panorama-linear.pfm"),
                                panorama.width, panorama.height)
                 : std::vector<std::array<float, 3>>{};
    RgbImage range_preview{0, 0, {}};
    const bool range_written = verification::json_root_flag(json, "range_preserved_preview_written");
    long double display_gain = 1, display_bias = 0;
    if (range_written) {
        require(floating, "Display range mapping has no preserved numeric source");
        range_preview = read_rgb8(
            folder / (planar ? "planar-panorama-range-preserved.png" : "cylindrical-panorama-range-preserved.png"));
        require(range_preview.width == panorama.width && range_preview.height == panorama.height,
                "Display range changed complete observation support");
        display_gain = metric_number(json, "display_window_gain");
        display_bias = metric_number(json, "display_window_bias");
        require(display_gain > 0 && display_gain <= 1, "Display range mapping is not a common non-expanding transform");
    }
    require(!cylindrical || focal > 0, "Cylinder has no positive projection parameter");
    const auto reference = [&](long double x, long double y) {
        if (planar)
            return Point{x, y};
        const auto a = (x - cx) / focal;
        require(std::abs(a) < 1.57079632679489661923L, "Cylinder crossed its front-hemisphere chart");
        return Point{focal * std::tan(a) + cx, (y - cy) / std::cos(a) + cy};
    };
    const auto map_rows = table(root / "photometry/maps.csv", 7), poses = table(root / "diagnostic-poses.csv", 10);
    require(map_rows.size() == images.size() && poses.size() == images.size(),
            "Composition source frame metadata was dropped");
    std::vector<Map> maps(images.size());
    std::vector<Matrix> inverses(images.size());
    long double minx = std::numeric_limits<long double>::infinity(), miny = minx, maxx = -minx, maxy = -minx;
    std::optional<std::size_t> identity_frame;
    for (std::size_t f = 0; f < images.size(); ++f) {
        require(integer(map_rows[f][0]) == f && integer(poses[f][0]) == f, "Composition original frame order changed");
        Matrix h;
        for (std::size_t k = 0; k < 9; ++k)
            h[k] = number(poses[f][k + 1]);
        bool identity = true;
        for (std::size_t k = 0; k < 9; ++k)
            identity &= std::abs(h[k] / h[8] - (k == 0 || k == 4 || k == 8 ? 1.L : 0.L)) < 1e-10L;
        if (identity)
            identity_frame = f;
        inverses[f] = inverse(h);
        // Independent dense native boundaries include endpoints and nonlinear
        // cylindrical edge interiors; no production bounds routine is called.
        for (std::size_t side = 0; side < 4; ++side)
            for (std::size_t i = 0; i <= 4096; ++i) {
                const auto t = i / 4096.L;
                const auto xx = (side == 1 ? 1.L : side == 3 ? 0.L : t) * (images[f].width - 1);
                const auto yy = (side == 0 ? 0.L : side == 2 ? 1.L : t) * (images[f].height - 1);
                auto q = project(h, {xx, yy});
                if (cylindrical) {
                    const auto a = std::atan((q[0] - cx) / focal);
                    q = {focal * a + cx, (q[1] - cy) * std::cos(a) + cy};
                }
                minx = std::min(minx, q[0]);
                miny = std::min(miny, q[1]);
                maxx = std::max(maxx, q[0]);
                maxy = std::max(maxy, q[1]);
            }
        for (std::size_t c = 0; c < 3; ++c) {
            maps[f].gain[c] = number(map_rows[f][c + 1]);
            maps[f].bias[c] = number(map_rows[f][c + 4]);
        }
    }
    require(ox <= minx + 1e-6L && oy <= miny + 1e-6L && ox + panorama.width - 1 >= maxx - 1e-6L &&
                oy + panorama.height - 1 >= maxy - 1e-6L && minx - ox < 1.001L && miny - oy < 1.001L &&
                ox + panorama.width - 1 - maxx < 1.001L && oy + panorama.height - 1 - maxy < 1.001L,
            "Composition cropped native boundary support or inflated its canvas");
    std::map<std::size_t, std::array<long double, 15>> blends;
    RgbImage checker{0, 0, {}};
    if (original) {
        require(identity_frame && original_order.size() == images.size(),
                "Known photo control lost its exact original gauge");
        checker = read_rgb8(root / "photometry/after-colour-checkerboard.png");
        require(checker.width == panorama.width && checker.height == panorama.height,
                "Known control comparison canvas differs");
        result.composed_clean_mse = result.checker_clean_mse = 0;
    }
    for (const auto &row : table(folder / "blend-weights.csv", 3)) {
        const auto p = integer(row[0]), f = integer(row[1]);
        const auto weight = number(row[2]);
        require(p < panorama.width * panorama.height && f < images.size() && weight > 0 && weight <= 1,
                "Invalid blend contributor");
        auto &value = blends[p][f];
        require(value == 0, "Duplicated original blend contributor");
        value = weight;
    }
    const auto threshold = metric_number(json, "seam_excess_threshold");
    std::vector<Colour> previous_expected(panorama.width), current_expected(panorama.width),
        previous_primary(panorama.width), current_primary(panorama.width);
    const auto native_colour = [&](std::size_t source, Point world) -> std::optional<Colour> {
        const auto &h = inverses[source];
        if (std::abs(h[6] * world[0] + h[7] * world[1] + h[8]) < 1e-18L)
            return std::nullopt;
        const auto q = project(inverses[source], world);
        if (q[0] < -1e-8L || q[1] < -1e-8L || q[0] > images[source].width - 1 + 1e-8L ||
            q[1] > images[source].height - 1 + 1e-8L)
            return std::nullopt;
        auto raw = sample(images[source], q, false);
        for (std::size_t c = 0; c < 3; ++c)
            raw[c] = maps[source].gain[c] * raw[c] + maps[source].bias[c];
        return raw;
    };
    std::vector<std::uint8_t> band_pixels(panorama.width * panorama.height);
    std::map<std::pair<std::size_t, std::size_t>, Colour> low_bands;
    const bool has_band_metadata = json.find("\"radiometric_band_blending\"") != std::string::npos;
    const bool band_enabled = has_band_metadata && verification::json_root_flag(json, "radiometric_band_blending");
    if (has_band_metadata) {
        const auto rows = table(folder / "band-blends.csv", 1);
        require(rows.size() == std::size_t(metric_number(json, "radiometric_band_pixels")) &&
                    (band_enabled || rows.empty()),
                "Band reconstruction count/mode contradicts operator provenance");
        for (const auto &row : rows) {
            const auto p = integer(row[0]);
            require(p < band_pixels.size() && !band_pixels[p] && blends.contains(p),
                    "Duplicate, unsupported or non-blended low-band pixel");
            band_pixels[p] = 1;
        }
        if (!rows.empty()) {
            const auto radius_value = metric_number(json, "radiometric_band_radius");
            require(radius_value >= 1 && radius_value <= 64 && radius_value == std::floor(radius_value),
                    "Invalid low-band reconstruction footprint");
            const auto radius = std::size_t(radius_value);
            for (std::size_t f = 0; f < images.size(); ++f) {
                std::vector<std::size_t> requested;
                for (const auto &row : rows) {
                    const auto p = integer(row[0]);
                    if (slots.pixels[3 * p] == f + 1 || blends.at(p)[f] > 0)
                        requested.push_back(p);
                }
                const auto values = verification::reference_low_band(
                    panorama.width, panorama.height, radius, requested,
                    [&](std::size_t x, std::size_t y) { return native_colour(f, reference(ox + x, oy + y)); });
                require(values.size() == requested.size(),
                        "Low-band provenance used a partial/unobserved native window");
                for (const auto &[p, value] : values)
                    low_bands.emplace(std::pair{f, p}, value);
            }
        }
    }
    for (std::size_t y = 0; y < panorama.height; ++y) {
        for (std::size_t x = 0; x < panorama.width; ++x) {
            const auto p = y * panorama.width + x;
            const auto world = reference(ox + x, oy + y);
            bool observed = false, interior = false;
            for (std::size_t f = 0; f < images.size(); ++f) {
                const auto q = project(inverses[f], world);
                const auto dx = std::min(q[0], (long double)images[f].width - 1 - q[0]);
                const auto dy = std::min(q[1], (long double)images[f].height - 1 - q[1]);
                observed |= dx >= -1e-7L && dy >= -1e-7L;
                interior |= dx > 1e-7L && dy > 1e-7L;
            }
            const auto slot = slots.pixels[3 * p];
            require((!slot || observed) && (slot || !interior),
                    "Actual panorama invented observations or omitted native interior support");
            require(slots.pixels[3 * p + 1] == slot && slots.pixels[3 * p + 2] == slot &&
                        bool(coverage.pixels[3 * p]) == bool(slot),
                    "Source slots contradict observed coverage");
            if (!slot) {
                require(!blends.contains(p) && panorama.pixels[3 * p] == 0 && panorama.pixels[3 * p + 1] == 0 &&
                            panorama.pixels[3 * p + 2] == 0,
                        "An unobserved pixel was filled");
                if (floating)
                    for (const auto v : linear[p])
                        require(v == 0, "Floating master filled an unobserved hole");
                if (range_written)
                    for (std::size_t c = 0; c < 3; ++c)
                        require(range_preview.pixels[3 * p + c] == 0, "Display range lifted an unobserved hole");
                continue;
            }
            require(slot <= images.size(), "Panorama source slot is not an original frame");
            std::array<long double, 15> weights{};
            weights[slot - 1] = 1;
            if (const auto found = blends.find(p); found != blends.end())
                weights = found->second;
            long double mass = 0;
            Colour expected{};
            require(weights[slot - 1] > 0, "Primary source vanished from actual output provenance");
            for (std::size_t f = 0; f < images.size(); ++f)
                if (weights[f] > 0) {
                    mass += weights[f];
                    const auto native = sample(images[f], project(inverses[f], world), false);
                    for (std::size_t c = 0; c < 3; ++c) {
                        const auto corrected = maps[f].gain[c] * native[c] + maps[f].bias[c];
                        expected[c] += weights[f] * corrected;
                        if (f == slot - 1)
                            current_primary[x][c] = corrected;
                    }
                }
            require(std::abs(mass - 1) < 1e-6L, "Exported feather weights do not sum to observed radiance mass");
            if (band_pixels[p]) {
                expected = current_primary[x];
                for (std::size_t c = 0; c < 3; ++c) {
                    expected[c] -= low_bands.at({slot - 1, p})[c];
                    for (std::size_t f = 0; f < images.size(); ++f)
                        if (weights[f] > 0)
                            expected[c] += weights[f] * low_bands.at({f, p})[c];
                }
            }
            current_expected[x] = expected;
            const auto check_edge = [&](std::size_t q, const Colour &other_expected, const Colour &other_primary) {
                const auto other_slot = slots.pixels[3 * q];
                if (!other_slot)
                    return;
                const auto other_world = reference(ox + q % panorama.width, oy + q / panorama.width);
                const auto here_at_other = native_colour(slot - 1, other_world),
                           other_at_here = native_colour(other_slot - 1, world);
                require(here_at_other || other_at_here, "Published blend crosses an unobserved source transition");
                long double excess = 0, actual = 0;
                for (std::size_t c = 0; c < 3; ++c) {
                    long double native = 0;
                    if (here_at_other)
                        native = std::abs(current_primary[x][c] - (*here_at_other)[c]);
                    if (other_at_here)
                        native = std::max(native, std::abs(other_primary[c] - (*other_at_here)[c]));
                    excess =
                        std::max(excess, std::max(0.L, std::abs(current_primary[x][c] - other_primary[c]) - native));
                    actual = std::max(actual, std::max(0.L, std::abs(expected[c] - other_expected[c]) - native));
                }
                result.seam_edges += slot != other_slot;
                result.maximum_seam_excess = std::max(result.maximum_seam_excess, excess);
                result.maximum_actual_excess = std::max(result.maximum_actual_excess, actual);
                require(excess <= threshold + 2e-6L && actual <= threshold + 2e-6L,
                        "Actual atlas/blend violates independent channelwise native contrast bound");
            };
            if (x)
                check_edge(p - 1, current_expected[x - 1], current_primary[x - 1]);
            if (y)
                check_edge(p - panorama.width, previous_expected[x], previous_primary[x]);
            for (std::size_t c = 0; c < 3; ++c) {
                if (floating) {
                    result.maximum_float_error =
                        std::max(result.maximum_float_error, std::abs(expected[c] - linear[p][c]));
                    ++result.float_channels;
                }
                if (range_written)
                    require(std::abs(encode(display_gain * expected[c] + display_bias) -
                                     int(range_preview.pixels[3 * p + c])) <= 1,
                            "Range-preserved preview differs from its explicit original-RGB/display transform");
                result.max_rgb_error =
                    std::max(result.max_rgb_error, std::abs(encode(expected[c]) - int(panorama.pixels[3 * p + c])));
                ++result.rgb_channels;
            }
            if (original) {
                const auto truth =
                    sample(*original, {ox + x + 40 * original_order[*identity_frame], oy + y + 40}, false);
                for (std::size_t c = 0; c < 3; ++c) {
                    result.composed_clean_mse += std::pow(decode(panorama.pixels[3 * p + c]) - truth[c], 2);
                    result.checker_clean_mse += std::pow(decode(checker.pixels[3 * p + c]) - truth[c], 2);
                }
            }
        }
        previous_expected.swap(current_expected);
        previous_primary.swap(current_primary);
    }
    require(result.seam_edges == std::size_t(metric_number(json, "seam_edges")),
            "Published seam count differs from original-source oracle");
    require(result.max_rgb_error <= 1,
            "Actual panorama differs from independent original-RGB projective/feather oracle");
    require(result.maximum_float_error <= 2e-6L,
            "Floating master clipped, shifted or corrupted computed original-RGB colours");
    if (verification::json_root_flag(json, "presentation_frame_written"))
        verify_frame(folder, panorama, coverage, ox, oy, range_written ? &range_preview : nullptr, result);
    if (original) {
        result.composed_clean_mse /= result.rgb_channels;
        result.checker_clean_mse /= result.rgb_channels;
        std::cout << "Composition/checker clean MSE " << double(result.composed_clean_mse) << '/'
                  << double(result.checker_clean_mse) << '\n';
        require(result.composed_clean_mse <= result.checker_clean_mse + 1e-12L,
                "Quality-aware seam fusion degraded the known clean scene versus corrected checkerboard");
    }
    return result;
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--self-test-correspondences") {
            correspondence_self_test();
            return 0;
        }
        if (argc == 3 && std::string_view(argv[1]) == "--verify-photometry") {
            const fs::path root(argv[2]);
            std::vector<RgbImage> images;
            for (std::size_t i = 0; i < 15; ++i) {
                const auto file = root / ("F" + std::to_string(i) + ".png");
                if (!fs::exists(file))
                    break;
                images.push_back(read_rgb8(file));
            }
            require(images.size() >= 5, "Photometry verification lost original frames");
            const bool accepted =
                verification::json_root_flag(read(root / "photometry/metrics.json"), "photometry_supported");
            const auto result = verify(root, images, accepted);
            std::cout << "Independent patch mean channels " << result.mean_channels << " maximum mean error "
                      << double(result.max_mean_error) << " RGB channels " << result.rgb_channels
                      << " maximum code error " << result.max_rgb_error << '\n';
            return 0;
        }
        if (argc == 3 && std::string_view(argv[1]) == "--self-test-framing") {
            framing_verifier_self_test(argv[2]);
            return 0;
        }
        if ((argc == 3 || argc == 4) && std::string_view(argv[1]) == "--verify-composition") {
            const fs::path root(argv[2]);
            std::vector<RgbImage> images;
            for (std::size_t i = 0; i < 15; ++i) {
                const auto file = root / ("F" + std::to_string(i) + ".png");
                if (!fs::exists(file))
                    break;
                images.push_back(read_rgb8(file));
            }
            require(images.size() >= 5, "Existing run lost original decoded RGB frames");
            const auto r =
                verify_composition(root, images, true, nullptr, {}, argc == 4 ? fs::path(argv[3]) : fs::path{});
            std::cout << "Independent original-RGB channels " << r.rgb_channels << " maximum code error "
                      << r.max_rgb_error << " seams " << r.seam_edges << " maximum seam/blend excess "
                      << double(r.maximum_seam_excess) << '/' << double(r.maximum_actual_excess) << " float channels "
                      << r.float_channels << " maximum float error " << double(r.maximum_float_error)
                      << " independently verified framed pixels " << r.framed_pixels << '\n';
            return 0;
        }
        require(argc == 4 || (argc == 5 && std::string_view(argv[4]) == "--compose"),
                "Usage: panorama_verify_series_photometry DATA OUTPUT MODE [--compose]");
        const bool composition = argc == 5;
        const std::string mode = argv[3];
        require(mode == "controlled" || mode == "colour" || mode == "geometry" || mode == "leuven" || mode == "boat",
                "Unknown photometry case");
        require(mode != "boat" || composition, "Boat regression requires the complete RGB composition entry");
        const auto root =
            fs::path(argv[2]) / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        require(fs::create_directories(root / "input"), "Photometry evidence already exists");
        std::cout << root << std::endl;
        std::vector<RgbImage> images, clean_images;
        RgbImage original_control{0, 0, {}};
        const std::vector<std::size_t> order = mode == "leuven" || mode == "boat"
                                                   ? std::vector<std::size_t>{3, 0, 5, 1, 4, 2}
                                                   : std::vector<std::size_t>{4, 1, 3, 0, 2};
        if (mode == "boat") {
            constexpr std::array<std::string_view, 6> hashes{
                "c084dab5e87d0c7a018fc6ab75e847621f0809b20a968c42bfb5d58b81303f2e",
                "3bb4e222a5879d2555c3f1109e6b77284b418f378db02e6e86cc414f46fb33ad",
                "dd3c5c15bff43782039aeeff19361251ab9d60b3fb6d1195df6b7dc357e33e65",
                "be8392f53a624426de2ce918dd803e55236e79cf7bb573338d7b684ba950848f",
                "076fcf028c3078e9f7b612c380a6c75d6e08109e74835ac5147a5a1960e5fc68",
                "48f20d18f28c9156bf516e7f8726fe3ea60ac378fa1b198c71bc2d4edf5c4e34"};
            for (const auto frame : order) {
                const auto path = fs::path(argv[1]) / ("boat" + std::to_string(frame + 1) + ".jpg");
                require(verification::file_sha256(path) == hashes[frame], "Pinned real Boat capture changed");
                const auto raw = read_rgb8(path, 32000000);
                require(raw.width == 3888 && raw.height == 2592, "Original Boat capture dimensions changed");
                auto working = prepare_working_rgb(raw);
                require(working.image.width == 1224 && working.image.height == 816, "Working-copy footprint changed");
                images.push_back(std::move(working.image));
            }
        } else if (mode == "leuven") {
            constexpr std::array<std::string_view, 6> hashes{
                "e56caad1390baccad0a8c062dbbb8e8cb9318af274cac991ae2e93b603eba502",
                "cca7dc75cd1c434e24d26cd61c5daa81089d772c83b6efaa19d5273352a898b6",
                "57417a1339680838db8cc73cab3e49ab9568c7869c33d62e352e97d91d93bbec",
                "e3c8168345c19aad64e99acc418ad778ae469c6ec1b4312727cf41481e9ee1d0",
                "4f10148590e2f13543b9e72a963981adc76ced33754eb5100291d99a5a535d94",
                "83a226e54c354630eceeddfbac8b1de1343bfcee590b7fcbbe7decb7f55916f2"};
            for (auto i : order) {
                const auto path = fs::path(argv[1]) / ("img" + std::to_string(i + 1) + ".ppm");
                require(verification::file_sha256(path) == hashes[i], "Pinned Leuven input changed");
                images.push_back(verification::read_ppm(path));
            }
        } else {
            const auto original = read_rgb8(fs::path(argv[1]) / "coffee.png");
            original_control = original;
            for (const auto &fixture : verification::fixtures)
                if (fixture.name == "coffee.png")
                    require(verification::file_sha256(fs::path(argv[1]) / fixture.name) == fixture.sha256,
                            "Pinned control photo changed");
            constexpr std::array<double, 5> gains{1, .8, .5, .35, .2}, biases{0, .01, .02, .015, .01};
            for (auto frame : order) {
                RgbImage image{384, 320, std::vector<std::uint8_t>(3 * 384 * 320)};
                auto clean = image;
                for (std::size_t y = 0; y < 320; ++y)
                    for (std::size_t x = 0; x < 384; ++x)
                        for (std::size_t c = 0; c < 3; ++c) {
                            const auto code = original.pixels[3 * ((y + 40) * original.width + x + 40 * frame) + c];
                            clean.pixels[3 * (y * 384 + x) + c] = code;
                            image.pixels[3 * (y * 384 + x) + c] =
                                std::uint8_t(encode(gains[frame] * decode(code) + biases[frame]));
                        }
                images.push_back(std::move(image));
                clean_images.push_back(std::move(clean));
            }
            if (mode == "geometry")
                images.back() = read_rgb8(fs::path(argv[1]) / "camera.png");
            if (mode == "colour") {
                auto &image = images.back();
                constexpr long double ratio = .2126L / .7152L;
                for (std::size_t y = 0; y < image.height; ++y)
                    for (std::size_t x = 0; x < image.width; ++x) {
                        const auto i = 3 * (y * image.width + x);
                        const auto r = decode(image.pixels[i]);
                        const auto g = decode(image.pixels[i + 1]);
                        const bool positive = (x / 48 + y / 48) % 2;
                        const auto delta =
                            .9L * (positive ? std::min(1 - r, g / ratio) : -std::min(r, (1 - g) / ratio));
                        image.pixels[i] = std::uint8_t(encode(r + delta));
                        image.pixels[i + 1] = std::uint8_t(encode(g - ratio * delta));
                    }
            }
        }
        std::vector<std::string> text{"panorama_align_series", (root / "result").string()};
        for (std::size_t i = 0; i < images.size(); ++i) {
            const auto path = root / "input" / ("F" + std::to_string(i) + ".png");
            write_rgb_png(path, images[i]);
            text.push_back(path.string());
        }
        text.push_back(composition ? "--compose" : "--photometry");
        std::vector<std::string_view> args;
        for (const auto &value : text)
            args.push_back(value);
        std::ostringstream out, err;
        require(run_align_series(args, out, err) == 0, "Normal RGB photometry CLI failed");
        std::cout << out.str() << std::flush;
        const auto folder = root / "result" / "photometry";
        const auto json = read(folder / "metrics.json");
        const auto accepted = verification::json_root_flag(json, "photometry_supported");
        if (mode == "controlled" || mode == "boat")
            require(accepted, "Known photometric control was refused by normal CLI");
        if (mode == "colour" || mode == "geometry")
            require(!accepted, "A deliberate colour/geometry contradiction was accepted");
        if (mode == "colour")
            require(verification::json_root_flag(json, "geometry_supported"),
                    "Colour test failed geometry, so photometry refusal is untested");
        if (mode == "geometry")
            require(!verification::json_root_flag(json, "geometry_supported") &&
                        !verification::json_root_flag(json, "original_rgb_warped_once"),
                    "Geometry refusal claimed sampled geometry");
        for (const auto flag :
             {"rgb8_intermediate_warped", "final_panorama_written", "training_run", "reference_geometry_loaded",
              "spherical_coverage_assessed", "series_reliability_calibrated"})
            require(!verification::json_root_flag(json, flag),
                    "Intermediate photometry claimed a completed capability");
        const auto result = verify(root / "result", images, accepted);
        const auto composed = composition
                                  ? verify_composition(root / "result", images, mode == "controlled" || mode == "boat",
                                                       mode == "controlled" ? &original_control : nullptr, order)
                                  : Oracle{};
        long double before_mse = -1, after_mse = -1;
        if (mode == "controlled") {
            const auto frames = table(folder / "frames.csv", 9);
            std::size_t references = 0;
            before_mse = after_mse = 0;
            std::size_t checked_channels = 0;
            for (std::size_t i = 0; i < images.size(); ++i) {
                const auto corrected = read_rgb8(folder / ("corrected-native-F" + std::to_string(i) + ".png"));
                if (integer(frames[i][5])) {
                    ++references;
                    require(order[i] == 0 && corrected.pixels == images[i].pixels,
                            "Normal CLI selected a degraded reference or changed the clean original frame");
                }
                for (std::size_t k = 0; k < corrected.pixels.size(); ++k) {
                    const auto truth = decode(clean_images[i].pixels[k]);
                    const auto before = decode(images[i].pixels[k]) - truth;
                    const auto after = decode(corrected.pixels[k]) - truth;
                    before_mse += before * before;
                    after_mse += after * after;
                    ++checked_channels;
                }
            }
            require(references == 1, "Photometry lacks a unique original reference");
            before_mse /= checked_channels;
            after_mse /= checked_channels;
            require(after_mse < .05 * before_mse, "Shared calibration did not recover known clean-photo colours");
        }
        std::ofstream report(root / "verification.json");
        report << std::setprecision(17) << "{\"normal_rgb_cli\":true,\"accepted\":" << (accepted ? "true" : "false")
               << ",\"independently_checked_mean_channels\":" << result.mean_channels
               << ",\"maximum_mean_error\":" << double(result.max_mean_error)
               << ",\"independently_checked_rgb_channels\":" << result.rgb_channels
               << ",\"maximum_rgb_error\":" << result.max_rgb_error
               << ",\"independently_checked_composed_rgb_channels\":" << composed.rgb_channels
               << ",\"maximum_composed_rgb_error\":" << composed.max_rgb_error
               << ",\"composition_clean_linear_mse\":" << double(composed.composed_clean_mse)
               << ",\"corrected_checker_clean_linear_mse\":" << double(composed.checker_clean_mse)
               << ",\"oracle_long_double_mantissa_bits\":" << std::numeric_limits<long double>::digits
               << ",\"controlled_clean_linear_mse_before\":" << double(before_mse)
               << ",\"controlled_clean_linear_mse_after\":" << double(after_mse) << ",\"reference_H_loaded\":false}\n";
        report.flush();
        require(bool(report), "Cannot save independent photometric verification");
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
