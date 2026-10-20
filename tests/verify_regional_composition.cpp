#include "json_root_flag.hpp"
#include "pair_fixtures.hpp"
#include "pair_support.hpp"
#include "panorama/regional_alignment.hpp"
#include "panorama/regional_composition.hpp"
#include "reference.hpp"
#include "sha256.hpp"
#include "stitch_cli.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stb_image.h>
#include <stdexcept>
namespace {
using namespace panorama;
namespace fs = std::filesystem;
using Matrix = std::array<long double, 9>;
using Point = std::array<long double, 2>;
using Colour = std::array<double, 3>;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
std::string read(const fs::path &path) {
    std::ifstream in(path);
    require(bool(in), "Missing regional composition artifact");
    return {std::istreambuf_iterator<char>(in), {}};
}
Matrix inverse(const Homography &h) {
    return {static_cast<long double>(h[4]) * h[8] - static_cast<long double>(h[5]) * h[7],
            static_cast<long double>(h[2]) * h[7] - static_cast<long double>(h[1]) * h[8],
            static_cast<long double>(h[1]) * h[5] - static_cast<long double>(h[2]) * h[4],
            static_cast<long double>(h[5]) * h[6] - static_cast<long double>(h[3]) * h[8],
            static_cast<long double>(h[0]) * h[8] - static_cast<long double>(h[2]) * h[6],
            static_cast<long double>(h[2]) * h[3] - static_cast<long double>(h[0]) * h[5],
            static_cast<long double>(h[3]) * h[7] - static_cast<long double>(h[4]) * h[6],
            static_cast<long double>(h[1]) * h[6] - static_cast<long double>(h[0]) * h[7],
            static_cast<long double>(h[0]) * h[4] - static_cast<long double>(h[1]) * h[3]};
}
std::optional<Point> project(const Matrix &h, Point p) {
    const auto w = h[6] * p[0] + h[7] * p[1] + h[8];
    if (w == 0)
        return {};
    Point q{(h[0] * p[0] + h[1] * p[1] + h[2]) / w, (h[3] * p[0] + h[4] * p[1] + h[5]) / w};
    if (!std::isfinite(q[0]) || !std::isfinite(q[1]))
        return {};
    return q;
}
bool inside(Point p, std::size_t w, std::size_t h) {
    return p[0] >= -1e-9L && p[1] >= -1e-9L && p[0] <= w - 1 + 1e-9L && p[1] <= h - 1 + 1e-9L;
}
std::size_t band(long double value, std::size_t count, std::size_t extent) {
    auto scaled = value * count / extent;
    const auto nearest = std::round(scaled);
    if (nearest > 0 && nearest < count && std::abs(value - nearest * extent / count) <= 1e-9L)
        scaled = nearest;
    return std::min(count - 1, std::size_t(std::max(0.L, scaled)));
}
std::size_t component(const RegionalMotionMap &m, Point p) {
    const auto w = m.target_partition ? m.target_width : m.source_width;
    const auto h = m.target_partition ? m.target_height : m.source_height;
    const auto x = band(p[0], m.columns, w);
    const auto y = band(p[1], m.rows, h);
    return (m.omission == SpatialOmission::row      ? y
            : m.omission == SpatialOmission::column ? x
                                                    : y * m.columns + x) == m.partition;
}
Colour sample(const RgbImage &image, Point p) {
    p[0] = std::clamp(p[0], 0.L, static_cast<long double>(image.width - 1));
    p[1] = std::clamp(p[1], 0.L, static_cast<long double>(image.height - 1));
    const auto x = std::size_t(p[0]);
    const auto y = std::size_t(p[1]);
    const auto u = p[0] - x;
    const auto v = p[1] - y;
    Colour out{};
    for (std::size_t c = 0; c < 3; ++c) {
        long double value = 0;
        for (std::size_t yy = 0; yy < 2; ++yy)
            for (std::size_t xx = 0; xx < 2; ++xx) {
                const long double code = image.pixels[3 * (std::min(y + yy, image.height - 1) * image.width +
                                                           std::min(x + xx, image.width - 1)) +
                                                      c] /
                                         255.L;
                const auto linear = code <= .04045L ? code / 12.92L : std::pow((code + .055L) / 1.055L, 2.4L);
                value += (xx ? u : 1 - u) * (yy ? v : 1 - v) * linear;
            }
        out[c] = double(value);
    }
    return out;
}
struct Check {
    bool accepted = false, observed = false;
    bool reviewable = false;
    int maximum_rgb_error = 0;
    double maximum_linear_error = 0;
    std::size_t channels = 0, contrast_edges = 0;
    std::vector<std::uint8_t> rgb, risk;
};
Check oracle(const RgbImage &a, const RgbImage &b, const RegionalPairAlignment &alignment,
             const RegionalComposition &result) {
    Check check;
    check.accepted = result.accepted;
    check.reviewable = result.reviewable;
    check.observed = true;
    if (!result.composition)
        return check;
    const auto &p = *result.composition;
    if (result.reviewable) {
        require(!result.accepted && !p.radiometry.allow_render && p.gain == std::array<double, 3>{1, 1, 1} &&
                    p.bias == std::array<double, 3>{} && p.target_gain == std::array<double, 3>{1, 1, 1} &&
                    p.target_bias == std::array<double, 3>{} &&
                    p.highlight_samples == std::array<std::size_t, 3>{},
                "Review applied unsupported colour correction or falsified acceptance");
        require(reviewable_regional_panorama(result).pixels == p.panorama.pixels,
                "Review accessor changed the qualified panorama");
    }
    require(p.covered_pixels == result.canvas.covered_pixels,
            "Compositor coverage count changed the raw union");
    if (!p.seam_constraints_satisfied)
        return check;
    RegionalMotionMap m;
    bool local = bool(alignment.selected_candidate);
    if (local) {
        const auto &candidate = alignment.candidates.at(*alignment.selected_candidate);
        require(bool(candidate.motion), "Accepted motion has no field");
        m = *candidate.motion;
    } else {
        const auto &stage = alignment.baseline.stages.at(alignment.baseline.final_stage);
        require(bool(stage.geometry.candidate), "Global result lost estimated H");
        m.forward = {*stage.geometry.candidate, *stage.geometry.candidate};
    }
    const std::array<Matrix, 2> inverses{inverse(m.forward[0]), inverse(m.forward[1])};
    const auto n = p.panorama.width * p.panorama.height;
    std::vector<Colour> source(n), target(n), output(n);
    std::vector<std::uint8_t> valid(n);
    double gain_max = 1;
    double highlight_sensitivity = 0;
    for (auto gain : p.gain)
        gain_max = std::max(gain_max, std::abs(gain));
    for (auto gain : p.target_gain)
        gain_max = std::max(gain_max, std::abs(gain));
    for (std::size_t c = 0; c < 3; ++c)
        if (p.highlight_samples[c] >= 32)
            // Smoothstep on [.98,1] has maximum derivative 1.5/.02.
            // Bound float native-sample roundoff through that actual operator;
            // this is NOT a colour-acceptance threshold.
            highlight_sensitivity = std::max(
                highlight_sensitivity, 75 * std::abs(p.highlight_endpoint[c] - (p.gain[c] + p.bias[c])));
    for (std::size_t y = 0; y < p.panorama.height; ++y)
        for (std::size_t x = 0; x < p.panorama.width; ++x) {
            const auto i = y * p.panorama.width + x;
            const Point world{static_cast<long double>(p.origin_x) + x,
                              static_cast<long double>(p.origin_y) + y};
            const double alpha = p.source_weight.pixels()[i];
            require(std::isfinite(alpha) && alpha >= 0 && alpha <= 1, "Invalid published source weight");
            const bool raw_a = result.canvas.coverage_bits[i] & 3, raw_b = result.canvas.coverage_bits[i] & 4;
            require(bool(p.coverage.pixels[3 * i]) == (raw_a || raw_b),
                    "Published coverage hid or invented observations");
            if (raw_a && !raw_b)
                require(alpha == 1, "Unique original source was lost");
            if (!raw_a && raw_b)
                require(alpha == 0, "Unique target was replaced");
            if (result.reference_only[i])
                require(alpha == 0, "Reference-only selection was blended away");
            if (result.source_allowed[i]) {
                std::optional<Point> chosen;
                for (std::size_t k = 0; k < (local ? 2 : 1); ++k) {
                    const auto point = project(inverses[k], world);
                    if (!point || !inside(*point, a.width, a.height))
                        continue;
                    if (local) {
                        const auto domain = m.target_partition ? world : *point;
                        const auto dw = m.target_partition ? m.target_width : m.source_width;
                        const auto dh = m.target_partition ? m.target_height : m.source_height;
                        if (!inside(domain, dw, dh) || component(m, domain) != k)
                            continue;
                    }
                    if (chosen)
                        require(std::hypot(chosen->at(0) - point->at(0), chosen->at(1) - point->at(1)) <=
                                    1.01e-7L,
                                "An ambiguous source branch became colour input");
                    chosen = point;
                }
                require(bool(chosen), "Selected source has no independently valid inverse/domain");
                source[i] = sample(a, *chosen);
                valid[i] |= 1;
                for (std::size_t c = 0; c < 3; ++c) {
                    const double raw = source[i][c];
                    double value = p.gain[c] * raw + p.bias[c];
                    if (p.highlight_samples[c] >= 32 && raw > .98) {
                        const auto t = std::clamp((raw - .98) / .02, 0., 1.);
                        value += t * t * (3 - 2 * t) * (p.highlight_endpoint[c] - (p.gain[c] + p.bias[c]));
                    }
                    source[i][c] = float(std::clamp(value, 0., 1.));
                }
            }
            if (inside(world, b.width, b.height)) {
                target[i] = sample(b, world);
                valid[i] |= 2;
                for (std::size_t c = 0; c < 3; ++c)
                    target[i][c] =
                        float(std::clamp(p.target_gain[c] * target[i][c] + p.target_bias[c], 0., 1.));
            }
            if (alpha > 0)
                require(valid[i] & 1, "Output colour uses an unavailable source");
            if (alpha < 1 && p.coverage.pixels[3 * i])
                require(valid[i] & 2, "Output colour uses an unavailable target");
            if (!p.coverage.pixels[3 * i])
                continue;
            if (result.reviewable) {
                const bool single = !raw_a || !raw_b;
                const auto expected_bits = 2 | 8 | (single ? 1 : 0) |
                                           (p.disagreement.pixels()[i] > .06 ? 4 : 0) |
                                           (alpha != 0 && alpha != 1 ? 16 : 0);
                require(result.review_risk[i] == expected_bits, "Risk mask hid an unverified observation");
            }
            for (std::size_t c = 0; c < 3; ++c) {
                const long double value = alpha * source[i][c] + (1 - alpha) * target[i][c];
                output[i][c] = double(value);
                require(p.linear_rgb.size() == n, "Linear master is missing");
                check.maximum_linear_error =
                    std::max(check.maximum_linear_error, std::abs(double(value) - p.linear_rgb[i][c]));
                const auto encoded =
                    value <= .0031308L ? 12.92L * value : 1.055L * std::pow(value, 1 / 2.4L) - .055L;
                const auto expected = int(std::llround(255 * std::clamp(encoded, 0.L, 1.L)));
                check.maximum_rgb_error =
                    std::max(check.maximum_rgb_error, std::abs(expected - int(p.panorama.pixels[3 * i + c])));
                ++check.channels;
            }
        }
    const auto jump = [](const Colour &first, const Colour &second) {
        double sum = 0;
        for (std::size_t c = 0; c < 3; ++c)
            sum += std::abs(first[c] - second[c]) / 3;
        return sum;
    };
    std::vector<double> contrast(n);
    for (std::size_t y = 0; y < p.panorama.height; ++y)
        for (std::size_t x = 0; x < p.panorama.width; ++x) {
            const auto i = y * p.panorama.width + x;
            for (const auto j :
                 {x ? i - 1 : n, x + 1 < p.panorama.width ? i + 1 : n, y ? i - p.panorama.width : n,
                  y + 1 < p.panorama.height ? i + p.panorama.width : n})
                if (j < n) {
                    if ((valid[i] & 1) && (valid[j] & 1))
                        contrast[i] = std::max(contrast[i], jump(source[i], source[j]));
                    if ((valid[i] & 2) && (valid[j] & 2))
                        contrast[i] = std::max(contrast[i], jump(target[i], target[j]));
                }
        }
    for (std::size_t y = 0; y < p.panorama.height; ++y)
        for (std::size_t x = 0; x < p.panorama.width; ++x) {
            const auto i = y * p.panorama.width + x;
            if (!valid[i])
                continue;
            for (const auto j :
                 {x + 1 < p.panorama.width ? i + 1 : n, y + 1 < p.panorama.height ? i + p.panorama.width : n})
                if (j < n && valid[j] && p.source_weight.pixels()[i] != p.source_weight.pixels()[j]) {
                    require(jump(output[i], output[j]) <=
                                std::max(contrast[i], contrast[j]) + .06 + 3e-6 * (1 + gain_max),
                            "Independent final linear-RGB contrast gate failed");
                    ++check.contrast_edges;
                }
        }
    require(check.maximum_rgb_error <= 1,
            "Regional colour differs from independent original-RGB/adjugate/radiometry oracle");
    if (check.maximum_linear_error > 3e-7 * (1 + gain_max + highlight_sensitivity))
        throw std::runtime_error("Linear master differs from independent original RGB samples: error=" +
                                 std::to_string(check.maximum_linear_error) +
                                 " max_gain=" + std::to_string(gain_max));
    check.rgb = p.panorama.pixels;
    check.risk = result.review_risk;
    return check;
}
void alpha_matches(const fs::path &path, const RgbImage &rgb, const RgbImage &mask) {
    int w = 0, h = 0, channels = 0;
    require(stbi_info(path.string().c_str(), &w, &h, &channels) && channels == 4 && w == int(rgb.width) &&
                h == int(rgb.height),
            "Panorama RGBA dimensions differ");
    using Buffer = std::unique_ptr<stbi_uc, decltype(&stbi_image_free)>;
    Buffer bytes(stbi_load(path.string().c_str(), &w, &h, &channels, 4), stbi_image_free);
    require(bool(bytes), "Cannot read panorama RGBA");
    for (std::size_t i = 0; i < rgb.width * rgb.height; ++i) {
        require(bytes.get()[4 * i + 3] == mask.pixels[3 * i], "Panorama alpha differs from actual coverage");
        for (std::size_t c = 0; c < 3; ++c)
            require(bytes.get()[4 * i + c] == rgb.pixels[3 * i + c], "Alpha export changed panorama RGB");
    }
}
void photometry_control(const fs::path &root, std::string_view name, const RgbImage &a, const RgbImage &b,
                        bool expected) {
    const auto folder = root / name;
    fs::create_directory(folder);
    write_rgb_png(folder / "left.png", a);
    write_rgb_png(folder / "right.png", b);
    const std::vector<std::string> text{"panorama_stitch_pair", (folder / "left.png").string(),
                                        (folder / "right.png").string(), (folder / "result").string()};
    std::vector<std::string_view> args;
    for (const auto &s : text)
        args.push_back(s);
    std::ostringstream out, err;
    Check check;
    bool geometry_supported = false, photometry_accepted = false;
    std::size_t observed_means = 0;
    require(run_stitch_pair(args, out, err,
                            [&](const auto &alignment, const auto &result) {
                                geometry_supported = alignment.geometry_supported;
                                check = oracle(a, b, alignment, result);
                                require(bool(result.composition),
                                        "Photometric control failed before colour evaluation");
                                const auto &r = result.composition->radiometry;
                                require(r.examined, "Default automatic path bypassed mandatory photometry");
                                photometry_accepted = r.allow_render;
                                observed_means = r.observations.size();
                                for (const auto &s : r.observations)
                                    if (s.validation)
                                        require(s.valid_channels == s.range_channels,
                                                "Default automatic path hid a held-out shape contradiction");
                            }) == 0 &&
                err.str().empty(),
            "Default automatic photometry control failed to execute");
    std::cout << name << ": " << out.str();
    require(check.observed && geometry_supported && check.accepted == expected &&
                photometry_accepted == expected && observed_means > 1000 &&
                (!expected || check.channels > 100'000),
            "Default automatic path changed a declared positive/negative real-photo control");
    const auto result = folder / "result";
    const auto json = read(result / "metrics.json");
    require(json.find("\"model_selection_policy\":\"automatic\"") != std::string::npos &&
                verification::json_root_flag(json, "accepted") == expected &&
                verification::json_root_flag(json, "panorama_written") == expected &&
                !verification::json_root_flag(json, "reference_geometry_used"),
            "Automatic photometry control published misleading decision flags");
    if (expected) {
        const auto rgb = read_rgb8(result / "panorama.png"), coverage = read_rgb8(result / "coverage.png");
        require(rgb.pixels == check.rgb,
                "Automatic photometry PNG differs from independently reconstructed RGB");
        alpha_matches(result / "panorama-transparent.png", rgb, coverage);
    } else
        require(!fs::exists(result / "panorama.png") && !fs::exists(result / "panorama-transparent.png"),
                "Rejected automatic colour control left a final-looking panorama");
    std::ofstream report(folder / "verification.json");
    report << "{\"normal_rgb_cli\":true,\"automatic_model_selection\":true,\"reference_homography_loaded\":"
              "false,"
              "\"controlled_degradation_not_independent_views\":true,\"expected_acceptance\":"
           << (expected ? "true" : "false") << ",\"accepted\":" << (check.accepted ? "true" : "false")
           << ",\"retained_observed_means\":" << observed_means
           << ",\"original_rgb_oracle_channels\":" << check.channels
           << ",\"maximum_rgb_error\":" << check.maximum_rgb_error
           << ",\"independently_checked_contrast_edges\":" << check.contrast_edges << "}\n";
    report.flush();
    require(bool(report), "Cannot save automatic photometry control evidence");
}
void photometry_controls(const fs::path &input, const fs::path &output) {
    require(verification::file_sha256(input) == PANORAMA_COFFEE_SHA,
            "Automatic photometry source hash changed");
    const auto photo = read_rgb8(input);
    require(photo.width == 600 && photo.height == 400, "Automatic photometry source dimensions changed");
    const auto root =
        output / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    require(fs::create_directories(root), "Automatic photometry evidence already exists");
    const auto crop = [&](const RgbImage &image, std::size_t offset, double contrast) {
        RgbImage result{480, 400, std::vector<std::uint8_t>(480 * 400 * 3)};
        for (std::size_t y = 0; y < result.height; ++y)
            for (std::size_t x = 0; x < result.width; ++x)
                for (std::size_t c = 0; c < 3; ++c) {
                    const auto value =
                        srgb_to_linear(image.pixels[3 * (y * image.width + x + offset) + c] / 255.);
                    result.pixels[3 * (y * result.width + x) + c] =
                        std::uint8_t(std::lround(255 * linear_to_srgb(.24 + contrast * (value - .24))));
                }
        return result;
    };
    const auto good = crop(photo, 0, 1), weak = crop(photo, 120, .03);
    photometry_control(root, "weak-direct", good, weak, true);
    photometry_control(root, "weak-reversed", weak, good, true);
    auto negative_a = photo, negative_b = photo;
    // Preserve luminance/geometric texture, but contradict the red colour relation.
    for (std::size_t i = 0; i < photo.width * photo.height; ++i) {
        const auto r = srgb_to_linear(photo.pixels[3 * i] / 255.),
                   g = srgb_to_linear(photo.pixels[3 * i + 1] / 255.),
                   b = srgb_to_linear(photo.pixels[3 * i + 2] / 255.);
        const auto y = .32 + .35 * (.2126 * r + .7152 * g + .0722 * b), ar = .38 + .15 * r,
                   common_b = .36 + .08 * b;
        for (const auto [image, red] : {std::pair{&negative_a, ar}, std::pair{&negative_b, 1 - ar}}) {
            const std::array colour{red, (y - .2126 * red - .0722 * common_b) / .7152, common_b};
            for (std::size_t c = 0; c < 3; ++c) {
                require(colour[c] > 0 && colour[c] < 1,
                        "Automatic negative control clipped its geometric texture");
                image->pixels[3 * i + c] = std::uint8_t(std::lround(255 * linear_to_srgb(colour[c])));
            }
        }
    }
    photometry_control(root, "contradictory-colour", crop(negative_a, 0, 1), crop(negative_b, 120, 1), false);
    std::cout << root << " automatic positive/negative original-RGB controls passed\n";
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc == 4 && std::string_view(argv[1]) == "--photometry-controls") {
            photometry_controls(argv[2], argv[3]);
            return 0;
        }
        const bool review_mode = argc == 4 && std::string_view(argv[1]) == "--risk-review";
        require(argc == 3 || review_mode,
                "Usage: panorama_verify_regional_composition [--risk-review] DATA OUTPUT_ROOT");
        const fs::path data = argv[review_mode ? 2 : 1];
        const auto root =
            fs::path(argv[review_mode ? 3 : 2]) /
            ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        require(fs::create_directories(root), "Regional compositor evidence already exists");
        std::cout << root << std::endl;
        std::size_t accepted = 0, reviewed = 0, hard_refused = 0;
        for (const auto &fixture : verification::pair_fixtures) {
            const auto folder = root / std::string(fixture.id);
            fs::create_directory(folder);
            require(verification::file_sha256(data / fixture.left) == fixture.left_hash &&
                        verification::file_sha256(data / fixture.right) == fixture.right_hash,
                    "Pinned compositor input changed");
            const auto a = verification::read_ppm(data / fixture.left);
            const auto b = verification::read_ppm(data / fixture.right);
            write_rgb_png(folder / "left.png", a);
            write_rgb_png(folder / "right.png", b);
            std::vector<std::string> text{"panorama_stitch_pair", (folder / "left.png").string(),
                                          (folder / "right.png").string(), (folder / "result").string()};
            if (review_mode)
                text.push_back("--review-with-risk");
            std::vector<std::string_view> args;
            for (const auto &s : text)
                args.push_back(s);
            std::ostringstream out, err;
            Check check;
            const auto code = run_stitch_pair(args, out, err, [&](const auto &alignment, const auto &result) {
                check = oracle(a, b, alignment, result);
            });
            if (code != 0)
                throw std::runtime_error("Normal regional stitch CLI failed: " + err.str());
            std::cout << out.str();
            require(check.observed, "Normal pipeline did not publish its read-only result observation");
            const auto result = folder / "result";
            const auto json = read(result / "metrics.json");
            require(json.find("\"model_selection_policy\":\"automatic\"") != std::string::npos,
                    "Real RGB run did not use default automatic model selection");
            require(verification::json_root_flag(json, "accepted") == check.accepted &&
                        verification::json_root_flag(json, "panorama_written") == check.accepted &&
                        !verification::json_root_flag(json, "reference_geometry_used") &&
                        !verification::json_root_flag(json, "rgb8_warp_used_for_colour"),
                    "Regional stitch flags disagree with actual processing");
            if (check.accepted) {
                const auto rgb = read_rgb8(result / "panorama.png");
                const auto coverage = read_rgb8(result / "coverage.png");
                require(rgb.pixels == check.rgb, "PNG exporter changed independently checked panorama");
                alpha_matches(result / "panorama-transparent.png", rgb, coverage);
                const auto weights = reference::read_pfm(result / "source-weight.pfm");
                require(weights.width == rgb.width && weights.height == rgb.height,
                        "Exported source weights changed shape");
                ++accepted;
            } else if (check.reviewable) {
                require(review_mode && verification::json_root_flag(json, "review_panorama_written") &&
                            !verification::json_root_flag(json, "fully_certified"),
                        "Review metadata falsified certification");
                const auto rgb = read_rgb8(result / "panorama-review.png");
                require(rgb.pixels == check.rgb && fs::exists(result / "risk-overlay.png") &&
                            fs::exists(result / "risk-bits.png"),
                        "Qualified output lost pixels or its risk mask");
                alpha_matches(result / "panorama-review-transparent.png", rgb,
                              read_rgb8(result / "coverage.png"));
                const auto risk = read_rgb8(result / "risk-bits.png");
                require(risk.width == rgb.width && risk.height == rgb.height &&
                            check.risk.size() == rgb.width * rgb.height,
                        "Exported risk mask dimensions differ from full output coverage");
                for (std::size_t i = 0; i < check.risk.size(); ++i)
                    for (std::size_t c = 0; c < 3; ++c)
                        require(risk.pixels[3 * i + c] == check.risk[i],
                                "PNG risk exporter lost an unsupported or unverified observation");
                require(!fs::exists(result / "panorama.png"), "Review leaked a strict accepted output");
                ++reviewed;
            } else {
                require(!fs::exists(result / "panorama.png") &&
                            !fs::exists(result / "panorama-transparent.png"),
                        "Refused pair left a final-looking panorama");
                require(!fs::exists(result / "panorama-review.png"),
                        "Critical seam refusal leaked a review panorama");
                ++hard_refused;
            }
            require(verification::file_sha256(data / fixture.left) == fixture.left_hash &&
                        verification::file_sha256(data / fixture.right) == fixture.right_hash &&
                        read_rgb8(folder / "left.png").pixels == a.pixels &&
                        read_rgb8(folder / "right.png").pixels == b.pixels,
                    "Original source files or bound RGB inputs changed during processing");
            std::ofstream report(folder / "verification.json");
            report << "{\"normal_rgb_cli\":true,\"automatic_model_selection\":true,\"reference_homography_"
                      "loaded\":"
                      "false,\"accepted\":"
                   << (check.accepted ? "true" : "false")
                   << ",\"original_rgb_oracle_channels\":" << check.channels
                   << ",\"maximum_rgb_error\":" << check.maximum_rgb_error
                   << ",\"maximum_linear_error\":" << check.maximum_linear_error
                   << ",\"reviewable\":" << (check.reviewable ? "true" : "false")
                   << ",\"independently_checked_contrast_edges\":" << check.contrast_edges
                   << ",\"pixels_tolerance\":1}\n";
            report.flush();
            require(bool(report), "Cannot record regional original-RGB oracle");
        }
        require(accepted > 0,
                "Regional compositor accepted none of the real captures; positive path unverified");
        if (review_mode)
            require(reviewed > 0 && hard_refused > 0,
                    "Risk review did not exercise both qualified and hard-refusal paths");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
