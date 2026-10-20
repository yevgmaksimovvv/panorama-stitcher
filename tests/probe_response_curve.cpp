#include "evidence_space.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/radiometry.hpp"
#include "panorama/response_curve.hpp"
#include "panorama/response_holdout.hpp"
#include "panorama/series_response_curve.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace {
namespace fs = std::filesystem;
using namespace panorama;
using namespace panorama::response;
using Table = std::vector<std::vector<std::string>>;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
double number(const std::string &s) {
    std::size_t used = 0;
    const auto v = std::stod(s, &used);
    require(used == s.size() && std::isfinite(v), "Malformed frozen curve number");
    return v;
}
std::size_t integer(const std::string &s) {
    const auto v = number(s);
    require(v >= 0 && v == std::floor(v) && v < 1000000, "Invalid frozen curve index");
    return std::size_t(v);
}
Table csv(const fs::path &path, std::size_t columns) {
    require(fs::is_regular_file(path) && fs::file_size(path) < 128000000, "Missing/oversize frozen curve data");
    std::ifstream in(path);
    std::string line;
    std::getline(in, line);
    Table out;
    while (std::getline(in, line)) {
        std::istringstream stream(line);
        std::vector<std::string> row;
        std::string cell;
        while (std::getline(stream, cell, ','))
            row.push_back(cell);
        require(row.size() == columns, "Frozen curve CSV schema differs");
        out.push_back(std::move(row));
    }
    require(!in.bad(), "Cannot read frozen curve data");
    return out;
}
using Manifest = std::vector<std::pair<std::string, std::string>>;
Manifest snapshot(const fs::path &root) {
    Manifest out;
    for (const auto &entry : fs::recursive_directory_iterator(root)) {
        require(!entry.is_symlink(), "Curve input contains a symlink");
        if (entry.is_regular_file())
            out.emplace_back(fs::relative(entry.path(), root).generic_string(),
                             verification::file_sha256(entry.path()));
    }
    std::sort(out.begin(), out.end());
    return out;
}
std::string digest(const Manifest &files) {
    std::string s;
    for (const auto &[name, hash] : files)
        s += name + '\0' + hash + '\n';
    return verification::sha256({reinterpret_cast<const std::uint8_t *>(s.data()), s.size()});
}
fs::path output(const fs::path &requested, const fs::path &input, std::uintmax_t required = 64ULL * 1024 * 1024) {
    const auto root = fs::weakly_canonical(
        requested / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())));
    const auto original = fs::weakly_canonical(input).generic_string();
    require(root.generic_string() != original && !root.generic_string().starts_with(original + "/"),
            "Curve output cannot modify its input");
    verification::require_evidence_space(root, required);
    require(fs::create_directories(root), "Curve output already exists");
    return root;
}
ResponseCurve identity() {
    ResponseCurve out;
    out.knots = 9;
    out.minimum_slope = 1. / 64;
    out.maximum_slope = 64;
    out.measured.fill(true);
    for (std::size_t i = 0; i < 9; ++i)
        out.values[i] = i / 8.;
    return out;
}
double decode_code(std::uint8_t code) {
    const double x = code / 255.;
    return x <= .04045 ? x / 12.92 : std::pow((x + .055) / 1.055, 2.4);
}
std::uint8_t encode(double value) {
    require(std::isfinite(value), "Nonfinite curve preview colour");
    value = std::clamp(value, 0., 1.);
    return std::uint8_t(
        std::llround(255 * (value <= .0031308 ? 12.92 * value : 1.055 * std::pow(value, 1 / 2.4) - .055)));
}
struct Record {
    Point2d target{};
    Colour a{}, b{}, q{};
    bool validation = false;
    std::uint8_t valid = 0, observed = 0;
};
struct DisplayMetrics {
    std::size_t pixels = 0, unknown = 0, outside = 0;
    bool curve_evaluated = false, affine_evaluated = false;
    double curve_mse = -1, affine_mse = -1;
};
DisplayMetrics render(const fs::path &root, const RgbImage &source, const RgbImage &target, const Homography &h,
                      const std::array<CurveFit, 3> &fits, const std::array<radiometry::AffineRelation, 3> &affine,
                      bool known_control) {
    using namespace panorama::detail::raster;
    const bool available = std::all_of(fits.begin(), fits.end(), [](const auto &f) { return f.available; });
    const NativeCurveImage native(source);
    const auto raw = native.prepare_candidates({identity(), identity(), identity()});
    std::optional<PreparedCurveImage> mapped;
    if (available)
        mapped = native.prepare_candidates({fits[0].curve, fits[1].curve, fits[2].curve});
    auto original = target, linear = target, curved = target, confidence = target;
    DisplayMetrics metrics;
    metrics.curve_evaluated = bool(mapped);
    metrics.affine_evaluated =
        std::all_of(affine.begin(), affine.end(), [](const auto &f) { return f.candidate_available; });
    long double curve_error = 0, affine_error = 0;
    for (std::size_t y = 0; y < target.height; ++y)
        for (std::size_t x = 0; x < target.width; ++x) {
            const auto p = project(h, {double(x), double(y)});
            const auto value = p ? raw.sample_candidate(*p) : std::nullopt;
            const auto corrected = mapped && p ? mapped->sample_candidate(*p) : std::nullopt;
            bool outside = false;
            for (std::size_t c = 0; c < 3; ++c) {
                const auto i = 3 * (y * target.width + x) + c;
                if (!value) {
                    original.pixels[i] = linear.pixels[i] = curved.pixels[i] = confidence.pixels[i] = 25;
                    continue;
                }
                original.pixels[i] = encode(value->value[c]);
                const auto baseline = affine[c].proposed_gain * value->value[c] + affine[c].proposed_bias;
                linear.pixels[i] = metrics.affine_evaluated ? encode(baseline) : 25;
                curved.pixels[i] = corrected ? encode(corrected->value[c]) : 25;
                const auto colour = corrected && corrected->measured_channels == 7
                                        ? panorama::detail::raster::Colour{40, 220, 100}[c]
                                        : panorama::detail::raster::Colour{255, 165, 40}[c];
                confidence.pixels[i] = std::uint8_t((45 * unsigned(target.pixels[i]) + 55 * unsigned(colour)) / 100);
                const auto truth = decode_code(target.pixels[i]);
                if (metrics.affine_evaluated)
                    affine_error += (baseline - truth) * (baseline - truth);
                if (corrected) {
                    outside |= corrected->value[c] < -1e-12 || corrected->value[c] > 1 + 1e-12;
                    curve_error += (corrected->value[c] - truth) * (corrected->value[c] - truth);
                }
            }
            metrics.pixels += bool(value);
            metrics.outside += outside;
            metrics.unknown += value && (!corrected || corrected->measured_channels != 7);
        }
    if (metrics.pixels && metrics.affine_evaluated)
        metrics.affine_mse = double(affine_error / (3 * metrics.pixels));
    if (mapped && metrics.pixels)
        metrics.curve_mse = double(curve_error / (3 * metrics.pixels));
    require(!metrics.outside, "Bounded nonlinear response escaped unit RGB");
    Canvas canvas(1800, 1000);
    canvas.rectangle(0, 0, 1800, 100, ink);
    canvas.text(24, 20, "BOUNDED MONOTONE RESPONSE / NATIVE PIXELS BEFORE WARP / OWN C++", 3, white);
    canvas.text(24, 65,
                known_control ? "REAL PHOTO WITH KNOWN NONLINEAR CHANGE / NOT INDEPENDENT VIEWPOINTS"
                              : "FROZEN REAL PAIR / CANDIDATE ONLY / NOT A FINAL PANORAMA",
                2, white);
    const std::array<std::string_view, 4> labels{"WARPED ORIGINAL", "OBSERVED TARGET",
                                                 metrics.affine_evaluated ? "AFFINE CANDIDATE" : "AFFINE UNAVAILABLE",
                                                 metrics.curve_evaluated ? "CURVE CANDIDATE" : "CURVE UNAVAILABLE"};
    const std::array<const RgbImage *, 4> images{&original, &target, &linear, &curved};
    for (std::size_t i = 0; i < 4; ++i) {
        const auto x = 24 + 444 * i;
        canvas.text(x, 128, labels[i], 2);
        canvas.fit(*images[i], x, 162, 420, 280, true);
    }
    for (std::size_t c = 0; c < 3; ++c) {
        const auto x = 24 + 592 * c;
        canvas.text(x, 490, std::string(1, "RGB"[c]) + " / RESPONSE CURVE / X,Y 0 TO 1", 2);
        canvas.rectangle(x, 530, 536, 300, white);
        if (fits[c].available)
            for (std::size_t i = 0; i <= 535; ++i) {
                const auto v = evaluate_candidate(fits[c].curve, i / 535.);
                const auto y = 530 + 299 - std::size_t(std::llround(v * 299));
                canvas.rectangle(x + i, y, 1, 1,
                                 c == 0   ? panorama::detail::raster::Colour{215, 60, 55}
                                 : c == 1 ? panorama::detail::raster::Colour{40, 160, 80}
                                          : panorama::detail::raster::Colour{45, 105, 220});
            }
        canvas.text(x, 858, "HELDOUT UNKNOWN " + std::to_string(fits[c].unknown_validation), 2);
        canvas.text(x, 894, fits[c].supported ? "CONDITIONAL EVIDENCE PASSES" : "NOT EVIDENCE-SUPPORTED", 2);
    }
    canvas.text(24, 954, "NO NEURAL TRAINING / UNMEASURED DOMAINS ARE NOT CERTIFIED / NO RGB8 CORRECTION IS REWARPED",
                2);
    canvas.save(root / "curve-sheet.png");
    write_rgb_png(root / "curve-candidate.png", curved);
    write_rgb_png(root / "measured-domain.png", confidence);
    return metrics;
}
void curves_csv(const fs::path &path, std::size_t edge, const std::array<CurveFit, 3> &fits, bool append) {
    std::ofstream out(path, append ? std::ios::app : std::ios::out);
    out << std::setprecision(17);
    if (!append)
        out << "edge,channel,knot,value,training_windows,measured\n";
    for (std::size_t c = 0; c < 3; ++c)
        if (fits[c].available)
            for (std::size_t k = 0; k < fits[c].curve.knots; ++k)
                out << edge << ',' << c << ',' << k << ',' << fits[c].curve.values[k] << ','
                    << fits[c].curve.training_windows[k] << ',' << fits[c].curve.measured[k] << '\n';
    out.flush();
    require(bool(out), "Cannot save fitted response knots");
}
void frozen(const fs::path &input, const fs::path &requested) {
    const auto before = snapshot(input);
    const auto root = output(requested, input);
    std::vector<RgbImage> rgb;
    std::vector<NativeCurveImage> native;
    for (std::size_t i = 0; i < 15; ++i) {
        const auto path = input / "input" / ("F" + std::to_string(i) + ".png");
        if (!fs::exists(path))
            break;
        rgb.push_back(read_rgb8(path));
        native.emplace_back(rgb.back());
    }
    require(rgb.size() >= 5, "Expected a frozen full series input");
    const auto folder = input / "result/photometry";
    const auto edges = csv(folder / "edges.csv", 11), channels = csv(folder / "channels.csv", 16),
               rows = csv(folder / "observations.csv", 17), models = csv(folder / "sampling-models.csv", 10);
    std::vector<std::map<std::size_t, Record>> records(edges.size());
    for (const auto &row : rows) {
        const auto e = integer(row[0]), k = integer(row[1]), c = integer(row[7]);
        require(e < edges.size() && c < 3, "Unknown curve record identity");
        auto &p = records[e][k];
        const Point2d point{number(row[5]), number(row[6])};
        require(!(p.observed & (1U << c)) && (!p.observed || (p.target.x == point.x && p.target.y == point.y &&
                                                              p.validation == (integer(row[2]) != 0))),
                "Changed curve record coordinate, split or channel");
        p.observed |= std::uint8_t(1U << c);
        p.target = point;
        p.validation = integer(row[2]) != 0;
        require(integer(row[16]) <= 1 && integer(row[2]) <= 1, "Invalid frozen curve eligibility/split bit");
        if (integer(row[16]))
            p.valid |= std::uint8_t(1U << c);
        p.a[c] = number(row[8]);
        p.b[c] = number(row[9]);
        p.q[c] = number(row[13]);
    }
    std::ofstream stats(root / "channels.csv");
    stats << std::setprecision(17)
          << "edge,channel,training,validation,available,predictive_gate,evidence_supported,unknown_validation,"
             "correlation,median,p95,median_limit,p95_limit,maximum_kkt_error,limit_informative,data_rank,status\n";
    std::size_t old_edges = 0, predictive_edges = 0, supported_edges = 0, verified_means = 0;
    double maximum_mean_error = 0, maximum_mass_roundoff = 0;
    DisplayMetrics display;
    for (std::size_t e = 0; e < edges.size(); ++e) {
        const auto source = integer(edges[e][2]), target = integer(edges[e][3]);
        require(source < rgb.size() && target < rgb.size(), "Curve pair lost its frame");
        const auto found =
            std::find_if(models.begin(), models.end(), [e](const auto &row) { return integer(row[0]) == e; });
        require(found != models.end(), "Missing frozen native sampling model");
        Homography h;
        for (std::size_t k = 0; k < 9; ++k)
            h[k] = number((*found)[k + 1]);
        std::array<CurveFit, 3> fits;
        std::array<radiometry::AffineRelation, 3> baseline;
        bool predictive = true, supported = true;
        for (std::size_t c = 0; c < 3; ++c) {
            std::vector<CurveObservation> points;
            std::vector<radiometry::Sample> scalar;
            for (const auto &[id, p] : records[e]) {
                (void)id;
                require(p.observed == 7, "Missing known RGB channel");
                const auto a = native[source].window(h, p.target, c),
                           b = native[target].window(identity_homography, p.target, c);
                require(a && b, "Frozen curve window lost geometric coverage");
                maximum_mean_error =
                    std::max({maximum_mean_error, std::abs(a->raw_mean - p.a[c]), std::abs(b->raw_mean - p.b[c])});
                maximum_mass_roundoff = std::max({maximum_mass_roundoff, a->mass_roundoff, b->mass_roundoff});
                verified_means += 2;
                require((a->source_working_range && b->source_working_range) == bool(p.valid & (1U << c)),
                        "Native response window changed frozen channel eligibility");
                const bool eligible = p.valid & (1U << c);
                points.push_back({a->basis, p.b[c], p.q[c], p.validation, eligible});
                scalar.push_back({eligible ? p.a[c] : 0, eligible ? p.b[c] : 0, p.validation});
            }
            baseline[c] = radiometry::fit_relation(scalar);
            const auto &saved = channels[3 * e + c];
            require(integer(saved[0]) == e && integer(saved[1]) == c, "Curve budgets changed identity");
            const auto scale = integer(saved[4]) ? 1. : number(saved[7]);
            CurveConfig config;
            config.median_limit = number(saved[10]) * scale;
            config.p95_limit = number(saved[11]) * scale;
            if (!integer(saved[3]) || config.median_limit <= 0 || config.p95_limit <= 0) {
                fits[c].status = "locked_budget_unavailable";
                predictive = supported = false;
            } else {
                fits[c] = fit_response_curve(points, config);
                const bool pass = fits[c].available && fits[c].correlation >= config.minimum_correlation &&
                                  fits[c].median <= config.median_limit && fits[c].p95 <= config.p95_limit;
                predictive &= pass;
                supported &= fits[c].supported;
            }
            const auto &f = fits[c];
            stats << e << ',' << c << ',' << f.training << ',' << f.validation << ',' << f.available << ','
                  << (f.available && f.correlation >= .94 && f.median <= config.median_limit &&
                      f.p95 <= config.p95_limit)
                  << ',' << f.supported << ',' << f.unknown_validation << ',' << f.correlation << ',' << f.median << ','
                  << f.p95 << ',' << config.median_limit << ',' << config.p95_limit << ',' << f.maximum_kkt_error << ','
                  << f.validation_limits_informative << ',' << f.data_rank << ',' << f.status << '\n';
        }
        curves_csv(root / "knots.csv", e, fits, e != 0);
        old_edges += integer(edges[e][4]) != 0;
        predictive_edges += predictive;
        supported_edges += supported;
        if (e == 0)
            display = render(root, rgb[source], rgb[target], h, fits, baseline, false);
    }
    require(maximum_mean_error < 3e-7, "Native spline basis failed original mean reproduction");
    require(snapshot(input) == before, "Curve probe modified original production evidence");
    stats.flush();
    require(bool(stats), "Cannot save response validation");
    std::ofstream json(root / "probe.json");
    json << std::setprecision(17)
         << "{\"schema_version\":1,\"native_before_warp_basis\":true,\"reference_H_loaded\":false,\"neural_training_"
            "run\":false,"
            "\"production_changed\":false,\"frozen_digest\":\""
         << digest(before) << "\",\"old_edges\":" << old_edges << ",\"predictive_curve_edges\":" << predictive_edges
         << ",\"evidence_curve_edges\":" << supported_edges << ",\"total_edges\":" << edges.size()
         << ",\"native_means_checked\":" << verified_means << ",\"maximum_mean_error\":" << maximum_mean_error
         << ",\"maximum_basis_mass_roundoff\":" << maximum_mass_roundoff << ",\"display_covered\":" << display.pixels
         << ",\"display_unknown\":" << display.unknown
         << ",\"curve_display_evaluated\":" << (display.curve_evaluated ? "true" : "false")
         << ",\"out_of_range_curve_pixels\":" << (display.curve_evaluated ? std::to_string(display.outside) : "null")
         << "}\n";
    json.flush();
    require(bool(json), "Cannot save response probe");
    std::cout << root << " scalar/predictive/evidence " << old_edges << '/' << predictive_edges << '/'
              << supported_edges << '\n';
}
struct SeriesProbeResult {
    bool latent_supported = false;
    std::size_t native_edges = 0, total_edges = 0, unknown_validation = 0, eligible_validation = 0;
    double known_mse = -1, same_known_before_mse = -1;
};
SeriesProbeResult series(const fs::path &input, const fs::path &requested, std::size_t reference) {
    const auto before = snapshot(input);
    std::vector<RgbImage> rgb;
    std::vector<NativeCurveImage> native;
    for (std::size_t f = 0; f < 15; ++f) {
        const auto file = input / "input" / ("F" + std::to_string(f) + ".png");
        if (!fs::exists(file))
            break;
        rgb.push_back(read_rgb8(file));
        native.emplace_back(rgb.back());
    }
    require(rgb.size() >= 5 && reference < rgb.size(), "Series curve probe requires all frames and an explicit gauge");
    const auto folder = input / "result/photometry";
    const auto edges = csv(folder / "edges.csv", 11), channels = csv(folder / "channels.csv", 16),
               rows = csv(folder / "observations.csv", 17), models = csv(folder / "sampling-models.csv", 10);
    require(channels.size() == 3 * edges.size(), "Missing locked native curve budgets");
    std::vector<Homography> geometry(edges.size(), identity_homography);
    std::vector<std::uint8_t> geometry_available(edges.size());
    for (std::size_t e = 0; e < edges.size(); ++e) {
        const auto found =
            std::find_if(models.begin(), models.end(), [e](const auto &p) { return integer(p[0]) == e; });
        if (found == models.end()) {
            require(integer(edges[e][9]) == 0 && edges[e][10] == "unavailable_geometry_edge",
                    "A claimed native response relationship lost its measured geometry");
            continue;
        }
        Homography h;
        for (std::size_t k = 0; k < 9; ++k)
            h[k] = number((*found)[k + 1]);
        geometry[e] = h;
        geometry_available[e] = 1;
        require(integer(edges[e][2]) < rgb.size() && integer(edges[e][3]) < rgb.size(), "Series edge lost a frame");
    }
    std::vector<std::map<std::size_t, Record>> records(edges.size());
    const auto measured_edges = std::size_t(std::count(geometry_available.begin(), geometry_available.end(), 1));
    require(measured_edges > 0, "No image-derived relationship exists for the nonlinear series probe");
    const auto display_edge =
        std::size_t(std::find(geometry_available.begin(), geometry_available.end(), 1) - geometry_available.begin());
    std::array<std::vector<SeriesCurveObservation>, 3> observations;
    std::array<std::vector<std::pair<std::size_t, std::size_t>>, 3> observation_keys;
    double maximum_mean_error = 0;
    for (const auto &row : rows) {
        const auto e = integer(row[0]), id = integer(row[1]), c = integer(row[7]);
        require(e < edges.size() && geometry_available[e] && c < 3 && integer(row[2]) <= 1 && integer(row[16]) <= 1,
                "Malformed series native row");
        const auto source = integer(edges[e][2]), target = integer(edges[e][3]);
        auto &record = records[e][id];
        const Point2d point{number(row[5]), number(row[6])};
        require(!(record.observed & (1U << c)) &&
                    (!record.observed || (record.target.x == point.x && record.target.y == point.y &&
                                          record.validation == bool(integer(row[2])))),
                "Series response row changed geometry, split or channel");
        record.observed |= std::uint8_t(1U << c);
        record.target = point;
        record.validation = bool(integer(row[2]));
        if (integer(row[16]))
            record.valid |= std::uint8_t(1U << c);
        record.a[c] = number(row[8]);
        record.b[c] = number(row[9]);
        const auto a = native[source].window(geometry[e], point, c),
                   b = native[target].window(identity_homography, point, c);
        require(a && b, "Series response lost a frozen native window");
        maximum_mean_error =
            std::max({maximum_mean_error, std::abs(a->raw_mean - record.a[c]), std::abs(b->raw_mean - record.b[c])});
        require((a->source_working_range && b->source_working_range) == bool(integer(row[16])),
                "Series curve changed frozen eligibility");
        observations[c].push_back(
            {source, target, a->basis, b->basis, .0001, record.validation, bool(integer(row[16]))});
        observation_keys[c].emplace_back(e, id);
    }
    require(maximum_mean_error < 3e-7, "Joint response failed frozen native reproduction");
    std::vector<NativeResponseExtent> extents;
    for (const auto &image : rgb)
        extents.push_back({image.width, image.height});
    std::vector<ResponseFootprint> footprints;
    std::vector<std::pair<std::size_t, std::size_t>> footprint_keys;
    for (std::size_t e = 0; e < records.size(); ++e)
        for (const auto &[id, p] : records[e]) {
            footprints.push_back(
                {integer(edges[e][2]), integer(edges[e][3]), geometry[e], p.target, p.valid, p.validation});
            footprint_keys.emplace_back(e, id);
        }
    const auto holdout = protect_response_holdout(extents, footprints);
    std::vector<std::map<std::size_t, std::uint8_t>> allowed_training(edges.size());
    for (std::size_t i = 0; i < footprints.size(); ++i)
        allowed_training[footprint_keys[i].first][footprint_keys[i].second] = holdout.training_channels[i];
    std::array<std::size_t, 3> remaining_training{};
    for (std::size_t c = 0; c < 3; ++c)
        for (std::size_t i = 0; i < observations[c].size(); ++i) {
            auto &p = observations[c][i];
            if (p.validation)
                continue;
            const auto [edge, id] = observation_keys[c][i];
            p.eligible = p.eligible && bool(allowed_training[edge].at(id) & (1U << c));
            remaining_training[c] += p.eligible;
        }
    std::array<SeriesCurveFit, 3> fits;
    for (std::size_t c = 0; c < 3; ++c)
        fits[c] = fit_series_response(rgb.size(), reference, observations[c]);
    const auto root = output(requested, input);
    const bool available = std::all_of(fits.begin(), fits.end(), [](const auto &f) { return f.available; });
    std::ofstream partition(root / "global-holdout.csv");
    partition << "edge,index,validation,eligible_channels,allowed_training_channels\n";
    for (std::size_t i = 0; i < footprints.size(); ++i)
        partition << footprint_keys[i].first << ',' << footprint_keys[i].second << ',' << footprints[i].validation
                  << ',' << unsigned(footprints[i].eligible_channels) << ',' << unsigned(holdout.training_channels[i])
                  << '\n';
    partition.flush();
    require(bool(partition), "Cannot save common holdout partition");
    std::ofstream knots(root / "series-knots.csv"), stats(root / "native-validation.csv"),
        latent(root / "latent-validation.csv");
    knots << std::setprecision(17) << "frame,channel,knot,value,measured,training_windows\n";
    stats << std::setprecision(17)
          << "edge,channel,training,validation,known_validation,unknown_validation,correlation,median,p95,locked_"
             "median_limit,locked_p95_limit,native_supported\n";
    latent << std::setprecision(17)
           << "channel,first,second,training,validation,unknown_validation,correlation,median,p95,latent_supported\n";
    std::vector<std::array<ResponseCurve, 3>> curves(rgb.size());
    for (std::size_t c = 0; c < 3; ++c) {
        for (const auto &p : fits[c].pairs)
            latent << c << ',' << p.first << ',' << p.second << ',' << p.training << ',' << p.validation << ','
                   << p.unknown_validation << ',' << p.correlation << ',' << p.median << ',' << p.p95 << ','
                   << p.latent_supported << '\n';
        for (std::size_t f = 0; f < rgb.size(); ++f) {
            curves[f][c] = fits[c].curves[f];
            for (std::size_t k = 0; k < 9; ++k)
                knots << f << ',' << c << ',' << k << ',' << curves[f][c].values[k] << ',' << curves[f][c].measured[k]
                      << ',' << curves[f][c].training_windows[k] << '\n';
        }
    }
    std::size_t native_edges = 0, unknown_windows = 0, eligible_windows = 0, display_known = 0, display_covered = 0;
    long double display_error = 0, display_before_error = 0;
    RgbImage display_raw, display_target, display_corrected, display_mask;
    for (std::size_t e = 0; e < edges.size(); ++e) {
        if (!geometry_available[e])
            continue; // Geometry selection is frozen BEFORE any colour fit or validation.
        const auto source = integer(edges[e][2]), target = integer(edges[e][3]);
        std::optional<PreparedCurveImage> composed;
        if (available)
            composed = native[source].prepare_composed(curves[source], curves[target]);
        bool edge_supported = available;
        std::array<std::vector<double>, 3> errors, predicted, observed;
        std::array<std::size_t, 3> training{}, validation{}, unknown{};
        for (const auto &[id, p] : records[e]) {
            (void)id;
            require(p.observed == 7, "Series response native record lost RGB");
            const auto sample = composed && p.validation ? composed->window(geometry[e], p.target) : std::nullopt;
            for (std::size_t c = 0; c < 3; ++c)
                if (p.valid & (1U << c)) {
                    if (!p.validation) {
                        training[c] += bool(allowed_training[e].at(id) & (1U << c));
                        continue;
                    }
                    ++validation[c];
                    if (!sample || !(sample->measured_channels & (1U << c))) {
                        ++unknown[c];
                        continue;
                    }
                    predicted[c].push_back(sample->value[c]);
                    observed[c].push_back(p.b[c]);
                    errors[c].push_back(std::abs(sample->value[c] - p.b[c]));
                }
        }
        for (std::size_t c = 0; c < 3; ++c) {
            const auto &saved = channels[3 * e + c];
            require(integer(saved[0]) == e && integer(saved[1]) == c, "Joint response changed locked budget identity");
            const auto scale = integer(saved[4]) ? 1. : number(saved[7]);
            const auto med_limit = number(saved[10]) * scale, tail_limit = number(saved[11]) * scale;
            double correlation = -1;
            if (!errors[c].empty()) {
                const auto ma = std::accumulate(predicted[c].begin(), predicted[c].end(), 0.) / predicted[c].size();
                const auto mb = std::accumulate(observed[c].begin(), observed[c].end(), 0.) / observed[c].size();
                double aa = 0, bb = 0, ab = 0;
                for (std::size_t i = 0; i < predicted[c].size(); ++i) {
                    aa += std::pow(predicted[c][i] - ma, 2);
                    bb += std::pow(observed[c][i] - mb, 2);
                    ab += (predicted[c][i] - ma) * (observed[c][i] - mb);
                }
                if (aa > 0 && bb > 0)
                    correlation = ab / std::sqrt(aa * bb);
                std::sort(errors[c].begin(), errors[c].end());
            }
            const auto median = errors[c].empty() ? -1. : errors[c][(errors[c].size() - 1) / 2];
            const auto p95 = errors[c].empty() ? -1. : errors[c][std::size_t(.95 * (errors[c].size() - 1))];
            const bool supported = available && integer(saved[3]) && training[c] >= 128 && validation[c] >= 32 &&
                                   unknown[c] == 0 && tail_limit < 1 && med_limit > 0 && tail_limit > 0 &&
                                   correlation >= .94 && median >= 0 && median <= med_limit && p95 <= tail_limit;
            edge_supported &= supported;
            unknown_windows += unknown[c];
            eligible_windows += validation[c];
            stats << e << ',' << c << ',' << training[c] << ',' << validation[c] << ',' << errors[c].size() << ','
                  << unknown[c] << ',' << correlation << ',' << median << ',' << p95 << ',' << med_limit << ','
                  << tail_limit << ',' << supported << '\n';
        }
        native_edges += edge_supported;
        if (e != display_edge)
            continue;
        display_raw = display_target = display_corrected = display_mask = rgb[target];
        const auto raw = native[source].prepare_candidates({identity(), identity(), identity()});
        for (std::size_t y = 0; y < rgb[target].height; ++y)
            for (std::size_t x = 0; x < rgb[target].width; ++x) {
                const auto point = project(geometry[e], {double(x), double(y)});
                const auto original = point ? raw.sample_candidate(*point) : std::nullopt;
                const auto value = point && composed ? composed->sample_candidate(*point) : std::nullopt;
                const bool known = value && value->measured_channels == 7;
                display_covered += bool(original);
                display_known += bool(original) && known;
                for (std::size_t c = 0; c < 3; ++c) {
                    const auto i = 3 * (y * rgb[target].width + x) + c;
                    display_raw.pixels[i] = original ? encode(original->value[c]) : 25;
                    display_corrected.pixels[i] =
                        known ? encode(value->value[c]) : panorama::detail::raster::Colour{255, 165, 40}[c];
                    display_mask.pixels[i] = known ? panorama::detail::raster::Colour{40, 220, 100}[c]
                                                   : panorama::detail::raster::Colour{255, 165, 40}[c];
                    if (known && original) {
                        const auto actual = decode_code(rgb[target].pixels[i]);
                        display_error += std::pow(value->value[c] - actual, 2);
                        display_before_error += std::pow(original->value[c] - actual, 2);
                    }
                }
            }
    }
    using namespace panorama::detail::raster;
    Canvas canvas(1800, 1000);
    canvas.rectangle(0, 0, 1800, 100, ink);
    canvas.text(24, 20, "JOINT FRAME CURVES / OWN BLOCK QP / NATIVE INVERSE BEFORE WARP", 3, white);
    canvas.text(24, 65,
                "EXPLICIT ORIGINAL GAUGE F" + std::to_string(reference) +
                    " / NOT AUTOMATIC QUALITY SELECTION / NOT FINAL PANORAMA",
                2, white);
    const std::array<const RgbImage *, 4> images{&display_raw, &display_target, &display_corrected, &display_mask};
    const std::array<std::string_view, 4> labels{"WARPED ORIGINAL", "OBSERVED TARGET", "NATIVE COMPOSITION",
                                                 "GREEN KNOWN / ORANGE UNKNOWN"};
    for (std::size_t i = 0; i < 4; ++i) {
        canvas.text(24 + 444 * i, 128, labels[i], 2);
        canvas.fit(*images[i], 24 + 444 * i, 162, 420, 280, true);
    }
    constexpr std::array<panorama::detail::raster::Colour, 6> colours{
        {{220, 50, 50}, {40, 140, 220}, {30, 170, 80}, {160, 70, 210}, {230, 130, 20}, {20, 170, 170}}};
    for (std::size_t c = 0; c < 3; ++c) {
        const auto x = 24 + 592 * c;
        canvas.text(x, 490, std::string(1, "RGB"[c]) + " / ONE CURVE PER FRAME / REFERENCE IDENTITY", 2);
        canvas.rectangle(x, 530, 536, 300, white);
        if (fits[c].available)
            for (std::size_t f = 0; f < rgb.size(); ++f)
                for (std::size_t k = 0; k <= 504; ++k) {
                    const auto value = evaluate_candidate(curves[f][c], k / 504.);
                    canvas.rectangle(x + 16 + k, 814 - std::size_t(std::llround(268 * value)), 1, 1,
                                     colours[f % colours.size()]);
                }
        else
            canvas.text(x + 16, 650, "NO FIT / INSUFFICIENT JOINT EVIDENCE", 2);
        canvas.text(x, 850,
                    "RANK " + std::to_string(fits[c].data_rank) + "/" + std::to_string(fits[c].variables) +
                        (fits[c].latent_supported ? " / COMMON SCALE PASSES" : " / COMMON SCALE NOT SUPPORTED"),
                    1);
    }
    canvas.text(24, 905,
                "NATIVE TARGET GATES: " + std::to_string(native_edges) + "/" + std::to_string(edges.size()) +
                    " PAIRS / UNKNOWN WINDOWS " + std::to_string(unknown_windows) + "/" +
                    std::to_string(eligible_windows),
                2);
    canvas.text(24, 945,
                "COMMON-SCALE AGREEMENT ALONE IS NOT A NATIVE PIXEL PROOF. UNKNOWN VALUES ARE NEVER EXTRAPOLATED.", 2);
    canvas.save(root / "series-sheet.png");
    write_rgb_png(root / "native-composition.png", display_corrected);
    write_rgb_png(root / "native-known-mask.png", display_mask);
    knots.flush();
    stats.flush();
    latent.flush();
    require(bool(knots) && bool(stats) && bool(latent), "Cannot save joint curve evidence");
    require(snapshot(input) == before, "Joint curve probe modified frozen evidence");
    std::ofstream json(root / "series.json");
    json << std::setprecision(17)
         << "{\"schema_version\":2,\"cross_pair_validation_footprints_protected\":true,\"removed_training\":["
         << holdout.removed_training[0] << ',' << holdout.removed_training[1] << ',' << holdout.removed_training[2]
         << "],\"remaining_training\":[" << remaining_training[0] << ',' << remaining_training[1] << ','
         << remaining_training[2] << "],\"protected_native_validation_pixels\":[" << holdout.protected_native_pixels[0]
         << ',' << holdout.protected_native_pixels[1] << ',' << holdout.protected_native_pixels[2]
         << "],\"frozen_digest\":\"" << digest(before) << "\",\"frames\":" << rgb.size()
         << ",\"reference\":" << reference
         << ",\"automatic_quality_reference_selected\":false,\"available\":" << (available ? "true" : "false")
         << ",\"solver_status\":[\"" << fits[0].status << "\",\"" << fits[1].status << "\",\"" << fits[2].status
         << "\"],\"data_rank\":[" << fits[0].data_rank << ',' << fits[1].data_rank << ',' << fits[2].data_rank << ']'
         << ",\"latent_supported_channels\":[" << fits[0].latent_supported << ',' << fits[1].latent_supported << ','
         << fits[2].latent_supported << "],\"native_supported_edges\":" << native_edges
         << ",\"native_evaluable_edges\":" << measured_edges
         << ",\"unmeasured_geometry_edges\":" << edges.size() - measured_edges << ",\"total_edges\":" << edges.size()
         << ",\"unknown_validation_windows\":" << unknown_windows
         << ",\"eligible_validation_windows\":" << eligible_windows
         << ",\"maximum_native_mean_error\":" << maximum_mean_error << ",\"display_covered\":" << display_covered
         << ",\"display_known\":" << display_known
         << ",\"display_known_mse\":" << (display_known ? double(display_error / (3 * display_known)) : -1)
         << ",\"display_same_known_before_mse\":"
         << (display_known ? double(display_before_error / (3 * display_known)) : -1)
         << ",\"neural_training_run\":false,\"production_changed\":false,\"final_panorama_written\":false,\"reference_"
            "H_loaded\":false}\n";
    json.flush();
    require(bool(json), "Cannot save joint series summary");
    std::cout << root << " native edges " << native_edges << '/' << measured_edges << " unknown " << unknown_windows
              << '/' << eligible_windows << '\n';
    return {fits[0].latent_supported && fits[1].latent_supported && fits[2].latent_supported,
            native_edges,
            measured_edges,
            unknown_windows,
            eligible_windows,
            display_known ? double(display_error / (3 * display_known)) : -1,
            display_known ? double(display_before_error / (3 * display_known)) : -1};
}
void series_control(const fs::path &photo, const fs::path &requested) {
    const auto original_hash = verification::file_sha256(photo);
    const auto original = read_rgb8(photo);
    require(original.width > 160 && original.height > 100, "Joint photo control too small");
    require(checked_area(original.width, original.height) <= 8000000, "Joint photo control image budget exceeded");
    const auto root = output(requested, photo);
    const auto frozen_root = root / "frozen";
    const auto folder = frozen_root / "result/photometry";
    fs::create_directories(folder);
    fs::create_directories(frozen_root / "input");
    const auto width = original.width - 64, height = original.height - 16;
    std::vector<RgbImage> frames;
    // Independent analytic control. F2 is an unchanged crop of the real photo.
    // All five maps preserve endpoints and have derivative in [0.84,1.16].
    // Integer crops isolate colour calibration from subpixel geometry errors.
    constexpr std::array<double, 3> channel_weight{1, -.75, .5};
    for (std::size_t f = 0; f < 5; ++f) {
        RgbImage image{width, height, std::vector<std::uint8_t>(3 * width * height)};
        for (std::size_t y = 0; y < height; ++y)
            for (std::size_t x = 0; x < width; ++x)
                for (std::size_t c = 0; c < 3; ++c) {
                    const auto raw = decode_code(original.pixels[3 * ((y + 8) * original.width + x + 16 * f) + c]);
                    const auto alpha = .08 * (double(f) - 2) * channel_weight[c];
                    image.pixels[3 * (y * width + x) + c] = encode(raw + alpha * raw * (1 - raw));
                }
        write_rgb_png(frozen_root / "input" / ("F" + std::to_string(f) + ".png"), image);
        frames.push_back(std::move(image));
    }
    std::ofstream edges(folder / "edges.csv"), channels(folder / "channels.csv"),
        models(folder / "sampling-models.csv"), rows(folder / "observations.csv");
    edges << "edge,geometry_edge,source,target,eligible,critical,joint_validated,grid_step,attempts,observations,"
             "status\n";
    channels << "edge,channel,supported,candidate_available,fitted_source_to_target,training,validation,gain,bias,"
                "validation_correlation,median_limit,p95_limit,joint_median,joint_p95,raw_supported,reason\n";
    models << "edge,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
    rows << std::setprecision(17)
         << "edge,index,validation,sx,sy,tx,ty,channel,source_mean,target_mean,source_raw,target_raw,source_native_"
            "quantization,target_native_quantization,fit_source_error,fit_target_error,channel_valid\n";
    std::size_t edge = 0;
    const auto direct_window = [&](std::size_t f, std::size_t x, std::size_t y, std::size_t c) {
        double sum = 0;
        bool valid = true;
        for (int dy = -3; dy <= 3; ++dy)
            for (int dx = -3; dx <= 3; ++dx) {
                const auto value = decode_code(
                    frames[f].pixels[3 * ((std::size_t(int(y) + dy) * width) + std::size_t(int(x) + dx)) + c]);
                sum += value / 49;
                const auto cached = float(value);
                valid &= cached >= .01 && cached <= .99;
            }
        return std::pair{sum, valid};
    };
    for (std::size_t source = 0; source < 5; ++source)
        for (std::size_t target = source + 1; target < 5; ++target) {
            const auto dx = 16 * (target - source);
            models << edge << ",1,0," << dx << ",0,1,0,0,0,1\n";
            std::size_t index = 0;
            for (std::size_t y = 8; y + 3 < height; y += 8)
                for (std::size_t x = 8; x + dx + 3 < width; x += 8) {
                    const auto world_x = x + 16 * target, world_y = y + 8;
                    if ((world_x - 3) / 32 != world_x / 32 || (world_x + 3) / 32 != world_x / 32 ||
                        (world_y - 3) / 32 != world_y / 32 || (world_y + 3) / 32 != world_y / 32)
                        continue;
                    const auto validation = (world_x / 32 + world_y / 32) % 4 == 0;
                    for (std::size_t c = 0; c < 3; ++c) {
                        const auto a = direct_window(source, x + dx, y, c), b = direct_window(target, x, y, c);
                        rows << edge << ',' << index << ',' << validation << ',' << x + dx << ',' << y << ',' << x
                             << ',' << y << ',' << c << ',' << a.first << ',' << b.first << ',' << a.first << ','
                             << b.first << ",0.0001,0.0001,-1,-1," << (a.second && b.second) << '\n';
                    }
                    ++index;
                }
            edges << edge << ',' << edge << ',' << source << ',' << target << ",1,0,1,8," << index << ',' << index
                  << ",known_control_only\n";
            for (std::size_t c = 0; c < 3; ++c)
                channels << edge << ',' << c << ",0,1,1,0,0,1,0,-1,0.002,0.005,-1,-1,0,predeclared_control_budget\n";
            ++edge;
        }
    edges.close();
    channels.close();
    models.close();
    rows.close();
    require(bool(edges) && bool(channels) && bool(models) && bool(rows), "Cannot save independent series control");
    std::ofstream provenance(frozen_root / "control.json");
    provenance
        << "{\"source_sha256\":\"" << original_hash
        << "\",\"real_photo_independent_views\":false,\"known_control_geometry\":true,\"analytic_native_generation\":"
           "true,\"clean_original_crop\":2,\"response\":\"x + 0.08*(frame-2)*(1,-0.75,0.5)[channel]*x*(1-x)\"}\n";
    provenance.close();
    require(bool(provenance), "Cannot save series control provenance");
    const auto proof = series(frozen_root, root / "fit", 2);
    require(proof.latent_supported && proof.native_edges == 10 && proof.total_edges == 10 &&
                proof.unknown_validation == 0 && proof.eligible_validation >= 3 * 10 * 32,
            "Known nonlinear five-frame control failed latent or native target evidence");
    require(proof.known_mse >= 0 && proof.known_mse < .25 * proof.same_known_before_mse,
            "Joint nonlinear photo control did not improve native prediction on the same known pixels");
    require(verification::file_sha256(photo) == original_hash, "Joint control changed its real source photo");
}
constexpr std::array<double, 3> powers{1.6, 1.8, 1.4}, gains{.72, .68, .70}, offsets{.02, .015, .025};
void control(const fs::path &photo, const fs::path &requested) {
    const auto source = read_rgb8(photo);
    const auto original_hash = verification::file_sha256(photo);
    require(source.width > 100 && source.height > 100, "Nonlinear photo control too small");
    require(checked_area(source.width, source.height) <= 8000000, "Nonlinear photo control exceeds image budget");
    const auto root = output(requested, photo, 64ULL * 1024 * 1024 + 8 * source.pixels.size());
    const auto w = source.width - 40, h = source.height - 40;
    RgbImage target{w, h, std::vector<std::uint8_t>(3 * w * h)};
    const Homography geometry{1, 0, 20.35, 0, 1, 19.6, 0, 0, 1};
    // Independent analytic generation: transform each original native neighbour
    // before bilinear integration; no production curve, basis or sampler here.
    for (std::size_t y = 0; y < h; ++y)
        for (std::size_t x = 0; x < w; ++x) {
            const double px = x + 20.35, py = y + 19.6;
            const auto ix = std::size_t(px), iy = std::size_t(py);
            const double u = px - ix, v = py - iy;
            for (std::size_t c = 0; c < 3; ++c) {
                double value = 0;
                for (std::size_t dy = 0; dy < 2; ++dy)
                    for (std::size_t dx = 0; dx < 2; ++dx) {
                        const auto raw = decode_code(source.pixels[3 * ((iy + dy) * source.width + ix + dx) + c]);
                        value +=
                            (dx ? u : 1 - u) * (dy ? v : 1 - v) * (offsets[c] + gains[c] * std::pow(raw, powers[c]));
                    }
                target.pixels[3 * (y * w + x) + c] = encode(value);
            }
        }
    write_rgb_png(root / "source.png", source);
    write_rgb_png(root / "target.png", target);
    const NativeCurveImage a(source), b(target);
    std::array<CurveFit, 3> fits;
    std::array<radiometry::AffineRelation, 3> affine;
    std::array<double, 3> curve_mse{}, scalar_mse{};
    for (std::size_t c = 0; c < 3; ++c) {
        std::vector<CurveObservation> points;
        std::vector<radiometry::Sample> samples;
        for (std::size_t y = 8; y + 3 < h; y += 8)
            for (std::size_t x = 8; x + 3 < w; x += 8) {
                if ((x - 3) / 32 != x / 32 || (x + 3) / 32 != x / 32 || (y - 3) / 32 != y / 32 ||
                    (y + 3) / 32 != y / 32)
                    continue;
                const Point2d p{double(x), double(y)};
                const auto left = a.window(geometry, p, c), right = b.window(identity_homography, p, c);
                require(left && right, "Known nonlinear control lost coverage");
                const bool eligible = left->source_working_range && right->source_working_range;
                const bool validation = (x / 32 + y / 32) % 4 == 0;
                const auto code = std::clamp<unsigned>(target.pixels[3 * (y * w + x) + c], 1, 254);
                const double quant =
                    (decode_code(std::uint8_t(code + 1)) - decode_code(std::uint8_t(code - 1))) / (2 * std::sqrt(12.));
                points.push_back({left->basis, right->raw_mean, quant, validation, eligible});
                samples.push_back({eligible ? left->raw_mean : 0, eligible ? right->raw_mean : 0, validation});
            }
        fits[c] = fit_response_curve(points);
        affine[c] = radiometry::fit_relation(samples);
        require(fits[c].available, "Known nonlinear photo curve was not fitted");
        require(affine[c].candidate_available, "Nonlinear photo control lacks its explicit affine baseline candidate");
        std::size_t count = 0;
        for (std::size_t i = 0; i < points.size(); ++i)
            if (points[i].eligible && points[i].validation) {
                const auto predicted = std::inner_product(points[i].basis.begin(), points[i].basis.begin() + 9,
                                                          fits[c].curve.values.begin(), 0.);
                const auto baseline = affine[c].proposed_gain * samples[i].source + affine[c].proposed_bias;
                curve_mse[c] += std::pow(predicted - points[i].target, 2);
                scalar_mse[c] += std::pow(baseline - points[i].target, 2);
                ++count;
            }
        curve_mse[c] /= count;
        scalar_mse[c] /= count;
        require(fits[c].correlation >= .94 && fits[c].median <= .002 && fits[c].p95 <= .005,
                "Known nonlinear photo prediction failed fixed heldout limits");
    }
    const auto curve_total = std::accumulate(curve_mse.begin(), curve_mse.end(), 0.) / 3;
    const auto scalar_total = std::accumulate(scalar_mse.begin(), scalar_mse.end(), 0.) / 3;
    require(curve_total < .25 * scalar_total,
            "Native nonlinear model did not materially improve known heldout prediction");
    curves_csv(root / "knots.csv", 0, fits, false);
    const auto display = render(root, source, target, geometry, fits, affine, true);
    require(verification::file_sha256(photo) == original_hash, "Nonlinear control modified its source photo");
    std::ofstream out(root / "control.json");
    out << std::setprecision(17) << "{\"schema_version\":1,\"source_sha256\":\"" << original_hash
        << "\",\"known_geometry_only_in_control\":true,"
           "\"independent_analytic_native_generation\":true,\"heldout_curve_mse\":"
        << curve_total << ",\"heldout_affine_mse\":" << scalar_total << ",\"native_curve_mse\":" << display.curve_mse
        << ",\"native_affine_mse\":" << display.affine_mse << ",\"covered\":" << display.pixels
        << ",\"candidate_unmeasured_pixels\":" << display.unknown
        << ",\"out_of_range_curve_pixels\":" << display.outside << ",\"evidence_supported_channels\":["
        << fits[0].supported << ',' << fits[1].supported << ',' << fits[2].supported << "],\"unknown_validation\":["
        << fits[0].unknown_validation << ',' << fits[1].unknown_validation << ',' << fits[2].unknown_validation
        << "],\"data_rank\":[" << fits[0].data_rank << ',' << fits[1].data_rank << ',' << fits[2].data_rank
        << "],\"neural_training_run\":false,\"final_panorama_written\":false}\n";
    out.flush();
    require(bool(out), "Cannot save known nonlinear control");
    std::cout << root << " nonlinear/affine MSE " << curve_total << '/' << scalar_total << '\n';
}
std::vector<std::string> json_tokens(const fs::path &path) {
    std::ifstream in(path);
    require(bool(in), "Missing response comparison JSON");
    const std::string text{std::istreambuf_iterator<char>(in), {}};
    std::vector<std::string> tokens;
    for (std::size_t i = 0; i < text.size();) {
        if (std::isspace(static_cast<unsigned char>(text[i]))) {
            ++i;
            continue;
        }
        const auto start = i++;
        if (text[start] == '"') {
            while (i < text.size() && text[i] != '"') {
                if (text[i] == '\\')
                    ++i;
                ++i;
            }
            require(i < text.size(), "Unclosed response JSON string");
            ++i;
        } else if (std::string_view("{}[],:").find(text[start]) == std::string_view::npos) {
            while (i < text.size() && !std::isspace(static_cast<unsigned char>(text[i])) &&
                   std::string_view("{}[],:").find(text[i]) == std::string_view::npos)
                ++i;
        }
        tokens.push_back(text.substr(start, i - start));
    }
    require(!tokens.empty(), "Empty response comparison JSON");
    return tokens;
}
void compare(const fs::path &a, const fs::path &b) {
    const auto pngs = [](const fs::path &root) {
        std::vector<std::string> files;
        for (const auto &entry : fs::directory_iterator(root))
            if (entry.path().extension() == ".png") {
                require(entry.is_regular_file() && !entry.is_symlink(), "Invalid curve PNG evidence");
                files.push_back(entry.path().filename().string());
            }
        std::sort(files.begin(), files.end());
        return files;
    };
    const auto images = pngs(a);
    require(images.size() >= 3 && images == pngs(b), "Curve image inventory differs");
    for (const auto &file : images)
        require(verification::file_sha256(a / file) == verification::file_sha256(b / file), "Curve PNG pixels differ");
    double maximum = 0;
    std::size_t values = 0;
    for (const auto &[name, columns, numeric] :
         {std::tuple{"knots.csv", 6, 6}, std::tuple{"channels.csv", 17, 16}, std::tuple{"series-knots.csv", 6, 6},
          std::tuple{"native-validation.csv", 12, 12}, std::tuple{"latent-validation.csv", 10, 10},
          std::tuple{"global-holdout.csv", 5, 5}}) {
        require(fs::exists(a / name) == fs::exists(b / name), "Curve CSV presence differs");
        if (!fs::exists(a / name))
            continue;
        const auto first = csv(a / name, columns), second = csv(b / name, columns);
        require(first.size() == second.size(), "Curve numeric row count differs");
        for (std::size_t i = 0; i < first.size(); ++i)
            for (std::size_t j = 0; j < std::size_t(columns); ++j) {
                if (j < std::size_t(numeric)) {
                    maximum = std::max(maximum, std::abs(number(first[i][j]) - number(second[i][j])));
                    ++values;
                } else
                    require(first[i][j] == second[i][j], "Curve decision reason differs");
            }
    }
    const auto name = fs::exists(a / "series.json")    ? "series.json"
                      : fs::exists(a / "control.json") ? "control.json"
                                                       : "probe.json";
    require(fs::exists(b / name), "Curve comparison case type differs");
    const auto first = json_tokens(a / name), second = json_tokens(b / name);
    require(first.size() == second.size(), "Curve JSON shape differs");
    for (std::size_t i = 0; i < first.size(); ++i) {
        const bool numeric =
            !first[i].empty() && (std::isdigit(static_cast<unsigned char>(first[i][0])) || first[i][0] == '-');
        if (numeric) {
            maximum = std::max(maximum, std::abs(number(first[i]) - number(second[i])));
            ++values;
        } else
            require(first[i] == second[i], "Curve JSON decision or source identity differs");
    }
    require(maximum <= 1e-12, "Curve values differ beyond rounding tolerance");
    std::cout << std::setprecision(17) << "{\"byte_identical_PNGs\":" << images.size()
              << ",\"decisions_equal\":true,\"numeric_values_checked\":" << values
              << ",\"maximum_numeric_difference\":" << maximum << "}\n";
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc == 4 && std::string_view(argv[1]) == "--series-control")
            series_control(argv[2], argv[3]);
        else if (argc == 5 && std::string_view(argv[1]) == "--series")
            series(argv[2], argv[3], integer(argv[4]));
        else if (argc == 4 && std::string_view(argv[1]) == "--compare")
            compare(argv[2], argv[3]);
        else if (argc == 4 && std::string_view(argv[1]) == "--control")
            control(argv[2], argv[3]);
        else {
            require(argc == 3, "Usage: panorama_probe_response_curve RUN_WITH_INPUT OUTPUT | --control PHOTO OUTPUT");
            frozen(argv[1], argv[2]);
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
