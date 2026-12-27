#include "panorama/detail/native_local_minima.hpp"
#include "panorama/detail/native_descriptor_filter.hpp"
#include "panorama/native_image_geometry.hpp"
#include "panorama/native_window_mean_supplement.hpp"
#include "panorama/native_refinement_guard.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numbers>
#include <stdexcept>

namespace {
using namespace panorama;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
template <class F> void rejects(F fn) {
    bool rejected = false;
    try {
        fn();
    } catch (const std::exception &) {
        rejected = true;
    }
    require(rejected, "Invalid native image geometry accepted");
}
RgbImage rich(std::size_t width = 192, std::size_t height = 160, double dx = 0, double dy = 0) {
    RgbImage out{width, height, std::vector<std::uint8_t>(3 * width * height)};
    for (std::size_t y = 0; y < height; ++y)
        for (std::size_t x = 0; x < width; ++x) {
            const auto u = x - dx, v = y - dy;
            const auto value = .45 + .12 * std::sin(.23 * u + .05 * v) + .10 * std::cos(.15 * v - .07 * u) +
                               .08 * std::sin(.11 * u + .31 * v) + .06 * std::cos(.53 * u - .17 * v);
            for (std::size_t c = 0; c < 3; ++c)
                out.pixels[3 * (y * width + x) + c] = std::uint8_t(std::lround(255 * linear_to_srgb(value)));
        }
    return out;
}
struct Fixture {
    std::vector<RgbImage> images{rich(), rich()};
    std::vector<Homography> poses{identity_homography, identity_homography};
    std::vector<NativeGeometryPair> pairs{{0, 1, true}};
    NativeImageGeometryConfig config;
    Fixture() {
        config.columns = 8;
        config.rows = 6;
    }
    NativeImageGeometryAudit run() const { return audit_native_image_geometry(images, poses, pairs, config); }
};
void gaussian_grid() {
    // Independent dense 2-D convolution with long-double coefficients.
    constexpr std::size_t side = 19, width = side - 6;
    std::vector<double> input(side * side), horizontal(side * width), filtered(width * width);
    for (std::size_t y = 0; y < side; ++y)
        for (std::size_t x = 0; x < side; ++x)
            input[y * side + x] = .3 + .1 * std::sin(.7 * x + .2 * y) + .2 * std::cos(.3 * x - .8 * y);
    detail::filter_native_descriptor_grid(input, side, horizontal, filtered);
    long double mass = 0;
    for (int y = -3; y <= 3; ++y)
        for (int x = -3; x <= 3; ++x) mass += std::exp(-.5L * (x * x + y * y));
    long double maximum = 0;
    for (std::size_t y = 0; y < width; ++y)
        for (std::size_t x = 0; x < width; ++x) {
            long double expected = 0;
            for (unsigned ky = 0; ky < 7; ++ky)
                for (unsigned kx = 0; kx < 7; ++kx) {
                    const auto dx = int(kx) - 3, dy = int(ky) - 3;
                    expected += std::exp(-.5L * (dx * dx + dy * dy)) / mass * input[(y + ky) * side + x + kx];
                }
            maximum = std::max(maximum, std::abs(expected - filtered[y * width + x]));
        }
    require(maximum < 3e-16L, "Descriptor filter disagrees with independent full 2-D Gaussian oracle");
    rejects([&] { detail::filter_native_descriptor_grid(input, side, {}, filtered); });
    Fixture f;
    f.config.sampling = NativePatchSampling::common_footprint;
    f.config.descriptor = NativePatchDescriptor::gaussian_grid;
    const auto original = f.images[0].pixels;
    const auto exact = f.run();
    require(exact.image_alignment_supported && exact.observations.size() == 96 && exact.pairs[0].p95_drift < 1e-6,
            "Fixed descriptor operator failed exact identity or dropped grid attempts");
    f.images[1] = rich(192, 160, .9, -.6);
    f.poses[1][2] = -.9; f.poses[1][5] = .6;
    const auto fractional = f.run();
    require(fractional.image_alignment_supported && fractional.pairs[0].p95_drift < .1,
            "Descriptor smoothing hid an inaccurate fractional native-coordinate measurement");
    f.images[1] = f.images[0];
    f.poses[1] = identity_homography; f.poses[1][2] = 3.25;
    const auto wrong = f.run();
    require(!wrong.image_alignment_supported && wrong.pairs[0].p95_drift > 3,
            "Descriptor smoothing made a known 3.25-native-pixel error acceptable");
    require(f.images[0].pixels == original, "Descriptor operator modified original RGB");
    f.config.sampling = NativePatchSampling::point;
    rejects([&] { (void)f.run(); });
    std::cout << "Gaussian descriptor: independent 2-D filter error " << double(maximum)
              << "; exact/fractional controls passed, wrong native shift refused\n";
}
void window_supplement() {
    Fixture f;
    f.images = {rich(320, 256), rich(320, 256)};
    f.config.sampling = NativePatchSampling::common_footprint;
    f.config.descriptor = NativePatchDescriptor::gaussian_grid;
    f.config.query_placement = NativeQueryPlacement::source_harris;
    const std::vector<ProjectiveLensSource> lenses{
        {{320, 256}, identity_homography}, {{320, 256}, identity_homography}};
    for (std::size_t frame = 0; frame < lenses.size(); ++frame)
        f.poses[frame] = lenses[frame].homography();
    auto primary = audit_native_image_geometry(f.images, f.poses, f.pairs, f.config, {}, {}, {}, f.poses, {}, lenses);
    require(primary.image_alignment_supported, "Supplement control requires exact original RGB in both views");
    auto empty = NativeImageGeometryAudit{};
    empty.processing_completed = empty.required_graph_connected = true;
    empty.configuration = f.config;
    empty.columns = f.config.columns;
    empty.rows = f.config.rows;
    rejects([&] { (void)audit_native_window_mean_supplement({}, empty); });
    const auto exact = audit_native_window_mean_supplement(f.images, primary);
    require(exact.attempts.empty() && exact.image_alignment_supported, "The supplement rechecked resolved queries");

    // Simulate different dispositions on two distinct acquired cells of the
    // fixed audit. The underlying RGB and coordinate maps remain identical.
    const auto unresolved = std::ranges::find_if(primary.observations, [](const auto &o) { return o.match_valid; });
    require(unresolved != primary.observations.end(), "Supplement control cannot find a matched cell");
    const auto other = std::find_if(unresolved + 1, primary.observations.end(), [](const auto &o) { return o.match_valid; });
    require(other != primary.observations.end(), "Supplement control needs a distinct matched cell");
    unresolved->match_valid = false;
    unresolved->status = "ambiguous_local_match";
    other->symmetric_drift = f.config.maximum_p95_drift + 1;
    const auto proof = audit_native_window_mean_supplement(f.images, primary);
    require(proof.attempts.size() == 1 && proof.attempts[0].observation.match_valid &&
                proof.attempts[0].primary_row == std::size_t(unresolved - primary.observations.begin()) &&
                proof.combined_pairs[0].drift_exceeded == 1 && !unresolved->match_valid,
            "A sparse window mean recheck erased primary evidence or moved its query");
    const std::vector<Point2d> vertices{{-.5, -.5}, {319.5, -.5}, {-.5, 255.5}, {319.5, 255.5}};
    std::vector<ForwardSourceMesh> meshes;
    for (int i = 0; i < 2; ++i)
        meshes.emplace_back(320, 256, 2, 2, vertices);
    auto local = audit_native_image_geometry(f.images, f.poses, f.pairs, f.config, {}, {}, meshes, f.poses);
    auto &local_missing = local.observations.at(std::size_t(unresolved - primary.observations.begin()));
    require(local_missing.match_valid, "Mesh control needs the same resolved primary query");
    local_missing.match_valid = false;
    const auto mesh_proof = audit_native_window_mean_supplement(f.images, local);
    require(mesh_proof.attempts.size() == 1 && mesh_proof.attempts[0].observation.match_valid,
            "Certified exact mesh did not preserve the secondary descriptor's measurement");
    const auto without = assess_native_refinement(primary, local, &proof, nullptr);
    const auto with = assess_native_refinement(primary, local, &proof, &mesh_proof);
    require(without.missing_matches == 1 && with.missing_matches == 0 &&
            with.points.size() == without.points.size(),
            "Refinement guard discarded a frozen secondary witness instead of comparing it");
    f.images[0].pixels[0] ^= 1;
    rejects([&] { (void)audit_native_window_mean_supplement(f.images, primary); });
}

void source_harris_grid() {
    Fixture f;
    f.images = {rich(320, 256), rich(320, 256)};
    f.config.sampling = NativePatchSampling::common_footprint;
    f.config.descriptor = NativePatchDescriptor::gaussian_grid;
    f.config.query_placement = NativeQueryPlacement::source_harris;
    const auto exact = f.run();
    require(exact.image_alignment_supported && exact.observations.size() == 96,
            "Strong source-Harris cells did not supply correct geometry evidence");
    for (const auto &o : exact.observations) {
        if (o.status == "source_no_harris_corner") continue;
        require(std::floor(o.source_point.x) == o.source_point.x && std::floor(o.source_point.y) == o.source_point.y &&
                    std::size_t(o.source_point.x) * f.config.columns / 320 == o.cell % f.config.columns &&
                    std::size_t(o.source_point.y) * f.config.rows / 256 == o.cell / f.config.columns,
                "Source query moved outside its own spatial cell");
    }
    f.poses[1][2] = 3.25;
    const auto wrong = f.run();
    require(!wrong.image_alignment_supported && wrong.pairs[0].p95_drift > 3,
            "Harris source selection made known wrong geometry acceptable");
    for (std::size_t i = 0; i < exact.observations.size(); ++i)
        require(exact.observations[i].source_point.x == wrong.observations[i].source_point.x &&
                    exact.observations[i].source_point.y == wrong.observations[i].source_point.y,
                "A changed pose selected different convenient source points");
    f.poses[1] = identity_homography;
    for (std::size_t y = 60; y < 210; ++y)
        for (std::size_t x = 90; x < 260; ++x)
            for (unsigned c = 0; c < 3; ++c) f.images[1].pixels[3 * (y * 320 + x) + c] = 100;
    const auto missing = f.run();
    require(!missing.image_alignment_supported && missing.observations.size() == 96 &&
                missing.pairs[0].largest_failure_cluster > 4,
            "Missing target detail disappeared behind source-only corner selection");
    for (std::size_t i = 0; i < 48; ++i)
        require(exact.observations[i].source_point.x == missing.observations[i].source_point.x &&
                    exact.observations[i].source_point.y == missing.observations[i].source_point.y,
                "Target content moved the frozen source queries");
    for (auto &image : f.images) std::fill(image.pixels.begin(), image.pixels.end(), 128);
    const auto blank = f.run();
    require(!blank.image_alignment_supported && blank.pairs[0].eligible == 0 && blank.observations.size() == 96,
            "A cornerless image manufactured geometry or lost its cell attempts");
    std::cout << "Harris audit cells: source-only query placement frozen across pose/target changes; wrong drift and missing region refused\n";
}
// Independent red-channel descriptor for a translation (unit Jacobian).
// Use the full 3x3 footprint and dense 7x7 sums, without sliding windows.
std::array<double, 121> reference_window_descriptor(const RgbImage &image, Point2d centre) {
    const auto filtered = [&](int x, int y) {
        double sum = 0;
        for (int j = -1; j <= 1; ++j)
            for (int i = -1; i <= 1; ++i) {
                const auto red = image.pixels.at(3 * ((y + j) * image.width + x + i));
                sum += (i ? 1 : 6) * (j ? 1 : 6) * double(float(srgb_to_linear(red / 255.)));
            }
        return float(sum / 64);
    };
    const auto u = centre.x - std::floor(centre.x), v = centre.y - std::floor(centre.y);
    std::array<double, 289> samples;
    for (int j = 0; j < 17; ++j)
        for (int i = 0; i < 17; ++i) {
            const int x = int(centre.x) + i - 8, y = int(centre.y) + j - 8;
            const auto upper = (1 - u) * filtered(x, y) + u * filtered(x + 1, y);
            const auto lower = (1 - u) * filtered(x, y + 1) + u * filtered(x + 1, y + 1);
            samples[17 * j + i] = (1 - v) * upper + v * lower;
        }
    std::array<double, 121> values{};
    double mean = 0;
    for (int y = 0; y < 11; ++y)
        for (int x = 0; x < 11; ++x) {
            auto &value = values[11 * y + x];
            for (int j = y; j < y + 7; ++j)
                for (int i = x; i < x + 7; ++i)
                    value += samples[17 * j + i] / 49;
            mean += value / values.size();
        }
    double squared = 0;
    for (auto v : values) squared += (v - mean) * (v - mean);
    for (auto &v : values) v = (v - mean) / std::sqrt(squared);
    return values;
}
void translated_window_search(NativeImageGeometryConfig config) {
    config.channel = 0;
    const auto image = rich();
    const Homography shift{1, 0, 1.25, 0, 1, -.75, 0, 0, 1};
    const std::array<Point2d, 3> points{{{51.375, 48.25}, {10, 48}, {0, 0}}};
    const auto measured = measure_native_pair_points(image, image, shift, points, config);
    const auto &match = measured.at(0);
    const auto source = reference_window_descriptor(image, points[0]);
    const auto distance = [&](const RgbImage &target, Point2d p) {
        const auto sampled = reference_window_descriptor(target, p);
        double squared = 0;
        for (std::size_t i = 0; i < source.size(); ++i)
            squared += (sampled[i] - source[i]) * (sampled[i] - source[i]);
        return std::sqrt(squared);
    };
    require(match.match_valid && std::abs(match.predicted_distance - distance(image, {52.625, 47.5})) < 1e-12 &&
                std::abs(match.best_distance) < 1e-12 && std::abs(match.backward_distance) < 1e-12 &&
                std::hypot(match.matched.x - points[0].x, match.matched.y - points[0].y) < 1e-10 &&
                std::abs(match.roundtrip) < 1e-10,
            "Fractional colour-window search disagrees with direct descriptor or reverse translation");
    require(measured.at(1).status == "target_search_footprint_outside" && !measured[1].eligible &&
                measured[1].best_distance == -1 && measured.at(2).status == "source_patch_outside",
            "A missing descriptor or search halo became an observed distance");

    const auto shifted = rich(image.width, image.height, .6, -.35);
    const auto refined = measure_native_pair_points(image, shifted, shift, points, config).at(0);
    require(refined.match_valid && refined.best_distance > 0 &&
                std::abs(refined.best_distance - distance(shifted, refined.matched)) < 1e-12,
            "Refined colour-window distance differs from dense resampling");

    auto periodic = image;
    for (std::size_t y = 0; y < periodic.height; ++y)
        for (std::size_t x = 0; x < periodic.width; ++x)
            periodic.pixels[3 * (y * periodic.width + x)] = 24 + 32 * (x % 4) + 35 * (y % 4);
    const auto repeated = measure_native_pair_points(periodic, periodic, shift, points, config);
    const auto &rival = repeated.at(0);
    require(!rival.match_valid && rival.status == "ambiguous_local_match" &&
                rival.best_distance >= 0 && rival.best_distance < 1e-12 &&
                rival.second_distance >= 0 && rival.second_distance < 1e-12,
            "Distinct periodic subpixel minima were merged or accepted");

    config.search_support = NativeSearchSupport::acquired_translations;
    const auto edge = measure_native_pair_points(image, image, identity_homography, points, config).at(1);
    require(edge.match_valid && edge.forward_search_domain && edge.backward_search_domain &&
                edge.forward_search_domain->left == -1 && edge.backward_search_domain->left == -1 &&
                edge.forward_search_domain->acquisition_sides == 1 && std::abs(edge.roundtrip) < 1e-10,
            "Edge translation ignored the acquired support or lost the reverse check");
}
void colour_window_means() {
    constexpr std::size_t side = 19, width = 13;
    std::vector<double> input(side * side), horizontal(side * width), output(width * width);
    for (std::size_t i = 0; i < input.size(); ++i) input[i] = .2 + .1 * std::sin(.31 * i) + .05 * std::cos(.17 * i);
    detail::mean_native_descriptor_grid(input, side, 3, horizontal, output);
    long double maximum = 0;
    for (std::size_t y = 0; y < width; ++y)
        for (std::size_t x = 0; x < width; ++x) {
            long double expected = 0;
            for (std::size_t yy = 0; yy < 7; ++yy)
                for (std::size_t xx = 0; xx < 7; ++xx) expected += input[(y + yy) * side + x + xx] / 49.L;
            maximum = std::max(maximum, std::abs(expected - output[y * width + x]));
        }
    require(maximum < 5e-16L, "Colour-window mean differs from independent full 2-D averaging");
    Fixture f;
    f.config.sampling = NativePatchSampling::common_footprint;
    f.config.descriptor = NativePatchDescriptor::colour_window_means;
    translated_window_search(f.config);
    const auto exact = f.run();
    require(exact.image_alignment_supported && exact.observations.size() == 96,
            "Mean-support geometry failed exact original-image identity");
    std::vector<Point2d> points;
    for (const auto &o : exact.observations) if (!o.reverse) points.push_back(o.source_point);
    const auto map = [](Point2d p) { return project(identity_homography, p); };
    const auto explicit_points = measure_native_mapped_points(f.images[0], f.images[1], points, map, map,
        f.config, {}, identity_homography);
    require(explicit_points.size() == points.size(), "Mean-support mapped queries lost attempts");
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto &a = explicit_points[i], &b = exact.observations[i];
        require(a.status == b.status && a.eligible == b.eligible && a.match_valid == b.match_valid &&
                    std::abs(a.source_stddev - b.source_stddev) < 1e-12 &&
                    std::abs(a.best_distance - b.best_distance) < 1e-12,
                "Explicit and fixed mean-support operators disagree");
    }
    rejects([&] { (void)measure_native_mapped_points(f.images[0], f.images[1], points, map, map, f.config); });
    f.poses[1][2] = 3.25;
    const auto wrong = f.run();
    require(!wrong.image_alignment_supported && wrong.pairs[0].p95_drift > 3,
            "Colour averaging hid a known original-pixel registration error");
    std::cout << "Colour-window mean oracle error " << double(maximum)
              << "; fixed/explicit identity consistent and 3.25px wrong geometry refused\n";
}
void identity() {
    Fixture f;
    const auto source = f.images[0].pixels;
    const auto poses = f.poses;
    const auto r = f.run();
    require(r.processing_completed && r.required_graph_connected && r.image_alignment_supported &&
                r.observations.size() == 96,
            "Exact native identity did not pass all fixed-grid evidence");
    require(r.pairs[0].matched >= 64 && r.pairs[0].p95_drift == 0 && r.pairs[0].match_fraction == 1,
            "Native identity drift/coverage is incorrect");
    for (const auto &o : r.observations)
        if (o.match_valid)
            require(o.best_distance < 1e-10 && o.roundtrip < 1e-10,
                    "Native identical images did not produce zero residual");
    require(f.images[0].pixels == source && f.poses == poses,
            "Native image geometry silently fitted/changed inputs");
    f.pairs[0].required = false;
    require(!f.run().image_alignment_supported,
            "No protected connected graph became global geometry success");
}
void point_queries() {
    Fixture f;
    f.images[1] = rich(192, 160, .9, -.6);
    const auto fixed = f.run();
    std::vector<Point2d> queries;
    for (const auto &o : fixed.observations)
        if (!o.reverse)
            queries.push_back(o.source_point);
    const auto measured =
        measure_native_pair_points(f.images[0], f.images[1], identity_homography, queries, f.config);
    require(measured.size() == queries.size(), "Native fitting queries silently dropped failed observations");
    for (std::size_t i = 0; i < measured.size(); ++i) {
        const auto &a = measured[i], &b = fixed.observations[i];
        require(a.status == b.status && a.eligible == b.eligible && a.match_valid == b.match_valid,
                "Point-query gates differ from the unchanged fixed native auditor");
        for (auto [x, y] :
             {std::pair{a.source_stddev, b.source_stddev}, std::pair{a.corner_fraction, b.corner_fraction},
              std::pair{a.best_distance, b.best_distance}, std::pair{a.second_distance, b.second_distance},
              std::pair{a.roundtrip, b.roundtrip}, std::pair{a.symmetric_drift, b.symmetric_drift}})
            require(std::abs(x - y) <= 1e-12, "Native local measurement changed frozen-audit arithmetic");
    }
    const std::array<Point2d, 2> border{{{0, 0}, {-1, 20}}};
    const auto absent =
        measure_native_pair_points(f.images[0], f.images[1], identity_homography, border, f.config);
    require(absent.size() == 2 && !absent[0].match_valid && !absent[1].match_valid &&
                absent[0].status == "source_patch_outside" && absent[1].best_distance == -1,
            "Unobservable native fitting point became a perfect observation");
    rejects([&] { (void)measure_native_pair_points(f.images[0], f.images[1], identity_homography, {}); });
    rejects([&] { (void)measure_native_pair_points(f.images[0], f.images[1], Homography{}, queries); });
}
RgbImage nonlinear_rich(Point2d coefficient) {
    auto image = rich();
    for (std::size_t y = 0; y < image.height; ++y)
        for (std::size_t x = 0; x < image.width; ++x) {
            const auto r = std::hypot((x + .5) / image.width - .5, (y + .5) / image.height - .5) / .4;
            const auto phi = r >= 1 ? 0 : std::pow(1 - r, 4) * (1 + 4 * r);
            const auto u = x + image.width * coefficient.x * phi, v = y + image.height * coefficient.y * phi;
            const auto value = .45 + .12 * std::sin(.23 * u + .05 * v) + .10 * std::cos(.15 * v - .07 * u) +
                               .08 * std::sin(.11 * u + .31 * v) + .06 * std::cos(.53 * u - .17 * v);
            for (unsigned c = 0; c < 3; ++c)
                image.pixels[3 * (y * image.width + x) + c] =
                    std::uint8_t(std::lround(255 * linear_to_srgb(value)));
        }
    return image;
}
void deformed_queries() {
    const Point2d ca{.02, .008}, cb{-.015, -.006};
    const auto a = nonlinear_rich(ca), b = nonlinear_rich(cb);
    LocalDeformation da, db;
    for (auto *d : {&da, &db}) {
        d->radius = .4;
        d->centres = {{.5, .5}};
    }
    da.coefficients = {ca};
    db.coefficients = {cb};
    require(certify_local_deformation(da) && certify_local_deformation(db),
            "Controlled 2-D camera fields must be injective");
    const std::array<Point2d, 3> points{{{55, 60}, {96, 80}, {137, 100}}};
    const auto measured = measure_native_pair_points(a, b, identity_homography, points, {}, &da, &db);
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto u = (points[i].x + .5) / a.width, v = (points[i].y + .5) / a.height;
        const auto r = std::hypot(u - .5, v - .5) / .4;
        const auto phi = r >= 1 ? 0 : std::pow(1 - r, 4) * (1 + 4 * r);
        const auto qx = u + ca.x * phi, qy = v + ca.y * phi;
        // Scalar bisection of t=phi(q-c*t). Strict contraction of the vector
        // field makes t-phi(q-c*t) strictly increasing on [0,1].
        double left = 0, right = 1;
        for (unsigned k = 0; k < 80; ++k) {
            const auto t = (left + right) / 2;
            const auto distance = std::hypot(qx - cb.x * t - .5, qy - cb.y * t - .5) / .4;
            const auto value = distance >= 1 ? 0 : std::pow(1 - distance, 4) * (1 + 4 * distance);
            if (t < value)
                left = t;
            else
                right = t;
        }
        const auto t = (left + right) / 2;
        const Point2d expected{b.width * (qx - cb.x * t) - .5, b.height * (qy - cb.y * t) - .5};
        require(std::hypot(expected.x - measured[i].predicted.x, expected.y - measured[i].predicted.y) < 1e-7,
                "Native nonlinear patch coordinates differ from independent 2-D bisection");
        require(measured[i].match_valid && measured[i].symmetric_drift < .5,
                "Known nonlinear camera pair did not retain native patch agreement");
    }
    const auto plain = measure_native_pair_points(a, a, identity_homography, points);
    const auto nulls = measure_native_pair_points(a, a, identity_homography, points, {}, nullptr, nullptr);
    for (std::size_t i = 0; i < points.size(); ++i)
        require(plain[i].status == nulls[i].status &&
                    plain[i].predicted_distance == nulls[i].predicted_distance &&
                    plain[i].best_distance == nulls[i].best_distance &&
                    plain[i].roundtrip == nulls[i].roundtrip,
                "Null nonlinear fields changed legacy native query bits");
    db.lipschitz_bound = 0;
    rejects([&] { (void)measure_native_pair_points(a, b, identity_homography, points, {}, &da, &db); });
}
void deformed_audit() {
    Fixture f;
    const std::array<Point2d, 2> coefficients{{{.02, .008}, {-.015, -.006}}};
    std::vector<std::optional<LocalDeformation>> fields(2);
    for (std::size_t i = 0; i < fields.size(); ++i) {
        f.images[i] = nonlinear_rich(coefficients[i]);
        LocalDeformation d;
        d.radius = .4;
        d.centres = {{.5, .5}};
        d.coefficients = {coefficients[i]};
        require(certify_local_deformation(d), "Known nonlinear audit field is not certified");
        fields[i] = d;
    }
    const auto plain = f.run();
    const auto audited = audit_native_image_geometry(f.images, f.poses, f.pairs, f.config, {}, fields);
    require(audited.processing_completed && audited.image_alignment_supported &&
                audited.observations.size() == plain.observations.size() && audited.pairs[0].p95_drift < .5 &&
                audited.pairs[0].unproved_mappings == 0 && !plain.image_alignment_supported,
            "Fixed native auditor did not distinguish correct nonlinear maps from H only");
    std::size_t checked = 0;
    for (const auto &o : audited.observations) {
        if (!o.eligible)
            continue;
        const auto &a = f.images[o.source], &b = f.images[o.target];
        const auto ca = coefficients[o.source], cb = coefficients[o.target];
        const auto u = (o.source_point.x + .5) / a.width, v = (o.source_point.y + .5) / a.height;
        const auto kernel = [](double x, double y) {
            const auto r = std::hypot(x - .5, y - .5) / .4;
            return r >= 1 ? 0 : std::pow(1 - r, 4) * (1 + 4 * r);
        };
        const auto weight = kernel(u, v), qx = u + ca.x * weight, qy = v + ca.y * weight;
        double lo = 0, hi = 1;
        for (unsigned k = 0; k < 80; ++k) {
            const auto t = (lo + hi) / 2;
            if (t < kernel(qx - cb.x * t, qy - cb.y * t))
                lo = t;
            else
                hi = t;
        }
        const auto t = (lo + hi) / 2;
        const Point2d expected{b.width * (qx - cb.x * t) - .5, b.height * (qy - cb.y * t) - .5};
        require(std::hypot(expected.x - o.predicted.x, expected.y - o.predicted.y) < 1e-7,
                "Fixed audit differs from independent nonlinear inverse in one direction");
        ++checked;
    }
    require(checked >= 64, "Nonlinear audit test did not exercise enough original grid points");
    const auto before = audited.source_deformations[0]->coefficients[0].x;
    fields[0]->coefficients[0].x += .001;
    require(audited.source_deformations[0]->coefficients[0].x == before,
            "Native audit retained a borrowed nonlinear map");
    fields[0] = audited.source_deformations[0];
    rejects([&] {
        (void)audit_native_image_geometry(
            f.images, f.poses, f.pairs, f.config, [&](auto, auto) { fields[0]->coefficients[0].x += .001; },
            fields);
    });
    fields[0] = audited.source_deformations[0];
    fields[0]->lipschitz_bound = 0;
    rejects([&] { (void)audit_native_image_geometry(f.images, f.poses, f.pairs, f.config, {}, fields); });
    fields.resize(1);
    rejects([&] { (void)audit_native_image_geometry(f.images, f.poses, f.pairs, f.config, {}, fields); });
    fields.assign(2, std::nullopt);
    const auto nulls = audit_native_image_geometry(f.images, f.poses, f.pairs, f.config, {}, fields);
    require(nulls.source_deformations.empty(), "Null nonlinear maps were not normalized to legacy geometry");
    for (std::size_t i = 0; i < plain.observations.size(); ++i) {
        const auto &a = plain.observations[i], &b = nulls.observations[i];
        require(a.status == b.status && a.predicted.x == b.predicted.x && a.predicted.y == b.predicted.y &&
                    a.predicted_distance == b.predicted_distance && a.best_distance == b.best_distance &&
                    a.roundtrip == b.roundtrip && a.symmetric_drift == b.symmetric_drift,
                "All-null maps changed the existing native audit");
    }
    std::cout << "nonlinear audit checked " << checked << " fixed coordinates, p95 "
              << audited.pairs[0].p95_drift << ", H-only p95 " << plain.pairs[0].p95_drift << '\n';
}
void mesh_audit() {
    Fixture f;
    constexpr std::array<double,2> amplitude{8,-6};
    std::vector<ForwardSourceMesh> meshes;
    for(std::size_t frame=0;frame<2;++frame) {
        auto&image=f.images[frame];
        for(std::size_t y=0;y<image.height;++y)for(std::size_t x=0;x<image.width;++x) {
            const auto u=x+amplitude[frame]*(x+.5)*(y+.5)/(image.width*image.height),v=double(y);
            const auto value=.45+.12*std::sin(.23*u+.05*v)+.10*std::cos(.15*v-.07*u)+.08*std::sin(.11*u+.31*v)+.06*std::cos(.53*u-.17*v);
            for(unsigned c=0;c<3;++c)image.pixels[3*(y*image.width+x)+c]=std::uint8_t(std::lround(255*linear_to_srgb(value)));
        }
        std::vector<Point2d> nodes;
        for(unsigned y=0;y<3;++y)for(unsigned x=0;x<3;++x) {
            const auto px=-.5+double(x)/2*image.width,py=-.5+double(y)/2*image.height;
            nodes.push_back({px+amplitude[frame]*(px+.5)*(py+.5)/(image.width*image.height),py});
        }
        meshes.emplace_back(image.width,image.height,3,3,nodes);
    }
    const auto plain=f.run();
    const auto result=audit_native_image_geometry(f.images,f.poses,f.pairs,f.config,{}, {},meshes);
    require(!plain.image_alignment_supported && result.processing_completed && result.image_alignment_supported &&
            result.observations.size()==96 && result.pairs[0].p95_drift<.5 && result.pairs[0].unproved_mappings==0,
            "Fixed native audit did not measure the actual nonlinear source meshes");
    std::size_t checked=0;
    for(const auto&o:result.observations) {
        const auto&p=o.source_point;
        const long double wy=p.y,world_x=p.x+amplitude[o.source]*(p.x+.5L)*(p.y+.5L)/(192.L*160);
        const auto a=amplitude[o.target]*(wy+.5L)/(192.L*160);
        const long double expected_x=(world_x-.5L*a)/(1+a);
        if(o.eligible) {require(std::hypot(o.predicted.x-expected_x,o.predicted.y-wy)<1e-7L,"Mesh audit coordinates differ from independent bilinear inverse truth");++checked;}
    }
    require(checked>=64,"Native source-mesh control did not exercise enough original patch footprints");
    auto landmark_config = f.config;
    landmark_config.sampling = NativePatchSampling::common_footprint;
    landmark_config.descriptor = NativePatchDescriptor::gaussian_grid;
    landmark_config.query_placement = NativeQueryPlacement::source_harris;
    const auto landmarks = audit_native_image_geometry(f.images, f.poses, f.pairs, landmark_config, {}, {}, meshes);
    require(landmarks.processing_completed && landmarks.observations.size() == 96 &&
                landmarks.pairs[0].matched >= 16 && landmarks.pairs[0].p95_drift < .5 &&
                landmarks.pairs[0].unproved_mappings == 0,
            "Source-Harris/Gaussian measurement did not use actual nonlinear source meshes");
    for (const auto &o : landmarks.observations) {
        if (!o.eligible) continue;
        const auto &p = o.source_point;
        const long double world_x = p.x + amplitude[o.source] * (p.x + .5L) * (p.y + .5L) / (192.L * 160);
        const auto a = amplitude[o.target] * (p.y + .5L) / (192.L * 160);
        require(std::hypot(o.predicted.x - (world_x - .5L * a) / (1 + a), o.predicted.y - p.y) < 1e-7L,
                "Source-Harris Gaussian coordinates failed independent nonlinear inverse truth");
    }
    auto limited=f.config;limited.maximum_inverse_iterations=1;
    const auto unknown=audit_native_image_geometry(f.images,f.poses,f.pairs,limited,{}, {},meshes);
    require(!unknown.image_alignment_supported && unknown.pairs[0].unproved_mappings>0 && unknown.observations.size()==result.observations.size(),
            "Exhausted mesh inverse disappeared as an outside-image/missing query");
    auto translated=meshes;
    auto nodes=std::vector<Point2d>(translated[1].vertices().begin(),translated[1].vertices().end());for(auto&p:nodes)p.x+=60;
    translated[1]=ForwardSourceMesh(192,160,3,3,nodes);
    const auto outside=audit_native_image_geometry(f.images,f.poses,f.pairs,f.config,{}, {},translated);
    require(outside.pairs[0].unproved_mappings==0 && std::any_of(outside.observations.begin(),outside.observations.end(),[](const auto&o){return o.status=="outside_mesh_target_support";}),
            "Known missing target coverage was labelled inverse exhaustion");
    const auto before=result.source_meshes[0].vertices().front().x;
    meshes[0]=translated[1];require(result.source_meshes[0].vertices().front().x==before,"Native mesh snapshot borrows mutable producer data");
    meshes=result.source_meshes;
    rejects([&]{(void)audit_native_image_geometry(f.images,f.poses,f.pairs,f.config,[&](auto,auto){meshes[0]=translated[1];},{},meshes);});
    auto bad=meshes;bad.pop_back();rejects([&]{(void)audit_native_image_geometry(f.images,f.poses,f.pairs,f.config,{},{},bad);});
    NativeImageGeometryConfig common=f.config;common.sampling=NativePatchSampling::common_footprint;common.maximum_sampling_work=1;
    const auto no_work=audit_native_image_geometry(f.images,f.poses,f.pairs,common,{},{},result.source_meshes);
    require(no_work.processing_completed && !no_work.image_alignment_supported && no_work.pairs[0].unproved_sampling>0 && no_work.observations.size()==result.observations.size(),
            "Sampling work exhaustion disappeared from the native audit");
    const auto limited_overlap = audit_native_image_geometry(f.images, f.poses, f.pairs, common, {}, {}, translated);
    std::size_t proven_outside = 0, unknown_inside = 0;
    for (const auto &o : limited_overlap.observations) {
        const auto &p = o.source_point;
        const auto source_shift = o.source == 1 ? 60. : 0.;
        const auto target_shift = o.target == 1 ? 60. : 0.;
        const auto a = amplitude[o.target] * (p.y + .5) / (192. * 160.);
        const auto world_x = p.x + source_shift +
            amplitude[o.source] * (p.x + .5) * (p.y + .5) / (192. * 160.);
        const auto target_x = (world_x - target_shift - .5 * a) / (1 + a);
        if (target_x < -.5 || target_x >= 191.5) {
            require(o.status == "outside_mesh_target_support" && !o.eligible,
                    "Proven mesh absence fell through to sampling work exhaustion");
            ++proven_outside;
        } else {
            require(o.status == "native_sampling_work_or_metric_unproved" && !o.eligible,
                    "Sampling work exhaustion inside mesh overlap was hidden");
            ++unknown_inside;
        }
    }
    require(proven_outside > 0 && unknown_inside > 0 &&
                limited_overlap.pairs[0].unproved_sampling == unknown_inside &&
                !limited_overlap.image_alignment_supported,
            "Mixed mesh coverage must distinguish physical absence from unproved sampling");
    common.maximum_sampling_work=2'000'000;auto reference=f.poses;
    rejects([&]{(void)audit_native_image_geometry(f.images,f.poses,f.pairs,common,[&](auto,auto){reference[1][2]+=.5;},{},result.source_meshes,reference);});
    std::cout<<"Native source meshes: "<<checked<<" independent bilinear coordinates, p95 "<<result.pairs[0].p95_drift<<"; absence/exhaustion and immutable snapshot controls passed\n";
}
void channel_queries() {
    const auto source = rich();
    auto target = source;
    const std::array<Point2d, 3> queries{{{48, 40}, {96, 80}, {144, 120}}};
    const auto before =
        measure_native_pair_points(source, target, identity_homography, queries, {}, nullptr, nullptr, 2);
    for (std::size_t i = 0; i < target.width * target.height; ++i)
        target.pixels[3 * i] = std::uint8_t((i * 13) % 256);
    const auto after =
        measure_native_pair_points(source, target, identity_homography, queries, {}, nullptr, nullptr, 2);
    for (std::size_t i = 0; i < queries.size(); ++i)
        require(before[i].match_valid && before[i].status == after[i].status &&
                    before[i].predicted_distance == after[i].predicted_distance &&
                    before[i].roundtrip == after[i].roundtrip,
                "Red corruption changed independently measured blue correspondences");
    NativeImageGeometryConfig blue;
    blue.channel = 2;
    const auto configured = measure_native_pair_points(source, target, identity_homography, queries, blue);
    const auto border = measure_native_border_points(source, target, identity_homography, queries, blue);
    for (std::size_t i = 0; i < queries.size(); ++i)
        require(configured[i].match_valid && configured[i].best_distance == after[i].best_distance &&
                    border[i].point.match_valid && border[i].point.best_distance < 1e-12,
                "Configured point/border operator ignored the frozen original RGB channel");
    rejects([&] {
        (void)measure_native_pair_points(source, target, identity_homography, queries, {}, nullptr, nullptr,
                                         3);
    });
}
void colour_bias() {
    Fixture f;
    for (std::size_t frame = 0; frame < f.images.size(); ++frame) {
        auto &image = f.images[frame];
        for (std::size_t y = 0; y < image.height; ++y)
            for (std::size_t x = 0; x < image.width; ++x) {
                const auto u = .23 * x + .07 * y, v = .15 * y - .05 * x, w = .11 * x + .31 * y;
                const std::array<double, 3> original{
                    .18 + .06 * std::sin(u) + .04 * std::cos(v) + .035 * std::sin(w),
                    .28 + .09 * std::sin(u + 1.5) + .06 * std::cos(v + .4) + .05 * std::sin(w + .7),
                    .20 + .06 * std::sin(u - .8) + .05 * std::cos(v - .3) + .04 * std::sin(w - .6)};
                constexpr std::array<double, 3> gain{3, .3, 1}, offset{.01, .02, .03};
                for (std::size_t c = 0; c < 3; ++c) {
                    const auto value = frame ? gain[c] * original[c] + offset[c] : original[c];
                    require(value > 0 && value < 1, "Affine colour control must not clip any channel");
                    image.pixels[3 * (y * image.width + x) + c] =
                        std::uint8_t(std::lround(255 * linear_to_srgb(value)));
                }
            }
    }
    const auto luma = f.run();
    require(!luma.image_alignment_supported,
            "Colour-confounding control did not challenge luminance geometry");
    for (std::size_t c = 0; c < 3; ++c) {
        f.config.channel = c;
        const auto good = f.run();
        require(good.image_alignment_supported && good.pairs[0].p95_drift < .25,
                "Fixed-channel normalized patches did not retain known affine RGB invariance");
        f.poses[1][2] = -3.25;
        const auto wrong = f.run();
        require(!wrong.image_alignment_supported && wrong.pairs[0].p95_drift > 3,
                "Fixed RGB channel hid a real geometric displacement behind colour invariance");
        f.poses[1] = identity_homography;
        std::cout << "channel " << c << " exact p95 " << good.pairs[0].p95_drift << ", wrong p95 "
                  << wrong.pairs[0].p95_drift << '\n';
    }
    f.config.channel = 3;
    rejects([&] { (void)f.run(); });
    f.config.channel = 0;
    const std::array<Point2d, 1> point{{{96, 80}}};
    rejects([&] {
        (void)measure_native_pair_points(f.images[0], f.images[1], identity_homography, point, f.config,
                                         nullptr, nullptr, 1);
    });
    std::cout << "Luminance-only p95 under known zero geometric error: " << luma.pairs[0].p95_drift << '\n';
}
void deformed_audit_unknown() {
    Fixture f;
    LocalDeformation d;
    d.radius = .4;
    d.centres = {{.5, .5}};
    d.coefficients = {{.185, 0}};
    require(certify_local_deformation(d), "Near-limit numerical control must still be injective");
    const std::array<std::optional<LocalDeformation>, 2> fields{std::nullopt, d};
    const auto resolved = audit_native_image_geometry(f.images, f.poses, f.pairs, f.config, {}, fields);
    require(resolved.processing_completed && !resolved.image_alignment_supported &&
                resolved.pairs[0].unproved_mappings == 0 && resolved.observations.size() == 96,
            "The regular inverse failed to resolve the old near-limit control or invented image accuracy");
    // Force numerical exhaustion explicitly: improvements in the inverse must
    // not make the unknown-path test depend on an old solver's limitations.
    f.config.maximum_inverse_iterations = 1;
    const auto result = audit_native_image_geometry(f.images, f.poses, f.pairs, f.config, {}, fields);
    require(result.processing_completed && !result.image_alignment_supported &&
                result.pairs[0].unproved_mappings > 0 && result.observations.size() == 96,
            "Exhausted nonlinear inverse disappeared into outside-image coverage or false success");
    std::size_t unknown = 0;
    for (const auto &o : result.observations)
        if (o.status == "native_nonlinear_mapping_unproved") {
            require(!o.match_valid && o.symmetric_drift == -1,
                    "Unknown nonlinear map became zero-error evidence");
            ++unknown;
        }
    require(unknown == result.pairs[0].unproved_mappings, "Unknown nonlinear audit attempts were dropped");
    for (auto budget : {0U, 257U}) {
        f.config.maximum_inverse_iterations = budget;
        rejects([&] { (void)f.run(); });
    }
}
void shift() {
    Fixture f;
    f.poses[1][2] = -3.25;
    const auto r = f.run();
    require(r.processing_completed && !r.image_alignment_supported && r.pairs[0].matched >= 64 &&
                r.pairs[0].p95_drift >= 3.2 && r.pairs[0].p95_drift <= 3.3,
            "Native 3.25-pixel model error was not measured/refused");
    require(r.pairs[0].drift_exceeded == r.pairs[0].matched && r.pairs[0].largest_failure_cluster > 4,
            "Bad native model was hidden by inlier-only validation");
    for (const auto &o : r.observations)
        if (o.match_valid) {
            const auto expected = o.reverse ? 3.25 : -3.25;
            require(std::abs((o.matched.x - o.predicted.x) - expected) < 1e-10 && o.roundtrip < 1e-10,
                    "Native drift direction or bidirectional return is incorrect");
        }
}
void fractional() {
    Fixture f;
    f.images[1] = rich(192, 160, 1.25, -.75);
    f.poses[1][2] = -1.25;
    f.poses[1][5] = .75;
    const auto r = f.run();
    require(r.image_alignment_supported && r.pairs[0].matched >= 64 && r.pairs[0].p95_drift <= .5,
            "Correct fractional native geometry was rejected");
}
void ambiguous() {
    std::vector<double> basin(81), repeated(81);
    for (std::size_t y = 0; y < 9; ++y)
        for (std::size_t x = 0; x < 9; ++x) {
            const auto u = double(x) - 4, v = double(y) - 4;
            basin[y * 9 + x] = .04 + .001 * (u * u + v * v);
            repeated[y * 9 + x] = .04 + .01 * std::min((u - 2) * (u - 2) + v * v, (u + 2) * (u + 2) + v * v);
        }
    require(detail::native_local_minima(basin, 4, {0, 0}, .04, .8).unique,
            "One broad native correlation basin became multiple correspondences");
    require(!detail::native_local_minima(repeated, 4, {-2, 0}, .04, .8).unique,
            "Two competing native minima were merged");
    Fixture f;
    for (auto &image : f.images)
        for (std::size_t y = 0; y < image.height; ++y)
            for (std::size_t x = 0; x < image.width; ++x) {
                const auto v = .45 + .18 * std::sin(2 * std::numbers::pi * x / 4) +
                               .18 * std::cos(2 * std::numbers::pi * y / 4);
                for (std::size_t c = 0; c < 3; ++c)
                    image.pixels[3 * (y * image.width + x) + c] =
                        std::uint8_t(std::lround(255 * linear_to_srgb(v)));
            }
    const auto r = f.run();
    std::size_t ambiguous = 0;
    for (const auto &o : r.observations)
        ambiguous += o.status == "ambiguous_local_match";
    require(!r.image_alignment_supported && r.pairs[0].eligible >= 64 && ambiguous >= 64 &&
                r.pairs[0].p95_drift == -1,
            "Periodic ambiguity became a zero-error native match");
}
void unobservable() {
    Fixture f;
    for (auto &image : f.images)
        std::fill(image.pixels.begin(), image.pixels.end(), 128);
    auto r = f.run();
    require(!r.image_alignment_supported && r.pairs[0].eligible == 0 && r.pairs[0].p95_drift == -1 &&
                r.observations.size() == 96,
            "Flat native images became geometry success");
    for (auto &image : f.images)
        for (std::size_t p = 0; p < image.width * image.height; ++p)
            for (std::size_t c = 0; c < 3; ++c)
                image.pixels[3 * p + c] = std::uint8_t(30 + 150 * (p % image.width) / image.width);
    r = f.run();
    require(!r.image_alignment_supported && r.pairs[0].eligible == 0,
            "One-dimensional edge supplied two-dimensional geometry evidence");
    f.images = {rich(), rich()};
    f.poses[1][2] = -500;
    r = f.run();
    require(!r.image_alignment_supported && r.pairs[0].eligible == 0 && r.observations.size() == 96,
            "Outside-model attempts were dropped or counted as good");
}
void missing_cluster() {
    Fixture f;
    auto &image = f.images[1];
    for (std::size_t y = 40; y < 120; ++y)
        for (std::size_t x = 45; x < 150; ++x)
            for (std::size_t c = 0; c < 3; ++c)
                image.pixels[3 * (y * image.width + x) + c] = 100;
    const auto r = f.run();
    require(!r.image_alignment_supported && r.observations.size() == 96 &&
                r.pairs[0].largest_failure_cluster > 4 && r.pairs[0].matched > 0,
            "A missing contiguous detail region disappeared from native validation");
}
void invalid() {
    Fixture f;
    f.config.maximum_p95_drift = 3;
    rejects([&] { (void)f.run(); });
    f.config.maximum_p95_drift = 2;
    f.pairs.push_back(f.pairs[0]);
    rejects([&] { (void)f.run(); });
    f.pairs.pop_back();
    f.poses[1] = {};
    rejects([&] { (void)f.run(); });
}
void immutable() {
    Fixture f;
    bool changed = false;
    rejects([&] {
        (void)audit_native_image_geometry(f.images, f.poses, f.pairs, f.config, [&](auto, auto) {
            f.images[0].pixels[0] ^= 1;
            changed = true;
        });
    });
    require(changed, "Native source mutation control did not run");
    f.images[0].pixels[0] ^= 1;
    rejects([&] {
        (void)audit_native_image_geometry(f.images, f.poses, f.pairs, f.config,
                                          [&](auto, auto) { f.poses[1][2] = .1; });
    });
    f.poses[1]=identity_homography;
    rejects([&]{(void)audit_native_image_geometry(f.images,f.poses,f.pairs,f.config,[&](auto,auto){f.config.rows+=1;});});
    f.config.rows=6;
    rejects([&]{(void)audit_native_image_geometry(f.images,f.poses,f.pairs,f.config,[&](auto,auto){f.pairs[0].required=false;});});
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Expected native image geometry test");
        const std::string_view name(argv[1]);
        if (name == "identity")
            identity();
        else if (name == "gaussian_grid")
            gaussian_grid();
        else if (name == "source_harris_grid")
            source_harris_grid();
        else if (name == "colour_window_means")
            colour_window_means();
        else if (name == "window_supplement")
            window_supplement();
        else if (name == "point_queries")
            point_queries();
        else if (name == "deformed_queries")
            deformed_queries();
        else if (name == "deformed_audit")
            deformed_audit();
        else if (name == "deformed_audit_unknown")
            deformed_audit_unknown();
        else if (name == "channel_queries")
            channel_queries();
        else if(name=="mesh_audit")
            mesh_audit();
        else if (name == "colour_bias")
            colour_bias();
        else if (name == "shift")
            shift();
        else if (name == "fractional")
            fractional();
        else if (name == "ambiguous")
            ambiguous();
        else if (name == "unobservable")
            unobservable();
        else if (name == "missing_cluster")
            missing_cluster();
        else if (name == "invalid")
            invalid();
        else if (name == "immutable")
            immutable();
        else
            throw std::invalid_argument("Unknown native image geometry test");
        std::cout << "native image geometry " << name << " passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
