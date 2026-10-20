#include "panorama/detail/native_local_minima.hpp"
#include "panorama/native_image_geometry.hpp"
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
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Expected native image geometry test");
        const std::string_view name(argv[1]);
        if (name == "identity")
            identity();
        else if (name == "point_queries")
            point_queries();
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
