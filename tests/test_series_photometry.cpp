#include "panorama/codecs.hpp"
#include "panorama/detail/colour_correspondences.hpp"
#include "panorama/series_photometry.hpp"
#include "panorama/series_photometry_visualization.hpp"
#include "reference_series_photometry.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
namespace {
using namespace panorama;
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
template <class F> void rejects(F function) {
    bool rejected = false;
    try {
        function();
    } catch (const std::exception &) {
        rejected = true;
    }
    require(rejected, "Malformed or refused photometry exposed accepted maps");
}
constexpr std::array<double, 5> exposure{1, .8, .5, .25, .08}, offset{0, .015, .025, .005, .01};
constexpr std::array<double, 5> warp{0, .025, -.035, .045, -.02};
// Independent scalar polynomial and bracketed inverse; no production warp or
// inverse is used to generate the cameras or calculate their expected samples.
long double horizontal_warp(long double x, long double y, long double coefficient) {
    const auto r = std::hypot(x - .5L, y - .5L) / .45L;
    return x + (r >= 1 ? 0 : coefficient * std::pow(1 - r, 4) * (1 + 4 * r));
}
long double horizontal_inverse(long double q, long double y, long double coefficient) {
    if (!coefficient)
        return q;
    auto lo = q - std::abs(coefficient), hi = q + std::abs(coefficient);
    for (unsigned i = 0; i < 80; ++i) {
        const auto mid = (lo + hi) / 2;
        if (horizontal_warp(mid, y, coefficient) < q)
            lo = mid;
        else
            hi = mid;
    }
    return (lo + hi) / 2;
}
struct Fixture {
    std::vector<RgbImage> images;
    SeriesPipelineResult geometry;
    std::vector<std::size_t> physical;
    std::vector<std::optional<LocalDeformation>> fields;
    explicit Fixture(std::vector<std::size_t> permutation = {0, 1, 2, 3, 4}, bool nonlinear = false)
        : physical(std::move(permutation)) {
        geometry.geometry_supported = true;
        geometry.initial.graph.accepted = true;
        if (nonlinear)
            fields.resize(physical.size());
        for (auto frame : physical) {
            RgbImage image{256, 192, std::vector<std::uint8_t>(3 * 256 * 192)};
            for (std::size_t y = 0; y < image.height; ++y)
                for (std::size_t x = 0; x < image.width; ++x)
                    for (std::size_t channel = 0; channel < 3; ++channel) {
                        const double world =
                            nonlinear ? double(256 * horizontal_warp((x + .5L) / 256, (y + .5L) / 192,
                                                                     warp[frame]) -
                                               .5L) +
                                            16 * frame
                                      : double(x) + 16 * frame;
                        const double radiance = .4 + .12 * std::sin(.13 * world + .17 * y + .3 * channel) +
                                                .1 * std::cos(.09 * world - .11 * y) +
                                                .04 * std::sin(.23 * world + .29 * y);
                        const double value = exposure[frame] * radiance + offset[frame];
                        image.pixels[3 * (y * image.width + x) + channel] =
                            std::uint8_t(std::lround(255 * linear_to_srgb(value)));
                    }
            images.push_back(std::move(image));
            if (nonlinear && warp[frame]) {
                LocalDeformation field;
                field.radius = .45;
                field.centres = {{.5, .5}};
                field.coefficients = {{warp[frame], 0}};
                require(certify_local_deformation(field), "Analytical camera warp must be injective");
                fields[images.size() - 1] = std::move(field);
            }
            geometry.initial.frames.push_back({256, 192});
            geometry.diagnostic_poses.push_back({1, 0, double(16 * frame), 0, 1, 0, 0, 0, 1});
        }
        for (std::size_t a = 0; a < 5; ++a)
            for (std::size_t b = a + 1; b < 5; ++b) {
                SeriesEdge edge;
                edge.source = a;
                edge.target = b;
                edge.mandatory_pair_gates_passed = true;
                edge.model = Homography{1, 0, double(16 * a) - double(16 * b), 0, 1, 0, 0, 0, 1};
                geometry.initial.edges.push_back(edge);
                geometry.protected_edges.push_back(1);
            }
    }
};
void supported(const SeriesPhotometry &result) {
    std::cout << result.status << " edges=" << result.edges.size() << " reference=" << result.reference;
    for (auto reason : result.reasons)
        std::cout << ' ' << reason;
    std::cout << '\n';
    require(result.supported && result.reasons.empty() && result.frames.size() == 5,
            "Known five-frame exposure graph refused");
    for (const auto &edge : result.edges)
        require(edge.eligible && edge.joint_validated, "A known edge was dropped instead of validated");
}
void affine() {
    const Fixture fixture;
    const auto result = estimate_series_photometry(fixture.images, fixture.geometry);
    supported(result);
    const auto maps = supported_series_colour_maps(result);
    const auto reference = fixture.physical[result.reference];
    for (std::size_t frame = 0; frame < 5; ++frame)
        for (std::size_t channel = 0; channel < 3; ++channel) {
            const double gain = exposure[reference] / exposure[frame];
            const double bias = offset[reference] - gain * offset[frame];
            require(std::abs(maps[frame].gain[channel] - gain) < .02 * gain &&
                        std::abs(maps[frame].bias[channel] - bias) < .01,
                    "Joint maps differ from independent known affine camera response");
        }
    require(result.frames[result.reference].map.gain == std::array<double, 3>{1, 1, 1} &&
                result.frames[result.reference].map.bias == std::array<double, 3>{0, 0, 0},
            "Reference gauge changed original reference colours");
}
void reference_choice() {
    const Fixture fixture({4, 2, 0, 3, 1});
    const auto result = estimate_series_photometry(fixture.images, fixture.geometry);
    supported(result);
    require(fixture.physical[result.reference] == 0,
            "Photometry used weak first frame instead of information-preserving reference");
}
void permutation() {
    const Fixture a;
    const Fixture b({4, 2, 0, 3, 1});
    const auto first = estimate_series_photometry(a.images, a.geometry);
    const auto second = estimate_series_photometry(b.images, b.geometry);
    supported(first);
    supported(second);
    require(a.physical[first.reference] == b.physical[second.reference], "Input ordering changed physical reference");
    for (std::size_t i = 0; i < 5; ++i) {
        const auto j = std::size_t(std::find(b.physical.begin(), b.physical.end(), i) - b.physical.begin());
        for (std::size_t channel = 0; channel < 3; ++channel)
            require(std::abs(first.frames[i].map.gain[channel] - second.frames[j].map.gain[channel]) < 1e-10 &&
                        std::abs(first.frames[i].map.bias[channel] - second.frames[j].map.bias[channel]) < 1e-10,
                    "A permutation changed same physical photometric maps");
    }
}
void inconsistent() {
    Fixture fixture;
    auto &image = fixture.images[3];
    for (std::size_t y = 0; y < image.height; ++y)
        for (std::size_t x = 0; x < image.width; ++x)
            for (std::size_t c = 0; c < 3; ++c)
                image.pixels[3 * (y * image.width + x) + c] =
                    std::uint8_t(x < image.width / 2 ? 45 + y % 19 : 180 + y % 43);
    const auto result = estimate_series_photometry(fixture.images, fixture.geometry);
    require(!result.supported && !result.reasons.empty() && result.attempts > 0 && result.edges.size() == 10,
            "Contradictory protected image relationship was averaged or silently dropped");
    rejects([&] { (void)supported_series_colour_maps(result); });
}
void unknown() {
    Fixture fixture;
    for (auto &image : fixture.images)
        std::fill(image.pixels.begin(), image.pixels.end(), 128);
    const auto result = estimate_series_photometry(fixture.images, fixture.geometry);
    require(!result.supported && result.attempts > 0 &&
                std::none_of(result.edges.begin(), result.edges.end(), [](const auto &edge) { return edge.eligible; }),
            "Flat unknown photometry became a supported identity graph");
    rejects([&] { (void)supported_series_colour_maps(result); });
}
void geometry() {
    Fixture fixture;
    fixture.geometry.geometry_supported = false;
    const auto result = estimate_series_photometry(fixture.images, fixture.geometry);
    require(!result.supported && result.attempts == 0 && result.edges.empty(),
            "Photometry bypassed geometry-stage refusal");
}
void budget() {
    const Fixture fixture;
    SeriesPhotometryConfig config;
    config.maximum_samples_per_edge = config.maximum_total_attempts = 256;
    const auto result = estimate_series_photometry(fixture.images, fixture.geometry, config);
    require(!result.supported && result.attempts <= config.maximum_total_attempts,
            "Insufficient sampling budget silently extrapolated or exceeded cap");
}
void oracle() {
    const Fixture fixture;
    const auto result = estimate_series_photometry(fixture.images, fixture.geometry);
    supported(result);
    std::vector<reference::ColourEdge> edges;
    for (const auto &edge : result.edges) {
        reference::ColourEdge value;
        value.source = edge.source;
        value.target = edge.target;
        for (std::size_t c = 0; c < 3; ++c) {
            value.gain[c] = edge.channels[c].gain;
            value.bias[c] = edge.channels[c].bias;
        }
        edges.push_back(value);
    }
    const auto independent = reference::joint_colour_oracle(5, result.canonical_anchor, result.reference, edges);
    for (std::size_t i = 0; i < 5; ++i)
        for (std::size_t c = 0; c < 3; ++c)
            require(std::abs(result.frames[i].map.gain[c] - independent[i].gain[c]) < 1e-9 &&
                        std::abs(result.frames[i].map.bias[c] - independent[i].bias[c]) < 1e-9,
                    "Own graph Cholesky differs from independent long-double QR oracle");
}
long double decode(unsigned code) {
    const long double value = code / 255.L;
    return value <= .04045L ? value / 12.92L : std::pow((value + .055L) / 1.055L, 2.4L);
}
float independent_sample(const RgbImage &image, long double x, long double y, std::size_t c) {
    require(x >= 0 && y >= 0 && x <= image.width - 1 && y <= image.height - 1, "Oracle outside native RGB");
    const auto ix = std::size_t(x), iy = std::size_t(y);
    long double sum = 0;
    for (unsigned dy = 0; dy < 2; ++dy)
        for (unsigned dx = 0; dx < 2; ++dx)
            sum += (dx ? x - ix : 1 - (x - ix)) * (dy ? y - iy : 1 - (y - iy)) *
                   float(decode(image.pixels[3 * (std::min(iy + dy, image.height - 1) * image.width +
                                                  std::min(ix + dx, image.width - 1)) +
                                             c]));
    return float(sum);
}
void deformed_sampling() {
    const Fixture fixture({0, 1, 2, 3, 4}, true);
    const auto result = estimate_series_photometry(fixture.images, fixture.geometry, {}, fixture.fields);
    supported(result);
    require(result.sampling_geometry == "deformed_series_poses" &&
                series_photometry_geometry_matches(result, fixture.geometry.diagnostic_poses, fixture.fields),
            "Nonlinear observations lost their complete geometry context");
    double max_position = 0, max_mean = 0;
    std::size_t checked = 0, moved = 0;
    for (const auto &edge : result.edges) {
        const auto a = fixture.physical[edge.source], b = fixture.physical[edge.target];
        const auto source_x = [&](long double x, long double y) {
            const auto mapped = 256 * horizontal_warp((x + .5L) / 256, (y + .5L) / 192, warp[b]) - .5L +
                                16 * (static_cast<long double>(b) - a);
            return 256 * horizontal_inverse((mapped + .5L) / 256, (y + .5L) / 192, warp[a]) - .5L;
        };
        for (const auto &p : edge.observations) {
            const auto expected_x = source_x(p.target.x, p.target.y);
            max_position =
                std::max(max_position, double(std::hypot(expected_x - p.source.x, p.target.y - p.source.y)));
            moved += std::abs(expected_x - (p.target.x + 16 * (double(b) - a))) > .1;
            for (std::size_t c = 0; c < 3; ++c) {
                double source = 0, target = 0;
                for (int dy = -3; dy <= 3; ++dy)
                    for (int dx = -3; dx <= 3; ++dx) {
                        const auto x = p.target.x + dx, y = p.target.y + dy;
                        source += independent_sample(fixture.images[edge.source], source_x(x, y), y, c);
                        target += independent_sample(fixture.images[edge.target], x, y, c);
                    }
                max_mean = std::max({max_mean, std::abs(double(float(source / 49)) - p.source_mean[c]),
                                     std::abs(double(float(target / 49)) - p.target_mean[c])});
                ++checked;
            }
        }
    }
    require(checked > 10000 && moved > 1000 && max_position < 1e-7 && max_mean < 3e-7,
            "Deformed photometry disagrees with independent bisection/native-RGB sums");
    const auto ref = fixture.physical[result.reference];
    for (std::size_t i = 0; i < 5; ++i)
        for (std::size_t c = 0; c < 3; ++c) {
            const auto gain = exposure[ref] / exposure[fixture.physical[i]];
            const auto bias = offset[ref] - gain * offset[fixture.physical[i]];
            require(std::abs(result.frames[i].map.gain[c] - gain) < .02 * gain &&
                        std::abs(result.frames[i].map.bias[c] - bias) < .01,
                    "Nonlinear camera photometry differs from known exposure response");
        }
    std::cout << "independent channels=" << checked << " moved=" << moved
              << " max_position_px=" << max_position << " max_mean=" << max_mean << '\n';
}
void deformed_permutation() {
    const Fixture a({0, 1, 2, 3, 4}, true), b({4, 2, 0, 3, 1}, true);
    const auto first = estimate_series_photometry(a.images, a.geometry, {}, a.fields);
    const auto second = estimate_series_photometry(b.images, b.geometry, {}, b.fields);
    supported(first);
    supported(second);
    require(a.physical[first.reference] == b.physical[second.reference],
            "Nonlinear reference changed with order");
    for (std::size_t i = 0; i < 5; ++i) {
        const auto j = std::size_t(std::find(b.physical.begin(), b.physical.end(), i) - b.physical.begin());
        for (std::size_t c = 0; c < 3; ++c)
            require(std::abs(first.frames[i].map.gain[c] - second.frames[j].map.gain[c]) < 1e-10 &&
                        std::abs(first.frames[i].map.bias[c] - second.frames[j].map.bias[c]) < 1e-10,
                    "Nonlinear colour maps depend on input order");
    }
}
void geometry_binding() {
    const Fixture plain, nonlinear({0, 1, 2, 3, 4}, true);
    const auto old = estimate_series_photometry(plain.images, plain.geometry);
    const std::vector<std::optional<LocalDeformation>> nulls(5);
    const auto same = estimate_series_photometry(plain.images, plain.geometry, {}, nulls);
    require(series_photometry_geometry_matches(old, plain.geometry.diagnostic_poses, nulls),
            "Null slots changed geometry");
    for (std::size_t i = 0; i < old.edges.size(); ++i) {
        require(old.edges[i].observations.size() == same.edges[i].observations.size(),
                "Null slots changed sampling");
        for (std::size_t j = 0; j < old.edges[i].observations.size(); ++j) {
            const auto &a = old.edges[i].observations[j], &b = same.edges[i].observations[j];
            require(a.source.x == b.source.x && a.source.y == b.source.y && a.source_mean == b.source_mean &&
                        a.target_mean == b.target_mean && a.valid_channels == b.valid_channels,
                    "Legacy null-slot observations changed bits");
        }
    }
    auto poses = plain.geometry.diagnostic_poses;
    poses[1][2] += .25;
    require(!series_photometry_geometry_matches(old, poses) &&
                !series_photometry_geometry_matches(old, plain.geometry.diagnostic_poses, nonlinear.fields),
            "Stale global/nonlinear photometry passed context binding");
    const auto bound = estimate_series_photometry(nonlinear.images, nonlinear.geometry, {}, nonlinear.fields);
    auto fields = nonlinear.fields;
    fields[1]->coefficients[0].x += .001;
    require(certify_local_deformation(*fields[1]), "Mutated test warp is not injective");
    require(!series_photometry_geometry_matches(bound, nonlinear.geometry.diagnostic_poses, fields) &&
                !series_photometry_geometry_matches(bound, nonlinear.geometry.diagnostic_poses),
            "Stale nonlinear calibration survived a different source map");
    fields.pop_back();
    rejects([&] { (void)estimate_series_photometry(nonlinear.images, nonlinear.geometry, {}, fields); });
    fields = nonlinear.fields;
    fields[1]->lipschitz_bound = 0;
    rejects([&] { (void)estimate_series_photometry(nonlinear.images, nonlinear.geometry, {}, fields); });
    SeriesPhotometryConfig config;
    config.sampling_geometry = SeriesPhotometryGeometry::direct_pairs;
    rejects([&] {
        (void)estimate_series_photometry(nonlinear.images, nonlinear.geometry, config, nonlinear.fields);
    });
    auto refused = bound;
    refused.supported = false;
    refused.reasons = {"controlled_colour_refusal"};
    const auto review = series_render_colour_maps(refused, SeriesColourPolicy::original_colours_for_review);
    for (const auto &map : review)
        require(map.gain == std::array<double, 3>{1, 1, 1} && map.bias == std::array<double, 3>{0, 0, 0},
                "Refused nonlinear calibration changed original review colours");
}
void deformed_evidence(const std::filesystem::path &root, bool qualified = false) {
    require(!std::filesystem::exists(root), "Nonlinear control output must be new");
    const Fixture fixture({0, 1, 2, 3, 4}, true);
    SeriesPhotometryConfig config;
    config.require_native_correspondences = qualified;
    const auto result = estimate_series_photometry(fixture.images, fixture.geometry, config, fixture.fields);
    supported(result);
    std::filesystem::create_directories(root);
    for (std::size_t i = 0; i < fixture.images.size(); ++i)
        write_rgb_png(root / ("F" + std::to_string(i) + ".png"), fixture.images[i]);
    std::ofstream poses(root / "diagnostic-poses.csv");
    poses << std::setprecision(17) << "frame,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
    for (std::size_t i = 0; i < fixture.images.size(); ++i) {
        poses << i;
        for (auto x : fixture.geometry.diagnostic_poses[i])
            poses << ',' << x;
        poses << '\n';
    }
    poses.flush();
    require(bool(poses), "Could not write nonlinear control poses");
    write_series_photometry(root / "photometry", fixture.images, fixture.geometry, result, config);
}
void sampling() {
    const Fixture fixture;
    const auto result = estimate_series_photometry(fixture.images, fixture.geometry);
    supported(result);
    require(result.attempts == 7680, "Fixed sampling grid lost explicit attempts");
    for (const auto &edge : result.edges)
        for (const auto &point : edge.observations) {
            const auto x = std::size_t(point.target.x);
            const auto y = std::size_t(point.target.y);
            const auto sx = std::size_t(std::llround(double(x) + 16 * (double(edge.target) - double(edge.source))));
            require(std::abs(point.source.x - sx) < 1e-8 && std::abs(point.source.y - y) < 1e-8 &&
                        (x - 3) / 32 == x / 32 && (x + 3) / 32 == x / 32 && (y - 3) / 32 == y / 32 &&
                        (y + 3) / 32 == y / 32 && point.validation == ((x / 32 + y / 32) % 4 == 0),
                    "Photometric observation changed its analytic mapping or spatial holdout");
            for (std::size_t c = 0; c < 3; ++c) {
                double a = 0, b = 0;
                for (int dy = -3; dy <= 3; ++dy)
                    for (int dx = -3; dx <= 3; ++dx) {
                        a += float(
                            decode(fixture.images[edge.source]
                                       .pixels[3 * (std::size_t(int(y) + dy) * 256 + std::size_t(int(sx) + dx)) + c]));
                        b += float(
                            decode(fixture.images[edge.target]
                                       .pixels[3 * (std::size_t(int(y) + dy) * 256 + std::size_t(int(x) + dx)) + c]));
                    }
                require(std::abs(point.source_mean[c] - float(a / 49)) < 1e-7 &&
                            std::abs(point.target_mean[c] - float(b / 49)) < 1e-7,
                        "Stored patch means differ from independent native-pixel sums");
                const unsigned code = fixture.images[edge.source].pixels[3 * (y * 256 + sx) + c];
                const auto k = std::clamp(code, 1U, 254U);
                const long double sigma = (decode(k + 1) - decode(k - 1)) / (2 * std::sqrt(12.L));
                require(std::abs(point.source_native_quantization[c] - sigma) < 1e-9,
                        "Reference information proxy came from interpolated/reencoded rather than original codes");
            }
        }
}
void direct_models() {
    auto fixture = Fixture{};
    SeriesPhotometryConfig config;
    config.sampling_geometry = SeriesPhotometryGeometry::direct_pairs;
    const auto baseline = estimate_series_photometry(fixture.images, fixture.geometry, config);
    supported(baseline);
    for (std::size_t i = 0; i < 5; ++i)
        fixture.geometry.diagnostic_poses[i][2] += .75 * i;
    const auto result = estimate_series_photometry(fixture.images, fixture.geometry, config);
    supported(result);
    for (std::size_t i = 0; i < 5; ++i)
        require(result.frames[i].map.gain == baseline.frames[i].map.gain &&
                    result.frames[i].map.bias == baseline.frames[i].map.bias,
                "Direct-pair calibration secretly used final global poses");
    fixture.geometry.initial.edges[0].model.reset();
    rejects([&] { (void)estimate_series_photometry(fixture.images, fixture.geometry, config); });
}
void invalid() {
    Fixture fixture;
    auto config = SeriesPhotometryConfig{};
    config.grid_step = 0;
    rejects([&] { (void)estimate_series_photometry(fixture.images, fixture.geometry, config); });
    fixture.geometry.initial.edges[0].target = 5;
    rejects([&] { (void)estimate_series_photometry(fixture.images, fixture.geometry); });
    fixture = Fixture{};
    fixture.images[0].pixels.pop_back();
    rejects([&] { (void)estimate_series_photometry(fixture.images, fixture.geometry); });
    fixture = Fixture{};
    auto result = estimate_series_photometry(fixture.images, fixture.geometry);
    result.frames[0].map.gain[0] = NAN;
    rejects([&] { (void)supported_series_colour_maps(result); });
}
void coarse() {
    const auto within_cells = [](const SeriesPhotometry &result) {
        for (const auto &edge : result.edges)
            for (const auto &point : edge.observations) {
                const auto x = std::size_t(point.target.x), y = std::size_t(point.target.y);
                require(x >= 3 && y >= 3 && (x - 3) / 32 == x / 32 && (x + 3) / 32 == x / 32 &&
                            (y - 3) / 32 == y / 32 && (y + 3) / 32 == y / 32,
                        "Coarse photometry window leaked across a spatial validation block");
            }
    };
    const auto fixture = [](std::size_t extent) {
        Fixture result;
        RgbImage image{extent, extent, std::vector<std::uint8_t>(3 * extent * extent)};
        for (std::size_t y = 0; y < extent; ++y)
            for (std::size_t x = 0; x < extent; ++x)
                for (std::size_t c = 0; c < 3; ++c)
                    image.pixels[3 * (y * extent + x) + c] = std::uint8_t(
                        120 + 45 * std::sin(.013 * x + .017 * y + .2 * c) + 30 * std::cos(.029 * x - .019 * y));
        for (std::size_t i = 0; i < 5; ++i) {
            result.images[i] = image;
            result.geometry.initial.frames[i] = {extent, extent};
            result.geometry.diagnostic_poses[i] = identity_homography;
        }
        for (auto &edge : result.geometry.initial.edges)
            edge.model = identity_homography;
        return result;
    };
    {
        const auto input = fixture(512);
        SeriesPhotometryConfig config;
        config.grid_step = 32;
        auto result = estimate_series_photometry(input.images, input.geometry, config);
        require(result.supported, "32px sampling aliases all patch windows onto holdout boundaries");
        within_cells(result);
        config.grid_step = 16;
        config.maximum_samples_per_edge = 256;
        result = estimate_series_photometry(input.images, input.geometry, config);
        require(result.supported && result.edges[0].grid_step == 32,
                "Automatic budget coarsening produced empty photometric evidence");
        within_cells(result);
        config.grid_step = 64;
        config.fit.minimum_training = 16;
        config.fit.minimum_validation = 8;
        result = estimate_series_photometry(input.images, input.geometry, config);
        require(result.supported && result.edges[0].channels[0].training >= 16 &&
                    result.edges[0].channels[0].validation >= 8,
                "64px sampling aliased the spatial train/validation split");
        within_cells(result);
    }
    {
        auto input = fixture(2048);
        std::fill(input.geometry.protected_edges.begin(), input.geometry.protected_edges.end(), 0);
        input.geometry.protected_edges[0] = 1;
        SeriesPhotometryConfig config;
        config.maximum_samples_per_edge = 256;
        const auto result = estimate_series_photometry(input.images, input.geometry, config);
        const auto found = std::find_if(result.edges.begin(), result.edges.end(),
                                        [](const auto &edge) { return edge.geometric_edge == 0; });
        require(!result.supported && found != result.edges.end() && found->grid_step == 128 && found->eligible &&
                    found->channels[0].training >= 128 && found->channels[0].validation >= 32,
                "128px native sampling lost observations or bypassed the disconnected-graph refusal");
        within_cells(result);
    }
}
void channel_clipping(bool qualified = false) {
    SeriesPhotometryConfig configuration;
    configuration.require_native_correspondences = qualified;
    Fixture input;
    for (std::size_t i = 0; i < 5; ++i) {
        input.images[i] = input.images[0];
        input.geometry.diagnostic_poses[i] = identity_homography;
    }
    for (auto &edge : input.geometry.initial.edges)
        edge.model = identity_homography;
    const auto baseline = estimate_series_photometry(input.images, input.geometry, configuration);
    require(baseline.supported, "Unclipped identity colour fixture failed");
    const auto blue_training = baseline.edges[0].channels[2].training;
    const auto blue_validation = baseline.edges[0].channels[2].validation;
    for (std::size_t y = 0; y < 48; ++y)
        for (std::size_t x = 0; x < 256; ++x)
            input.images[4].pixels[3 * (y * 256 + x)] = 255;
    const auto changed = estimate_series_photometry(input.images, input.geometry, configuration);
    for (const auto &edge : changed.edges)
        if (edge.source == 4 || edge.target == 4)
            require(edge.channels[2].supported && edge.channels[2].training == blue_training &&
                        edge.channels[2].validation == blue_validation &&
                        edge.channels[0].training < edge.channels[2].training,
                    "Red clipping erased independently valid blue observations");
    SeriesPhotometryConfig legacy_config = configuration;
    legacy_config.joint_rgb_clipping = true;
    const auto legacy = estimate_series_photometry(input.images, input.geometry, legacy_config);
    bool reproduced_loss = false;
    for (const auto &old_edge : legacy.edges) {
        const auto found = std::find_if(changed.edges.begin(), changed.edges.end(),
                                        [&](const auto &e) { return e.geometric_edge == old_edge.geometric_edge; });
        require(found != changed.edges.end(), "Channel policy dropped an old geometry edge");
        if (old_edge.source == 4 || old_edge.target == 4)
            reproduced_loss |= old_edge.channels[2].training < found->channels[2].training;
        for (const auto &old_point : old_edge.observations) {
            const auto point = std::find_if(found->observations.begin(), found->observations.end(), [&](const auto &p) {
                return p.target.x == old_point.target.x && p.target.y == old_point.target.y;
            });
            require(point != found->observations.end() && point->valid_channels == 7 &&
                        point->validation == old_point.validation && point->source_mean == old_point.source_mean &&
                        point->target_mean == old_point.target_mean && point->source_raw == old_point.source_raw &&
                        point->target_raw == old_point.target_raw,
                    "Per-channel policy lost or changed legacy joint-RGB evidence");
        }
    }
    require(reproduced_loss, "Explicit RGB-joint ablation did not reproduce the original information loss");
}
void information() {
    const Fixture fixture;
    const auto result = estimate_series_photometry(fixture.images, fixture.geometry);
    supported(result);
    std::vector<reference::ColourEdge> comparisons;
    constexpr std::array<double, 3> weights{.2126, .7152, .0722};
    for (const auto &e : result.edges) {
        require(bool(e.matched_information_log_ratio), "Missing matched-overlap information measurement");
        double a = 0, b = 0;
        for (std::size_t c = 0; c < 3; ++c) {
            long double va = 0, vb = 0;
            std::size_t count = 0;
            for (const auto &p : e.observations)
                if (!p.validation && (p.valid_channels & p.geometry_channels & (1U << c))) {
                    va += double(p.source_native_quantization[c]) * p.source_native_quantization[c];
                    vb += double(p.target_native_quantization[c]) * p.target_native_quantization[c];
                    ++count;
                }
            require(count >= 128, "Information comparison lost its training cohort");
            a += weights[c] * result.frames[e.source].map.gain[c] / result.frames[result.canonical_anchor].map.gain[c] *
                 std::sqrt(double(va / count));
            b += weights[c] * result.frames[e.target].map.gain[c] / result.frames[result.canonical_anchor].map.gain[c] *
                 std::sqrt(double(vb / count));
        }
        require(std::abs(std::log(a / b) - *e.matched_information_log_ratio) < 1e-10,
                "Reference ranking compared unmatched scene content");
        reference::ColourEdge edge;
        edge.source = e.source;
        edge.target = e.target;
        edge.gain.fill(std::exp(*e.matched_information_log_ratio));
        edge.bias.fill(0);
        comparisons.push_back(edge);
    }
    const auto oracle = reference::joint_colour_oracle(5, result.canonical_anchor, result.reference, comparisons);
    for (std::size_t i = 0; i < 5; ++i)
        require(std::abs(result.frames[i].matched_information_penalty /
                             result.frames[result.reference].matched_information_penalty -
                         oracle[i].gain[0]) < 1e-9,
                "Reference information graph differs from independent QR");
}
void correspondence_sampling() {
    Fixture fixture;
    SeriesPhotometryConfig config;
    config.require_native_correspondences = true;
    auto legacy_config = config;
    legacy_config.require_native_correspondences = false;
    const auto raw = estimate_series_photometry(fixture.images, fixture.geometry, legacy_config);
    const auto result = estimate_series_photometry(fixture.images, fixture.geometry, config);
    for (std::size_t e = 0; e < result.edges.size(); ++e) {
        const auto &edge = result.edges[e];
        std::cout << "edge " << e << " source " << edge.source << " target " << edge.target;
        for (const auto &c : edge.channels)
            std::cout << " / " << c.training << ',' << c.validation << ':' << c.reason;
        std::cout << '\n';
        require(edge.observations.size() == raw.edges[e].observations.size(),
                "Geometry qualification erased measured RGB evidence");
        for (std::size_t k = 0; k < edge.observations.size(); ++k) {
            const auto &p = edge.observations[k], &old = raw.edges[e].observations[k];
            require(p.source_mean == old.source_mean && p.target_mean == old.target_mean &&
                        p.valid_channels == old.valid_channels && p.validation == old.validation,
                    "Geometry qualification changed raw means, clipping or spatial holdout");
            for (std::size_t c = 0; c < 3; ++c) {
                const NativeImageGeometryConfig gates;
                bool verified = false;
                for (std::size_t other = 0; other < 3; ++other) {
                    const auto &w = edge.correspondence_geometry[other][k];
                    verified |= w.match_valid && w.predicted_distance >= 0 &&
                                w.predicted_distance <= gates.maximum_patch_distance &&
                                w.symmetric_drift >= 0 && w.symmetric_drift <= gates.maximum_p95_drift;
                }
                const bool expected = !edge.mixed_geometry[c] || verified;
                require(bool(p.geometry_channels & (1U << c)) == expected,
                        "Photometric residuals changed native correspondence admission");
            }
        }
    }
    supported(result);
}
void correspondence_holdout() {
    SeriesColourEdge edge;
    edge.observations.resize(4);
    edge.observations[2].validation = edge.observations[3].validation = true;
    for (auto &channel : edge.correspondence_geometry) {
        channel.resize(4);
        for (auto &n : channel) {
            n.predicted_distance = .1;
            n.match_valid = true;
            n.symmetric_drift = .2;
        }
        channel[3].predicted_distance = .9;
    }
    detail::qualify_native_colour_cohort(edge);
    require(edge.mixed_geometry == std::array<bool, 3>{false, false, false},
            "Held-out geometry selected the fitted colour model");
    for (const auto &p : edge.observations)
        require(p.geometry_channels == 7,
                "Held-out contradiction was removed from unselected global-model validation");
    edge.correspondence_geometry[0][0].predicted_distance = .9;
    edge.correspondence_geometry[0][1].match_valid = false;
    detail::qualify_native_colour_cohort(edge);
    require(edge.mixed_geometry == std::array<bool, 3>{false, false, false} &&
                edge.observations[0].geometry_channels == 7,
            "A blue/green geometric witness hid a contradictory red colour observation");
    for (auto &channel : edge.correspondence_geometry)
        channel[0].predicted_distance = .9;
    detail::qualify_native_colour_cohort(edge);
    require(edge.mixed_geometry == std::array<bool, 3>{true, true, true} &&
                edge.observations[0].geometry_channels == 0 && edge.observations[1].geometry_channels == 7 &&
                edge.observations[2].geometry_channels == 7 && edge.observations[3].geometry_channels == 0,
            "Shared RGB geometry lost a reliable channel or changed frozen held-out admission");
    for (auto &p : edge.observations) {
        p.source_mean = {0, 1, 0};
        p.target_mean = {1, 0, 1};
    }
    const auto before = edge.observations;
    detail::qualify_native_colour_cohort(edge);
    for (std::size_t k = 0; k < before.size(); ++k)
        require(before[k].geometry_channels == edge.observations[k].geometry_channels,
                "Colour values changed the geometry-only admission policy");
}
void correspondence_occlusion() {
    Fixture fixture;
    for (std::size_t y = 144; y < 192; ++y)
        for (std::size_t x = 0; x < 256; ++x)
            for (std::size_t c = 0; c < 3; ++c) {
                std::uint32_t hash = std::uint32_t(x) * 0x9e3779b9U ^ std::uint32_t(y) * 0x85ebca6bU ^
                                     std::uint32_t(c) * 0xc2b2ae35U;
                hash ^= hash >> 16;
                hash *= 0x7feb352dU;
                hash ^= hash >> 15;
                fixture.images[1].pixels[3 * (y * 256 + x) + c] = std::uint8_t(30 + hash % 180);
            }
    SeriesPhotometryConfig config;
    config.require_native_correspondences = true;
    auto legacy_config = config;
    legacy_config.require_native_correspondences = false;
    const auto raw = estimate_series_photometry(fixture.images, fixture.geometry, legacy_config);
    const auto result = estimate_series_photometry(fixture.images, fixture.geometry, config);
    require(result.supported && result.reasons.empty(),
            "Opaque moving foreground prevented calibration of unchanged background");
    std::size_t excluded = 0, measured = 0;
    for (std::size_t e = 0; e < result.edges.size(); ++e) {
        const auto &edge = result.edges[e];
        require(edge.observations.size() == raw.edges[e].observations.size(),
                "Occlusion qualification deleted original RGB observations");
        for (std::size_t k = 0; k < edge.observations.size(); ++k) {
            const auto &p = edge.observations[k], &r = raw.edges[e].observations[k];
            require(p.source_mean == r.source_mean && p.target_mean == r.target_mean &&
                        p.valid_channels == r.valid_channels,
                    "Occlusion qualification altered measured data rather than its explicit admission");
            if ((edge.source == 1 && p.source.y >= 154 && p.source.y <= 174) ||
                (edge.target == 1 && p.target.y >= 154 && p.target.y <= 174)) {
                ++measured;
                excluded += p.geometry_channels == 0;
            }
        }
    }
    std::cout << "foreground observations=" << measured << " excluded=" << excluded << '\n';
    require(measured > 0, "Moving foreground control had no common interior observations");
    require(excluded == measured,
            "An observed independent foreground interior entered background calibration");
    const auto ref = fixture.physical[result.reference];
    for (std::size_t i = 0; i < 5; ++i)
        for (unsigned c = 0; c < 3; ++c) {
            const auto gain = exposure[ref] / exposure[i], bias = offset[ref] - gain * offset[i];
            require(std::abs(result.frames[i].map.gain[c] - gain) < .02 * gain &&
                        std::abs(result.frames[i].map.bias[c] - bias) < .01,
                    "Moving foreground contaminated known camera response on background");
        }
    std::cout << "moving-foreground observations retained=" << measured << " excluded from fit=" << excluded
              << '\n';
}
void training_colour_holdout() {
    SeriesColourEdge edge;
    for (std::size_t i = 0; i < 400; ++i) {
        const auto x = .06 + .85 * double((i * 37) % 397) / 396;
        SeriesColourObservation point;
        point.source_mean.fill(float(x));
        point.target_mean.fill(float(.7 * x + .03));
        point.validation = i % 5 == 0;
        edge.observations.push_back(point);
    }
    for (auto &channel : edge.correspondence_geometry) {
        channel.resize(edge.observations.size());
        for (auto &point : channel) point.predicted_distance = .9;
    }
    const radiometry::FitConfig config;
    const auto before = detail::training_colour_consistency(edge, config);
    for (const auto &proposal : before)
        require(proposal.supported && proposal.training >= 128 && proposal.validation >= 32,
                "Training-only nested colour proposal lacks unchanged support");
    for (auto &point : edge.observations)
        if (point.validation)
            for (auto &value : point.target_mean) value = 1 - value;
    const auto after = detail::training_colour_consistency(edge, config);
    std::array<bool, 3> complete{};
    for (std::size_t c = 0; c < 3; ++c) {
        require(before[c].supported == after[c].supported && before[c].gain == after[c].gain &&
                    before[c].bias == after[c].bias && before[c].training == after[c].training &&
                    before[c].validation == after[c].validation,
                "Final held-out colour selected the training cohort model");
        complete[c] = after[c].supported;
    }
    detail::qualify_native_colour_cohort(edge, complete);
    require(edge.mixed_geometry == std::array<bool, 3>{false, false, false},
            "Training-consistent colour was removed by unresolved appearance");
    for (const auto &point : edge.observations)
        require(point.geometry_channels == 7, "A held-out colour contradiction was hidden by geometry admission");
    std::vector<radiometry::Sample> final_samples;
    for (const auto &point : edge.observations)
        final_samples.push_back({point.source_mean[0], point.target_mean[0], point.validation});
    require(!radiometry::fit_relation(final_samples, config).supported,
            "Final held-out nonlinear/inverted colour contradiction passed calibration");
    auto &displaced = edge.correspondence_geometry[0][1];
    displaced.match_valid = true;
    displaced.symmetric_drift = 3.25;
    detail::qualify_native_colour_cohort(edge, complete);
    require(edge.mixed_geometry[0] && !(edge.observations[1].geometry_channels & 1U),
            "Colour consistency overrode a measured native geometric displacement");
    for (std::size_t k = 0; k < edge.observations.size(); ++k)
        if (k != 1) require(edge.observations[k].geometry_channels == 7,
            "One measured displacement incorrectly discarded unrelated unknown colour observations");
    std::cout << "Nested training-only colour selection: final validation untouched; measured wrong geometry not overridden\n";
}
void mesh_sampling() {
    const Fixture fixture;
    std::vector<ForwardSourceMesh> meshes;
    for(std::size_t f=0;f<fixture.images.size();++f) {
        std::vector<Point2d> vertices;
        for(unsigned y=0;y<3;++y) for(unsigned x=0;x<5;++x)
            vertices.push_back({-.5+64*x+16*double(f),-.5+96*y});
        meshes.emplace_back(256,192,5,3,vertices);
    }
    const auto result=estimate_series_photometry(fixture.images,fixture.geometry,{}, {},meshes);
    require(result.supported && result.sampling_geometry=="mesh_series_poses" && result.source_meshes.size()==5,
            "Whole-source mesh photometry failed known independent camera responses");
    require(series_photometry_geometry_matches(result,fixture.geometry.diagnostic_poses,{},meshes),
            "Measured source mesh context did not match itself");
    require(!series_photometry_geometry_matches(result,fixture.geometry.diagnostic_poses),
            "Mesh colour calibration was reused without its sampling geometry");
    const auto reference=fixture.physical[result.reference];
    for(std::size_t f=0;f<meshes.size();++f) for(unsigned c=0;c<3;++c) {
        const auto gain=exposure[reference]/exposure[f],bias=offset[reference]-gain*offset[f];
        require(std::abs(result.frames[f].map.gain[c]-gain)<.02*gain &&
                std::abs(result.frames[f].map.bias[c]-bias)<.01,"Mesh photometry disagrees with independent response truth");
    }
    auto moved=std::vector<Point2d>(meshes[0].vertices().begin(),meshes[0].vertices().end());
    moved[7].x+=.125;
    meshes[0]=ForwardSourceMesh(256,192,5,3,moved);
    require(!series_photometry_geometry_matches(result,fixture.geometry.diagnostic_poses,{},meshes),
            "A changed mesh silently reused old colour calibration");
}
void capacity() {
    const Fixture base;
    std::vector<RgbImage> images;
    SeriesPipelineResult geometry;
    geometry.geometry_supported = true;
    geometry.initial.graph.accepted = true;
    for (std::size_t i = 0; i < 15; ++i) {
        images.push_back(base.images[i % 5]);
        geometry.initial.frames.push_back({256, 192});
        geometry.diagnostic_poses.push_back(base.geometry.diagnostic_poses[i % 5]);
    }
    for (std::size_t a = 0; a < 15; ++a)
        for (std::size_t b = a + 1; b < 15; ++b) {
            SeriesEdge edge;
            edge.source = a;
            edge.target = b;
            edge.mandatory_pair_gates_passed = true;
            edge.model = Homography{1, 0, 16 * (double(a % 5) - double(b % 5)), 0, 1, 0, 0, 0, 1};
            geometry.initial.edges.push_back(edge);
            geometry.protected_edges.push_back(1);
        }
    const auto result = estimate_series_photometry(images, geometry);
    require(result.supported && result.frames.size() == 15 && result.edges.size() == 105 && result.attempts <= 640000,
            "15-frame capacity/control graph failed or dropped frames");
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc == 3 && (std::string_view(argv[1]) == "deformed_evidence" ||
                          std::string_view(argv[1]) == "correspondence_evidence")) {
            deformed_evidence(argv[2], std::string_view(argv[1]) == "correspondence_evidence");
            return 0;
        }
        require(argc == 2, "Expected series photometry test name");
        const std::string_view name = argv[1];
        if (name == "affine")
            affine();
        else if (name == "reference")
            reference_choice();
        else if (name == "permutation")
            permutation();
        else if (name == "inconsistent")
            inconsistent();
        else if (name == "unknown")
            unknown();
        else if (name == "geometry")
            geometry();
        else if (name == "budget")
            budget();
        else if (name == "invalid")
            invalid();
        else if (name == "oracle")
            oracle();
        else if (name == "sampling")
            sampling();
        else if (name == "direct")
            direct_models();
        else if (name == "capacity")
            capacity();
        else if (name == "coarse")
            coarse();
        else if (name == "channel_clipping")
            channel_clipping();
        else if (name == "information")
            information();
        else if (name == "correspondence_sampling")
            correspondence_sampling();
        else if (name == "correspondence_occlusion")
            correspondence_occlusion();
        else if (name == "correspondence_holdout")
            correspondence_holdout();
        else if (name == "training_colour_holdout")
            training_colour_holdout();
        else if (name == "correspondence_clipping")
            channel_clipping(true);
        else if (name == "deformed_sampling")
            deformed_sampling();
        else if (name == "deformed_permutation")
            deformed_permutation();
        else if (name == "geometry_binding")
            geometry_binding();
        else if(name=="mesh_sampling")
            mesh_sampling();
        else
            throw std::invalid_argument("Unknown series photometry test");
        std::cout << "series_photometry." << name << " passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
