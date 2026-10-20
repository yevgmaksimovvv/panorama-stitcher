#include "panorama/series_photometry.hpp"
#include "reference_series_photometry.hpp"
#include <algorithm>
#include <cmath>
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
struct Fixture {
    std::vector<RgbImage> images;
    SeriesPipelineResult geometry;
    std::vector<std::size_t> physical;
    explicit Fixture(std::vector<std::size_t> permutation = {0, 1, 2, 3, 4}) : physical(std::move(permutation)) {
        geometry.geometry_supported = true;
        geometry.initial.graph.accepted = true;
        for (auto frame : physical) {
            RgbImage image{256, 192, std::vector<std::uint8_t>(3 * 256 * 192)};
            for (std::size_t y = 0; y < image.height; ++y)
                for (std::size_t x = 0; x < image.width; ++x)
                    for (std::size_t channel = 0; channel < 3; ++channel) {
                        const double world = double(x) + 16 * frame;
                        const double radiance = .4 + .12 * std::sin(.13 * world + .17 * y + .3 * channel) +
                                                .1 * std::cos(.09 * world - .11 * y) +
                                                .04 * std::sin(.23 * world + .29 * y);
                        const double value = exposure[frame] * radiance + offset[frame];
                        image.pixels[3 * (y * image.width + x) + channel] =
                            std::uint8_t(std::lround(255 * linear_to_srgb(value)));
                    }
            images.push_back(std::move(image));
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
    require(!result.supported && std::any_of(result.edges.begin(), result.edges.end(),
                                             [](const auto &edge) { return edge.critical_conflict; }),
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
void channel_clipping() {
    Fixture input;
    for (std::size_t i = 0; i < 5; ++i) {
        input.images[i] = input.images[0];
        input.geometry.diagnostic_poses[i] = identity_homography;
    }
    for (auto &edge : input.geometry.initial.edges)
        edge.model = identity_homography;
    const auto baseline = estimate_series_photometry(input.images, input.geometry);
    require(baseline.supported, "Unclipped identity colour fixture failed");
    const auto blue_training = baseline.edges[0].channels[2].training;
    const auto blue_validation = baseline.edges[0].channels[2].validation;
    for (std::size_t y = 0; y < 48; ++y)
        for (std::size_t x = 0; x < 256; ++x)
            input.images[4].pixels[3 * (y * 256 + x)] = 255;
    const auto changed = estimate_series_photometry(input.images, input.geometry);
    for (const auto &edge : changed.edges)
        if (edge.source == 4 || edge.target == 4)
            require(edge.channels[2].supported && edge.channels[2].training == blue_training &&
                        edge.channels[2].validation == blue_validation &&
                        edge.channels[0].training < edge.channels[2].training,
                    "Red clipping erased independently valid blue observations");
    SeriesPhotometryConfig legacy_config;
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
                if (!p.validation && (p.valid_channels & (1U << c))) {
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
        else
            throw std::invalid_argument("Unknown series photometry test");
        std::cout << "series_photometry." << name << " passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
