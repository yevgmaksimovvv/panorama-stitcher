#include "panorama/series_composition.hpp"
#include <string_view>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
using namespace panorama;
constexpr std::size_t frames = 5, side = 256, changed = 4;
constexpr std::size_t blue = 2;
double exposure(std::size_t frame) { return 1 - .05 * frame; }

void require(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}
bool holdout(std::size_t x, std::size_t y) { return (x / 32 + y / 32) % 4 == 0; }

// Translating by (+32, -32) preserves the 32-pixel blocks AND their validation
// phase. The split is identical in either edge direction, even if the altered
// frame changes the RGB fingerprint order used to choose the sampling image.
RgbImage crop(std::size_t frame, bool contradict) {
    RgbImage image{side, side, std::vector<std::uint8_t>(3 * side * side)};
    for (std::size_t y = 0; y < side; ++y)
        for (std::size_t x = 0; x < side; ++x) {
            const double u = x + 32 * frame, v = y + 32 * (frames - 1 - frame);
            const double texture = .4 + .12 * std::sin(.23 * u + .05 * v) + .10 * std::cos(.15 * v - .07 * u)
                                 + .08 * std::sin(.11 * u + .31 * v) + .06 * std::cos(.53 * u - .17 * v);
            for (std::size_t c = 0; c < 3; ++c) {
                double value = texture * exposure(frame);
                if (contradict && frame == changed && c == blue && holdout(x, y)) value += .06;
                image.pixels[3 * (y * side + x) + c] = std::uint8_t(std::lround(255 * linear_to_srgb(value)));
            }
        }
    return image;
}

void run(bool contradict) {
    std::vector<RgbImage> images;
    SeriesPipelineResult geometry;
    std::vector<NativeGeometryPair> pairs;
    for (std::size_t f = 0; f < frames; ++f) {
        images.push_back(crop(f, contradict));
        geometry.initial.frames.push_back({side, side});
        const auto shift = 32. * f;
        geometry.diagnostic_poses.push_back({1, 0, shift, 0, 1, -shift, 0, 0, 1});
        for (std::size_t a = 0; a < f; ++a) {
            SeriesEdge edge;
            edge.source = a;
            edge.target = f;
            geometry.initial.edges.push_back(edge);
            geometry.protected_edges.push_back(1);
            pairs.push_back({a, f, true});
        }
    }
    const auto audit = audit_native_image_geometry(images, geometry.diagnostic_poses, pairs);
    require(audit.processing_completed && audit.required_graph_connected && audit.image_alignment_supported &&
                audit.pairs.size() == pairs.size(), "Known translations failed the original-image geometry audit");
    geometry.initial.graph.accepted = audit.required_graph_connected;
    geometry.geometry_supported = audit.image_alignment_supported;
    geometry.status = "audited_known_translations";
    std::cout << "Geometry supported on " << audit.pairs.size() << " required pairs\n";

    const SeriesPhotometryConfig config;
    const auto colour = estimate_series_photometry(images, geometry, config);
    std::cout << "Photometry " << colour.status << '\n';
    require(colour.edges.size() == pairs.size(), "Missing measured colour pairs");
    std::size_t witnesses = 0;
    for (const auto &edge : colour.edges) {
        const bool affected = edge.source == changed || edge.target == changed;
        for (const auto &point : edge.observations) {
            require(point.validation == holdout(point.source.x, point.source.y) &&
                        point.validation == holdout(point.target.x, point.target.y),
                    "Changed region crossed the spatial training split");
        }
        for (std::size_t c = 0; c < 3; ++c) {
            const auto &fit = edge.channels[c];
            const bool conflict = contradict && affected && c == blue;
            require(edge.training_colour_proposals[c].supported && fit.candidate_available &&
                        fit.training >= config.fit.minimum_training && fit.validation >= config.fit.minimum_validation,
                    "Missing training support or outer holdout evidence");
            const double expected = exposure(edge.target) / exposure(edge.source);
            require(std::abs(fit.gain - expected) < .02 * expected,
                    "Training fit did not recover the known exposure ratio");
            if (affected && c == blue) {
                const auto p95 = fit.fitted_source_to_target ? fit.validation_p95_target : fit.validation_p95_source;
                std::cout << edge.source << "->" << edge.target << " blue training=" << fit.training
                          << " validation=" << fit.validation << " p95=" << p95
                          << " limit=" << fit.validation_p95_limit << " reason=" << fit.reason << '\n';
                if (conflict) {
                    require(!fit.supported && edge.critical_conflict && fit.reason == "contradictory_validation_residual" &&
                                p95 > fit.validation_p95_limit, "Missing measured blue holdout contradiction");
                    ++witnesses;
                }
            }
            if (!conflict) require(fit.supported, "Consistent colour relationship was refused");
        }
    }
    SeriesCompositionConfig render;
    render.projection = SeriesProjectionMode::planar;
    render.pixel_support = PixelSupport::complete_pixels;
    const auto result = compose_series(images, geometry, colour, render, {}, {}, &audit);
    std::cout << "Composition " << result.status << " permitted=" << series_panorama_permitted(result) << '\n';
    require(result.native_geometry_checked && result.native_geometry_supported, "Composition lost known geometry");
    if (contradict) {
        require(witnesses == frames - 1 && !colour.supported && colour.status == "refused_photometric_evidence" &&
                    result.status == "refused_series_photometry" && !series_panorama_permitted(result) &&
                    result.panorama.pixels.empty(), "Contradictory colour did not block publication at photometry");
    } else {
        require(colour.supported && series_panorama_permitted(result) && !renderable_series_panorama(result).pixels.empty(),
                "Consistent colour did not pass the same publication gate");
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        require(argc == 2, "Expected consistent or contradiction");
        const std::string_view mode = argv[1];
        require(mode == "consistent" || mode == "contradiction", "Invalid holdout mode");
        run(mode == "contradiction");
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
