#include "json_root_flag.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/filters.hpp"
#include "panorama/framing.hpp"
#include "panorama/series_composition.hpp"
#include "panorama/series_composition_visualization.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace panorama;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
    bool refused = false;
    try {
        f();
    } catch (const std::exception &) {
        refused = true;
    }
    require(refused, "Invalid/refused series composition was published");
}
std::uint64_t key(const RgbImage &image) {
    std::uint64_t v = 14695981039346656037ULL;
    for (auto extent : {image.width, image.height})
        for (int b = 0; b < 8; ++b) {
            v ^= std::uint8_t(std::uint64_t(extent) >> (8 * b));
            v *= 1099511628211ULL;
        }
    for (auto byte : image.pixels) {
        v ^= byte;
        v *= 1099511628211ULL;
    }
    return v;
}
std::uint8_t code(std::size_t x, std::size_t y, std::size_t c) {
    return std::uint8_t(35 + ((3 * x + 5 * y + 17 * c + (x / 13) * 31 + (y / 11) * 23) % 175));
}
struct Fixture {
    std::vector<RgbImage> images;
    SeriesPipelineResult geometry;
    SeriesPhotometry colour;
};
Fixture fixture(bool holes = false) {
    Fixture f;
    const std::vector<std::pair<std::size_t, std::size_t>> positions =
        holes
            ? std::vector<std::pair<std::size_t, std::size_t>>{{0, 0}, {64, 0}, {128, 0}, {0, 64}, {128, 64}}
            : std::vector<std::pair<std::size_t, std::size_t>>{{0, 0}, {32, 0}, {64, 0}, {96, 0}, {128, 0}};
    const std::size_t width = holes ? 72 : 96, height = holes ? 72 : 80;
    for (const auto [x0, y0] : positions) {
        RgbImage image{width, height, std::vector<std::uint8_t>(3 * width * height)};
        for (std::size_t y = 0; y < height; ++y)
            for (std::size_t x = 0; x < width; ++x)
                for (std::size_t c = 0; c < 3; ++c)
                    image.pixels[3 * (y * width + x) + c] = code(x + x0, y + y0, c);
        auto pose = identity_homography;
        pose[2] = double(x0);
        pose[5] = double(y0);
        f.geometry.diagnostic_poses.push_back(pose);
        f.images.push_back(std::move(image));
        SeriesColourFrame frame;
        frame.native_measured = true;
        frame.measurements = 1000;
        frame.canonical_quantization_sigma = .001;
        frame.matched_information_penalty = 1;
        frame.stable_key = key(f.images.back());
        f.colour.frames.push_back(frame);
    }
    f.geometry.geometry_supported = true;
    f.colour.supported = true;
    f.colour.reference = 0;
    return f;
}
SeriesCompositionConfig configuration() {
    SeriesCompositionConfig c;
    c.quality_aware = false;
    c.maximum_rounds = 8;
    return c;
}
void review_contract() {
    auto f = fixture();
    auto config = configuration();
    f.colour.supported = false;
    f.colour.reasons = {"controlled_unsupported_colour"};
    f.colour.attempts = 100;
    for (auto &frame : f.colour.frames) {
        frame.map.gain = {8, 9, 10};
        frame.map.bias = {-3, -2, -1};
        frame.canonical_quantization_sigma = -1;
        frame.matched_information_penalty = -1;
    }
    require(!compose_series(f.images, f.geometry, f.colour, config).completed,
            "Default series compositor bypassed unsupported colour");
    config.colour_policy = SeriesColourPolicy::original_colours_for_review;
    const auto r = compose_series(f.images, f.geometry, f.colour, config);
    require(r.completed && r.seam_supported && r.original_colours_for_review && !f.colour.supported,
            "Qualified series rendering forged strict colour acceptance");
    rejects([&] { (void)renderable_series_panorama(r); });
    for (std::size_t p = 0; p < r.source_index.size(); ++p)
        if (r.source_index[p] != 255)
            for (std::size_t c = 0; c < 3; ++c)
                require(r.panorama.pixels[3 * p + c] == code(std::size_t(r.origin_x) + p % r.panorama.width,
                                                             std::size_t(r.origin_y) + p / r.panorama.width,
                                                             c),
                        "Series review applied unsupported affine maps to original pixels");
    for (const auto &frame : f.colour.frames)
        require(frame.canonical_quantization_sigma == -1 && frame.matched_information_penalty == -1,
                "Unknown colour/quality evidence was replaced by perfect measurements");
    f.geometry.geometry_supported = false;
    require(!compose_series(f.images, f.geometry, f.colour, config).completed,
            "Risk review bypassed the hard series geometry refusal");
}
void deformation() {
    const auto f = fixture();
    auto config = configuration();
    config.feather_radius = 0;
    std::vector<std::optional<LocalDeformation>> fields(f.images.size());
    const std::array<LocalDisplacement, 1> observation{{{{.12, .5}, {.003, 0}}}};
    const auto fit = fit_local_deformation(observation, .08);
    require(fit.available, "Controlled local source warp lost injectivity");
    fields[0] = fit.proposed;
    rejects([&] { (void)compose_series(f.images, f.geometry, f.colour, config, fields); });
    config.colour_policy = SeriesColourPolicy::original_colours_for_review;
    auto photo = f.colour;
    photo.attempts = 100;
    const auto r = compose_series(f.images, f.geometry, photo, config, fields);
    std::cout << "deformed original control: " << r.status << " completed=" << r.completed
              << " safe=" << r.seam_supported << " covered=" << r.covered_pixels
              << " blends=" << r.blends.size() << " conflicts=" << r.conflicting_seam_edges
              << " unknown=" << r.unknown_seam_edges << '\n';
    require(r.completed && r.seam_supported && r.original_colours_for_review && r.blends.empty() &&
                r.covered_pixels == 224 * 80 && r.source_deformations.size() == f.images.size(),
            "Local original-source rendering lost its complete union or unchanged hard seam gates");
    rejects([&] { (void)renderable_series_panorama(r); });
    std::size_t moved = 0, checked = 0;
    const double coefficient = .003 / 1.0001;
    for (std::size_t p = 0; p < r.source_index.size(); ++p) {
        const auto source = r.source_index[p];
        if (source == 255)
            continue;
        const auto &image = f.images[source];
        double sx = double(r.origin_x) + p % r.panorama.width - 32 * source;
        double sy = double(r.origin_y) + p / r.panorama.width;
        if (source == 0) {
            const auto qx = (sx + .5) / image.width, qy = (sy + .5) / image.height;
            // Independent scalar bisection: x = q - coefficient*phi(x).
            // This does not call the production field evaluator or inverse.
            double left = 0, right = 1;
            for (std::size_t iteration = 0; iteration < 70; ++iteration) {
                const auto t = (left + right) / 2;
                const auto radius = std::hypot(qx - coefficient * t - .12, qy - .5) / .08;
                const auto value = radius >= 1 ? 0 : std::pow(1 - radius, 4) * (1 + 4 * radius);
                if (t > value)
                    right = t;
                else
                    left = t;
            }
            const auto original = (qx - coefficient * (left + right) / 2) * image.width - .5;
            moved += std::abs(original - sx) > 1e-4;
            sx = original;
        }
        sx = std::clamp(sx, 0., double(image.width - 1));
        sy = std::clamp(sy, 0., double(image.height - 1));
        const auto x = std::size_t(sx), y = std::size_t(sy);
        for (std::size_t c = 0; c < 3; ++c) {
            double expected = 0;
            for (std::size_t dy = 0; dy < 2; ++dy)
                for (std::size_t dx = 0; dx < 2; ++dx) {
                    const auto code = image.pixels[3 * (std::min(y + dy, image.height - 1) * image.width +
                                                        std::min(x + dx, image.width - 1)) +
                                                   c] /
                                      255.;
                    const auto linear = code <= .04045 ? code / 12.92 : std::pow((code + .055) / 1.055, 2.4);
                    expected += (dx ? sx - x : 1 - (sx - x)) * (dy ? sy - y : 1 - (sy - y)) * linear;
                }
            require(std::abs(expected - r.linear_rgb[p][c]) < 3e-7,
                    "Deformed master differs from independent inverse/bilinear/original-code oracle");
            ++checked;
        }
    }
    require(moved > 20 && checked == 3 * r.covered_pixels,
            "Deformation test never exercised uniquely owned warped original pixels");
}
void coverage_gap_render() {
    auto f = fixture();
    for (std::size_t s = 0; s < f.images.size(); ++s) {
        std::fill(f.images[s].pixels.begin(), f.images[s].pixels.end(), std::uint8_t(24 + 45 * s));
        f.colour.frames[s].stable_key = key(f.images[s]);
        f.geometry.diagnostic_poses[s][2] = 96.2 * s;
    }
    f.colour.supported = false;
    f.colour.attempts = 100;
    f.colour.reasons = {"controlled_unconfirmed_colour"};
    SeriesCompositionConfig c;
    c.colour_policy = SeriesColourPolicy::original_colours_for_review;
    c.pixel_support = PixelSupport::complete_pixels;
    c.feather_radius = 0;
    const auto binary = compose_series(f.images, f.geometry, f.colour, c);
    require(!binary.seam_supported, "Continuous gap control did not actually lack a native joined gradient");
    c.prove_coverage_gaps = true;
    const auto gap = compose_series(f.images, f.geometry, f.colour, c);
    require(gap.completed && gap.seam_supported && !gap.coverage_gaps.empty() &&
                gap.covered_pixels == binary.covered_pixels && gap.overlap_pixels == binary.overlap_pixels &&
                gap.unknown_seam_edges == 0,
            "Proved outside-coverage intervals deleted observed pixels or became failed certified joins");
    for (const auto &g : gap.coverage_gaps)
        require(g.proof.proved && g.proof.end > g.proof.begin && g.proof.sources.size() == 5 &&
                    (gap.review_risk[g.first] & 64) && (gap.review_risk[g.second] & 64),
                "Coverage discontinuity omitted its complete interval proof or risk flag");
    for (std::size_t p = 0; p < gap.source_index.size(); ++p)
        if (gap.source_index[p] != 255)
            require(gap.linear_rgb[p] == binary.linear_rgb[p],
                    "Coverage classification altered original source RGB");
    for (std::size_t s = 0; s < 5; ++s)
        f.geometry.diagnostic_poses[s][2] = 95.2 * s;
    const auto overlap = compose_series(f.images, f.geometry, f.colour, c);
    require(!overlap.seam_supported && overlap.coverage_gaps.empty(),
            "Bad co-observed colour was relabelled as absent data");
}
void convex_handoff_render() {
    auto f = fixture();
    f.images.clear();
    f.geometry.diagnostic_poses.clear();
    const std::array<unsigned, 5> positions{0, 32, 47, 80, 112};
    for (std::size_t s = 0; s < 5; ++s) {
        f.images.push_back({16, 16, std::vector<std::uint8_t>(16 * 16 * 3, s == 1 ? 0 : s == 2 ? 96 : 24)});
        auto h = identity_homography;
        h[2] = positions[s];
        f.geometry.diagnostic_poses.push_back(h);
        f.colour.frames[s].stable_key = key(f.images.back());
    }
    f.colour.supported = false;
    f.colour.attempts = 100;
    f.colour.reasons = {"controlled_unconfirmed_colour"};
    SeriesCompositionConfig c;
    c.colour_policy = SeriesColourPolicy::original_colours_for_review;
    c.feather_radius = 0;
    c.coarse_step = 4;
    const auto binary = compose_series(f.images, f.geometry, f.colour, c);
    require(binary.completed && !binary.seam_supported,
            "Convex positive control did not actually defeat pure-source labels");
    c.convex_handoff_repair = true;
    c.maximum_convex_handoffs = 8;
    const auto limited = compose_series(f.images, f.geometry, f.colour, c);
    require(!limited.seam_supported && limited.convex_handoffs.size() == 8,
            "Work exhaustion became successful quality certification");
    c.maximum_convex_handoffs = 128;
    const auto mixed = compose_series(f.images, f.geometry, f.colour, c);
    std::cerr << "convex control status=" << mixed.status << " supported=" << mixed.seam_supported
              << " handoffs=" << mixed.convex_handoffs.size() << " conflicts=" << mixed.conflicting_seam_edges
              << " unknown=" << mixed.unknown_seam_edges << " coverage=" << mixed.covered_pixels
              << " binary coverage=" << binary.covered_pixels << " maximum=" << mixed.maximum_seam_excess
              << '\n';
    require(mixed.completed && mixed.seam_supported && mixed.convex_handoffs.size() == 16 &&
                mixed.conflicting_seam_edges == 0 && mixed.unknown_seam_edges == 0 &&
                mixed.maximum_seam_excess <= .06 && mixed.covered_pixels == binary.covered_pixels &&
                mixed.overlap_pixels == binary.overlap_pixels,
            "Measured convex handoff failed or changed original observation coverage");
    std::size_t unique = 0;
    const auto light = float(srgb_to_linear(96. / 255));
    for (std::size_t p = 0; p < mixed.source_index.size(); ++p) {
        const auto x = mixed.origin_x + static_cast<long long>(p % mixed.panorama.width);
        if (mixed.source_index[p] == 255)
            continue;
        if (x == 47)
            continue;
        const auto expected = x >= 32 && x < 47   ? 0.f
                              : x > 47 && x <= 62 ? light
                                                  : float(srgb_to_linear(24. / 255));
        for (auto v : mixed.linear_rgb[p])
            require(v == expected, "Convex repair altered a unique or original-reference pixel");
        ++unique;
    }
    require(unique > 100, "Convex original-pixel retention check was vacuous");
    for (const auto &row : mixed.convex_handoffs) {
        require(row.weights[1] > 0 && row.weights[2] > 0 && row.weights[0] == 0 && row.weights[3] == 0 &&
                    row.weights[4] == 0,
                "Convex handoff borrowed an unobserving/reference source");
        for (auto v : mixed.linear_rgb[row.pixel])
            require(v == float(double(row.weights[2]) * light),
                    "Convex float master disagrees with original-source weights");
    }
    f.images[2].pixels.assign(16 * 16 * 3, 224);
    f.colour.frames[2].stable_key = key(f.images[2]);
    const auto impossible = compose_series(f.images, f.geometry, f.colour, c);
    require(!impossible.seam_supported, "Convex fallback hid a truly infeasible colour jump");
    c.feather_radius = 2;
    rejects([&] { (void)compose_series(f.images, f.geometry, f.colour, c); });
}
void subpixel_bridge_render() {
    auto f = fixture();
    for (std::size_t source = 0; source < f.images.size(); ++source) {
        std::fill(f.images[source].pixels.begin(), f.images[source].pixels.end(), 120);
        f.colour.frames[source].stable_key = key(f.images[source]);
        auto &h = f.geometry.diagnostic_poses[source];
        h[0] = 94.6 / 95.;
        h[2] = 94.4 * source;
    }
    auto config = configuration();
    config.feather_radius = 0;
    const auto unmeasured = compose_series(f.images, f.geometry, f.colour, config);
    require(unmeasured.completed && !unmeasured.seam_supported && unmeasured.unknown_seam_edges > 0,
            "Subpixel bridge fixture already had full-pixel native transition evidence");
    config.subpixel_bridge_evidence = true;
    const auto observed = compose_series(f.images, f.geometry, f.colour, config);
    require(observed.completed && observed.seam_supported && !observed.subpixel_seams.empty() &&
                !observed.unknown_seam_edges && !observed.conflicting_seam_edges,
            "Real shared subpixel observations failed unchanged seam acceptance");
    for (const auto &s : observed.subpixel_seams)
        require(s.observation.observed && s.observation.excess <= .06 && s.observation.queries <= 63,
                "Subpixel seam escaped original edge-excess or observation-budget bounds");
    auto mismatch = f;
    std::fill(mismatch.images[1].pixels.begin(), mismatch.images[1].pixels.end(), 200);
    mismatch.colour.frames[1].stable_key = key(mismatch.images[1]);
    const auto bad = compose_series(mismatch.images, mismatch.geometry, mismatch.colour, config);
    require(bad.completed && !bad.seam_supported && bad.conflicting_seam_edges > 0,
            "Subpixel observation bypassed the unchanged colour-discontinuity limit");
    auto gap = f;
    for (std::size_t source = 0; source < gap.images.size(); ++source)
        gap.geometry.diagnostic_poses[source][2] = 94.9 * source;
    const auto missing = compose_series(gap.images, gap.geometry, gap.colour, config);
    require(missing.completed && !missing.seam_supported && missing.unknown_seam_edges > 0,
            "Identical colours hid a genuinely unobserved gap between original footprints");
}
void pixel_cells() {
    const auto f0 = fixture();
    auto f = f0;
    for (auto &h : f.geometry.diagnostic_poses)
        h[2] += .3;
    auto config = configuration();
    config.feather_radius = 0;
    const auto centres = compose_series(f.images, f.geometry, f.colour, config);
    config.pixel_support = PixelSupport::complete_pixels;
    const auto cells = compose_series(f.images, f.geometry, f.colour, config);
    require(centres.seam_supported && cells.seam_supported && cells.covered_pixels == 224 * 80 &&
                centres.covered_pixels == 223 * 80 && cells.pixel_support == PixelSupport::complete_pixels,
            "Full pixel-domain reconstruction erased an acquired border cell or changed centre coordinates");
    std::size_t border = 0;
    for (std::size_t p = 0; p < cells.source_index.size(); ++p) {
        const auto worldx = cells.origin_x + static_cast<long long>(p % cells.panorama.width);
        const auto worldy = cells.origin_y + static_cast<long long>(p / cells.panorama.width);
        if (worldx == 0 && worldy >= 0 && worldy < 80) {
            require(cells.source_index[p] == 0, "Half-pixel border acquired a fabricated or wrong source");
            for (std::size_t c = 0; c < 3; ++c)
                require(cells.panorama.pixels[3 * p + c] ==
                            f.images[0].pixels[3 * std::size_t(worldy) * 96 + c],
                        "Acquired border-cell reconstruction differs from the original edge pixel");
            ++border;
        }
    }
    require(border == 80, "Border-cell test failed to examine the complete original edge column");
    require(inside_pixel_support(96, 80, -.5, 0, PixelSupport::complete_pixels) &&
                !inside_pixel_support(96, 80, 95.5, 0, PixelSupport::complete_pixels) &&
                !inside_pixel_support(96, 80, -.5001, 0, PixelSupport::complete_pixels) &&
                !inside_pixel_support(96, 80, -.1, 0, PixelSupport::sample_centres),
            "Full-pixel support silently expanded beyond the acquired image extent");
    const auto bounds = deformed_series_surface_bounds({96, 80}, identity_homography, {}, nullptr, 8000000,
                                                       PixelSupport::complete_pixels);
    require(bounds && std::abs(bounds->min_x + .5) < 1e-12 && std::abs(bounds->max_x - 95.5) < 1e-12 &&
                std::abs(bounds->min_y + .5) < 1e-12 && std::abs(bounds->max_y - 79.5) < 1e-12,
            "Projected pixel-cell bounds do not contain exactly the full source image area");
}
void check_provenance(const Fixture &f, const SeriesComposition &r) {
    require(r.completed && r.source_index.size() == r.panorama.width * r.panorama.height,
            "Missing composition provenance");
    const auto reference_pixel = [&](std::size_t p) {
        const double x = double(r.origin_x) + p % r.panorama.width,
                     y = double(r.origin_y) + p / r.panorama.width;
        if (r.surface.kind == SeriesSurfaceKind::planar)
            return Point2d{x, y};
        const auto a = (x - r.surface.principal.x) / r.surface.focal;
        return Point2d{r.surface.focal * std::tan(a) + r.surface.principal.x,
                       (y - r.surface.principal.y) / std::cos(a) + r.surface.principal.y};
    };
    for (std::size_t p = 0; p < r.source_index.size(); ++p) {
        const bool observed = r.coverage.pixels[3 * p] != 0;
        if (!observed) {
            require(r.source_index[p] == 255 && r.panorama.pixels[3 * p] == 0 &&
                        r.panorama.pixels[3 * p + 1] == 0 && r.panorama.pixels[3 * p + 2] == 0,
                    "Unobserved hole was filled or assigned a fake source");
            continue;
        }
        const auto source = r.source_index[p];
        require(source < f.images.size(), "Invalid original source slot");
        const auto inverse = invert_homography(f.geometry.diagnostic_poses[source]);
        const auto world = reference_pixel(p);
        const auto point = project(*inverse, world);
        require(point && point->x >= 0 && point->y >= 0 && point->x <= f.images[source].width - 1 &&
                    point->y <= f.images[source].height - 1,
                "Selected source is not originally observed");
        for (std::size_t c = 0; c < 3; ++c) {
            int expected = 0;
            if (r.surface.kind == SeriesSurfaceKind::planar)
                expected = code(std::size_t(r.origin_x) + p % r.panorama.width,
                                std::size_t(r.origin_y) + p / r.panorama.width, c);
            else {
                require(world.x >= -1e-8 && world.y >= -1e-8,
                        "Cylinder invented scene outside original union");
                const auto xx = std::max(0., world.x), yy = std::max(0., world.y), u = xx - std::floor(xx),
                           v = yy - std::floor(yy);
                const auto ix = std::size_t(std::floor(xx)), iy = std::size_t(std::floor(yy));
                double linear = 0;
                for (std::size_t dy = 0; dy < 2; ++dy)
                    for (std::size_t dx = 0; dx < 2; ++dx) {
                        const auto encoded = code(ix + dx, iy + dy, c) / 255.;
                        const auto raw =
                            encoded <= .04045 ? encoded / 12.92 : std::pow((encoded + .055) / 1.055, 2.4);
                        linear += (dx ? u : 1 - u) * (dy ? v : 1 - v) * raw;
                    }
                expected = int(std::lround(
                    255 * (linear <= .0031308 ? 12.92 * linear : 1.055 * std::pow(linear, 1 / 2.4) - .055)));
            }
            require(std::abs(int(r.panorama.pixels[3 * p + c]) - expected) <= 1,
                    "Stitched original scene differs from independent world-coordinate RGB oracle");
        }
    }
    for (const auto &blend : r.blends) {
        require(blend.pixel < r.source_index.size() && r.source_index[blend.pixel] != 255,
                "Blend filled an unobserved pixel");
        double sum = 0;
        for (std::size_t source = 0; source < 15; ++source) {
            require(std::isfinite(blend.weights[source]) && blend.weights[source] >= 0,
                    "Invalid original-source blend weight");
            sum += blend.weights[source];
            if (source >= f.images.size())
                require(blend.weights[source] == 0, "Blend refers to a nonexistent frame");
            else if (blend.weights[source] > 0) {
                const auto inverse = invert_homography(f.geometry.diagnostic_poses[source]);
                const auto point = project(*inverse, reference_pixel(blend.pixel));
                require(point && point->x >= 0 && point->y >= 0 && point->x <= f.images[source].width - 1 &&
                            point->y <= f.images[source].height - 1,
                        "A feather contributor is outside its original observation footprint");
            }
        }
        require(std::abs(sum - 1) < 1e-6, "Blend weights do not preserve observed radiance mass");
    }
}
void reconstruction() {
    const auto f = fixture();
    const auto r = compose_series(f.images, f.geometry, f.colour, configuration());
    std::cout << r.status << " seams=" << r.seam_edges << " conflicts=" << r.conflicting_seam_edges
              << " unknown=" << r.unknown_seam_edges << '\n';
    require(r.completed && r.seam_supported && r.graph_converged && r.panorama.width == 224 &&
                r.panorama.height == 80,
            "Five-frame original-pixel panorama failed");
    require(r.covered_pixels == 224 * 80 && r.overlap_pixels > 0 && r.refine_nodes <= 200000 &&
                r.coarse_nodes > 0,
            "Full union coverage or bounded seam stages are wrong");
    check_provenance(f, r);
    require(&renderable_series_panorama(r) == &r.panorama, "Supported panorama accessor changed data");
}
void holes() {
    const auto f = fixture(true);
    const auto r = compose_series(f.images, f.geometry, f.colour, configuration());
    std::cout << r.status << " covered=" << r.covered_pixels << '\n';
    require(r.completed && r.seam_supported && r.panorama.width == 200 && r.panorama.height == 136 &&
                r.covered_pixels == 200 * 136 - 56 * 64,
            "Observed union was cropped, expanded or hole-filled");
    check_provenance(f, r);
}
void permutation() {
    auto f = fixture();
    const auto first = compose_series(f.images, f.geometry, f.colour, configuration());
    auto reordered = f;
    constexpr std::array<std::size_t, 5> order{4, 1, 3, 0, 2};
    for (std::size_t i = 0; i < 5; ++i) {
        reordered.images[i] = f.images[order[i]];
        reordered.geometry.diagnostic_poses[i] = f.geometry.diagnostic_poses[order[i]];
        reordered.colour.frames[i] = f.colour.frames[order[i]];
        if (order[i] == f.colour.reference)
            reordered.colour.reference = i;
    }
    const auto second =
        compose_series(reordered.images, reordered.geometry, reordered.colour, configuration());
    require(first.seam_supported && second.seam_supported &&
                first.panorama.pixels == second.panorama.pixels &&
                first.source_map.pixels == second.source_map.pixels,
            "Input permutation changed physical panorama or canonical source colours");
    for (std::size_t p = 0; p < first.source_index.size(); ++p)
        if (first.source_index[p] != 255)
            require(order[second.source_index[p]] == first.source_index[p],
                    "Permutation provenance no longer identifies original RGB");
}
void refusal() {
    auto f = fixture();
    f.geometry.geometry_supported = false;
    auto r = compose_series(f.images, f.geometry, f.colour, configuration());
    require(!r.completed && !r.seam_supported && r.panorama.pixels.empty(), "Refused geometry was rendered");
    rejects([&] { renderable_series_panorama(r); });
    f.geometry.geometry_supported = true;
    f.colour.supported = false;
    r = compose_series(f.images, f.geometry, f.colour, configuration());
    require(!r.completed, "Refused photometry was rendered");
    f.colour.supported = true;
    f.colour.sampling_geometry = "direct_pairs";
    r = compose_series(f.images, f.geometry, f.colour, configuration());
    require(!r.completed, "Noncanvas photometry silently substituted");
}
void contradiction() {
    auto f = fixture();
    for (std::size_t source = 0; source < f.images.size(); ++source) {
        for (std::size_t p = 0; p < f.images[source].pixels.size() / 3; ++p) {
            f.images[source].pixels[3 * p] = source ? 40 : 210;
            f.images[source].pixels[3 * p + 1] = 50;
            f.images[source].pixels[3 * p + 2] = source ? 210 : 40;
        }
        f.colour.frames[source].stable_key = key(f.images[source]);
    }
    const auto r = compose_series(f.images, f.geometry, f.colour, configuration());
    require(r.completed && !r.seam_supported, "Unavoidable contradictory colour cut was certified");
    rejects([&] { renderable_series_panorama(r); });
}
void budget() {
    const auto f = fixture();
    auto c = configuration();
    c.maximum_refine_nodes = 1;
    auto r = compose_series(f.images, f.geometry, f.colour, c);
    require(!r.seam_supported, "Full-resolution node budget silently bypassed");
    c = configuration();
    c.maximum_cached_pixels = 1;
    r = compose_series(f.images, f.geometry, f.colour, c);
    require(!r.completed, "Sample cache budget silently bypassed");
    c = configuration();
    c.maximum_canvas_pixels = 10;
    r = compose_series(f.images, f.geometry, f.colour, c);
    require(!r.completed, "Full footprint cropped to fit canvas budget");
}
void invalid() {
    auto f = fixture();
    f.images[0].pixels[0] ^= 1;
    rejects([&] { compose_series(f.images, f.geometry, f.colour, configuration()); });
    auto c = configuration();
    c.source_quality_mode = static_cast<SeriesSourceQualityMode>(99);
    rejects([&] { validate_series_composition_config(c); });
    c = configuration();
    c.feather_radius = 5;
    rejects([&] { validate_series_composition_config(c); });
    c = configuration();
    c.information_strength = std::numeric_limits<double>::infinity();
    rejects([&] { validate_series_composition_config(c); });
    c = configuration();
    c.radiometric_feather_radius = 65;
    rejects([&] { validate_series_composition_config(c); });
    auto missing = fixture();
    missing.colour.frames[0].matched_information_penalty = -1;
    rejects([&] { compose_series(missing.images, missing.geometry, missing.colour, configuration()); });
    c = configuration();
    c.conflict_threshold = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { validate_series_composition_config(c); });
    c = configuration();
    c.refine_tile_size = 0;
    rejects([&] { validate_series_composition_config(c); });
    c = configuration();
    c.maximum_refine_sweeps = 9;
    rejects([&] { validate_series_composition_config(c); });
    c = configuration();
    c.maximum_refine_work_nodes = 0;
    rejects([&] { validate_series_composition_config(c); });
}
void tiled() {
    const auto f = fixture();
    auto c = configuration();
    c.maximum_refine_nodes = 512;
    c.refine_tile_size = 16;
    c.refine_radius = 2;
    c.maximum_refine_sweeps = 8;
    const auto r = compose_series(f.images, f.geometry, f.colour, c);
    std::cout << r.status << " band=" << r.refine_band_nodes << " cut=" << r.refine_nodes
              << " work=" << r.refine_work_nodes << " sweeps=" << r.refine_sweeps << '\n';
    require(r.completed && r.seam_supported && r.graph_converged && r.tiled_refinement,
            "Bounded tiled refinement did not finish the entire original-resolution band");
    require(r.refine_nodes <= c.maximum_refine_nodes && r.refine_band_nodes > r.refine_nodes &&
                r.refine_work_nodes >= r.refine_band_nodes && r.refine_cuts > 1 && r.refine_sweeps > 0,
            "Tiled refinement concealed skipped pixels or an oversized individual cut");
    require(r.final_energy <= r.coarse_energy + 1e-8 * std::max(1., r.coarse_energy),
            "Fixed-boundary tile cuts increased the unchanged complete objective");
    check_provenance(f, r);
    c.maximum_refine_work_nodes = 1;
    const auto refused = compose_series(f.images, f.geometry, f.colour, c);
    require(!refused.seam_supported && !refused.graph_converged &&
                refused.status == "refused_tiled_seam_work_budget",
            "Tiled work exhaustion was silently certified as convergence");
    rejects([&] { renderable_series_panorama(refused); });
}
void adaptive() {
    auto f = fixture();
    for (std::size_t source = 0; source < f.images.size(); ++source) {
        auto &image = f.images[source];
        for (std::size_t y = 0; y < image.height; ++y)
            for (std::size_t x = 0; x < image.width; ++x) {
                const auto world = x + 32 * source;
                const auto value = std::uint8_t(!source || world == 65 || world == 66 ? 50 : 150);
                for (std::size_t c = 0; c < 3; ++c)
                    image.pixels[3 * (y * image.width + x) + c] = value;
            }
        f.colour.frames[source].stable_key = key(image);
    }
    auto c = configuration();
    c.feather_radius = 0;
    const auto r = compose_series(f.images, f.geometry, f.colour, c);
    std::cout << r.status << " atlas splits=" << r.atlas_resolution_refinements << " nodes=" << r.coarse_nodes
              << '\n';
    require(r.seam_supported && r.atlas_resolution_refinements > 0 && r.atlas_source_order.size() == 5,
            "A native feasible corridor hidden inside a coarse cell was discarded");
    require(r.covered_pixels == 224 * 80 && !r.conflicting_seam_edges && !r.unknown_seam_edges,
            "Adaptive splitting dropped observations or softened forbidden transitions");
    for (std::size_t p = 0; p < r.source_index.size(); ++p) {
        const auto expected = p % 224 <= 66 ? 50 : 150;
        for (std::size_t channel = 0; channel < 3; ++channel)
            require(r.panorama.pixels[3 * p + channel] == expected,
                    "Adaptive cut escaped the unique native safe corridor");
    }
}
void colour_contrast() {
    auto f = fixture();
    for (std::size_t source = 0; source < f.images.size(); ++source) {
        auto &image = f.images[source];
        for (std::size_t y = 0; y < image.height; ++y)
            for (std::size_t x = 0; x < image.width; ++x) {
                image.pixels[3 * (y * image.width + x)] = (x % 2) ? 200 : 50;
                image.pixels[3 * (y * image.width + x) + 1] = source ? 150 : 40;
                image.pixels[3 * (y * image.width + x) + 2] = 60;
            }
        f.colour.frames[source].stable_key = key(image);
    }
    const auto r = compose_series(f.images, f.geometry, f.colour, configuration());
    require(!r.seam_supported, "A real red edge concealed an artificial green seam");
    rejects([&] { renderable_series_panorama(r); });
}
void low_frequency() {
    auto f = fixture();
    for (std::size_t source = 0; source < f.images.size(); ++source) {
        auto &image = f.images[source];
        std::fill(image.pixels.begin(), image.pixels.end(), std::uint8_t(80 + 12 * source));
        f.colour.frames[source].stable_key = key(image);
    }
    auto c = configuration();
    c.quality_aware = true;
    const auto wide = compose_series(f.images, f.geometry, f.colour, c);
    require(wide.seam_supported && wide.low_frequency_blended_pixels > 0 && !wide.blends.empty(),
            "Measured flat areas did not exercise broad radiometric feathering");
    c.radiometric_feather_radius = 0;
    const auto narrow = compose_series(f.images, f.geometry, f.colour, c);
    require(narrow.seam_supported && !narrow.low_frequency_blended_pixels,
            "Radiometric feather ablation was not isolated");
    const auto maximum_jump = [](const SeriesComposition &r) {
        double maximum = 0;
        const auto y = r.panorama.height / 2;
        for (std::size_t x = 1; x < r.panorama.width; ++x) {
            const auto a = srgb_to_linear(r.panorama.pixels[3 * (y * r.panorama.width + x - 1)] / 255.);
            const auto b = srgb_to_linear(r.panorama.pixels[3 * (y * r.panorama.width + x)] / 255.);
            maximum = std::max(maximum, std::abs(a - b));
        }
        return maximum;
    };
    std::cout << "flat-field maximum step " << maximum_jump(wide) << '/' << maximum_jump(narrow) << '\n';
    require(maximum_jump(wide) < .6 * maximum_jump(narrow),
            "Broad blend retained the flat-field exposure step");
    require(wide.maximum_rendered_excess <= c.conflict_threshold + 1e-7,
            "Actual blend exceeded the native contrast bound");
    // Every emitted output remains an explicit convex mix of ORIGINAL pixels.
    std::vector<double> expected(wide.source_index.size());
    for (std::size_t p = 0; p < expected.size(); ++p)
        expected[p] = srgb_to_linear((80 + 12 * wide.source_index[p]) / 255.);
    for (const auto &blend : wide.blends) {
        double sum = 0, value = 0;
        for (std::size_t source = 0; source < 5; ++source) {
            sum += blend.weights[source];
            value += blend.weights[source] * srgb_to_linear((80 + 12 * source) / 255.);
        }
        require(std::abs(sum - 1) < 1e-6, "Wide feather lost original-source mass");
        expected[blend.pixel] = value;
    }
    for (std::size_t p = 0; p < expected.size(); ++p)
        require(std::abs(int(wide.panorama.pixels[3 * p]) -
                         int(std::lround(255 * linear_to_srgb(expected[p])))) <= 1,
                "Broad blend is not its reported original-source mixture");
}
void signed_float_blend() {
    auto f = fixture();
    f.colour.reference = 4;
    for (std::size_t source = 0; source < f.images.size(); ++source) {
        auto &image = f.images[source];
        for (std::size_t c = 0; c < 3; ++c) {
            f.colour.frames[source].map.gain[c] = source == 4 ? 1 : .7;
            f.colour.frames[source].map.bias[c] = source == 4 ? 0 : -.25;
        }
        for (std::size_t y = 0; y < image.height; ++y)
            for (std::size_t x = 0; x < image.width; ++x)
                for (std::size_t c = 0; c < 3; ++c) {
                    const double canonical = -.1 + .0012 * (x + 32 * source) + .015 * c;
                    const double raw = source == 4 ? canonical : (canonical + .25) / .7;
                    require(raw > .01 && raw < .95, "Signed fixture lost native information");
                    image.pixels[3 * (y * image.width + x) + c] =
                        std::uint8_t(std::lround(255 * linear_to_srgb(raw)));
                }
        f.colour.frames[source].stable_key = key(image);
    }
    auto c = configuration();
    c.quality_aware = true;
    const auto result = compose_series(f.images, f.geometry, f.colour, c);
    require(result.seam_supported && result.quality_window.minimum < 0 && result.covered_pixels == 224 * 80,
            "Unclipped quality window lost signed canonical observations");
    const auto negative_blends = [](const SeriesComposition &r) {
        return std::count_if(r.blends.begin(), r.blends.end(), [&](const auto &blend) {
            const auto &value = r.linear_rgb[blend.pixel];
            return *std::min_element(value.begin(), value.end()) < 0;
        });
    };
    require(negative_blends(result) > 0,
            "Unclipped float blending was not exercised in negative coordinates");
    for (const auto &blend : result.blends) {
        const auto x = blend.pixel % result.panorama.width, y = blend.pixel / result.panorama.width;
        for (std::size_t channel = 0; channel < 3; ++channel) {
            double expected = 0;
            for (std::size_t source = 0; source < f.images.size(); ++source)
                if (blend.weights[source]) {
                    require(x >= 32 * source && x - 32 * source < f.images[source].width,
                            "Signed blend invented original support");
                    const auto encoded =
                        f.images[source].pixels[3 * (y * 96 + x - 32 * source) + channel] / 255.;
                    const auto native =
                        encoded <= .04045 ? encoded / 12.92 : std::pow((encoded + .055) / 1.055, 2.4);
                    const auto &map = f.colour.frames[source].map;
                    expected += blend.weights[source] * (map.gain[channel] * native + map.bias[channel]);
                }
            require(std::abs(result.linear_rgb[blend.pixel][channel] - expected) < 2e-7,
                    "Signed float output is not its reported original-source mixture");
        }
    }
    c.float_colour_blending = false;
    const auto legacy = compose_series(f.images, f.geometry, f.colour, c);
    require(
        legacy.seam_supported && negative_blends(legacy) == 0 && legacy.source_index == result.source_index,
        "Float blending ablation changed geometry/source selection or retained clipped-coordinate blends");
    std::cout << "signed blends=" << negative_blends(result) << " window=" << result.quality_window.minimum
              << '/' << result.quality_window.maximum << '\n';
}
void float_range_cost() {
    auto f = fixture();
    f.colour.reference = 4;
    for (std::size_t source = 0; source < f.images.size(); ++source) {
        auto &image = f.images[source];
        std::fill(image.pixels.begin(), image.pixels.end(), source == 4 ? 20 : 120);
        if (source != 4)
            f.colour.frames[source].map.bias.fill(-.2);
        f.colour.frames[source].stable_key = key(image);
    }
    auto c = configuration();
    c.border_strength = c.smoothness = c.disagreement_strength = c.edge_strength = c.information_strength = 0;
    const auto correct = compose_series(f.images, f.geometry, f.colour, c);
    require(correct.seam_supported && correct.final_energy == 0 && correct.selected_introduced_clipping > 0 &&
                correct.selected_native_low_information == 0 && correct.covered_pixels == 224 * 80,
            "Float output confused a signed coordinate with native information loss");
    c.penalize_display_clipping = true;
    const auto legacy = compose_series(f.images, f.geometry, f.colour, c);
    require(legacy.seam_supported && legacy.final_energy > 1 &&
                legacy.coverage.pixels == correct.coverage.pixels,
            "Display-range source-cost ablation did not expose its nonphysical penalty");
    // The original-code penalty must survive: true input saturation is NOT the
    // display transform and must still be expensive under the new objective.
    for (std::size_t source = 0; source < f.images.size(); ++source) {
        auto &image = f.images[source];
        std::fill(image.pixels.begin(), image.pixels.end(), 255);
        f.colour.frames[source].stable_key = key(image);
        f.colour.frames[source].map.bias.fill(0);
    }
    c.penalize_display_clipping = false;
    const auto clipped = compose_series(f.images, f.geometry, f.colour, c);
    require(clipped.seam_supported && clipped.final_energy > 1 &&
                clipped.selected_native_low_information == clipped.covered_pixels,
            "Removing a PNG-only cost also removed the real native clipping penalty");
    std::cout << "display-only cost=" << legacy.final_energy << " native-only cost=" << correct.final_energy
              << " truly clipped cost=" << clipped.final_energy << '\n';
}
void chromatic_structure() {
    auto f = fixture();
    for (std::size_t source = 0; source < f.images.size(); ++source) {
        auto &image = f.images[source];
        for (std::size_t y = 0; y < image.height; ++y)
            for (std::size_t x = 0; x < image.width; ++x) {
                const double edge = x + 32 * source >= 80 ? .09 : 0;
                const std::array<double, 3> rgb{.25 + edge, .3 - edge * .2126 / .7152, .28};
                for (std::size_t channel = 0; channel < 3; ++channel)
                    image.pixels[3 * (y * image.width + x) + channel] =
                        std::uint8_t(std::lround(255 * linear_to_srgb(rgb[channel])));
            }
        f.colour.frames[source].stable_key = key(image);
    }
    auto c = configuration();
    const auto wide = compose_series(f.images, f.geometry, f.colour, c);
    require(wide.seam_supported && wide.low_frequency_blended_pixels > 0,
            "Chromatic structure control did not exercise broad blending in actual flat areas");
    for (const auto &blend : wide.blends) {
        const auto x = blend.pixel % wide.panorama.width, y = blend.pixel / wide.panorama.width;
        if (x >= 78 && x <= 82 && y >= 24 && y <= 55)
            require(!blend.low_frequency, "Isoluminant colour edge was misclassified as texture-free RGB");
    }
    c.radiometric_feather_radius = 0;
    const auto narrow = compose_series(f.images, f.geometry, f.colour, c);
    require(narrow.seam_supported && narrow.source_index == wide.source_index,
            "Chromatic feather guard changed immutable primary source selection");
    std::size_t edge_pixels = 0;
    for (std::size_t y = 24; y <= 55; ++y)
        for (std::size_t x = 78; x <= 82; ++x) {
            const auto p = y * wide.panorama.width + x;
            require(wide.coverage.pixels[3 * p] != 0, "Chromatic edge was hidden by a coverage omission");
            for (std::size_t channel = 0; channel < 3; ++channel)
                require(std::abs(int(wide.panorama.pixels[3 * p + channel]) -
                                 int(f.images[0].pixels[3 * (y * 96 + x) + channel])) <= 1,
                        "Broad feathering erased an observed chromatic boundary");
            ++edge_pixels;
        }
    std::cout << "protected chromatic edge pixels=" << edge_pixels << '\n';
}
void band_composition() {
    auto f = fixture();
    std::vector<std::vector<std::array<double, 3>>> decoded(5);
    for (std::size_t source = 0; source < 5; ++source) {
        auto &image = f.images[source];
        decoded[source].resize(image.width * image.height);
        for (std::size_t y = 0; y < image.height; ++y)
            for (std::size_t x = 0; x < image.width; ++x)
                for (std::size_t channel = 0; channel < 3; ++channel) {
                    const double amplitude = source % 2 ? .003 : .025;
                    const auto value =
                        .24 + .015 * channel + .003 * source + ((x + y) % 2 ? amplitude : -amplitude);
                    const auto encoded = std::uint8_t(std::lround(255 * linear_to_srgb(value)));
                    image.pixels[3 * (y * image.width + x) + channel] = encoded;
                    decoded[source][y * image.width + x][channel] = srgb_to_linear(encoded / 255.);
                }
        f.colour.frames[source].stable_key = key(image);
    }
    auto c = configuration();
    c.radiometric_band_blending = true;
    c.radiometric_feather_radius = 8;
    const auto band = compose_series(f.images, f.geometry, f.colour, c);
    require(band.seam_supported && band.radiometric_band_pixels > 100,
            "Band composition did not exercise actual multi-source low-band reconstruction");
    c.radiometric_band_blending = false;
    const auto flat = compose_series(f.images, f.geometry, f.colour, c);
    require(
        flat.seam_supported && band.source_index == flat.source_index &&
            band.coverage.pixels == flat.coverage.pixels,
        "Low-band reconstruction changed geometry, primary source selection or complete observation support");
    for (const auto &blend : band.blends) {
        if (!blend.radiometric_band)
            continue;
        const auto x = blend.pixel % band.panorama.width, y = blend.pixel / band.panorama.width;
        const auto source = band.source_index[blend.pixel];
        std::array<long double, 3> expected{};
        const auto mean = [&](std::size_t frame, std::size_t channel) {
            require(x >= 32 * frame + 8 && x + 8 < 32 * frame + 96 && y >= 8 && y + 8 < 80,
                    "Band composition used a partial native footprint");
            long double value = 0;
            for (std::size_t yy = y - 8; yy <= y + 8; ++yy)
                for (std::size_t xx = x - 8; xx <= x + 8; ++xx)
                    value += decoded[frame][yy * 96 + xx - 32 * frame][channel] / 289.L;
            return value;
        };
        for (std::size_t channel = 0; channel < 3; ++channel) {
            expected[channel] = decoded[source][y * 96 + x - 32 * source][channel] - mean(source, channel);
            for (std::size_t frame = 0; frame < 5; ++frame)
                if (blend.weights[frame])
                    expected[channel] += blend.weights[frame] * mean(frame, channel);
            require(std::abs(band.linear_rgb[blend.pixel][channel] - expected[channel]) < 2e-7L,
                    "Actual band composition differs from direct original-pixel long-double oracle");
        }
    }
    require(band.maximum_rendered_excess <= c.conflict_threshold + 1e-7,
            "Actual band reconstruction escaped the unchanged native-contrast guard");
    auto reordered = f;
    constexpr std::array<std::size_t, 5> order{4, 1, 3, 0, 2};
    for (std::size_t source = 0; source < 5; ++source) {
        reordered.images[source] = f.images[order[source]];
        reordered.geometry.diagnostic_poses[source] = f.geometry.diagnostic_poses[order[source]];
        reordered.colour.frames[source] = f.colour.frames[order[source]];
        if (order[source] == f.colour.reference)
            reordered.colour.reference = source;
    }
    c.radiometric_band_blending = true;
    const auto permuted = compose_series(reordered.images, reordered.geometry, reordered.colour, c);
    require(permuted.seam_supported && permuted.panorama.pixels == band.panorama.pixels &&
                permuted.linear_rgb == band.linear_rgb,
            "Input permutation changed low-band reconstruction or primary high-frequency detail");
    for (std::size_t p = 0; p < band.source_index.size(); ++p)
        require(order[permuted.source_index[p]] == band.source_index[p],
                "Band permutation changed physical original-source provenance");
    std::cout << "independently verified band pixels=" << band.radiometric_band_pixels << '\n';
}
void relative_quality() {
    const auto f = fixture();
    auto c = configuration();
    c.quality_aware = true;
    c.source_quality_mode = SeriesSourceQualityMode::pairwise_detail;
    const auto r = compose_series(f.images, f.geometry, f.colour, c);
    require(r.seam_supported && r.source_quality_pairs > 0 && r.source_quality_compared_points > 1000 &&
                r.source_quality_complete_pixels > 100 &&
                r.source_quality_complete_pixels + r.source_quality_abstained_overlap_pixels ==
                    r.overlap_pixels,
            "Relative quality omitted comparison evidence or concealed incomplete local candidate sets");
    check_provenance(f, r);
    auto zero = c;
    zero.quality_strength = 0;
    const auto inactive = compose_series(f.images, f.geometry, f.colour, zero);
    zero.quality_aware = false;
    const auto inactive_baseline = compose_series(f.images, f.geometry, f.colour, zero);
    require(inactive.seam_supported && !inactive.source_quality_pairs && !inactive.quality_repair_adopted &&
                inactive.source_index == inactive_baseline.source_index &&
                inactive.panorama.pixels == inactive_baseline.panorama.pixels,
            "Zero quality weight still measured or changed relative source choice");
    auto unknown = f;
    for (std::size_t source = 0; source < 5; ++source) {
        std::fill(unknown.images[source].pixels.begin(), unknown.images[source].pixels.end(), 100);
        unknown.colour.frames[source].stable_key = key(unknown.images[source]);
    }
    const auto abstained = compose_series(unknown.images, unknown.geometry, unknown.colour, c);
    c.quality_aware = false;
    const auto disabled = compose_series(unknown.images, unknown.geometry, unknown.colour, c);
    require(abstained.seam_supported && disabled.seam_supported &&
                !abstained.source_quality_complete_pixels &&
                abstained.source_quality_abstained_overlap_pixels == abstained.overlap_pixels &&
                abstained.source_index == disabled.source_index &&
                abstained.panorama.pixels == disabled.panorama.pixels,
            "Unavailable relative evidence unfairly rewarded one label instead of abstaining for every "
            "candidate");
}
void feather() {
    const auto f = fixture();
    auto c = configuration();
    const auto blended = compose_series(f.images, f.geometry, f.colour, c);
    require(blended.seam_supported && !blended.blends.empty(),
            "Safe original-source feathering was never exercised");
    check_provenance(f, blended);
    c.feather_radius = 0;
    const auto hard = compose_series(f.images, f.geometry, f.colour, c);
    require(hard.seam_supported && hard.blends.empty(), "Disabled feathering left unreported contributors");
    check_provenance(f, hard);
}
void sampling() {
    auto f = fixture();
    for (std::size_t source = 0; source < f.images.size(); ++source) {
        auto &image = f.images[source];
        for (std::size_t y = 0; y < image.height; ++y)
            for (std::size_t x = 0; x < image.width; ++x)
                for (std::size_t c = 0; c < 3; ++c)
                    image.pixels[3 * (y * image.width + x) + c] = (x + y + c) % 2 ? 255 : 0;
        f.geometry.diagnostic_poses[source] = {1, 0, .35, 0, 1, .4, 0, 0, 1};
        f.colour.frames[source].stable_key = key(image);
    }
    auto c = configuration();
    c.feather_radius = 0;
    const auto r = compose_series(f.images, f.geometry, f.colour, c);
    require(r.seam_supported && r.completed, "Fractional original-RGB composition failed");
    for (std::size_t p = 0; p < r.source_index.size(); ++p)
        if (r.source_index[p] != 255) {
            const auto &image = f.images[r.source_index[p]];
            const double x = double(r.origin_x) + p % r.panorama.width - .35,
                         y = double(r.origin_y) + p / r.panorama.width - .4;
            const auto ix = std::size_t(x), iy = std::size_t(y);
            const auto u = x - ix, v = y - iy;
            for (std::size_t channel = 0; channel < 3; ++channel) {
                double linear = 0;
                for (std::size_t dy = 0; dy < 2; ++dy)
                    for (std::size_t dx = 0; dx < 2; ++dx) {
                        const auto code = image.pixels[3 * ((iy + dy) * image.width + ix + dx) + channel];
                        // Original samples are exactly black/white, so the independent
                        // linear oracle needs neither production decode nor its sampler.
                        linear += (dx ? u : 1 - u) * (dy ? v : 1 - v) * (code ? 1. : 0.);
                    }
                const auto encoded =
                    linear <= .0031308 ? 12.92 * linear : 1.055 * std::pow(linear, 1 / 2.4) - .055;
                require(std::abs(int(r.panorama.pixels[3 * p + channel]) - int(std::lround(255 * encoded))) <=
                            1,
                        "Composition interpolated RGB8/gamma colours instead of original linear RGB");
            }
        }
}
void cylinder() {
    const auto f = fixture();
    auto c = configuration();
    c.projection = SeriesProjectionMode::cylindrical;
    c.projection_focal = 120;
    const auto r = compose_series(f.images, f.geometry, f.colour, c);
    require(r.completed && r.seam_supported && r.surface.kind == SeriesSurfaceKind::cylindrical &&
                r.panorama.width < 224,
            "Cylindrical composition did not render a guarded complete nonlinear surface");
    check_provenance(f, r);
    for (std::size_t source = 0; source < f.images.size(); ++source)
        for (std::size_t side = 0; side < 4; ++side)
            for (std::size_t i = 0; i <= 100; ++i) {
                const double t = i / 100.;
                const auto &w = f.images[source];
                const Point2d native = side == 0   ? Point2d{t * (w.width - 1), 0}
                                       : side == 1 ? Point2d{double(w.width - 1), t * (w.height - 1)}
                                       : side == 2 ? Point2d{t * (w.width - 1), double(w.height - 1)}
                                                   : Point2d{0, t * (w.height - 1)};
                const auto p = project(f.geometry.diagnostic_poses[source], native);
                const auto a = (p->x - r.surface.principal.x) / r.surface.focal;
                const auto x = r.surface.focal * std::atan(a) + r.surface.principal.x,
                           y = (p->y - r.surface.principal.y) / std::sqrt(1 + a * a) + r.surface.principal.y;
                require(x >= r.origin_x - 1e-8 && x <= r.origin_x + r.panorama.width - 1 + 1e-8 &&
                            y >= r.origin_y - 1e-8 && y <= r.origin_y + r.panorama.height - 1 + 1e-8,
                        "Cylindrical output cropped an original source footprint");
            }
}
void io(const std::filesystem::path &requested) {
    namespace fs = std::filesystem;
    const auto root =
        requested / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const auto f = fixture();
    const auto c = configuration();
    const auto r = compose_series(f.images, f.geometry, f.colour, c);
    write_series_composition(root / "supported", r, 5, c);
    const auto read = [](const fs::path &p) {
        std::ifstream in(p);
        require(bool(in), "Missing composition I/O state");
        return std::string(std::istreambuf_iterator<char>(in), {});
    };
    require(verification::json_root_flag(read(root / "supported/metrics.json"), "planar_candidate_written") &&
                read_rgb8(root / "supported/planar-panorama.png").pixels == r.panorama.pixels,
            "Written panorama differs from the verified original-source render");
    require(read_rgb8(root / "supported/panorama-framed.png").pixels == r.panorama.pixels,
            "A fully observed rectangle was needlessly reframed or stretched");
    const auto with_hole = fixture(true);
    const auto hole = compose_series(with_hole.images, with_hole.geometry, with_hole.colour, c);
    write_series_composition(root / "hole", hole, 5, c);
    const auto hole_frame = read_rgb8(root / "hole/panorama-framed.png");
    require(hole_frame.width == 200 && hole_frame.height == 72 && hole.panorama.width == 200 &&
                hole.panorama.height == 136,
            "Presentation did not remove holes independently of the preserved full union");
    for (std::size_t p = 0; p < hole_frame.pixels.size(); ++p)
        require(hole_frame.pixels[p] == hole.panorama.pixels[p], "Framing altered an observed pixel");
    const std::vector<std::array<float, 3>> floats{
        {{-.25F, .5F, 1.5F}}, {{0, -0.F, .125F}}, {{2, -1, .75F}}, {{.1F, 1, 0}}};
    write_rgb_pfm(root / "signed-rgb.pfm", 2, 2, floats);
    {
        std::ifstream pfm(root / "signed-rgb.pfm", std::ios::binary);
        std::string magic;
        std::size_t width = 0, height = 0;
        double scale = 0;
        pfm >> magic >> width >> height >> scale;
        require(magic == "PF" && width == 2 && height == 2 && std::abs(scale) == 1 && pfm.get() == '\n',
                "Floating RGB format header is incorrect");
        for (std::size_t y = 2; y-- > 0;)
            for (std::size_t x = 0; x < 2; ++x)
                for (std::size_t channel = 0; channel < 3; ++channel) {
                    std::array<unsigned char, 4> bytes{};
                    pfm.read(reinterpret_cast<char *>(bytes.data()), 4);
                    std::uint32_t bits = 0;
                    for (std::size_t b = 0; b < 4; ++b)
                        bits |= std::uint32_t(bytes[scale < 0 ? b : 3 - b]) << (8 * b);
                    require(bool(pfm) && bits == std::bit_cast<std::uint32_t>(floats[y * 2 + x][channel]),
                            "PFM clipped, reordered or rounded an original floating-point bit pattern");
                }
        require(pfm.peek() == std::char_traits<char>::eof(), "Floating RGB file has extra payload");
    }
    const auto original_pfm = read(root / "signed-rgb.pfm");
    auto bad_floats = floats;
    bad_floats[1][1] = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { write_rgb_pfm(root / "signed-rgb.pfm", 2, 2, bad_floats); });
    require(read(root / "signed-rgb.pfm") == original_pfm,
            "Invalid float data overwrote the existing output before validation");
    rejects([&] { write_series_composition(root / "supported", r, 5, c); });
    SeriesComposition refused;
    refused.status = "refused_series_geometry";
    write_series_composition(root / "refused", refused, 5, c);
    require(
        !verification::json_root_flag(read(root / "refused/metrics.json"), "planar_candidate_written") &&
            !verification::json_root_flag(read(root / "refused/metrics.json"), "original_rgb_warped_once") &&
            !fs::exists(root / "refused/planar-panorama.png"),
        "Data refusal wrote a publishable-looking panorama or false work flag");
    require(!fs::exists(root / "refused/panorama-framed.png") && !fs::exists(root / "refused/frame.csv"),
            "Refused composition was disguised as an accepted rectangular presentation");
    auto broken = r;
    broken.coverage.pixels.clear();
    rejects([&] { write_series_composition(root / "broken", broken, 5, c); });
    require(!fs::exists(root / "broken/metrics.json"),
            "Failed PNG/provenance I/O committed a false success marker");
    auto cylindrical = c;
    cylindrical.projection = SeriesProjectionMode::cylindrical;
    cylindrical.projection_focal = 120;
    const auto curved = compose_series(f.images, f.geometry, f.colour, cylindrical);
    write_series_composition(root / "cylindrical", curved, 5, cylindrical);
    const auto state = read(root / "cylindrical/metrics.json");
    require(verification::json_root_flag(state, "cylindrical_candidate_written") &&
                !verification::json_root_flag(state, "planar_candidate_written") &&
                !verification::json_root_flag(state, "camera_calibrated") &&
                fs::exists(root / "cylindrical/cylindrical-panorama.png") &&
                !fs::exists(root / "cylindrical/planar-panorama.png"),
            "Projection output misrepresented its surface or camera calibration");
}
std::string read_text(const std::filesystem::path &path) {
    std::ifstream file(path);
    require(bool(file), "Missing own replay state");
    return std::string(std::istreambuf_iterator<char>(file), {});
}
std::vector<std::vector<std::string>> csv(const std::filesystem::path &path, std::size_t columns) {
    std::istringstream in(read_text(path));
    std::string line;
    std::getline(in, line);
    std::vector<std::vector<std::string>> rows;
    while (std::getline(in, line)) {
        std::stringstream record(line);
        std::vector<std::string> row;
        std::string value;
        while (std::getline(record, value, ','))
            row.push_back(value);
        require(row.size() == columns, "Malformed own replay CSV");
        rows.push_back(std::move(row));
    }
    return rows;
}
void source_switch_control(const std::filesystem::path &folder, const Fixture &f,
                           const SeriesComposition &base, const SeriesComposition &quality,
                           const RgbImage &clean) {
    require(f.images.size() == 5, "Source-switch control lost its input frames");
    const auto native_width = f.images[0].width, native_height = f.images[0].height;
    require(clean.width == native_width + 128 && clean.height == native_height &&
                base.source_index.size() == clean.width * clean.height &&
                quality.source_index.size() == clean.width * clean.height,
            "Source-switch control requires its complete fixed known-photo fixture");
    for (const auto &image : f.images)
        require(image.width == native_width && image.height == native_height,
                "Source-switch native dimensions differ");
    std::vector<SourceQualityMaps> maps;
    std::vector<FloatImage> gray;
    for (const auto &image : f.images) {
        std::vector<std::uint8_t> observed(image.width * image.height, 1), clipped(observed.size());
        for (std::size_t p = 0; p < observed.size(); ++p)
            for (std::size_t c = 0; c < 3; ++c)
                clipped[p] |= image.pixels[3 * p + c] <= 8 || image.pixels[3 * p + c] >= 250;
        gray.push_back(to_grayscale(image));
        maps.push_back(analyze_source_quality(gray.back(), observed, clipped));
    }
    struct Group {
        std::size_t pixels = 0, measured = 0;
        long double base_error = 0, quality_error = 0, base_score = 0, quality_score = 0;
        long double base_structure = 0, quality_structure = 0, base_noise = 0, quality_noise = 0;
        std::size_t pair_compared = 0, pair_prefers_base = 0, pair_prefers_quality = 0;
        long double pair_preference = 0, pair_correlation = 0;
    };
    std::array<Group, 25> groups{};
    for (std::size_t p = 0; p < quality.source_index.size(); ++p) {
        const auto a = base.source_index[p], b = quality.source_index[p];
        require(a < 5 && b < 5, "Source control lost its observed original frame");
        auto &g = groups[5 * a + b];
        ++g.pixels;
        for (std::size_t c = 0; c < 3; ++c) {
            const auto truth = srgb_to_linear(clean.pixels[3 * p + c] / 255.);
            g.base_error += std::pow(srgb_to_linear(base.panorama.pixels[3 * p + c] / 255.) - truth, 2);
            g.quality_error += std::pow(srgb_to_linear(quality.panorama.pixels[3 * p + c] / 255.) - truth, 2);
        }
        const auto x = p % clean.width, y = p / clean.width;
        require(x >= 32 * a && x >= 32 * b && x < 32 * a + native_width && x < 32 * b + native_width,
                "Source control requested an unobserved comparison");
        const auto ia = y * native_width + x - 32 * a, ib = y * native_width + x - 32 * b;
        if (maps[a].valid.pixels()[ia] && maps[b].valid.pixels()[ib]) {
            ++g.measured;
            g.base_score += maps[a].score.pixels()[ia];
            g.quality_score += maps[b].score.pixels()[ib];
            g.base_structure += maps[a].structure.pixels()[ia];
            g.quality_structure += maps[b].structure.pixels()[ib];
            g.base_noise += maps[a].noise_sigma.pixels()[ia];
            g.quality_noise += maps[b].noise_sigma.pixels()[ib];
        }
    }
    const auto registered = [&](std::size_t source) {
        FloatImage image(clean.width, clean.height);
        SourceQualityMaps q{FloatImage(clean.width, clean.height), FloatImage(clean.width, clean.height),
                            FloatImage(clean.width, clean.height, -1), FloatImage(clean.width, clean.height),
                            FloatImage(clean.width, clean.height)};
        q.gradient_noise_gain = maps[source].gradient_noise_gain;
        for (std::size_t y = 0; y < native_height; ++y)
            for (std::size_t x = 0; x < native_width; ++x) {
                const auto native = y * native_width + x, world = y * clean.width + x + 32 * source;
                image.pixels()[world] = gray[source].pixels()[native];
                q.score.pixels()[world] = maps[source].score.pixels()[native];
                q.structure.pixels()[world] = maps[source].structure.pixels()[native];
                q.noise_sigma.pixels()[world] = maps[source].noise_sigma.pixels()[native];
                q.valid.pixels()[world] = maps[source].valid.pixels()[native];
                q.clipped_fraction.pixels()[world] = maps[source].clipped_fraction.pixels()[native];
            }
        return std::pair{std::move(image), std::move(q)};
    };
    for (std::size_t a = 0; a < 5; ++a)
        for (std::size_t b = 0; b < 5; ++b) {
            auto &g = groups[5 * a + b];
            if (a == b || !g.pixels)
                continue;
            auto first = registered(a), second = registered(b);
            std::vector<std::uint8_t> observed(clean.width * clean.height);
            for (std::size_t p = 0; p < observed.size(); ++p) {
                const auto x = p % clean.width;
                observed[p] =
                    x >= 32 * a && x < 32 * a + native_width && x >= 32 * b && x < 32 * b + native_width;
            }
            const auto pair =
                compare_source_quality(first.first, second.first, observed, first.second, second.second);
            for (std::size_t p = 0; p < observed.size(); ++p)
                if (base.source_index[p] == a && quality.source_index[p] == b &&
                    pair.blur_preference.pixels()[p] >= -1 && pair.shape_correlation.pixels()[p] >= .8) {
                    const auto preference = pair.blur_preference.pixels()[p];
                    ++g.pair_compared;
                    g.pair_prefers_base += preference > 0;
                    g.pair_prefers_quality += preference < 0;
                    g.pair_preference += preference;
                    g.pair_correlation += pair.shape_correlation.pixels()[p];
                }
        }
    std::ofstream out(folder / "source-switches.csv");
    out << std::setprecision(17)
        << "baseline_source,quality_source,pixels,baseline_mse,quality_mse,delta_mse,"
           "measured,baseline_focus,quality_focus,baseline_structure,quality_structure,baseline_noise,"
           "quality_noise,"
           "pair_compared,pair_prefers_baseline,pair_prefers_quality,mean_pair_preference,mean_pair_"
           "correlation\n";
    for (std::size_t a = 0; a < 5; ++a)
        for (std::size_t b = 0; b < 5; ++b) {
            const auto &g = groups[5 * a + b];
            if (!g.pixels)
                continue;
            const auto denominator = 3 * g.pixels;
            const auto mean = [&](long double v) { return g.measured ? v / g.measured : -1; };
            out << a << ',' << b << ',' << g.pixels << ',' << g.base_error / denominator << ','
                << g.quality_error / denominator << ',' << (g.quality_error - g.base_error) / denominator
                << ',' << g.measured << ',' << mean(g.base_score) << ',' << mean(g.quality_score) << ','
                << mean(g.base_structure) << ',' << mean(g.quality_structure) << ',' << mean(g.base_noise)
                << ',' << mean(g.quality_noise) << ',' << g.pair_compared << ',' << g.pair_prefers_base << ','
                << g.pair_prefers_quality << ','
                << (g.pair_compared ? g.pair_preference / g.pair_compared : -2) << ','
                << (g.pair_compared ? g.pair_correlation / g.pair_compared : -2) << '\n';
        }
    out.close();
    require(bool(out), "Cannot save matched-position source-switch control");
}
void photo_quality(const std::filesystem::path &data, const std::filesystem::path &output,
                   bool band_control = false, bool relative_quality = false, bool compare_band = true,
                   bool large_control = false) {
    namespace fs = std::filesystem;
    const auto root =
        output / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    require(fs::create_directories(root), "Photo quality evidence already exists");
    std::array<double, 256> decode{};
    for (std::size_t i = 0; i < 256; ++i)
        decode[i] = srgb_to_linear(i / 255.);
    bool band_supported = true;
    bool source_quality_supported = true;
    std::size_t band_pixels = 0;
    std::size_t repaired_pixels = 0;
    bool strict_quality_improvement = false;
    for (const auto name : {"coffee", "camera", "astronaut"}) {
        const auto original = read_rgb8(data / (std::string(name) + ".png"));
        const std::size_t w = large_control ? 384 : 192, h = large_control ? 320 : 160;
        const std::size_t world_width = band_control ? w + 128 : w;
        require(original.width >= world_width && original.height >= h, "Source quality photo is too small");
        RgbImage clean{world_width, h, std::vector<std::uint8_t>(3 * world_width * h)};
        for (std::size_t y = 0; y < h; ++y)
            for (std::size_t x = 0; x < world_width; ++x)
                for (std::size_t c = 0; c < 3; ++c)
                    clean.pixels[3 * (y * world_width + x) + c] =
                        original.pixels[3 * ((y + (original.height - h) / 2) * original.width + x +
                                             (original.width - world_width) / 2) +
                                        c];
        auto f = fixture();
        f.images.assign(5, RgbImage{w, h, std::vector<std::uint8_t>(3 * w * h)});
        for (std::size_t source = 0; source < 5; ++source)
            for (std::size_t y = 0; y < h; ++y)
                for (std::size_t x = 0; x < w; ++x)
                    for (std::size_t c = 0; c < 3; ++c)
                        f.images[source].pixels[3 * (y * w + x) + c] =
                            clean.pixels[3 * (y * world_width + x + (band_control ? 32 * source : 0)) + c];
        if (!band_control)
            f.geometry.diagnostic_poses.assign(5, identity_homography);
        std::mt19937 rng(983217);
        std::normal_distribution<float> noise(0, .025F);
        for (std::size_t source = 1; source < 5; ++source)
            for (std::size_t c = 0; c < 3; ++c) {
                FloatImage channel(w, h);
                for (std::size_t p = 0; p < w * h; ++p)
                    channel.pixels()[p] = float(decode[f.images[source].pixels[3 * p + c]]);
                if (source < 4)
                    channel = gaussian_blur(channel, .9 + .8 * (source - 1));
                else
                    for (auto &v : channel.pixels())
                        v = std::clamp(v + noise(rng), 0.F, 1.F);
                for (std::size_t p = 0; p < w * h; ++p)
                    f.images[source].pixels[3 * p + c] =
                        std::uint8_t(std::lround(255 * linear_to_srgb(channel.pixels()[p])));
            }
        for (std::size_t source = 0; source < 5; ++source)
            f.colour.frames[source].stable_key = key(f.images[source]);
        SeriesCompositionConfig config;
        if (relative_quality)
            config.source_quality_mode = SeriesSourceQualityMode::pairwise_detail;
        const auto quality = compose_series(f.images, f.geometry, f.colour, config);
        config.quality_aware = false;
        const auto baseline = compose_series(f.images, f.geometry, f.colour, config);
        require(quality.seam_supported && baseline.seam_supported,
                "Photo source-quality control was refused");
        const auto mse = [&](const RgbImage &rgb) {
            require(rgb.width == world_width && rgb.height == h,
                    "Quality control changed complete observation support");
            long double sum = 0;
            for (std::size_t i = 0; i < rgb.pixels.size(); ++i) {
                const auto error = decode[rgb.pixels[i]] - decode[clean.pixels[i]];
                sum += error * error;
            }
            return double(sum / rgb.pixels.size());
        };
        const auto a = mse(quality.panorama), b = mse(baseline.panorama);
        repaired_pixels += quality.quality_repair_changed_pixels;
        strict_quality_improvement |= a < b - 1e-12;
        std::cout << name << " quality/baseline linear MSE " << a << '/' << b << '\n';
        const auto folder = root / name;
        fs::create_directory(folder);
        write_rgb_png(folder / "clean.png", clean);
        write_rgb_png(folder / "quality-aware.png", quality.panorama);
        write_rgb_png(folder / "quality-disabled.png", baseline.panorama);
        for (std::size_t source = 0; source < 5; ++source)
            write_rgb_png(folder / ("input-F" + std::to_string(source) + ".png"), f.images[source]);
        if (band_control) {
            source_switch_control(folder, f, baseline, quality, clean);
            std::ofstream source_metrics(folder / "source-control.csv");
            source_metrics
                << std::setprecision(17)
                << "quality_mse,disabled_mse,not_degraded,compared_points,repair_eligible,repair_changed,"
                   "repair_status\n"
                << a << ',' << b << ',' << (a <= b + 1e-12) << ',' << quality.source_quality_compared_points
                << ',' << quality.quality_repair_eligible_pixels << ','
                << quality.quality_repair_changed_pixels << ',' << quality.quality_repair_status << '\n';
            source_metrics.close();
            require(bool(source_metrics), "Cannot save original-photo quality comparison");
        }
        if (band_control && compare_band) {
            config.quality_aware = true;
            config.radiometric_band_blending = true;
            const auto candidate = compose_series(f.images, f.geometry, f.colour, config);
            require(candidate.seam_supported && candidate.source_index == quality.source_index &&
                        candidate.coverage.pixels == quality.coverage.pixels,
                    "Band comparison changed its primary source atlas or complete observations");
            const auto candidate_mse = mse(candidate.panorama);
            band_pixels += candidate.radiometric_band_pixels;
            band_supported &= candidate_mse <= a + 1e-12;
            write_rgb_png(folder / "low-band.png", candidate.panorama);
            std::ofstream metrics(folder / "band-control.csv");
            metrics
                << std::setprecision(17)
                << "flat_mse,band_mse,band_pixels,locally_reverted,not_degraded,quality_disabled_mse,source_"
                   "quality_not_degraded\n"
                << a << ',' << candidate_mse << ',' << candidate.radiometric_band_pixels << ','
                << candidate.locally_reverted_blend_pixels << ',' << (candidate_mse <= a + 1e-12) << ',' << b
                << ',' << (a <= b + 1e-12) << '\n';
            metrics.close();
            require(bool(metrics), "Cannot save native-photo band control");
            std::cout << name << " low-band/flat MSE " << candidate_mse << '/' << a << " band pixels "
                      << candidate.radiometric_band_pixels << '\n';
        }
        source_quality_supported &= a <= b + 1e-12;
        if (!band_control)
            require(
                a <= b + 1e-12,
                "Local source quality degraded the known clean-photo control versus its explicit ablation");
    }
    require(!band_control ||
                (source_quality_supported && (!compare_band || (band_supported && band_pixels > 100))),
            "Experimental source-quality/low-band reconstruction degraded a clean-photo control or was not "
            "exercised");
    require(!large_control || (repaired_pixels > 0 && strict_quality_improvement),
            "Relative quality passed by doing nothing; a nonvacuous coherent native-photo improvement is "
            "required");
}
void crop_comparison(char **args, bool quality = false) {
    namespace fs = std::filesystem;
    const fs::path output(args[4]);
    require(!fs::exists(output), "Comparison output must be new");
    const auto number = [](const char *text) {
        std::size_t used = 0;
        const std::string value(text);
        const auto parsed = std::stoull(value, &used);
        require(used == value.size() && parsed <= 8000000, "Malformed comparison rectangle");
        return std::size_t(parsed);
    };
    const PixelRectangle rectangle{number(args[5]), number(args[6]), number(args[7]), number(args[8])};
    require(rectangle.width >= 320 && rectangle.width <= 1000 && rectangle.height > 0 &&
                rectangle.height <= 1000,
            "Invalid comparison panel dimensions");
    const auto a = read_rgb8(args[2]), b = read_rgb8(args[3]);
    require(a.width == b.width && a.height == b.height, "Comparison canvases differ");
    const auto first = crop_rgb(a, rectangle), second = crop_rgb(b, rectangle);
    using namespace panorama::detail::raster;
    Canvas sheet(2 * rectangle.width + 48, rectangle.height + 84);
    sheet.text(16, 16, "BASELINE / 1:1 PIXELS", 2);
    sheet.text(rectangle.width + 32, 16, quality ? "QUALITY REPAIR / 1:1" : "LOW BAND / EXPERIMENT", 2);
    sheet.fit(first, 16, 48, rectangle.width, rectangle.height, true);
    sheet.fit(second, rectangle.width + 32, 48, rectangle.width, rectangle.height, true);
    sheet.text(16, rectangle.height + 62, "SAME ROI / NO RESAMPLING / NO RETOUCH", 1);
    if (!output.parent_path().empty())
        fs::create_directories(output.parent_path());
    sheet.save(output);
}
void replay(const std::filesystem::path &input, const std::filesystem::path &output, bool band = false,
            bool relative_quality = false) {
    namespace fs = std::filesystem;
    const auto original = fs::canonical(input), destination = fs::weakly_canonical(output);
    require(destination != original &&
                !destination.generic_string().starts_with(original.generic_string() + "/"),
            "Replay output cannot alter its frozen input");
    const auto geometry_state = read_text(input / "geometry.json"),
               colour_state = read_text(input / "photometry/metrics.json");
    require(verification::json_root_flag(geometry_state, "geometry_supported") &&
                !verification::json_root_flag(geometry_state, "reference_matrices_loaded") &&
                verification::json_root_flag(colour_state, "photometry_supported") &&
                !verification::json_root_flag(colour_state, "reference_geometry_loaded"),
            "Replay requires our own already accepted RGB-only geometry and colour");
    std::vector<RgbImage> images;
    for (std::size_t i = 0; i < 15; ++i) {
        const auto path = input / ("F" + std::to_string(i) + ".png");
        if (!fs::exists(path))
            break;
        images.push_back(read_rgb8(path, 8000000));
    }
    require(images.size() >= 5, "Replay lost an original input frame");
    const auto poses = csv(input / "diagnostic-poses.csv", 10), maps = csv(input / "photometry/maps.csv", 7),
               frames = csv(input / "photometry/frames.csv", 9);
    require(poses.size() == images.size() && maps.size() == images.size() && frames.size() == images.size(),
            "Replay source identity arrays differ");
    SeriesPipelineResult geometry;
    geometry.geometry_supported = true;
    std::optional<std::size_t> reference;
    SeriesPhotometry colour;
    colour.supported = true;
    std::size_t colour_references = 0;
    for (std::size_t i = 0; i < images.size(); ++i) {
        require(std::stoull(poses[i][0]) == i && std::stoull(maps[i][0]) == i &&
                    std::stoull(frames[i][0]) == i,
                "Replay source slots changed");
        Homography h;
        for (std::size_t k = 0; k < 9; ++k)
            h[k] = std::stod(poses[i][k + 1]);
        geometry.diagnostic_poses.push_back(h);
        bool identity = true;
        for (std::size_t k = 0; k < 9; ++k)
            identity &= std::abs(h[k] / h[8] - (k == 0 || k == 4 || k == 8 ? 1. : 0.)) < 1e-10;
        if (identity)
            reference = i;
        SeriesColourFrame frame;
        frame.stable_key = std::stoull(frames[i][1]);
        frame.native_measured = std::stoull(frames[i][2]) != 0;
        frame.measurements = std::stoull(frames[i][3]);
        frame.native_clipped = std::stoull(frames[i][4]);
        frame.canonical_quantization_sigma = std::stod(frames[i][7]);
        const auto information = csv(input / "photometry/reference-information-frames.csv", 2);
        require(information.size() == images.size() && std::stoull(information[i][0]) == i,
                "Replay lost matched source information");
        frame.matched_information_penalty = std::stod(information[i][1]);
        require(frame.stable_key == key(images[i]),
                "Replay RGB differs from frozen photometric measurements");
        if (std::stoull(frames[i][5])) {
            colour.reference = i;
            ++colour_references;
        }
        for (std::size_t c = 0; c < 3; ++c) {
            frame.map.gain[c] = std::stod(maps[i][c + 1]);
            frame.map.bias[c] = std::stod(maps[i][c + 4]);
        }
        colour.frames.push_back(frame);
    }
    require(reference && colour_references == 1, "Replay lost its original geometric or photometric gauge");
    geometry.initial.graph.reference = *reference;
    SeriesCompositionConfig config;
    config.radiometric_band_blending = band;
    if (relative_quality)
        config.source_quality_mode = SeriesSourceQualityMode::pairwise_detail;
    const auto result = compose_series(images, geometry, colour, config);
    write_series_composition(output, result, images.size(), config);
    std::cout << result.status << " coarse=" << result.coarse_nodes << " refine=" << result.refine_nodes
              << " seams=" << result.seam_edges << " conflicts=" << result.conflicting_seam_edges
              << " unknown=" << result.unknown_seam_edges << '\n';
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc == 9 && std::string_view(argv[1]) == "--crop-comparison") {
            crop_comparison(argv);
            return 0;
        }
        if (argc == 9 && std::string_view(argv[1]) == "--quality-comparison") {
            crop_comparison(argv, true);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "photo_quality") {
            photo_quality(argv[2], argv[3]);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "photo_band") {
            photo_quality(argv[2], argv[3], true);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "photo_relative") {
            photo_quality(argv[2], argv[3], true, true, false);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "photo_relative_large") {
            photo_quality(argv[2], argv[3], true, true, false, true);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--replay-relative") {
            replay(argv[2], argv[3], false, true);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--replay") {
            replay(argv[2], argv[3]);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--replay-band") {
            replay(argv[2], argv[3], true);
            return 0;
        }
        require(argc == 2 || (argc == 3 && std::string_view(argv[1]) == "io"),
                "Supply a series composition test group");
        const std::string_view name(argv[1]);
        if (name == "reconstruction")
            reconstruction();
        else if (name == "review_contract")
            review_contract();
        else if (name == "deformation")
            deformation();
        else if (name == "subpixel_bridge_render")
            subpixel_bridge_render();
        else if (name == "convex_handoff_render")
            convex_handoff_render();
        else if (name == "coverage_gap_render")
            coverage_gap_render();
        else if (name == "pixel_cells")
            pixel_cells();
        else if (name == "holes")
            holes();
        else if (name == "permutation")
            permutation();
        else if (name == "refusal")
            refusal();
        else if (name == "contradiction")
            contradiction();
        else if (name == "budget")
            budget();
        else if (name == "invalid")
            invalid();
        else if (name == "tiled")
            tiled();
        else if (name == "adaptive")
            adaptive();
        else if (name == "colour_contrast")
            colour_contrast();
        else if (name == "low_frequency")
            low_frequency();
        else if (name == "signed_float_blend")
            signed_float_blend();
        else if (name == "float_range_cost")
            float_range_cost();
        else if (name == "band_composition")
            band_composition();
        else if (name == "relative_quality")
            relative_quality();
        else if (name == "chromatic_structure")
            chromatic_structure();
        else if (name == "feather")
            feather();
        else if (name == "sampling")
            sampling();
        else if (name == "cylinder")
            cylinder();
        else if (name == "io")
            io(argv[2]);
        else
            throw std::invalid_argument("Unknown series composition group");
        std::cout << "PASS " << name << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
