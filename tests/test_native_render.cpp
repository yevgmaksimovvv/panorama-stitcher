#include "panorama/native_render.hpp"
#include "panorama/resampling.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string_view>

namespace {
using namespace panorama;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
    bool rejected = false;
    try {
        f();
    } catch (const std::exception &) {
        rejected = true;
    }
    require(rejected, "Invalid native rendering input was accepted");
}
struct Fixture {
    std::vector<RgbImage> originals, working;
    SeriesPipelineResult geometry;
    SeriesPhotometry photometry;
    SeriesComposition composition;
    NativeRenderConfig config;
    Fixture(std::size_t width = 16, std::size_t height = 12, std::size_t budget = 12) {
        config.working_pixel_budget = budget;
        RgbImage image{width, height, std::vector<std::uint8_t>(3 * width * height)};
        for (std::size_t y = 0; y < height; ++y)
            for (std::size_t x = 0; x < width; ++x)
                for (std::size_t c = 0; c < 3; ++c)
                    image.pixels[3 * (y * width + x) + c] = (x + y) % 2 ? 255 : 0;
        originals.assign(5, image);
        geometry.geometry_supported = true;
        geometry.diagnostic_poses.assign(5, identity_homography);
        photometry.supported = true;
        photometry.reference = 4;
        photometry.frames.resize(5);
        refresh();
    }
    void refresh() {
        working.clear();
        for (std::size_t i = 0; i < originals.size(); ++i) {
            working.push_back(prepare_working_rgb(originals[i], config.working_pixel_budget).image);
            auto &f = photometry.frames[i];
            f.stable_key = rgb8_fingerprint(working.back());
            f.native_measured = true;
            f.measurements = 32;
            f.canonical_quantization_sigma = .001;
        }
        // Working-stage mocks isolate the native rendering operator. Flat and
        // checkerboard fixtures are NOT claimed to pass automatic alignment.
        composition.completed = composition.seam_supported = true;
        composition.panorama = {working[0].width, working[0].height,
                                std::vector<std::uint8_t>(3 * working[0].width * working[0].height, 187)};
        composition.source_index.assign(working[0].width * working[0].height, 0);
        composition.covered_pixels = composition.source_index.size();
        composition.atlas_source_order = {0, 1, 2, 3, 4};
    }
    NativePrimaryComposition run() const {
        return render_native_primary(originals, working, geometry, photometry, composition, config);
    }
};
long double decode(unsigned code) {
    const auto v = code / 255.L;
    return v <= .04045L ? v / 12.92L : std::pow((v + .055L) / 1.055L, 2.4L);
}
void detail() {
    Fixture f;
    const auto before = f.originals[0].pixels;
    const auto r = f.run();
    require(r.completed && r.seam_supported && r.covered_pixels == 192 && r.overlap_pixels == 192 &&
                r.fallback_pixels == 0 && r.working_primary_pixels == 192 && r.seam_edges == 0,
            "Identity native ownership lost original coverage or manufactured seams");
    long double mse = 0, contrast = 0;
    for (std::size_t p = 0; p < r.linear_rgb.size(); ++p) {
        const auto x = r.canvas.origin_x + static_cast<long long>(p % r.canvas.width),
                   y = r.canvas.origin_y + static_cast<long long>(p / r.canvas.width);
        if (r.source_index[p] == 255) {
            require(r.coverage_bits[p] == 0, "Outside-native sentinel has observed coverage");
            continue;
        }
        require(x >= 0 && y >= 0 && x < 16 && y < 12 && r.source_index[p] == 0 && r.coverage_bits[p] == 31,
                "Native output source or complete footprint provenance changed");
        for (std::size_t c = 0; c < 3; ++c) {
            const auto truth = decode(before[3 * (std::size_t(y) * 16 + std::size_t(x)) + c]);
            const auto error = r.linear_rgb[p][c] - truth;
            mse += error * error;
            contrast += (r.linear_rgb[p][c] - .5L) * (r.linear_rgb[p][c] - .5L);
        }
    }
    require(mse / (192 * 3) < 1e-12L && contrast / (192 * 3) > .2L && f.originals[0].pixels == before,
            "Native renderer enlarged working RGB instead of preserving original high-frequency pixels");
    require(f.working[0].pixels[0] == 188 && f.composition.panorama.pixels[0] == 187,
            "Detail negative control lost deliberately different working RGB values");
}
void pixel_cells() {
    Fixture f;
    for (auto &h : f.geometry.diagnostic_poses)
        h[2] = .1;
    const auto centres = f.run();
    f.config.pixel_support = PixelSupport::complete_pixels;
    f.composition.pixel_support = PixelSupport::complete_pixels;
    const auto cells = f.run();
    require(centres.completed && cells.completed && cells.seam_supported && cells.covered_pixels == 16 * 12 &&
                centres.covered_pixels == 15 * 12 && cells.pixel_support == PixelSupport::complete_pixels,
            "Native lifting erased a complete acquired border pixel after area preparation");
    std::size_t examined = 0;
    for (std::size_t p = 0; p < cells.source_index.size(); ++p) {
        const auto x = cells.canvas.origin_x + static_cast<long long>(p % cells.canvas.width),
                   y = cells.canvas.origin_y + static_cast<long long>(p / cells.canvas.width);
        const bool expected = x >= 0 && x < 16 && y >= 0 && y < 12;
        require((cells.coverage_bits[p] != 0) == expected,
                "Native full-cell coverage differs from independent translated rectangle");
        if (!expected)
            continue;
        if (x == 0) {
            for (std::size_t c = 0; c < 3; ++c)
                require(cells.linear_rgb[p][c] ==
                            float(decode(f.originals[0].pixels[3 * std::size_t(y) * 16 + c])),
                        "Native border reconstruction did not use the original first pixel");
            ++examined;
        }
    }
    require(examined == 12, "Native physical border control was vacuous");
    f.composition.pixel_support = PixelSupport::sample_centres;
    rejects([&] { (void)f.run(); });
}
void review_contract() {
    Fixture f;
    f.photometry.supported = false;
    f.photometry.reasons = {"controlled_unsupported_colour"};
    f.photometry.attempts = 100;
    for (auto &frame : f.photometry.frames) {
        frame.map.gain = {7, 9, 11};
        frame.map.bias = {-2, -3, -4};
    }
    require(!f.run().completed, "Default native renderer bypassed unsupported colour");
    f.config.colour_policy = SeriesColourPolicy::original_colours_for_review;
    rejects([&] { (void)f.run(); });
    f.composition.original_colours_for_review = true;
    const auto r = f.run();
    require(r.completed && r.seam_supported && r.original_colours_for_review && !f.photometry.supported &&
                !f.photometry.reasons.empty() && r.review_risk.size() == r.coverage_bits.size(),
            "Native review forged colour support or failed to retain the risk map");
    for (const auto &map : r.colour_maps)
        require(map.gain == std::array<double, 3>{1, 1, 1} && map.bias == std::array<double, 3>{},
                "Review applied an unsupported colour proposal");
    for (std::size_t p = 0; p < r.coverage_bits.size(); ++p) {
        if (!r.coverage_bits[p]) {
            require(r.review_risk[p] == 0, "Risk map invented observed coverage");
            continue;
        }
        const auto x = r.canvas.origin_x + static_cast<long long>(p % r.canvas.width);
        const auto y = r.canvas.origin_y + static_cast<long long>(p / r.canvas.width);
        for (auto channel : r.linear_rgb[p])
            require(channel == float((x + y) % 2), "Review altered original high-frequency detail");
        require(r.review_risk[p] == (2 | 8 | 32),
                "Review hid unconfirmed colour, geometry or native quality");
    }
    f.photometry.attempts = 0;
    rejects([&] { (void)f.run(); });
    f.photometry.attempts = 100;
    f.geometry.geometry_supported = false;
    require(!f.run().completed, "Risk review bypassed the hard geometry refusal");
    f.geometry.geometry_supported = true;
    f.composition.seam_supported = false;
    require(!f.run().completed, "Risk review bypassed the hard seam refusal");
    f.composition.seam_supported = true;
    const std::array<LocalDisplacement, 1> observation{{{{.5, .5}, {.001, 0}}}};
    f.composition.source_deformations.resize(f.originals.size());
    f.composition.source_deformations[0] = fit_local_deformation(observation, .2).proposed;
    const auto lifted = f.run();
    require(lifted.completed && lifted.coordinates.source_deformations.size() == 5 &&
                lifted.coordinates.source_deformations[0] &&
                lifted.coordinates.source_deformations[0]->coefficients[0].x ==
                    f.composition.source_deformations[0]->coefficients[0].x &&
                lifted.coordinates.source_deformations[0]->coefficients[0].y ==
                    f.composition.source_deformations[0]->coefficients[0].y,
            "Native rendering discarded or refitted normalized working geometry");
}
void deformed_originals() {
    Fixture f(80, 64, 320);
    for (std::size_t s = 0; s < 5; ++s)
        for (std::size_t y = 0; y < 64; ++y)
            for (std::size_t x = 0; x < 80; ++x)
                for (std::size_t c = 0; c < 3; ++c)
                    f.originals[s].pixels[3 * (y * 80 + x) + c] =
                        std::uint8_t((17 * x + 13 * y + 47 * c + 9 * s) % 256);
    f.refresh();
    f.photometry.supported = false;
    f.photometry.attempts = 100;
    f.photometry.reasons = {"controlled_unconfirmed_colour"};
    f.config.colour_policy = SeriesColourPolicy::original_colours_for_review;
    f.config.pixel_support = PixelSupport::complete_pixels;
    f.composition.original_colours_for_review = true;
    f.composition.pixel_support = PixelSupport::complete_pixels;
    std::fill(f.composition.source_index.begin(), f.composition.source_index.end(), 1);
    f.composition.source_deformations.resize(5);
    LocalDeformation d;
    d.radius = .3;
    d.centres = {{.98, .5}};
    d.coefficients = {{.02, .005}};
    d.displacement_bound = {.02, .005};
    d.lipschitz_bound = std::hypot(.02, .005) * 2.109375 / .3;
    f.composition.source_deformations[1] = d;
    const auto r = f.run();
    require(r.completed && r.coordinates.source_deformations[1] &&
                r.review_risk.size() == r.coverage_bits.size(),
            "Native nonlinear original-RGB rendering failed or omitted risk evidence");
    std::size_t checked = 0, extended = 0;
    for (std::size_t p = 0; p < r.coverage_bits.size(); ++p) {
        const long double x = r.canvas.origin_x + static_cast<long long>(p % r.canvas.width),
                          y = r.canvas.origin_y + static_cast<long long>(p / r.canvas.width);
        const long double u = (x + .5L) / 80, v = (y + .5L) / 64;
        long double lo = 0, hi = 1;
        for (int k = 0; k < 90; ++k) {
            const auto s = (lo + hi) / 2, rr = std::hypot(u - .02L * s - .98L, v - .005L * s - .5L) / .3L;
            const auto phi = rr >= 1 ? 0 : std::pow(1 - rr, 4) * (4 * rr + 1);
            if (s > phi)
                hi = s;
            else
                lo = s;
        }
        const auto s = (lo + hi) / 2;
        const auto sx = (u - .02L * s) * 80 - .5L, sy = (v - .005L * s) * 64 - .5L;
        const bool native = x >= -.5L && x < 79.5L && y >= -.5L && y < 63.5L,
                   moved = sx >= -.5L && sx < 79.5L && sy >= -.5L && sy < 63.5L;
        const auto bits = unsigned((native ? 29 : 0) | (moved ? 2 : 0));
        require(r.coverage_bits[p] == bits,
                "Native nonlinear coverage disagrees with independent scalar inverse");
        if (!bits)
            continue;
        const auto source = r.source_index[p];
        require(source < 5 && (bits & (1U << source)),
                "Native nonlinear owner is outside its original observations");
        const auto ax = std::clamp(source == 1 ? sx : x, 0.L, 79.L),
                   ay = std::clamp(source == 1 ? sy : y, 0.L, 63.L);
        const auto ix = std::size_t(ax), iy = std::size_t(ay);
        const auto fx = ax - ix, fy = ay - iy;
        for (std::size_t c = 0; c < 3; ++c) {
            long double expected = 0;
            for (std::size_t dy = 0; dy < 2; ++dy)
                for (std::size_t dx = 0; dx < 2; ++dx)
                    expected +=
                        (dx ? fx : 1 - fx) * (dy ? fy : 1 - fy) *
                        decode(f.originals[source].pixels[3 * (std::min(iy + dy, std::size_t(63)) * 80 +
                                                               std::min(ix + dx, std::size_t(79))) +
                                                          c]);
            require(
                std::abs(expected - r.linear_rgb[p][c]) < 2e-6L,
                "Native nonlinear RGB disagrees with independent original-gamma/bisection/bilinear oracle");
            ++checked;
        }
        extended += !native && moved;
    }
    require(checked >= 3 * 80 * 64 && extended > 0,
            "Native deformation check omitted original detail or moved border pixels");
    std::cout << "nonlinear native original RGB channels=" << checked << " added border pixels=" << extended
              << '\n';
}
void hdr() {
    Fixture f;
    f.photometry.frames[0].map.gain = {3, 3, 3};
    f.photometry.frames[0].map.bias = {-1, -1, -1};
    const auto r = f.run();
    require(r.completed && r.display_clipped_pixels == r.covered_pixels &&
                r.selected_native_clipped_taps == r.covered_pixels,
            "Native clipping/range accounting hid original or canonical coordinates");
    std::size_t negative = 0, above = 0;
    for (std::size_t p = 0; p < r.linear_rgb.size(); ++p)
        if (r.coverage_bits[p]) {
            const auto x = r.canvas.origin_x + static_cast<long long>(p % r.canvas.width),
                       y = r.canvas.origin_y + static_cast<long long>(p / r.canvas.width);
            const auto expected = (x + y) % 2 ? 2.F : -1.F;
            for (auto v : r.linear_rgb[p])
                require(v == expected, "Native affine map was clamped, applied twice or RGB8-resampled");
            negative += expected < 0;
            above += expected > 1;
        }
    require(negative == 96 && above == 96, "Signed native affine control was vacuous");
}
void seams() {
    Fixture f;
    std::fill(f.originals[0].pixels.begin(), f.originals[0].pixels.end(), 192);
    std::fill(f.originals[1].pixels.begin(), f.originals[1].pixels.end(), 32);
    f.refresh();
    for (std::size_t y = 0; y < f.composition.panorama.height; ++y)
        for (std::size_t x = 0; x < f.composition.panorama.width; ++x)
            f.composition.source_index[y * f.composition.panorama.width + x] = x < 2 ? 0 : 1;
    f.config.tile_width = 1;
    const auto first = f.run();
    f.config.tile_width = 7;
    const auto second = f.run();
    require(first.completed && !first.seam_supported && first.seam_edges == 12 &&
                first.conflicting_seam_edges == 12 && first.unknown_seam_edges == 0 &&
                first.maximum_seam_excess > .5 && first.linear_rgb == second.linear_rgb &&
                first.source_index == second.source_index && first.coverage_bits == second.coverage_bits &&
                first.seam_edges == second.seam_edges &&
                first.conflicting_seam_edges == second.conflicting_seam_edges &&
                first.seam_witnesses.size() == 12,
            "Native cross-tile/row source transitions escaped the directed seam audit");
    require(first.row_cache_bytes < first.linear_rgb.size() * f.originals.size() * 12,
            "Native renderer cached full warped source canvases instead of streamed rows");
}
void unknown() {
    Fixture f;
    f.geometry.diagnostic_poses[1][2] = 4;
    f.composition.panorama.width = 8;
    f.composition.source_index.resize(8 * 3);
    for (std::size_t y = 0; y < 3; ++y)
        for (std::size_t x = 0; x < 8; ++x)
            f.composition.source_index[8 * y + x] = x < 4 ? 0 : 1;
    f.composition.covered_pixels = 24;
    const auto r = f.run();
    require(r.completed && !r.seam_supported && r.covered_pixels == 384 && r.seam_edges == 12 &&
                r.unknown_seam_edges == 12 && r.conflicting_seam_edges == 0,
            "A native join without common observed gradient became a passed seam");
    std::size_t observed = 0;
    for (auto bits : r.coverage_bits)
        for (unsigned s = 0; s < 5; ++s)
            observed += bool(bits & (1U << s));
    require(observed == 5 * 192, "Unknown joins dropped unique original source observations");
}
void binding() {
    Fixture f;
    f.photometry.sampling_poses = f.geometry.diagnostic_poses;
    require(f.run().completed, "Measured identity calibration lost native geometry binding");
    auto stale = f;
    stale.geometry.diagnostic_poses[0][2] += .25;
    rejects([&] { (void)stale.run(); });
    stale = f;
    stale.composition.source_deformations.resize(5);
    require(stale.run().completed, "Empty and all-null nonlinear source slots differ");
    LocalDeformation field;
    field.radius = .3;
    field.centres = {{.5, .5}};
    field.coefficients = {{.001, 0}};
    require(certify_local_deformation(field), "Native binding control must be injective");
    stale.composition.source_deformations[0] = field;
    rejects([&] { (void)stale.run(); });
    stale.photometry.source_deformations = stale.composition.source_deformations;
    stale.photometry.sampling_geometry = "deformed_series_poses";
    require(stale.run().completed, "Bound analytical nonlinear calibration refused at native render");
    auto mixed = f;
    mixed.composition.convex_handoffs.push_back({});
    require(!mixed.run().completed &&
                mixed.run().status == "refused_convex_handoffs_not_transferred_at_native",
            "Native renderer silently ignored untransferred convex source provenance");
    auto gap = f;
    gap.composition.coverage_gaps.push_back({});
    require(!gap.run().completed && gap.run().status == "refused_coverage_gaps_not_reproved_at_native",
            "Native renderer silently inherited working-only no-data topology");
    auto bad = f;
    std::fill(bad.originals[0].pixels.begin(), bad.originals[0].pixels.end(), 10);
    rejects([&] { (void)bad.run(); });
    bad = f;
    ++bad.photometry.frames[0].stable_key;
    rejects([&] { (void)bad.run(); });
    bad = f;
    bad.composition.atlas_source_order = {0, 0, 2, 3, 4};
    rejects([&] { (void)bad.run(); });
    bad = f;
    bad.composition.source_index[0] = 9;
    rejects([&] { (void)bad.run(); });
    bad = f;
    bad.config.maximum_canvas_pixels = 10;
    const auto small = bad.run();
    require(!small.completed && small.linear_rgb.empty() && small.status == "refused_native_canvas_budget",
            "Native canvas budget failure allocated/published a raster");
    for (unsigned mask : {0U, 1U, 2U}) {
        bad = f;
        if (mask == 0)
            bad.geometry.geometry_supported = false;
        if (mask == 1)
            bad.photometry.supported = false;
        if (mask == 2)
            bad.composition.seam_supported = false;
        const auto refused = bad.run();
        require(!refused.completed && refused.linear_rgb.empty() && refused.source_index.empty(),
                "A working-stage refusal was bypassed by native rendering");
    }
}
void immutable() {
    Fixture f(2, 130, 260);
    bool changed = false;
    rejects([&] {
        (void)render_native_primary(f.originals, f.working, f.geometry, f.photometry, f.composition, f.config,
                                    [&](auto rows, auto) {
                                        if (rows >= 128 && !changed) {
                                            f.originals[0].pixels[0] ^= 1;
                                            changed = true;
                                        }
                                    });
    });
    require(changed, "Native source-mutation negative control never ran");
}
void ledger() {
    Fixture f(128, 128, 16);
    std::fill(f.originals[0].pixels.begin(), f.originals[0].pixels.end(), 192);
    std::fill(f.originals[1].pixels.begin(), f.originals[1].pixels.end(), 32);
    f.refresh();
    for (std::size_t y = 0; y < 4; ++y)
        for (std::size_t x = 0; x < 4; ++x)
            f.composition.source_index[y * 4 + x] = (x + y) % 2;
    std::size_t records = 0;
    const auto r = render_native_primary(
        f.originals, f.working, f.geometry, f.photometry, f.composition, f.config, {},
        [&](const NativeSeamObservation &o) {
            require(o.observed == 15 && o.second > o.first &&
                        (o.second - o.first == 1 || o.second - o.first == 128),
                    "Native seam ledger lost source observations or cardinal edge identity");
            double excess = 0;
            for (std::size_t c = 0; c < 3; ++c) {
                const auto gradient = std::max(std::abs(double(o.colours[0][c]) - o.colours[1][c]),
                                               std::abs(double(o.colours[2][c]) - o.colours[3][c]));
                excess = std::max(excess, std::abs(double(o.colours[0][c]) - o.colours[3][c]) - gradient);
            }
            require(o.excess == excess && excess > .5,
                    "Native seam ledger does not independently reproduce its exact gate");
            ++records;
        });
    require(r.completed && records == 768 && r.seam_edges == records &&
                r.emitted_seam_observations == records && r.conflicting_seam_edges == records &&
                r.seam_witnesses.size() == 512,
            "Native seam witness cap silently dropped validation measurements");
}
void repair() {
    Fixture f(64, 32, 128);
    std::fill(f.originals[0].pixels.begin(), f.originals[0].pixels.end(), 160);
    std::fill(f.originals[1].pixels.begin(), f.originals[1].pixels.end(), 128);
    for (std::size_t y = 0; y < 32; ++y)
        for (std::size_t c = 0; c < 3; ++c)
            f.originals[1].pixels[3 * (y * 64 + 29) + c] = 160;
    f.refresh();
    for (std::size_t y = 0; y < f.composition.panorama.height; ++y)
        for (std::size_t x = 0; x < f.composition.panorama.width; ++x)
            f.composition.source_index[y * f.composition.panorama.width + x] = x < 8 ? 0 : 1;
    const auto before = f.run();
    require(!before.seam_supported && before.conflicting_seam_edges == 32,
            "Native repair positive control had no real conflict");
    f.config.repair.enabled = true;
    f.config.repair.radius = 8;
    const auto repaired = f.run();
    require(repaired.completed && repaired.seam_supported && repaired.conflicting_seam_edges == 0 &&
                repaired.unknown_seam_edges == 0 && repaired.repair.initial_conflicts == 32 &&
                repaired.repair.feasible_cuts > 0 && repaired.repair.changed_pixels > 0 &&
                repaired.coverage_bits == before.coverage_bits &&
                repaired.covered_pixels == before.covered_pixels && repaired.selected_source_pixels[0] > 0 &&
                repaired.selected_source_pixels[1] > 0,
            "Native directed repair failed, deleted a source footprint or merely erased the complete source "
            "boundary");
    f.config.repair.maximum_nodes = 10;
    const auto limited = f.run();
    require(!limited.seam_supported && limited.repair.budget_refusals > 0 &&
                limited.source_index == before.source_index && limited.linear_rgb == before.linear_rgb,
            "Native repair node-budget refusal silently changed failed data");
    Fixture impossible(64, 32, 128);
    std::fill(impossible.originals[0].pixels.begin(), impossible.originals[0].pixels.end(), 192);
    std::fill(impossible.originals[1].pixels.begin(), impossible.originals[1].pixels.end(), 32);
    impossible.refresh();
    impossible.geometry.diagnostic_poses[1][2] = 8;
    impossible.composition.panorama.width = 24;
    impossible.composition.source_index.resize(24 * 8);
    impossible.composition.covered_pixels = 24 * 8;
    for (std::size_t y = 0; y < 8; ++y)
        for (std::size_t x = 0; x < 24; ++x)
            impossible.composition.source_index[y * 24 + x] = x < 12 ? 0 : 1;
    const auto failed = impossible.run();
    impossible.config.repair.enabled = true;
    const auto after = impossible.run();
    require(!after.seam_supported && after.repair.infeasible_cuts > 0 &&
                after.source_index == failed.source_index && after.linear_rgb == failed.linear_rgb,
            "Infeasible native seam constraints were hidden by a partial repair");
}
void oracle() {
    Fixture f;
    for (std::size_t s = 0; s < 5; ++s)
        for (std::size_t y = 0; y < 12; ++y)
            for (std::size_t x = 0; x < 16; ++x)
                for (std::size_t c = 0; c < 3; ++c)
                    f.originals[s].pixels[3 * (y * 16 + x) + c] =
                        std::uint8_t((17 * x + 13 * y + 31 * c + 19 * s) % 256);
    f.refresh();
    f.geometry.initial.graph.reference = 4;
    f.geometry.diagnostic_poses[0] = {1.03, .01, -.2, .04, .98, .15, .004, -.003, 1};
    f.photometry.frames[0].map = {{1.3, .8, 1.1}, {-.1, .04, -.02}};
    std::size_t channels = 0;
    for (auto kind : {SeriesSurfaceKind::planar, SeriesSurfaceKind::cylindrical}) {
        f.composition.surface = {kind, 6.3, {1.6, 1.4}};
        const auto r = f.run();
        std::vector<std::array<long double, 9>> inverse;
        for (const auto &m : r.coordinates.poses) {
            std::array<long double, 9> h;
            std::copy(m.begin(), m.end(), h.begin());
            inverse.push_back(
                {h[4] * h[8] - h[5] * h[7], h[2] * h[7] - h[1] * h[8], h[1] * h[5] - h[2] * h[4],
                 h[5] * h[6] - h[3] * h[8], h[0] * h[8] - h[2] * h[6], h[2] * h[3] - h[0] * h[5],
                 h[3] * h[7] - h[4] * h[6], h[1] * h[6] - h[0] * h[7], h[0] * h[4] - h[1] * h[3]});
        }
        for (std::size_t p = 0; p < r.linear_rgb.size(); ++p) {
            long double x = r.canvas.origin_x + static_cast<long long>(p % r.canvas.width),
                        y = r.canvas.origin_y + static_cast<long long>(p / r.canvas.width);
            if (kind == SeriesSurfaceKind::cylindrical) {
                const auto &s = r.coordinates.surface;
                const auto angle = (x - s.principal.x) / s.focal;
                x = s.principal.x + s.focal * std::tan(angle);
                y = s.principal.y + (y - s.principal.y) / std::cos(angle);
            }
            unsigned bits = 0;
            std::array<std::array<long double, 3>, 5> expected{};
            for (std::size_t s = 0; s < 5; ++s) {
                const auto &m = inverse[s];
                const auto z = m[6] * x + m[7] * y + m[8];
                auto sx = (m[0] * x + m[1] * y + m[2]) / z, sy = (m[3] * x + m[4] * y + m[5]) / z;
                if (sx < -1e-9L || sy < -1e-9L || sx > 15 + 1e-9L || sy > 11 + 1e-9L)
                    continue;
                bits |= 1U << s;
                sx = std::clamp(sx, 0.L, 15.L);
                sy = std::clamp(sy, 0.L, 11.L);
                const auto ix = std::size_t(sx), iy = std::size_t(sy);
                const auto u = sx - ix, v = sy - iy;
                for (std::size_t c = 0; c < 3; ++c) {
                    long double colour = 0;
                    for (std::size_t yy = 0; yy < 2; ++yy)
                        for (std::size_t xx = 0; xx < 2; ++xx)
                            colour +=
                                (xx ? u : 1 - u) * (yy ? v : 1 - v) *
                                decode(f.originals[s].pixels[3 * (std::min(iy + yy, std::size_t(11)) * 16 +
                                                                  std::min(ix + xx, std::size_t(15))) +
                                                             c]);
                    expected[s][c] =
                        f.photometry.frames[s].map.gain[c] * colour + f.photometry.frames[s].map.bias[c];
                }
            }
            require(bits == r.coverage_bits[p],
                    "Native coverage differs from independent all-source inverse oracle");
            if (!bits) {
                require(r.source_index[p] == 255, "Unknown native pixel acquired a source");
                continue;
            }
            const auto source = r.source_index[p];
            require(source < 5 && (bits & (1U << source)),
                    "Native primary selected an absent original sample");
            for (std::size_t c = 0; c < 3; ++c) {
                require(std::abs(expected[source][c] - r.linear_rgb[p][c]) < 2e-6L,
                        "Native RGB differs from independent original-code/gamma/adjugate oracle");
                ++channels;
            }
        }
    }
    require(channels > 1000, "Native all-source pixel oracle was vacuous");
    std::cout << "native independent original RGB channels=" << channels << '\n';
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Expected native rendering test name");
        const std::string_view name = argv[1];
        if (name == "detail")
            detail();
        else if (name == "pixel_cells")
            pixel_cells();
        else if (name == "deformed_originals")
            deformed_originals();
        else if (name == "review_contract")
            review_contract();
        else if (name == "hdr")
            hdr();
        else if (name == "seams")
            seams();
        else if (name == "unknown")
            unknown();
        else if (name == "binding")
            binding();
        else if (name == "immutable")
            immutable();
        else if (name == "oracle")
            oracle();
        else if (name == "ledger")
            ledger();
        else if (name == "repair")
            repair();
        else
            throw std::invalid_argument("Unknown native rendering test");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
