#include "panorama/native_blend.hpp"
#include "panorama/resampling.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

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
    require(rejected, "Invalid native blend input was accepted");
}
struct Fixture {
    std::vector<RgbImage> originals, working_images;
    SeriesPipelineResult geometry;
    SeriesPhotometry photometry;
    SeriesComposition work;
    NativeRenderConfig render;
    Fixture() {
        for (std::size_t i = 0; i < 5; ++i)
            originals.push_back({32, 16, std::vector<std::uint8_t>(32 * 16 * 3, std::uint8_t(128 + 4 * i))});
        render.working_pixel_budget = 128;
        geometry.geometry_supported = true;
        geometry.diagnostic_poses.assign(5, identity_homography);
        photometry.supported = true;
        photometry.reference = 4;
        photometry.frames.resize(5);
        refresh();
    }
    void refresh() {
        working_images.clear();
        for (std::size_t i = 0; i < 5; ++i) {
            working_images.push_back(prepare_working_rgb(originals[i], render.working_pixel_budget).image);
            auto &f = photometry.frames[i];
            f.stable_key = rgb8_fingerprint(working_images.back());
            f.native_measured = true;
            f.measurements = 32;
            f.canonical_quantization_sigma = .001;
        }
        const auto w = working_images[0].width, h = working_images[0].height;
        work.completed = work.seam_supported = true;
        work.panorama = {w, h,
                         std::vector<std::uint8_t>(3 * w * h, 250)}; // Deliberately wrong working colour.
        work.source_index.resize(w * h);
        work.covered_pixels = w * h;
        work.atlas_source_order = {0, 1, 2, 3, 4};
        work.blends.clear();
        for (std::size_t y = 0; y < h; ++y)
            for (std::size_t x = 0; x < w; ++x) {
                const auto p = y * w + x;
                work.source_index[p] = x < w / 2 ? 0 : 1;
                SeriesBlendPixel b;
                b.pixel = p;
                b.low_frequency = true;
                b.weights[1] = float(x + 1) / float(w + 1);
                b.weights[0] = 1 - b.weights[1];
                work.blends.push_back(b);
            }
    }
    NativePrimaryComposition primary() const {
        return render_native_primary(originals, working_images, geometry, photometry, work, render);
    }
};
void transfer() {
    Fixture f;
    const auto base = f.primary(), frozen = base;
    const auto r = blend_native_originals(f.originals, base, f.work);
    require(r.completed && r.edges_supported && !r.blends.empty() &&
                r.audited_edges > r.fixed_primary_edges &&
                r.fixed_primary_squared_excess_after < r.fixed_primary_squared_excess_before,
            "Native transfer did not smooth the fixed original seam or audit "
            "same-primary edges");
    // Missing working interpolation footprints at the border must abstain.
    const auto left = 8 * base.canvas.width + 15, right = left + 1;
    require(std::abs(double(r.linear_rgb[left][0]) - r.linear_rgb[right][0]) <
                .1 * std::abs(double(base.linear_rgb[left][0]) - base.linear_rgb[right][0]),
            "Native supported interior seam did not become a smooth transition");
    for (const auto &b : r.blends) {
        long double sum = 0;
        for (std::size_t s = 0; s < 5; ++s) {
            const auto code = f.originals[s].pixels[0] / 255.L;
            const auto linear = std::pow((code + .055L) / 1.055L, 2.4L);
            sum += b.weights[s] * linear;
        }
        for (auto v : r.linear_rgb[b.pixel])
            require(std::abs(v - sum) < 1e-7L && v < .3F,
                    "Native blend is not original RGB with its published "
                    "original-slot weights");
    }
    require(base.linear_rgb == frozen.linear_rgb && base.coverage_bits == frozen.coverage_bits &&
                base.source_index == frozen.source_index &&
                base.coordinates.poses == frozen.coordinates.poses,
            "Native blending modified immutable primary/coverage/poses");
    const auto again = blend_native_originals(f.originals, base, f.work);
    require(r.linear_rgb == again.linear_rgb && r.blends.size() == again.blends.size(),
            "Native transfer is nondeterministic");
}
void detail() {
    Fixture f;
    for (auto &im : f.originals)
        for (std::size_t p = 0; p < im.width * im.height; ++p)
            for (std::size_t c = 0; c < 3; ++c)
                im.pixels[3 * p + c] = p % 2 ? 180 : 80;
    f.refresh();
    f.photometry.frames[1].map.bias = {.01, .01, .01};
    const auto base = f.primary();
    const auto r = blend_native_originals(f.originals, base, f.work);
    require(r.completed && r.edges_supported && r.blends.empty() && r.detail_refusals > 0 &&
                r.linear_rgb == base.linear_rgb,
            "Native high-frequency detail was blurred using low-resolution "
            "texture evidence");
}
void clipping() {
    Fixture f;
    std::fill(f.originals[1].pixels.begin(), f.originals[1].pixels.end(), 255);
    f.refresh();
    f.photometry.frames[1].map.gain = {.22, .22, .22};
    const auto base = f.primary();
    const auto r = blend_native_originals(f.originals, base, f.work);
    require(r.blends.empty() && r.clipped_refusals > 0 && r.linear_rgb == base.linear_rgb,
            "Mapped agreement hid clipped native contributor codes");
    Fixture g;
    std::fill(g.work.source_index.begin(), g.work.source_index.end(), 0);
    g.photometry.frames[1].map.bias = {.1, .1, .1};
    const auto colour_base = g.primary();
    const auto colour = blend_native_originals(g.originals, colour_base, g.work);
    require(colour.blends.empty() && colour.colour_refusals > 0 &&
                colour.linear_rgb == colour_base.linear_rgb,
            "Disagreeing native colour was hidden by supported working blend weights");
}
void guard() {
    Fixture f;
    for (auto &im : f.originals)
        std::fill(im.pixels.begin(), im.pixels.end(), 128);
    f.refresh();
    f.photometry.frames[1].map.bias = {.055, .055, .055};
    f.photometry.frames[2].map.bias = {-.055, -.055, -.055};
    std::fill(f.work.source_index.begin(), f.work.source_index.end(), 0);
    for (auto &b : f.work.blends) {
        b.weights = {};
        b.weights[0] = .1F;
        b.weights[b.pixel % f.work.panorama.width < f.work.panorama.width / 2 ? 1 : 2] = .9F;
    }
    // A discontinuity in two mixtures INSIDE ONE primary label. Equal-label
    // edge skipping would falsely accept it. Use no reduction to make it sharp.
    f.render.working_pixel_budget = 512;
    f.refresh();
    std::fill(f.work.source_index.begin(), f.work.source_index.end(), 0);
    for (auto &b : f.work.blends) {
        b.weights = {};
        b.weights[0] = .1F;
        b.weights[b.pixel % 32 < 16 ? 1 : 2] = .9F;
    }
    const auto base = f.primary();
    const auto r = blend_native_originals(f.originals, base, f.work);
    require(r.edges_supported && r.blocked_edges > 0 && r.restored_pixels > 0 && !r.blends.empty() &&
                r.fixed_primary_edges == 0 && r.maximum_excess <= .06,
            "Native blend guard skipped unsafe equal-primary edges or globally "
            "discarded safe mixtures");
}
void binding() {
    Fixture f;
    const auto base = f.primary();
    f.originals[0].pixels[0] ^= 1;
    rejects([&] { (void)blend_native_originals(f.originals, base, f.work); });
    f.originals[0].pixels[0] ^= 1;
    auto changed = base;
    for (auto &rgb : changed.linear_rgb)
        rgb[0] += .001F;
    rejects([&] { (void)blend_native_originals(f.originals, changed, f.work); });
    changed = base;
    changed.seam_supported = false;
    require(!blend_native_originals(f.originals, changed, f.work).completed,
            "Native blending painted over an unsupported primary");
    const std::array<LocalDisplacement, 1> observation{{{{.5, .5}, {.001, 0}}}};
    f.work.source_deformations.resize(f.originals.size());
    f.work.source_deformations[0] = fit_local_deformation(observation, .2).proposed;
    require(blend_native_originals(f.originals, base, f.work).status ==
                "refused_unlifted_local_geometry_or_subpixel_evidence",
            "Native weight transfer silently ignored a changed local source geometry");
    f.work.source_deformations.clear();
    f.work.subpixel_seams.push_back({});
    require(!blend_native_originals(f.originals, base, f.work).completed,
            "Native weight transfer silently discarded subpixel seam evidence");
    f.work.subpixel_seams.clear();
    Fixture g;
    g.geometry.diagnostic_poses[1][2] = 2;
    const auto partial = g.primary();
    const auto mixed = blend_native_originals(g.originals, partial, g.work);
    require(mixed.completed && mixed.edges_supported && mixed.footprint_refusals > 0,
            "Native blend failed to abstain on an absent original contributor");
    for (const auto &b : mixed.blends)
        for (std::size_t s = 0; s < 15; ++s)
            require(!b.weights[s] || (partial.coverage_bits[b.pixel] & (1U << s)),
                    "Native blend invented an original footprint");
    for (auto &b : g.work.blends)
        b.radiometric_band = true;
    const auto band = blend_native_originals(g.originals, partial, g.work);
    require(band.blends.empty() && band.linear_rgb == partial.linear_rgb,
            "Native transfer interpreted a low-band operator as a convex RGB mixture");
}
void invalid() {
    Fixture f;
    const auto base = f.primary();
    for (auto value : {-1.F, std::numeric_limits<float>::quiet_NaN(), 2.F}) {
        auto work = f.work;
        work.blends[0].weights[0] = value;
        rejects([&] { (void)blend_native_originals(f.originals, base, work); });
    }
    auto work = f.work;
    work.blends.push_back(work.blends[0]);
    rejects([&] { (void)blend_native_originals(f.originals, base, work); });
    NativeBlendConfig c;
    c.maximum_blended_pixels = 1;
    rejects([&] { (void)blend_native_originals(f.originals, base, f.work, c); });
    c.maximum_native_gradient = .1;
    rejects([&] { (void)blend_native_originals(f.originals, base, f.work, c); });
}
void range() {
    Fixture f;
    f.photometry.frames[0].map.bias = {-1, -1, -1};
    f.photometry.frames[1].map.bias = {-1, -1, -1};
    const auto base = f.primary();
    const auto r = blend_native_originals(f.originals, base, f.work);
    require(!r.blends.empty(), "Signed canonical mixing control was vacuous");
    for (const auto &b : r.blends)
        for (auto v : r.linear_rgb[b.pixel])
            require(v < 0, "Native mixture silently clamped canonical floating values");
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Expected native blend test name");
        const std::string_view name(argv[1]);
        if (name == "transfer")
            transfer();
        else if (name == "detail")
            detail();
        else if (name == "clipping")
            clipping();
        else if (name == "guard")
            guard();
        else if (name == "binding")
            binding();
        else if (name == "invalid")
            invalid();
        else if (name == "range")
            range();
        else
            throw std::invalid_argument("Unknown native blend test");
        std::cout << "native blend " << name << " passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
