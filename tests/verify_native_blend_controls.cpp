#include "evidence_space.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/native_blend.hpp"
#include "panorama/native_render_visualization.hpp"
#include "panorama/resampling.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {
using namespace panorama;
namespace fs = std::filesystem;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
long double decode(std::uint8_t code) {
    const auto value = code / 255.L;
    return value <= .04045L ? value / 12.92L : std::pow((value + .055L) / 1.055L, 2.4L);
}
void check(const fs::path &path, const fs::path &root) {
    const auto image = read_rgb8(path, 1'000'000);
    const auto area = checked_area(image.width, image.height);
    // Operator control, not an independently captured panorama: five identical
    // native real-photo views with KNOWN opposite canonical biases. Geometry
    // and maps are deliberately mocked to isolate transfer/detail preservation.
    std::vector<RgbImage> originals(5, image), working;
    NativeRenderConfig config;
    config.working_pixel_budget = area / 4;
    SeriesPipelineResult geometry;
    geometry.geometry_supported = true;
    geometry.diagnostic_poses.assign(5, identity_homography);
    SeriesPhotometry photometry;
    photometry.supported = true;
    photometry.reference = 4;
    photometry.frames.resize(5);
    for (std::size_t s = 0; s < 5; ++s) {
        working.push_back(prepare_working_rgb(originals[s], config.working_pixel_budget).image);
        auto &frame = photometry.frames[s];
        frame.stable_key = rgb8_fingerprint(working.back());
        frame.native_measured = true;
        frame.measurements = 32;
        frame.canonical_quantization_sigma = .001;
    }
    photometry.frames[0].map.bias = {.012, .012, .012};
    photometry.frames[1].map.bias = {-.012, -.012, -.012};
    SeriesComposition work;
    const auto ww = working[0].width, wh = working[0].height;
    work.panorama = {ww, wh, std::vector<std::uint8_t>(3 * ww * wh, 250)};
    work.completed = work.seam_supported = true;
    work.covered_pixels = ww * wh;
    work.source_index.resize(ww * wh);
    work.atlas_source_order = {0, 1, 2, 3, 4};
    for (std::size_t y = 0; y < wh; ++y)
        for (std::size_t x = 0; x < ww; ++x) {
            const auto p = y * ww + x;
            work.source_index[p] = x < ww / 2 ? 0 : 1;
            SeriesBlendPixel blend;
            blend.pixel = p;
            blend.low_frequency = true; // Must NOT override texture in original photo.
            blend.weights[0] = blend.weights[1] = .5F;
            work.blends.push_back(blend);
        }
    const auto base = render_native_primary(originals, working, geometry, photometry, work, config);
    require(base.completed && base.seam_supported, "Real-photo native operator baseline was not supported");
    const auto result = blend_native_originals(originals, base, work);
    require(result.completed && result.edges_supported && !result.blends.empty(),
            "Real-photo native transfer was vacuous");
    std::vector<std::uint8_t> mixed(area);
    for (const auto &b : result.blends)
        mixed[b.pixel] = 1;
    long double before = 0, after = 0, maximum_mixed_error = 0;
    std::size_t detail_pixels = 0;
    RgbImage before_error = image, after_error = image, detail_mask = image;
    for (std::size_t p = 0; p < area; ++p) {
        bool detail = false;
        for (auto q :
             {p % image.width ? p - 1 : area, p % image.width + 1 < image.width ? p + 1 : area,
              p >= image.width ? p - image.width : area, p + image.width < area ? p + image.width : area})
            if (q != area)
                for (std::size_t ch = 0; ch < 3; ++ch) {
                    // Independent long-double decoding; the fixture's pixel
                    // geometry is exactly identity even though work is smaller.
                    const auto a = float(decode(image.pixels[3 * p + ch])),
                               b = float(decode(image.pixels[3 * q + ch]));
                    detail |= std::abs(double(a) - b) > .003;
                }
        if (detail) {
            ++detail_pixels;
            require(!mixed[p] && result.linear_rgb[p] == base.linear_rgb[p],
                    "Real-photo detail was changed by smooth working-weight transfer");
        }
        for (std::size_t ch = 0; ch < 3; ++ch) {
            const auto truth = decode(image.pixels[3 * p + ch]);
            const auto a = base.linear_rgb[p][ch] - truth, b = result.linear_rgb[p][ch] - truth;
            before += a * a;
            after += b * b;
            if (mixed[p])
                maximum_mixed_error = std::max(maximum_mixed_error, std::abs(b));
            before_error.pixels[3 * p + ch] =
                std::uint8_t(std::lround(255 * std::min(1.L, 20 * std::abs(a))));
            after_error.pixels[3 * p + ch] = std::uint8_t(std::lround(255 * std::min(1.L, 20 * std::abs(b))));
            detail_mask.pixels[3 * p + ch] = detail ? 255 : 0;
        }
    }
    before /= 3 * area;
    after /= 3 * area;
    require(detail_pixels > area / 10 && after < before && maximum_mixed_error < 1e-7L,
            "Real-photo native mixture worsened known bias truth or failed to preserve texture");
    write_native_primary(root / "primary", base);
    write_native_blend(root / "blend", base, work, result);
    write_rgb_png(root / "error-before-x20.png", before_error);
    write_rgb_png(root / "error-after-x20.png", after_error);
    write_rgb_png(root / "untouched-detail-mask.png", detail_mask);
    using namespace detail::raster;
    Canvas sheet(1440, 900);
    sheet.rectangle(0, 0, 1440, 105, ink);
    sheet.text(24, 20, "REAL PHOTO / CONTROLLED KNOWN BIAS / NATIVE RGB", 3, white);
    sheet.text(24, 70, "OPERATOR CONTROL - NOT INDEPENDENT VIEWS OR AUTOMATIC ALIGNMENT", 2, white);
    sheet.fit(image, 24, 145, 448, 300, true);
    sheet.fit(detail_mask, 496, 145, 448, 300, true);
    sheet.fit(read_rgb8(root / "blend/blend-mask.png"), 968, 145, 448, 300, true);
    sheet.text(24, 460, "REAL ORIGINAL", 2);
    sheet.text(496, 460, "NATIVE DETAIL - UNCHANGED", 2);
    sheet.text(968, 460, "ACTUAL BLEND MASK", 2);
    sheet.fit(before_error, 24, 520, 684, 300, true);
    sheet.fit(after_error, 732, 520, 684, 300, true);
    sheet.text(24, 837, "ERROR BEFORE X20", 2);
    sheet.text(732, 837, "ERROR AFTER X20", 2);
    sheet.save(root / "control-sheet.png");
    std::ofstream json(root / "verification.json");
    json << std::setprecision(17)
         << "{\"real_photo_control\":true,\"independent_captures\":false,\"automatic_alignment_test\":false,"
            "\"known_canonical_bias\":0.012,\"width\":"
         << image.width << ",\"height\":" << image.height << ",\"blended_pixels\":" << result.blends.size()
         << ",\"native_detail_pixels_unchanged\":" << detail_pixels << ",\"mse_before\":" << double(before)
         << ",\"mse_after\":" << double(after) << ",\"maximum_mixed_error\":" << double(maximum_mixed_error)
         << ",\"all_affected_edges_supported\":true,\"native_quality_certified\":false}\n";
    json.flush();
    require(bool(json), "Cannot save real-photo native blend oracle");
    std::cout << path.filename() << " blended " << result.blends.size() << " detail unchanged "
              << detail_pixels << " MSE " << double(before) << " -> " << double(after) << std::endl;
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 3, "Usage: panorama_verify_native_blend_controls REAL_PHOTO_DIR EVIDENCE_PARENT");
        const auto root =
            fs::absolute(fs::path(argv[2])) /
            ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        verification::require_evidence_space(root, 512ULL * 1024 * 1024);
        require(!fs::exists(root), "Native blend control evidence already exists");
        for (const auto *name : {"coffee", "camera", "astronaut"})
            check(fs::path(argv[1]) / (std::string(name) + ".png"), root / name);
        std::cout << "evidence " << root << std::endl;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
