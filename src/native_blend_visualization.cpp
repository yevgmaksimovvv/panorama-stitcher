#include "panorama/codecs.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/framing.hpp"
#include "panorama/native_blend.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace panorama {
void write_native_blend(const std::filesystem::path &root, const NativePrimaryComposition &base,
                        const SeriesComposition &working, const NativeBlendResult &r,
                        const NativeBlendConfig &config) {
    namespace fs = std::filesystem;
    if (fs::exists(root) || !r.completed || !r.edges_supported ||
        r.linear_rgb.size() != base.linear_rgb.size())
        throw std::invalid_argument("Native blend output must be new and edge-supported");
    const auto width = base.canvas.width, height = base.canvas.height, area = checked_area(width, height);
    const auto sources = base.coordinates.poses.size();
    if (area > 32'000'000 || sources < 5 || sources > 15 || base.linear_rgb.size() != area ||
        base.coverage_bits.size() != area || base.source_index.size() != area)
        throw std::invalid_argument("Native blend export lost immutable baseline dimensions");
    std::size_t last = 0;
    bool first = true;
    for (const auto &b : r.blends) {
        if (b.pixel >= area || !base.coverage_bits[b.pixel] || (!first && b.pixel <= last))
            throw std::invalid_argument("Invalid/duplicate native blend output pixel");
        first = false;
        last = b.pixel;
        double sum = 0;
        std::size_t contributors = 0;
        for (std::size_t s = 0; s < 15; ++s) {
            const auto w = b.weights[s];
            if (!std::isfinite(w) || w < 0 || w > 1 ||
                (w && (s >= sources || !(base.coverage_bits[b.pixel] & (1U << s)))))
                throw std::invalid_argument("Invalid native blend output provenance");
            sum += w;
            contributors += w > 0;
        }
        if (std::abs(sum - 1) > 2e-6 || contributors < 2)
            throw std::invalid_argument("Non-convex native blend output provenance");
    }
    fs::create_directories(root);
    std::ofstream parameters(root / "config.csv");
    parameters << std::setprecision(17)
               << "maximum_native_gradient,maximum_colour_difference,seam_threshold\n"
               << config.maximum_native_gradient << ',' << config.maximum_colour_difference << ','
               << base.conflict_threshold << '\n';
    parameters.flush();
    if (!parameters)
        throw std::runtime_error("Cannot save native blend frozen thresholds");
    std::ofstream kinds(root / "working-blend-kinds.csv");
    kinds << "pixel,low_texture,band\n";
    for (const auto &b : working.blends)
        kinds << b.pixel << ',' << unsigned(b.low_frequency) << ',' << unsigned(b.radiometric_band) << '\n';
    kinds.flush();
    if (!kinds)
        throw std::runtime_error("Cannot save working blend operator identity");
    std::ofstream counts(root / "counts.csv");
    counts
        << std::setprecision(17)
        << "blended,audited_edges,fixed_edges,conflicts,unknown,maximum_excess,squared_before,squared_after\n"
        << r.blends.size() << ',' << r.audited_edges << ',' << r.fixed_primary_edges << ','
        << r.conflicting_edges << ',' << r.unknown_edges << ',' << r.maximum_excess << ','
        << r.fixed_primary_squared_excess_before << ',' << r.fixed_primary_squared_excess_after << '\n';
    counts.flush();
    if (!counts)
        throw std::runtime_error("Cannot save native blend independent-check counters");
    RgbImage before{width, height, std::vector<std::uint8_t>(3 * area)}, after = before, mask = before;
    std::vector<std::uint8_t> observed(area);
    std::ofstream weights(root / "weights.csv");
    weights << std::setprecision(17) << "pixel";
    for (std::size_t s = 0; s < 15; ++s)
        weights << ",w" << s;
    weights << '\n';
    for (const auto &b : r.blends) {
        weights << b.pixel;
        for (auto w : b.weights)
            weights << ',' << w;
        weights << '\n';
        for (std::size_t c = 0; c < 3; ++c)
            mask.pixels[3 * b.pixel + c] = 255;
    }
    weights.flush();
    if (!weights)
        throw std::runtime_error("Cannot save native blend original-slot weights");
    for (std::size_t p = 0; p < area; ++p) {
        if (!mask.pixels[3 * p] && r.linear_rgb[p] != base.linear_rgb[p])
            throw std::invalid_argument("Untracked native blend modification during export");
        observed[p] = base.coverage_bits[p] != 0;
        for (std::size_t c = 0; c < 3; ++c) {
            const auto encode = [&](float v) {
                if (!std::isfinite(v))
                    throw std::invalid_argument("Nonfinite native blend export");
                return observed[p]
                           ? std::uint8_t(std::lround(255 * linear_to_srgb(std::clamp(double(v), 0., 1.))))
                           : std::uint8_t(0);
            };
            before.pixels[3 * p + c] = encode(base.linear_rgb[p][c]);
            after.pixels[3 * p + c] = encode(r.linear_rgb[p][c]);
        }
    }
    write_rgb_pfm(root / "native-linear.pfm", width, height, r.linear_rgb);
    write_rgb_png(root / "diagnostic-blended.png", after);
    write_rgb_png(root / "blend-mask.png", mask);
    const auto framing = maximum_observed_rectangle(width, height, observed);
    if (!framing)
        throw std::logic_error("Native blend lost its observed presentation rectangle");
    write_rgb_png(root / "diagnostic-blended-framed.png", crop_rgb(after, *framing));
    using namespace detail::raster;
    Canvas sheet(1680, 1000);
    sheet.rectangle(0, 0, 1680, 100, ink);
    sheet.text(24, 20, "NATIVE WEIGHT TRANSFER / ORIGINAL RGB ONLY", 3, white);
    sheet.text(24, 68, "SAME COVERAGE - POSES - COLOUR MAPS / LOW-TEXTURE CANDIDATE ONLY", 2, white);
    sheet.text(24, 122, "BEFORE / SAFE PRIMARY", 2);
    sheet.fit(crop_rgb(before, *framing), 24, 155, 1632, 350, true);
    sheet.text(24, 526, "AFTER / GUARDED ORIGINAL-RGB MIX", 2);
    sheet.fit(crop_rgb(after, *framing), 24, 559, 1632, 350, true);
    sheet.text(24, 931,
               "BLENDED " + std::to_string(r.blends.size()) + " / RESTORED " +
                   std::to_string(r.restored_pixels) + " / FAILED EDGES " +
                   std::to_string(r.conflicting_edges) + " / UNKNOWN " + std::to_string(r.unknown_edges),
               2);
    sheet.text(24, 970,
               "NOT A FINAL QUALITY CERTIFICATE / DETAIL AREAS ABSTAIN / NO "
               "WORKING RGB UPSCALING",
               2, muted);
    sheet.save(root / "comparison.png");
    std::ofstream json(root / "metrics.json");
    json << std::setprecision(17)
         << "{\"completed\":true,\"original_rgb_only\":true,\"working_rgb_"
            "enlarged\":false,"
            "\"coverage_poses_maps_unchanged\":true,\"native_quality_certified\":"
            "false,\"final_panorama_certified\":false,"
            "\"edges_supported\":"
         << (r.edges_supported ? "true" : "false")
         << ",\"maximum_native_gradient\":" << config.maximum_native_gradient
         << ",\"maximum_colour_difference\":" << config.maximum_colour_difference
         << ",\"unchanged_seam_threshold\":" << base.conflict_threshold
         << ",\"attempted_pixels\":" << r.attempted_pixels
         << ",\"footprint_refusals\":" << r.footprint_refusals
         << ",\"clipped_refusals\":" << r.clipped_refusals << ",\"detail_refusals\":" << r.detail_refusals
         << ",\"colour_refusals\":" << r.colour_refusals << ",\"primary_refusals\":" << r.primary_refusals
         << ",\"unchanged_pixels\":" << r.unchanged_pixels << ",\"proposed_pixels\":" << r.proposed_pixels
         << ",\"blended_pixels\":" << r.blends.size() << ",\"restored_pixels\":" << r.restored_pixels
         << ",\"blocked_edges\":" << r.blocked_edges << ",\"audited_edges\":" << r.audited_edges
         << ",\"fixed_primary_edges\":" << r.fixed_primary_edges
         << ",\"conflicting_edges\":" << r.conflicting_edges << ",\"unknown_edges\":" << r.unknown_edges
         << ",\"maximum_excess\":" << r.maximum_excess
         << ",\"fixed_primary_squared_excess_before\":" << r.fixed_primary_squared_excess_before
         << ",\"fixed_primary_squared_excess_after\":" << r.fixed_primary_squared_excess_after << "}\n";
    json.flush();
    if (!json)
        throw std::runtime_error("Cannot save native blend diagnostics");
}
} // namespace panorama
