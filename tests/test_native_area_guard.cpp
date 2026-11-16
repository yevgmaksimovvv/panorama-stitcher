#include "panorama/codecs.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/filters.hpp"
#include "panorama/native_area_fragments.hpp"
#include "panorama/native_area_guard.hpp"
#include "panorama/native_area_raster.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
using namespace panorama;
namespace {
using Colour = std::array<float, 3>;
void require(bool v, const char *m) {
    if (!v)
        throw std::runtime_error(m);
}
const NativeAreaContrast flat = [](auto, auto, bool) {
    return std::optional{std::array<double, 3>{0, 0, 0}};
};
void analytic() {
    const std::vector<Colour> primary{{.2F, .1F, 0}, {0, 0, 0}}, mixture{{0, 0, 0}, {0, 0, 0}};
    const auto r = guard_native_area_preference(2, 1, std::array<std::uint8_t, 2>{1, 1},
                                                std::array<std::uint8_t, 2>{1, 0}, primary, mixture, flat);
    require(r.feasible && r.mixed_components == 1 && r.primary_only_components == 0 && r.checked_edges == 1,
            "Unsafe area primary was not constrained");
    const auto analytic = .06 / double(primary[0][0]);
    require(r.primary_weights[0] <= analytic && analytic - r.primary_weights[0] < 2e-7,
            "Area preference differs from independent scalar feasible-interval endpoint");
    require(r.rgb[0][0] <= .06 && r.rgb[0][0] > .0599999 && r.maximum_excess <= .06,
            "Area preference relaxed actual float seam bound");
}
void components() {
    std::vector<Colour> primary(7, Colour{.2F, .2F, .2F}), mixture = primary;
    const std::vector<std::uint8_t> observed{1, 1, 0, 1, 1, 1, 1}, variable{1, 0, 0, 1, 1, 0, 0};
    primary[0] = {.4F, .4F, .4F};
    mixture[0] = {.2F, .2F, .2F};
    mixture[3] = {.21F, .21F, .21F};
    mixture[4] = {.21F, .21F, .21F};
    const auto r = guard_native_area_preference(7, 1, observed, variable, primary, mixture, flat);
    require(r.feasible && r.mixed_components == 1 && r.primary_only_components == 1,
            "Unrelated area components shared a blur coordinate");
    require(r.rgb[3] == primary[3] && r.rgb[4] == primary[4] && r.rgb[5] == primary[5],
            "Safe selected-source detail was needlessly averaged");
    require(r.primary_weights[r.component[0]] < 1 && r.primary_weights[r.component[3]] == 1,
            "Area preference component weights differ");
    const NativeAreaContrast mixed_only = [](auto, auto,
                                             bool primary_only) -> std::optional<std::array<double, 3>> {
        return primary_only ? std::nullopt : std::optional{std::array<double, 3>{0, 0, 0}};
    };
    const auto m = guard_native_area_preference(7, 1, observed, variable, primary, mixture, mixed_only);
    require(m.feasible && m.primary_only_components == 0 && m.primary_weights[m.component[3]] < 1,
            "Unobserved primary-only contrast was invented from mixture evidence");
}
void refusal() {
    const std::array<Colour, 2> p{{{.4F, 0, 0}, {0, 0, 0}}};
    const std::array<std::uint8_t, 2> observed{1, 1}, variable{1, 0};
    auto r = guard_native_area_preference(2, 1, observed, variable, p, p, flat);
    require(!r.feasible && r.rgb.empty() && r.status == "refused_infeasible_area_preference_interval",
            "Infeasible area preference adopted partial RGB");
    const NativeAreaContrast unknown = [](auto, auto, bool) -> std::optional<std::array<double, 3>> {
        return {};
    };
    r = guard_native_area_preference(2, 1, observed, variable, p, p, unknown);
    require(!r.feasible && r.rgb.empty(), "Unknown area contrast became a safe seam");
    bool failed = false;
    try {
        (void)guard_native_area_preference(2, 1, observed, std::array<std::uint8_t, 2>{0, 0}, p,
                                           std::array<Colour, 2>{}, flat);
    } catch (const std::invalid_argument &) {
        failed = true;
    }
    require(failed, "Changing fixed area pixels accepted");
    const NativeAreaContrast invalid = [](auto, auto, bool) {
        return std::optional{std::array<double, 3>{-1, 0, 0}};
    };
    failed = false;
    try {
        (void)guard_native_area_preference(2, 1, observed, variable, p, p, invalid);
    } catch (const std::invalid_argument &) {
        failed = true;
    }
    require(failed, "Negative native contrast accepted");
}
ForwardSourceMesh translated(std::size_t w, std::size_t h) {
    const double x = .3, y = .2;
    const std::array<Point2d, 4> v{
        {{x - .5, y - .5}, {x + w - .5, y - .5}, {x - .5, y + h - .5}, {x + w - .5, y + h - .5}}};
    return {w, h, 2, 2, v};
}
void real(const std::filesystem::path &path, const std::filesystem::path &root) {
    const auto input = read_rgb8(path);
    const auto w = std::min<std::size_t>(225, input.width), h = std::min<std::size_t>(141, input.height),
               sx = (input.width - w) / 2, sy = (input.height - h) / 2;
    RgbImage sharp{w, h, std::vector<std::uint8_t>(3 * w * h)}, blur = sharp;
    for (std::size_t y = 0; y < h; ++y)
        std::copy_n(input.pixels.begin() + std::ptrdiff_t(3 * ((sy + y) * input.width + sx)), 3 * w,
                    sharp.pixels.begin() + std::ptrdiff_t(3 * y * w));
    for (unsigned c = 0; c < 3; ++c) {
        FloatImage channel(w, h);
        for (std::size_t p = 0; p < w * h; ++p)
            channel.pixels()[p] = float(srgb_to_linear(sharp.pixels[3 * p + c] / 255.));
        const auto smoothed = gaussian_blur(channel, 1.5);
        for (std::size_t p = 0; p < w * h; ++p)
            blur.pixels[3 * p + c] = std::uint8_t(
                std::lround(255 * linear_to_srgb(std::clamp(double(smoothed.pixels()[p]), 0., 1.))));
    }
    const auto mesh = translated(w, h);
    const NativeAreaRegion roi{0, 0, w + 1, h + 1};
    const auto a = rasterize_native_pixel_areas(sharp, mesh, roi),
               b = rasterize_native_pixel_areas(blur, mesh, roi);
    const auto area = roi.width * roi.height;
    std::vector<Colour> primary(area), mixture(area);
    std::vector<std::uint8_t> observed(area), variable(area);
    for (std::size_t p = 0; p < area; ++p)
        if (a.coverage[p] > 0) {
            observed[p] = 1;
            variable[p] = a.coverage[p] < 1 - 1e-9;
            for (unsigned c = 0; c < 3; ++c) {
                primary[p][c] = float(a.linear_integral[p][c] / a.coverage[p]);
                mixture[p][c] = variable[p] ? float((a.linear_integral[p][c] + b.linear_integral[p][c]) /
                                                    (a.coverage[p] + b.coverage[p]))
                                            : primary[p][c];
            }
        }
    const auto sharp_reference = primary;
    auto fragments = collect_native_area_fragments(sharp, mesh, roi, variable, 0);
    auto degraded = collect_native_area_fragments(blur, mesh, roi, variable, 1);
    fragments.insert(fragments.end(), std::make_move_iterator(degraded.begin()),
                     std::make_move_iterator(degraded.end()));
    std::sort(fragments.begin(), fragments.end(), [](const auto &a, const auto &b) {
        return std::array{a.pixel, a.source, a.native_pixel} < std::array{b.pixel, b.source, b.native_pixel};
    });
    const std::array<radiometry::ColourMap, 2> maps{};
    std::size_t offset = 0;
    double maximum_area_reference_error = 0;
    for (std::size_t p = 0; p < area; ++p)
        if (variable[p]) {
            const auto first = offset;
            while (offset < fragments.size() && fragments[offset].pixel == p)
                ++offset;
            const auto fused = integrate_native_area_fragments(
                std::span<const NativeAreaFragment>(fragments).subspan(first, offset - first), maps,
                std::array<std::size_t, 2>{0, 1});
            require(fused.coverage > 0, "Exact fragment renderer lost a photographic border");
            for (unsigned c = 0; c < 3; ++c) {
                maximum_area_reference_error =
                    std::max(maximum_area_reference_error,
                             std::abs(fused.preferred_integral[c] / fused.coverage - sharp_reference[p][c]));
                primary[p][c] = float(fused.preferred_integral[c] / fused.coverage);
                mixture[p][c] = float(fused.uniform_integral[c] / fused.coverage);
            }
        }
    require(maximum_area_reference_error < 2 * std::numeric_limits<float>::epsilon(),
            "Exact visibility renderer changed the known sharp source beyond float rounding");
    const NativeAreaContrast native = [&](auto p, auto q, bool primary_only) {
        std::array<double, 3> contrast{};
        for (unsigned c = 0; c < 3; ++c) {
            contrast[c] = std::abs(double(primary[p][c]) - primary[q][c]);
            if (!primary_only)
                contrast[c] = std::max(contrast[c], std::abs(b.linear_integral[p][c] / b.coverage[p] -
                                                             b.linear_integral[q][c] / b.coverage[q]));
        }
        return std::optional{contrast};
    };
    const auto guarded =
        guard_native_area_preference(roi.width, roi.height, observed, variable, primary, mixture, native);
    require(guarded.feasible && guarded.mixed_components == 0,
            "Real sharp primary was unnecessarily mixed with a blurred photograph");
    double old_mse = 0, new_mse = 0;
    std::size_t count = 0;
    for (std::size_t p = 0; p < area; ++p)
        if (variable[p])
            for (unsigned c = 0; c < 3; ++c) {
                old_mse += std::pow(double(mixture[p][c]) - primary[p][c], 2);
                new_mse += std::pow(double(guarded.rgb[p][c]) - sharp_reference[p][c], 2);
                ++count;
            }
    require(count > 0 && old_mse / count > 1e-8 &&
                new_mse / count <= std::pow(2 * std::numeric_limits<float>::epsilon(), 2),
            "Mixed-quality photographic control is vacuous or loses known primary detail");
    std::cout << path.filename() << " / changed border channels " << count << " / equal-area mixture MSE "
              << old_mse / count << " / guarded primary MSE " << new_mse << '\n';
    std::filesystem::create_directories(root);
    detail::raster::Canvas sheet(1260, 660);
    sheet.text(20, 15, "MIXED QUALITY / KNOWN SHARP PRIMARY / NATIVE AREA BORDERS", 2);
    const auto display = [&](const auto &rgb) {
        RgbImage im{roi.width, roi.height, std::vector<std::uint8_t>(3 * area)};
        for (std::size_t p = 0; p < area; ++p)
            for (unsigned c = 0; c < 3; ++c)
                im.pixels[3 * p + c] = observed[p]
                                           ? std::uint8_t(std::lround(
                                                 255 * linear_to_srgb(std::clamp(double(rgb[p][c]), 0., 1.))))
                                           : 180;
        return im;
    };
    const std::array<RgbImage, 3> panels{display(primary), display(mixture), display(guarded.rgb)};
    const std::array<const std::vector<Colour> *, 3> fields{&primary, &mixture, &guarded.rgb};
    const std::array<std::string, 3> labels{"SHARP PRIMARY AREA REFERENCE", "UNCONDITIONAL AREA AVERAGE",
                                            "GUARDED PRIMARY PREFERENCE"};
    for (unsigned i = 0; i < 3; ++i) {
        const auto x = 20 + i * 415;
        sheet.text(x, 60, labels[i], 1);
        sheet.fit(panels[i], x, 85, 390, 250);
        const auto samples = count / 3, columns = 32UL, rows = (samples + columns - 1) / columns;
        RgbImage tiles{columns, rows, std::vector<std::uint8_t>(3 * columns * rows, 180)};
        std::size_t tile = 0;
        for (std::size_t p = 0; p < area; ++p)
            if (variable[p]) {
                double error = 0;
                for (unsigned c = 0; c < 3; ++c)
                    error = std::max(error, std::abs(double((*fields[i])[p][c]) - primary[p][c]));
                const auto intensity = std::uint8_t(std::lround(255 * std::clamp(8 * error, 0., 1.)));
                tiles.pixels[3 * tile] = intensity;
                tiles.pixels[3 * tile + 1] = std::uint8_t(intensity / 3);
                tiles.pixels[3 * tile + 2] = 0;
                ++tile;
            }
        sheet.text(x, 350, "BORDER ERROR TILES / X8 / BLACK = ZERO", 1);
        sheet.fit(tiles, x, 375, 360, 240, true);
    }
    sheet.text(20, 640,
               "SAME REAL PHOTO / OWN GAUSSIAN BLUR CONTROL / NO CLAIM OF CAPTURED-VIEW GEOMETRY ACCURACY",
               1);
    write_rgb_png(root / "comparison.png", sheet.image);
    std::ofstream metadata(root / "result.json");
    metadata
        << std::setprecision(17)
        << "{\"real_photo_control\":true,\"own_gaussian_degradation_sigma\":1.5,\"border_channels_checked\":"
        << count << ",\"uniform_area_mixture_mse_to_sharp_area\":" << old_mse / count
        << ",\"guarded_mse_to_sharp_area\":" << new_mse / count
        << ",\"primary_only_components\":" << guarded.primary_only_components
        << ",\"mixed_components\":" << guarded.mixed_components
        << ",\"captured_geometry_accuracy_claimed\":false}\n";
    metadata.close();
    require(bool(metadata), "Cannot save real-photo detail control evidence");
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc >= 2, "Supply native area preference test");
        const std::string_view name(argv[1]);
        if (name == "analytic")
            analytic();
        else if (name == "components")
            components();
        else if (name == "refusal")
            refusal();
        else if (name == "real" && argc == 4)
            real(argv[2], argv[3]);
        else
            throw std::invalid_argument("Unknown native area preference test");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
