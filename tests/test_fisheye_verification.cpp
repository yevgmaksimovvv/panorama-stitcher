#include "fisheye_verification.hpp"
#include "panorama/codecs.hpp"

#include <algorithm>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <stb_image.h>

namespace {
namespace fs = std::filesystem;

// Keep the original file and all metadata. Insert a valid, same-size RGBA
// replacement with exactly one changed colour channel at an acquired pixel.
void damage_colour(const fs::path &rig) {
    const auto path = rig / "nominal-spherical-rgb.png";
    int w = 0, h = 0, channels = 0;
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> rgba(
        stbi_load(path.string().c_str(), &w, &h, &channels, 4), stbi_image_free);
    if (!rgba || w != 1024 || h != 512 || channels != 4)
        throw std::runtime_error("Missing nominal RGBA fixture");
    const auto area = std::size_t(w) * h;
    panorama::RgbImage rgb{std::size_t(w), std::size_t(h), std::vector<std::uint8_t>(3 * area)};
    auto alpha = rgb;
    bool changed = false;
    for (std::size_t i = 0; i < area; ++i) {
        const auto *pixel = rgba.get() + 4 * i;
        std::copy_n(pixel, 3, rgb.pixels.begin() + 3 * i);
        std::fill_n(alpha.pixels.begin() + 3 * i, 3, pixel[3]);
        if (!changed && pixel[3] == 255) {
            rgb.pixels[3 * i] ^= 128;
            changed = true;
        }
    }
    const auto replacement = rig / "aperture" / path.filename();
    if (!changed || fs::exists(replacement))
        throw std::runtime_error("Cannot insert a damaged nominal export");
    panorama::write_coverage_png(replacement, rgb, alpha);
}
} // namespace

int main(int argc, char **argv) try {
    if (argc != 2)
        throw std::invalid_argument("Expected the verification fixture directory");
    const fs::path root(argv[1]);
    panorama::fisheye_cli::VerificationRequest request;
    request.root = root / "rig";
    request.originals = {root / "input/a.png", root / "input/b.png"};
    request.aperture_path = request.root / "aperture";
    request.seam_path = *request.aperture_path / "seams";
    request.rim_area_proof = root / "rim";

    std::ostringstream report, diagnostics;
    const auto result = panorama::fisheye_cli::verify_render(request, report, diagnostics);
    if (result.checked_pixels != 1024 * 512 || !result.verified_centres ||
        result.verified_centres > result.nominal_centres || result.maximum_rgb_code_error > 1 ||
        result.located_frames != 2 || result.original_pairs.empty() || !result.native_rows_checked ||
        result.rim_cells.empty() || diagnostics.str().find("partial_adopted") == std::string::npos)
        throw std::runtime_error("Incomplete replay of the synthetic pair");
    std::size_t trials = 0, passed = 0;
    for (const auto &pair : result.original_pairs) {
        trials += pair.passed + pair.unmatched + pair.outside_position_limit + pair.outside_colour_limit;
        passed += pair.passed;
    }
    if (trials != result.native_rows_checked || passed != result.native_rgb_pass)
        throw std::runtime_error("Per-pair measurements disagree with the replay totals");

    // The second invocation must reject the new evidence before returning
    // a result. The driver prints the exception exactly as the CLI would.
    damage_colour(request.root);
    std::ostringstream rejected_report, rejected_diagnostics;
    try {
        (void)panorama::fisheye_cli::verify_render(request, rejected_report, rejected_diagnostics);
    } catch (const std::exception &error) {
        if (!rejected_report.str().empty() || !rejected_diagnostics.str().empty())
            throw std::runtime_error("Corrupted RGB produced a replay report");
        std::cout << report.str();
        std::cerr << diagnostics.str() << error.what() << '\n';
        return 0;
    }
    throw std::runtime_error("Accepted a changed RGB channel in the encoded panorama");
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
