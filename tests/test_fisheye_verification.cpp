#include "fisheye_verification.hpp"
#include "panorama/codecs.hpp"

#include <algorithm>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <stb_image.h>

namespace {
namespace fs = std::filesystem;

void check_invalid_requests(const panorama::fisheye_cli::VerificationRequest &valid) {
    using namespace panorama::fisheye_cli;
    const auto output = valid.root.parent_path() / "rejected-outputs";
    fs::create_directory(output);
    const auto raster = *valid.seam_path / "spherical-seam.png";

    // A missing rig must produce the same option error as the complete fixture.
    // The preview and rim diagnostics also expose a rejection after replay began.
    const auto reject = [&](VerificationRequest request, std::string_view expected) {
        request.rim_preview = output / "preview.png";
        for (const auto &rig : {valid.root, output / "missing-rig"}) {
            request.root = rig;
            std::ostringstream report, diagnostics;
            try {
                (void)verify_render(request, report, diagnostics);
            } catch (const std::exception &error) {
                if (expected != error.what())
                    throw std::runtime_error(std::string("Wrong option rejection: ") + error.what());
                if (!report.str().empty() || !diagnostics.str().empty() || !fs::is_empty(output))
                    throw std::runtime_error("Rejected verification request produced output");
                continue;
            }
            throw std::runtime_error(std::string("Missing option rejection: ") + std::string(expected));
        }
    };

    auto multiband = valid;
    multiband.multiband_view.emplace(output / "blend", raster);
    for (bool proposal : {false, true})
        for (bool partial : {false, true})
            for (bool block : {false, true}) {
                auto request = multiband;
                request.private_multiband_proposal = proposal;
                request.partial_multiband = partial;
                request.block_exposure = block;
                if ((proposal && partial) || (proposal && block) || (partial && block))
                    reject(request, "Multiband modes are mutually exclusive");
                else if (proposal || partial || block) {
                    request.multiband_view.reset();
                    reject(request, "Multiband mode requires an output and a reference");
                }
            }

    auto request = multiband;
    request.floor_contours = true;
    reject(request, "Floor contours require partial multiband");
    FloorContourSources contours;
    request = multiband;
    request.partial_multiband = true;
    request.contour_sources = &contours;
    reject(request, "Contour sources require floor contour repair");
    request = multiband;
    request.block_exposure = request.coupled_seams = true;
    reject(request, "Coupled seams require an ordinary multiband reference");
    request = multiband;
    request.verify_boundary_seams = true;
    reject(request, "Verified boundary seams require partial multiband");
    request = multiband;
    request.floor_patch.emplace(valid.root, valid.originals.front());
    reject(request, "Full multiband requires complete verified projections");
    request = valid;
    request.rim_area_output = output / "rim";
    reject(request, "Render and verify the partial rim in separate invocations");
    request = valid;
    request.frozen_colour_output = output / "colour";
    request.frozen_colour_proof = raster;
    reject(request, "Render or verify frozen colour in separate runs");
    request = valid;
    request.describe_regression = true;
    reject(request, "Anchor regression requires an example output");
    request = valid;
    request.plane_frame = 1;
    reject(request, "Plane frame requires a plane directory");
    request.plane_path = valid.root;
    request.plane_frame = valid.originals.size();
    reject(request, "Plane frame is outside the original images");
    request = valid;
    request.merge_verified_geometry = true;
    reject(request, "Verified geometry merge requires an output directory");
    request = valid;
    request.merge_verified_floor_geometry = true;
    reject(request, "Verified floor geometry merge requires an output directory");
    request = valid;
    request.floor_colour_view.emplace(output / "floor", raster);
    reject(request, "Floor colour needs independently replayed floor and geometry");
}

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
    check_invalid_requests(request);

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
