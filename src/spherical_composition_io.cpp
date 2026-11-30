#include "panorama/spherical_composition.hpp"

#include "panorama/codecs.hpp"
#include "panorama/rotation_loop.hpp"
#include "panorama/spherical_coverage.hpp"
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace panorama {
namespace {
void finish(std::ofstream &out) {
    out.close();
    if (!out)
        throw std::runtime_error("Cannot write spherical composition evidence");
}
}

void write_spherical_loop_review(const std::filesystem::path &output, std::span<const RgbImage> images,
                                  const RotationCameraImageReview *review, const SphericalCompositionConfig &config) {
    namespace fs = std::filesystem;
    if (fs::exists(output))
        throw std::invalid_argument("Spherical review output must be new");
    const auto cameras = review ? selected_rotation_cameras(*review) : std::span<const RotationCamera>{};
    if (cameras.empty()) {
        fs::create_directories(output);
        std::ofstream state(output / "metrics.json");
        state << "{\"status\":\"no_bound_camera_model\",\"candidate_rendered\":false,\"panorama_permitted\":false}\n";
        finish(state);
        return;
    }
    const auto &audit = review->native;
    if (images.size()>default_fisheye_source_limit)
        throw std::invalid_argument("The legacy spherical review mask encodes up to fifteen originals");
    if (!review->completed || !audit.processing_completed || cameras.size() != images.size() ||
        !std::ranges::equal(audit.source_cameras, cameras) || audit.original_fingerprints.size() != images.size())
        throw std::invalid_argument("Spherical review is missing the original camera audit binding");
    for (std::size_t i = 0; i < images.size(); ++i)
        if (rgb8_fingerprint(images[i]) != audit.original_fingerprints[i])
            throw std::invalid_argument("Spherical review original pixels changed after camera audit");
    const auto loop = assess_rotation_loop(*review);
    const auto ring_supported = loop.supported;
    const auto result = compose_spherical(images, cameras, config);
    const auto continuous = certify_spherical_coverage(cameras);
    fs::create_directories(output);

    RgbImage mask{result.rgb.width, result.rgb.height, std::vector<std::uint8_t>(result.rgb.pixels.size())};
    for (std::size_t p = 0; p < result.coverage.size(); ++p)
        std::fill_n(mask.pixels.data() + 3*p, 3, result.coverage[p].any() ? 255 : 0);
    write_coverage_png(output / "candidate-rgba.png", result.rgb, mask);
    for (std::size_t p = 0; p < result.coverage.size(); ++p) {
        const auto legacy=(result.coverage[p]&SphericalSourceMask{65535}).to_ulong();
        mask.pixels[3*p] = std::uint8_t(legacy & 255);
        mask.pixels[3*p+1] = std::uint8_t(legacy >> 8);
        mask.pixels[3*p+2] = 0;
    }
    write_rgb_png(output / "coverage-bits.png", mask);
    for (std::size_t p = 0; p < result.owner.size(); ++p)
        std::fill_n(mask.pixels.data() + 3*p, 3, result.owner[p] == 255 ? 0 : result.owner[p] + 1);
    write_rgb_png(output / "source-index.png", mask);
    constexpr std::array<std::array<std::uint8_t, 3>, 4> palette{{{0,0,0}, {80,220,120}, {255,64,32}, {240,65,255}}};
    for (std::size_t p = 0; p < result.seam_risk.size(); ++p) {
        const auto &c = palette[result.seam_risk[p]];
        std::copy(c.begin(), c.end(), mask.pixels.data() + 3*p);
    }
    write_rgb_png(output / "seam-risk.png", mask);

    // The six faces are laid out in reading order, not as an unfolded net.
    // Dyadic face coordinates increase from left to right and top to bottom.
    const auto side = continuous.face_side;
    RgbImage cube{3*side, 2*side, std::vector<std::uint8_t>(18*side*side)};
    constexpr std::array<std::array<std::uint8_t, 3>, 4> cell_colours{
        {{25,31,40}, {66,202,147}, {228,133,44}, {169,100,217}}};
    std::array<std::size_t, 4> cell_counts{};
    for (std::size_t face = 0; face < 6; ++face)
        for (std::size_t y = 0; y < side; ++y)
            for (std::size_t x = 0; x < side; ++x) {
                const auto state = std::size_t(continuous.cells[(face*side+y)*side+x]);
                ++cell_counts[state];
                const auto &colour = cell_colours[state];
                const auto pixel = (face/3*side+y)*cube.width + face%3*side+x;
                std::copy(colour.begin(), colour.end(), cube.pixels.data()+3*pixel);
            }
    write_rgb_png(output / "continuous-coverage.png", cube);

    std::ofstream colour(output / "colour-pairs.csv"), gains(output / "applied-gains.csv");
    colour << std::setprecision(17) << "first,second,channel,training,validation,validation_p95,used\n";
    for (const auto &v : result.colour_checks)
        colour << v.first << ',' << v.second << ',' << v.channel << ',' << v.training << ',' << v.validation
               << ',' << v.validation_p95 << ',' << v.used << '\n';
    gains << std::setprecision(17) << "source,red,green,blue\n";
    for (std::size_t f = 0; f < result.applied_gains.size(); ++f) {
        const auto &v = result.applied_gains[f];
        gains << f << ',' << v[0] << ',' << v[1] << ',' << v[2] << '\n';
    }
    finish(colour);
    finish(gains);
    std::ofstream state(output / "metrics.json");
    state << std::boolalpha << std::setprecision(17)
          << "{\"status\":\"conditional_spherical_composition_review\",\"candidate_rendered\":true"
          << ",\"ordered_ring_geometry_supported\":" << ring_supported
          << ",\"nominal_horizon_continuously_covered\":" << loop.horizon_continuously_covered
          << ",\"nominal_horizon_reference\":" << review->model.reference
          << ",\"width\":" << result.rgb.width << ",\"height\":" << result.rgb.height
          << ",\"longitude_offset_radians\":" << config.longitude_offset
          << ",\"covered_centres\":" << result.covered << ",\"overlapping_centres\":" << result.overlaps
          << ",\"coverage_fallback_pixels\":" << result.coverage_fallback_pixels
          << ",\"seam_grid_width\":" << result.seam_width << ",\"seam_nodes\":" << result.seam_nodes
          << ",\"cut_converged\":" << result.cut_converged
          << ",\"initial_energy\":" << result.initial_energy << ",\"final_energy\":" << result.energy
          << ",\"colour_supported\":" << result.colour_supported
          << ",\"introduced_clipped_pixels\":" << result.introduced_clipped_pixels
          << ",\"sampled_seams_supported\":" << result.seams_supported()
          << ",\"seam_edges\":" << result.seam_edges << ",\"cut_wrap_edges\":" << result.cut_wrap_edges
          << ",\"wrap_neighbour_edges\":" << result.wrap_neighbour_edges
          << ",\"wrap_seam_edges\":" << result.wrap_seam_edges
          << ",\"conflicting_seams\":" << result.conflicting_seams
          << ",\"unmeasured_seams\":" << result.unmeasured_seams
          << ",\"initial_conflicting_seams\":" << result.initial_conflicting_seams
          << ",\"initial_unmeasured_seams\":" << result.initial_unmeasured_seams
          << ",\"repair_cuts\":" << result.repair_cuts << ",\"repair_adopted_cuts\":" << result.repair_adopted_cuts
          << ",\"repair_work_nodes\":" << result.repair_work_nodes
          << ",\"maximum_repair_nodes_per_cut\":" << config.maximum_repair_nodes
          << ",\"repair_budget_refusals\":" << result.repair_budget_refusals
          << ",\"repaired_source_pixels\":" << result.repaired_source_pixels
          << ",\"repair_wrap_edges\":" << result.repair_wrap_edges
          << ",\"maximum_linear_seam_excess\":" << result.maximum_seam_excess
          << ",\"coverage_encoding\":\"uint16_low_red_high_green\""
          << ",\"source_encoding\":\"source_index_plus_one_zero_unobserved\""
          << ",\"cube_coverage_face_side\":" << side
          << ",\"cube_coverage_visited_cells\":" << continuous.visited_cells
          << ",\"cube_coverage_budget_exhausted\":" << continuous.budget_exhausted
          << ",\"cube_coverage_covered_tiles\":" << cell_counts[1]
          << ",\"cube_coverage_empty_tiles\":" << cell_counts[0]
          << ",\"cube_coverage_mixed_tiles\":" << cell_counts[2]
          << ",\"cube_coverage_unproved_tiles\":" << cell_counts[3]
          << ",\"nominal_solid_angle_fraction_lower\":" << continuous.covered_fraction_lower
          << ",\"nominal_solid_angle_fraction_upper\":" << continuous.covered_fraction_upper
          << ",\"continuous_nominal_coverage_certified\":" << continuous.full()
          << ",\"continuous_spherical_coverage_certified\":" << (ring_supported && continuous.full())
          << ",\"panorama_permitted\":false}\n";
    finish(state);
}
} // namespace panorama
