#include "panorama/source_quality_visualization.hpp"
#include "panorama/codecs.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>
namespace panorama {
RgbImage source_quality_overlay(const PairComposition &r) {
    if (!r.quality_guidance)
        throw std::invalid_argument("No source quality guidance to render");
    const auto &q = *r.quality_guidance;
    const auto area = checked_area(r.panorama.width, r.panorama.height);
    if (r.panorama.width != q.advantage.width() || r.panorama.height != q.advantage.height() ||
        r.panorama.pixels.size() != 3 * area || r.coverage.width != r.panorama.width ||
        r.coverage.height != r.panorama.height || r.coverage.pixels.size() != 3 * area)
        throw std::invalid_argument("Source quality overlay dimensions differ");
    for (const auto *f :
         {&q.source.score, &q.source.structure, &q.source.noise_sigma, &q.source.valid, &q.source.clipped_fraction,
          &q.target.score, &q.target.structure, &q.target.noise_sigma, &q.target.valid, &q.target.clipped_fraction,
          &q.advantage, &q.shape_correlation, &q.blur_preference}) {
        if (f->width() != r.panorama.width || f->height() != r.panorama.height)
            throw std::invalid_argument("Source quality field dimensions differ");
        validate_finite(*f);
    }
    auto out = r.panorama;
    for (std::size_t i = 0; i < q.advantage.pixels().size(); ++i) {
        if (!r.coverage.pixels[3 * i])
            continue;
        std::array<double, 3> colour{100, 105, 115};
        if (q.source.valid.pixels()[i] && q.target.valid.pixels()[i] && q.blur_preference.pixels()[i] >= -1) {
            const double a = q.advantage.pixels()[i], t = std::min(1., std::abs(a) / .5);
            const std::array<double, 3> endpoint =
                a > 0 ? std::array<double, 3>{30, 170, 240} : std::array<double, 3>{250, 165, 35};
            for (std::size_t k = 0; k < 3; ++k)
                colour[k] = 150 * (1 - t) + endpoint[k] * t;
        }
        for (std::size_t k = 0; k < 3; ++k)
            out.pixels[3 * i + k] = static_cast<std::uint8_t>(.55 * out.pixels[3 * i + k] + .45 * colour[k]);
    }
    return out;
}
void write_source_quality(const std::filesystem::path &root, const PairComposition &r, const CompositionConfig &c) {
    if (!r.quality_guidance)
        throw std::invalid_argument("No source quality fields to export");
    std::filesystem::create_directories(root);
    const auto &q = *r.quality_guidance;
    write_rgb_png(root / "preference.png", source_quality_overlay(r));
    write_pfm(root / "advantage.pfm", q.advantage);
    write_pfm(root / "shape-correlation.pfm", q.shape_correlation);
    write_pfm(root / "blur-preference.pfm", q.blur_preference);
    for (const auto [name, fields] : {std::pair{"source", &q.source}, std::pair{"target", &q.target}}) {
        for (const auto &[field, p] :
             {std::pair{"score", &fields->score}, std::pair{"structure", &fields->structure},
              std::pair{"noise-sigma", &fields->noise_sigma}, std::pair{"valid", &fields->valid},
              std::pair{"clipped-fraction", &fields->clipped_fraction}})
            write_pfm(root / (std::string(name) + "-" + field + ".pfm"), *p);
    }
    std::ofstream json(root / "metrics.json");
    json << std::setprecision(17)
         << "{\"implementation\":\"own C++ registered-window source-quality "
            "prior\",\"index_is_probability\":false,\"noise_estimator\":\"HH-MAD capped by twice the square root of "
            "local 3x3-patch covariance minimum eigenvalue\",\"source_gradient_noise_gain\":"
         << q.source.gradient_noise_gain << ",\"target_gradient_noise_gain\":" << q.target.gradient_noise_gain
         << ",\"comparable_pixels\":" << q.comparable_pixels << ",\"preferred_source\":" << q.preferred_source
         << ",\"preferred_target\":" << q.preferred_target
         << ",\"seam_safety_checked\":" << (q.seam_safety_checked ? "true" : "false")
         << ",\"seam_safety_fallback\":" << (q.seam_safety_fallback ? "true" : "false")
         << ",\"proposed_conflicting_edges\":" << q.proposed_conflicting_edges
         << ",\"baseline_conflicting_edges\":" << q.baseline_conflicting_edges
         << ",\"proposed_unexplained_edges\":" << q.proposed_unexplained_edges
         << ",\"baseline_unexplained_edges\":" << q.baseline_unexplained_edges
         << ",\"repair_rounds\":" << q.repair_rounds << ",\"repair_groups\":" << q.repair_groups
         << ",\"introduced_source_clipping_pixels\":" << q.introduced_source_clipping_pixels
         << ",\"introduced_target_clipping_pixels\":" << q.introduced_target_clipping_pixels
         << ",\"source_quantization_floor\":" << q.source_quantization_floor
         << ",\"target_quantization_floor\":" << q.target_quantization_floor
         << ",\"raw_noise_maps_replaced_by_floors\":false"
         << ",\"repaired_conflicting_edges\":" << q.repaired_conflicting_edges
         << ",\"repaired_unexplained_edges\":" << q.repaired_unexplained_edges
         << ",\"selected_conflicting_edges\":" << q.selected_conflicting_edges
         << ",\"selected_unexplained_edges\":" << q.selected_unexplained_edges
         << ",\"shape_correlation_threshold\":0.97,\"blur_weight\":0.7,\"noise_weight\":0.3,\"noise_variance_"
            "regularizer\":0.00005,\"near_white_code\":250,\"configuration\":{\"radius\":"
         << c.quality.radius << ",\"noise_block\":" << c.quality.noise_block
         << ",\"sigma\":" << c.quality.smoothing_sigma << ",\"minimum_structure\":" << c.quality.minimum_structure
         << ",\"unary_strength\":" << c.quality_strength
         << "},\"legend\":\"Blue favours source; orange favours target; dark grey unavailable comparison; light grey "
            "comparable but neutral. Not actual provenance.\",\"limitations\":\"HH-MAD assumes locally sparse "
            "structure and approximately white noise. Fine texture, compression and correlated resampling may bias it. "
            "This prior does not certify geometry or identify objects.\"}\n";
    json.flush();
    if (!json)
        throw std::runtime_error("Cannot export source quality metrics");
}
} // namespace panorama
