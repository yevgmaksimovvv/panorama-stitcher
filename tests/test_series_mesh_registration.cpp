#include "panorama/series_mesh_registration.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace panorama;
void require(bool value, const char *message) { if (!value) throw std::runtime_error(message); }
int main() {
    try {
        RgbImage image{320, 256, std::vector<std::uint8_t>(3 * 320 * 256)};
        for (std::size_t y = 0; y < image.height; ++y)
            for (std::size_t x = 0; x < image.width; ++x) {
                const auto value = .45 + .12 * std::sin(.23 * x + .05 * y) + .10 * std::cos(.15 * y - .07 * x) +
                                   .08 * std::sin(.11 * x + .31 * y) + .06 * std::cos(.53 * x - .17 * y);
                for (unsigned c = 0; c < 3; ++c)
                    image.pixels[3 * (y * image.width + x) + c] = std::uint8_t(std::lround(255 * linear_to_srgb(value)));
            }
        std::vector<RgbImage> images(5, image);
        SeriesPipelineResult initial;
        initial.geometry_supported = initial.initial.graph.accepted = true;
        initial.initial.graph.reference = 0;
        initial.initial.frames.assign(5, {320, 256});
        initial.diagnostic_poses.assign(5, identity_homography);
        for (std::size_t a = 0; a < 5; ++a)
            for (std::size_t b = a + 1; b < 5; ++b) {
                SeriesEdge edge; edge.source = a; edge.target = b;
                initial.initial.edges.push_back(edge);
                initial.protected_edges.push_back(1);
            }
        const auto original = images;
        const auto result = register_series_source_meshes(images, initial);
        require(result.completed && result.geometry_supported && !result.uses_source_mesh &&
                    result.status == "supported_native_global_geometry" &&
                    !result.construction.complete && result.construction.meshes.empty() &&
                    result.features.observations.empty() && !result.mesh_guard,
                "A confirmed global source map triggered unnecessary local fitting/deformation");
        for (std::size_t f = 0; f < images.size(); ++f)
            require(images[f].pixels == original[f].pixels, "Model selection changed original RGB");
        auto invalid = SeriesMeshRegistrationConfig{};
        invalid.features.maximum_observations = 0;
        bool refused = false;
        try { (void)register_series_source_meshes(images, initial, invalid); }
        catch (const std::invalid_argument &) { refused = true; }
        require(refused, "Early global acceptance bypassed invalid fitting configuration");
        for (auto &photo : images) std::fill(photo.pixels.begin(), photo.pixels.end(), 128);
        const auto blank = register_series_source_meshes(images, initial);
        require(blank.completed && !blank.geometry_supported && !blank.uses_source_mesh &&
                    blank.audit.processing_completed && !blank.audit.image_alignment_supported,
                "Cached initial support replaced missing native image evidence");
        auto common = SeriesMeshRegistrationConfig{};
        common.features.matching.sampling = NativePatchSampling::common_footprint;
        common.features.matching.descriptor = NativePatchDescriptor::gaussian_grid;
        common.features.matching.search_radius = common.features.wider_search_radius = 8;
        common.propose_local_mesh = false;
        const auto common_blank = register_series_source_meshes(images, initial, common);
        require(common_blank.completed && !common_blank.geometry_supported && !common_blank.uses_source_mesh &&
                    !common_blank.construction.complete,
                "Common-footprint/global-only experiment manufactured support or a disabled mesh");
        std::cout << "Native model selection: confirmed H retained, local fitting skipped, blank/invalid controls refused\n";
    } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
