#pragma once

#include "fisheye_commands.hpp"
#include "panorama/spherical_composition.hpp"

#include <filesystem>
#include <string_view>

namespace panorama::fisheye_cli {

struct FactoryBlendAudit {
    ColourAudit selected;
    std::size_t direct_conflicts = 0;
    std::optional<std::size_t> initial_blend_conflicts;
    std::size_t restored_centres = 0;
    bool used_multiband = false;
    std::optional<std::size_t> limited_conflicts;
    bool used_edge_limits = false;
    std::string_view edge_limits_decision = "not_needed";
    bool used_local_tone = false;
};

// Projected inputs and measured ownership have already been fixed. This
// selects between the direct image and the verified OpenCV colour blend.
FactoryBlendAudit blend_factory_capture(std::ostream &diagnostics, const std::filesystem::path &direct,
    const std::filesystem::path &blend_directory, const RgbImage &owners,
    const SphericalComposition &composition, const SphericalSourceSampler &sample, bool constrain_edges = false);

enum class FactoryImuMode { off, requested, automatic };

void stitch_factory_capture(const PipelineStreams &streams, const std::filesystem::path &output, const std::filesystem::path &capture,
                            std::size_t sphere_width, bool measure_orientation, bool constrain_edges,
                            bool search_relative_rim, FactoryImuMode imu, bool review_seam_geometry,
                            bool automatic_plane=false);

} // namespace panorama::fisheye_cli
