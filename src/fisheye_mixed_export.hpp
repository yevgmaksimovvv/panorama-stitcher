#pragma once

#include "panorama/spherical_composition.hpp"

#include <iosfwd>
#include <vector>

namespace panorama::fisheye_cli {
struct FactorySeamGeometry;

struct MixedBlendEvidence {
    std::filesystem::path selected;
    std::size_t before=0,after=0,measured_details=0;
    std::size_t tone_pixels=0;
    bool tone_reviewed=false;
    bool aligned_tone_reviewed=false;
    std::filesystem::path tone_mask{};
    bool transport_verified=false;
    std::vector<std::pair<std::size_t,std::size_t>> colour_conflict_edges{};
};

MixedBlendEvidence select_mixed_colour(std::ostream &diagnostics,const std::filesystem::path &direct,
    const std::filesystem::path &scratch,const RgbImage &owners,
    const SphericalComposition &composition,const SphericalSourceSampler &sample,bool refine_transition,
    const FactorySeamGeometry *geometry,const std::filesystem::path &physical_reference={},
    bool collect_colour_conflicts=false);

struct MixedSourceProblem {
    enum class Reason { unconfirmed_geometry, unconfirmed_aperture };
    std::filesystem::path original;
    Reason reason;
};

struct MixedExportEvidence {
    std::size_t opaque_pixels, total_pixels, supported_apertures;
};

struct FloorInputOrder {
    std::vector<std::filesystem::path> paths;
    bool uses_exif_datetime;
};

FloorInputOrder order_floor_registration_inputs(std::span<const std::filesystem::path> originals);

MixedExportEvidence stitch_mixed_fisheye(std::ostream &errors,const std::filesystem::path &output,
    std::span<const std::filesystem::path> originals,std::size_t sphere_width,bool review_geometry=false,
    std::vector<MixedSourceProblem> *source_problems=nullptr);

} // namespace panorama::fisheye_cli
