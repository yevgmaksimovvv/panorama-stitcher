#pragma once

#include "fisheye_duplicate_audit.hpp"
#include "panorama/spherical_composition.hpp"

#include <functional>
#include <string>
#include <vector>

namespace panorama::fisheye_cli {
struct FactorySeamGeometry;
struct PairProfileRequest;

std::string file_sha256(const std::filesystem::path &file);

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

using MixedRasterCheck = std::function<bool(const std::filesystem::path &,const std::filesystem::path &)>;

MixedBlendEvidence select_mixed_colour(const std::filesystem::path &direct,
    const std::filesystem::path &scratch,const RgbImage &owners,
    const SphericalComposition &composition,const SphericalSourceSampler &sample,bool refine_transition,
    const FactorySeamGeometry *geometry,const std::filesystem::path &physical_reference={},
    bool collect_colour_conflicts=false,const MixedRasterCheck &orientation_check={},
    bool compare_seam_energy=false,bool feather_overlap=false);

struct MixedSourceProblem {
    enum class Reason { unconfirmed_geometry, unconfirmed_aperture };
    std::filesystem::path original;
    Reason reason;
};

struct MeasuredProjectionSource {
    std::filesystem::path original;
    DuplicateAuditCamera camera;
};

// Slots follow the selected encoded owner map. Missing slots are not evidence of absence.
using MeasuredProjectionSources = std::vector<std::optional<MeasuredProjectionSource>>;

struct MixedExportEvidence {
    std::size_t opaque_pixels, total_pixels, supported_apertures;
    MeasuredProjectionSources coverage_sources{};
};

// Source-local observations survive a calibration failure. No camera pose or
// solid angle is implied by a native interpolation footprint.
struct IndependentOriginal {
    std::filesystem::path file;
    std::string sha256;
    FisheyeAcquiredAperture aperture;
    bool measured;
};

struct FloorInputOrder {
    std::vector<std::filesystem::path> paths;
    bool uses_exif_datetime;
};

FloorInputOrder order_floor_registration_inputs(std::span<const std::filesystem::path> originals);

MixedExportEvidence stitch_mixed_fisheye(const std::filesystem::path &output,
    std::span<const std::filesystem::path> originals,std::size_t sphere_width,bool review_geometry=false,
    std::vector<MixedSourceProblem> *source_problems=nullptr,bool *bounded_rectangles=nullptr,
    bool recover_disconnected_reference=false,bool stage_visibility=false,bool rim_context_requested=false,
    std::vector<IndependentOriginal> *original_observations=nullptr,
    const std::filesystem::path& shifted_matcher={},const std::filesystem::path& lama_model={},
    bool review_colour_strips=false,const PairProfileRequest* pair_profile=nullptr,
    bool bounded_calibration=false,const std::filesystem::path& loop_matcher={},bool projection_retry=false);

} // namespace panorama::fisheye_cli
