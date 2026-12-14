#pragma once

#include "fisheye_factory_geometry.hpp"

#include <optional>

namespace panorama::fisheye_cli {

inline constexpr char reciprocal_depth_mask_name[]="seam-epipolar-ambiguity.png";
struct ReciprocalDepthEvidence {
    std::size_t evaluated=0,one_directional=0,ambiguous=0;
};

struct ReciprocalSeamEvidence {
    std::size_t attempted=0, aligned=0, displaced=0;
    std::optional<ReciprocalDepthEvidence> depth;
};

// This supplements the exact seam ledger of the selected export. Existing
// confirmed or displaced transitions remain in that ledger.
ReciprocalSeamEvidence review_reciprocal_factory_seams(const FactoryCapture& capture,
    const std::filesystem::path& directory,const RgbImage& owners,const FactoryRayMap& ray_map,
    std::span<const FactorySeamEdge> previous,bool observe_depth=false);

} // namespace panorama::fisheye_cli
