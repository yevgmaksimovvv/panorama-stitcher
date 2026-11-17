#pragma once
#include "panorama/projective_local_refinement.hpp"
#include "panorama/native_image_geometry.hpp"

namespace panorama {
struct ProjectiveLocalFeatureAttempt {
    bool coarse = false, measured = false, used = false;
    std::size_t pair = 0, row = 0, source = 0, target = 0;
    PointPair original;
    NativeGeometryObservation measurement;
    std::string_view status = "not_processed";
};
struct ProjectiveLocalFeatures {
    std::vector<SeriesFitMatch> original_coarse, fitting;
    std::vector<ProjectiveLocalFeatureAttempt> attempts;
    std::vector<std::uint64_t> original_fingerprints;
};
// Refine PREDECLARED fitting source points in original RGB with the ordinary
// common-footprint/Gaussian/uniqueness/roundtrip gates. No audit locations or
// measured validation targets are inputs. An unavailable coarse refinement
// retains the original row/weight. Additional raw proposals need their own
// image match and cannot duplicate an already measured source feature track.
ProjectiveLocalFeatures collect_projective_local_features(
    std::span<const RgbImage> originals,std::span<const ProjectiveLensSource> global,
    std::span<const SeriesFitMatch> coarse,std::span<const PlanarMotionPairDiscovery> motions,
    std::span<const Homography> frozen_sampling);
} // namespace panorama
