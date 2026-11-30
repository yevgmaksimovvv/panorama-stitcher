#pragma once

#include "panorama/fisheye_rotation.hpp"

namespace panorama::detail {

struct FisheyePairIndices {
    std::size_t from, to;
    std::vector<std::size_t> training, validation;
};

struct FisheyePairFit {
    std::optional<Homography> rotation;
    std::size_t count = 0;
    double cost = 0;
    FisheyePairSupport support;
};

FisheyePairFit fit_fisheye_pair_rotation(const FisheyePairIndices &pair,
    std::span<const SeriesFrame> frames, std::span<const SeriesFitMatch> observations,
    std::span<const FisheyeSensor> sensors);

FisheyePairSupport measure_fisheye_pair_support(std::span<const PointPair> inliers,
    std::size_t total, SeriesFrame source, SeriesFrame target);

double symmetric_fisheye_pair_error(const Homography &source_to_target,
    const Homography &target_to_source, PointPair pixels,
    const FisheyeSensor &source, const FisheyeSensor &target);

bool fisheye_holdout_group(std::size_t group);
} // namespace panorama::detail
