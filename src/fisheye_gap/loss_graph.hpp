#pragma once

#include "panorama/detail/fisheye_pair_fit.hpp"
#include <array>
#include <cmath>
#include <set>
#include <stdexcept>
#include <vector>

namespace missing::loss {

// A feature with more than one SIFT orientation may produce identical
// point pairs. Removing a known repetition removes one inlier and one
// trial, not an arbitrary outlier. Do not promote rejected calibration edges.
struct HeldPair {
    std::size_t trials=0, inliers=0, rows=0;
    bool originally_supported=false;
    std::set<std::array<double,4>> unique;

    void observe(std::array<double,4> sample) {
        for (auto v:sample) if(!std::isfinite(v))throw std::invalid_argument("Non-finite holdout");
        ++rows;
        unique.insert(sample);
    }
    std::size_t duplicates() const { return rows-unique.size(); }
    panorama::FisheyePairSupport recheck(panorama::SeriesFrame a,panorama::SeriesFrame b) const {
        if(rows!=inliers || inliers>trials)
            throw std::invalid_argument("Truncated or inconsistent mixed-camera holdout table");
        std::vector<panorama::PointPair> points;
        points.reserve(unique.size());
        for(const auto& t:unique)points.push_back({{t[0],t[1]},{t[2],t[3]}});
        return panorama::detail::measure_fisheye_pair_support(points,trials-duplicates(),a,b);
    }
};
} // namespace missing::loss
