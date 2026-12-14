#pragma once

#include "panorama/detail/match_groups.hpp"
#include <algorithm>
#include <cmath>
#include <set>
#include <span>
#include <vector>
#include <tuple>

namespace panorama::fisheye_cli::projection_retry {

// Merge repeated SIFT orientations / detections on the same pair only once.
// Do not merge unrelated pairs simply because they share a keypoint.
inline std::vector<SeriesFitMatch> distinct_matches(std::span<const SeriesFitMatch> first,
                                                     std::span<const SeriesFitMatch> second) {
    std::set<std::tuple<std::size_t,std::size_t,double,double,double,double>> seen;
    std::vector<SeriesFitMatch> unique;
    for(const auto sequence:{first,second})for(const auto& m:sequence) {
        const auto& a=m.points.left;const auto& b=m.points.right;
        if(!std::isfinite(a.x)||!std::isfinite(a.y)||!std::isfinite(b.x)||!std::isfinite(b.y))return {};
        if(seen.emplace(m.source,m.target,a.x,a.y,b.x,b.y).second)unique.push_back(m);
    }
    return unique;
}

// Once a pose has supplied a baseline, its original checks cannot enter a
// new fit, including via a different JPEG or a different keypoint orientation.
inline std::vector<SeriesFitMatch> exclude_reserved(std::vector<SeriesFitMatch> points,
                                                    std::span<const SeriesFitMatch> reserved) {
    if(reserved.empty())return points;
    const auto split=points.size();
    points.insert(points.end(),reserved.begin(),reserved.end());
    const auto groups=detail::group_match_endpoints(points,3,200'000);
    if(!groups.completed)return {};
    const auto group=[&](auto i){return groups.endpoint_groups[groups.match_endpoints[i][0]];};
    std::vector<bool> hidden(groups.count);
    for(std::size_t i=split;i<points.size();++i)hidden[group(i)]=true;
    std::size_t kept=0;
    for(std::size_t i=0;i<split;++i)if(!hidden[group(i)])points[kept++]=points[i];
    points.resize(kept);
    return points;
}

struct Raster {
    std::size_t cameras{}, pixels{}, displaced{}, aligned{}, colour{};
    double solid_angle{};
    bool verified_up{};
};

// An alternative must be a strict improvement, not just an opaque image.
// A measured seam is reviewed again on the same original sensor locations.
inline const char* rejection(const Raster& before,const Raster& after,std::size_t required,
                             std::size_t missing,std::size_t failed_checks) {
    if(after.cameras!=required || after.cameras<=before.cameras)return "no_complete_camera_gain";
    if(missing || after.pixels<=before.pixels || !(after.solid_angle>before.solid_angle))return "lost_observations";
    if(before.verified_up&&!after.verified_up)return "unverified_up";
    if(failed_checks || !after.aligned || after.displaced>before.displaced)return "geometry_regression";
    if(after.colour>before.colour)return "colour_regression";
    return nullptr;
}

} // namespace panorama::fisheye_cli::projection_retry
