#include "panorama/scene_tracks.hpp"
#include "panorama/detail/match_groups.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace panorama {
SceneTrackAssembly assemble_scene_tracks(std::span<const SeriesFrame> frames,
                                         std::span<const SeriesFitMatch> matches,
                                         double radius, std::size_t maximum_work) {
    if (frames.size() < 2 || frames.size() > 15 || matches.size() > 100'000 ||
        !std::isfinite(radius) || radius < .01 || radius > 128 || !maximum_work ||
        maximum_work > 32'000'000)
        throw std::invalid_argument("Invalid scene-track acquisition budget");
    for (const auto &frame : frames)
        if (frame.width < 2 || frame.height < 2 || frame.width > 100'000 || frame.height > 100'000)
            throw std::invalid_argument("Invalid scene-track frame");
    for (const auto &m : matches) {
        if (m.source >= frames.size() || m.target >= frames.size() || m.source == m.target ||
            !std::isfinite(m.weight) || m.weight <= 0 || m.weight > 1)
            throw std::invalid_argument("Invalid scene-track correspondence");
        for (const auto &[f,p] : {std::pair{m.source,m.points.left},std::pair{m.target,m.points.right}})
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || p.x < -.5 || p.y < -.5 ||
                p.x > frames[f].width-.5 || p.y > frames[f].height-.5)
                throw std::invalid_argument("Scene-track correspondence outside acquired frame");
    }
    const auto groups = detail::group_match_endpoints(matches,radius,maximum_work);
    SceneTrackAssembly out;
    out.alias_checks = groups.checks;
    if (!groups.completed)
        return out;
    out.tracks.resize(groups.count);
    std::vector<double> endpoint_weights(groups.endpoints.size());
    for (std::size_t i = 0; i < matches.size(); ++i) {
        const auto ends = groups.match_endpoints[i];
        const auto group = groups.endpoint_groups[ends[0]];
        out.match_tracks.push_back(group);
        ++out.tracks[group].source_matches;
        for (const auto endpoint : ends)
            endpoint_weights[endpoint] = std::max(endpoint_weights[endpoint],matches[i].weight);
    }
    std::vector<std::vector<std::size_t>> members(groups.count);
    for (std::size_t i = 0; i < groups.endpoints.size(); ++i)
        members[groups.endpoint_groups[i]].push_back(i);
    const auto radius_squared = radius*radius;
    for (std::size_t g = 0; g < members.size(); ++g) {
        auto &track = out.tracks[g];
        const auto &ids = members[g]; // In sensor/coordinate order.
        for (std::size_t start = 0; start < ids.size();) {
            const auto frame = groups.endpoints[ids[start]].frame;
            auto end = start+1;
            while (end < ids.size() && groups.endpoints[ids[end]].frame == frame)
                ++end;
            Point2d mean{};
            double sum = 0;
            for (auto i = start; i < end; ++i) {
                const auto p = groups.endpoints[ids[i]].p;
                const auto weight = endpoint_weights[ids[i]];
                mean.x += p.x*weight;
                mean.y += p.y*weight;
                sum += weight;
                for (auto j = i+1; j < end; ++j) {
                    if (out.alias_checks + out.conflict_checks == maximum_work)
                        return {false,out.alias_checks,out.conflict_checks,{},{}};
                    ++out.conflict_checks;
                    const auto q = groups.endpoints[ids[j]].p;
                    const auto dx = p.x-q.x, dy = p.y-q.y;
                    if (dx*dx+dy*dy > radius_squared)
                        track.status = SceneTrackStatus::conflicting_observations;
                }
            }
            mean.x /= sum;
            mean.y /= sum;
            const auto distance = [&](const auto i) {
                const auto p = groups.endpoints[i].p;
                return std::hypot(p.x-mean.x,p.y-mean.y);
            };
            // The nearest original endpoint is a weighted squared-distance
            // medoid. Never invent a subpixel measurement by averaging.
            const auto representative = *std::ranges::min_element(
                std::span(ids).subspan(start,end-start),{},distance);
            track.observations.push_back({frame,groups.endpoints[representative].p,
                                          endpoint_weights[representative]});
            start = end;
        }
        if (track.status == SceneTrackStatus::conflicting_observations)
            track.observations.clear();
    }
    out.completed = true;
    return out;
}
} // namespace panorama
