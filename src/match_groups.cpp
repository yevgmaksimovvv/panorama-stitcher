#include "panorama/detail/match_groups.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <tuple>

namespace panorama::detail {
namespace {
auto key(const MatchEndpoint &p) { return std::tuple{p.frame,p.p.x,p.p.y}; }
} // namespace

MatchGroups group_match_endpoints(std::span<const SeriesFitMatch> matches, double radius,
                                  std::size_t maximum_checks) {
    MatchGroups result;
    auto &points = result.endpoints;
    points.reserve(2*matches.size());
    for (const auto &m : matches) {
        points.push_back({m.source,m.points.left});
        points.push_back({m.target,m.points.right});
    }
    const auto less = [](const auto &a, const auto &b) { return key(a) < key(b); };
    std::ranges::sort(points,less);
    points.erase(std::unique(points.begin(),points.end(),[](auto a, auto b) { return key(a) == key(b); }),
                 points.end());
    const auto endpoint = [&](std::size_t frame, Point2d p) {
        return std::size_t(std::lower_bound(points.begin(),points.end(),MatchEndpoint{frame,p},less)-points.begin());
    };
    DisjointSets sets(points.size());
    result.match_endpoints.reserve(matches.size());
    for (const auto &m : matches) {
        const auto a = endpoint(m.source,m.points.left), b = endpoint(m.target,m.points.right);
        sets.join(a,b);
        result.match_endpoints.push_back({a,b});
    }
    using Bin = std::tuple<std::size_t,long long,long long>;
    std::map<Bin,std::vector<std::size_t>> bins;
    const auto bin_size = std::max(radius,1e-6);
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto &p = points[i];
        const auto x = static_cast<long long>(std::floor(p.p.x/bin_size));
        const auto y = static_cast<long long>(std::floor(p.p.y/bin_size));
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                const auto bin = bins.find({p.frame,x+dx,y+dy});
                if (bin == bins.end())
                    continue;
                for (auto other : bin->second) {
                    if (result.checks == maximum_checks)
                        return result;
                    ++result.checks;
                    const auto q = points[other].p;
                    if (std::hypot(p.p.x-q.x,p.p.y-q.y) <= radius)
                        sets.join(i,other);
                }
            }
        bins[{p.frame,x,y}].push_back(i);
    }
    std::vector<std::size_t> ids(points.size(),points.size());
    for (std::size_t i = 0; i < points.size(); ++i) {
        auto &id = ids[sets.root(i)];
        if (id == points.size())
            id = result.count++;
        result.endpoint_groups.push_back(id);
    }
    result.completed = true;
    return result;
}
} // namespace panorama::detail
