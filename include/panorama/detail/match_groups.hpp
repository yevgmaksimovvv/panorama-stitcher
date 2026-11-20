#pragma once

#include "panorama/series_refinement.hpp"
#include <algorithm>
#include <numeric>

namespace panorama::detail {
class DisjointSets {
  public:
    explicit DisjointSets(std::size_t n) : parent_(n), size_(n,1) {
        std::iota(parent_.begin(),parent_.end(),0);
    }
    std::size_t root(std::size_t i) {
        while (parent_[i] != i) {
            parent_[i] = parent_[parent_[i]];
            i = parent_[i];
        }
        return i;
    }
    bool join(std::size_t a, std::size_t b) {
        a = root(a);
        b = root(b);
        if (a == b)
            return false;
        if (size_[a] < size_[b])
            std::swap(a,b);
        parent_[b] = a;
        size_[a] += size_[b];
        return true;
    }
  private:
    std::vector<std::size_t> parent_, size_;
};
struct MatchEndpoint {
    std::size_t frame;
    Point2d p;
};
struct MatchGroups {
    bool completed = false;
    std::size_t checks = 0, count = 0;
    std::vector<MatchEndpoint> endpoints;
    std::vector<std::size_t> endpoint_groups;
    std::vector<std::array<std::size_t,2>> match_endpoints;
};

// Input endpoints have already been checked against the acquired sensors.
// Exact endpoints, pair matches, and bounded in-frame aliases make one
// transitive component. Components intentionally retain conflicts so leakage
// groups can keep them together while physical reconstruction can refuse them.
MatchGroups group_match_endpoints(std::span<const SeriesFitMatch> matches, double radius,
                                  std::size_t maximum_checks);
} // namespace panorama::detail
