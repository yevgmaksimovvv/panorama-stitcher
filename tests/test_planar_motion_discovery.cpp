#include "panorama/planar_motion_discovery.hpp"
#include <algorithm>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>

using namespace panorama;
namespace {
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
template<class F> void rejects(F action) {
    try { action(); } catch (const std::invalid_argument &) { return; }
    throw std::runtime_error("Invalid motion discovery request accepted");
}
struct Reference {
    std::map<std::size_t, std::set<std::size_t>> preferences, members;
    std::vector<PreferenceMerge> merges;
};
Reference naive(std::span<const std::vector<std::uint64_t>> input) {
    Reference r;
    for (std::size_t row = 0; row < input.size(); ++row) {
        r.members[row].insert(row);
        auto &p = r.preferences[row];
        for (std::size_t word = 0; word < input[row].size(); ++word)
            for (unsigned bit = 0; bit < 64; ++bit)
                if (input[row][word] & (std::uint64_t(1) << bit))
                    p.insert(64 * word + bit);
    }
    while (true) {
        std::optional<PreferenceMerge> best;
        for (auto a = r.preferences.begin(); a != r.preferences.end(); ++a)
            for (auto b = std::next(a); b != r.preferences.end(); ++b) {
                std::set<std::size_t> intersection, united = a->second;
                united.insert(b->second.begin(), b->second.end());
                std::set_intersection(a->second.begin(), a->second.end(), b->second.begin(), b->second.end(),
                                      std::inserter(intersection, intersection.end()));
                if (intersection.empty())
                    continue;
                const PreferenceMerge candidate{a->first, b->first, intersection.size(), united.size()};
                if (!best || candidate.intersection * best->union_size > best->intersection * candidate.union_size)
                    best = candidate;
            }
        if (!best)
            break;
        const auto a = best->first, b = best->second;
        std::set<std::size_t> intersection;
        std::set_intersection(r.preferences[a].begin(), r.preferences[a].end(),
                              r.preferences[b].begin(), r.preferences[b].end(),
                              std::inserter(intersection, intersection.end()));
        r.preferences[a] = std::move(intersection);
        r.preferences.erase(b);
        r.members[a].insert(r.members[b].begin(), r.members[b].end());
        r.members.erase(b);
        r.merges.push_back(*best);
    }
    return r;
}
void oracle() {
    std::uint64_t state = 0x1234567812345678ULL;
    for (unsigned trial = 0; trial < 100; ++trial) {
        std::vector<std::vector<std::uint64_t>> p(3 + trial % 23, std::vector<std::uint64_t>(2));
        for (auto &row : p)
            for (auto &word : row) {
                state ^= state << 13; state ^= state >> 7; state ^= state << 17;
                word = state & (state >> 1) & (state >> 3);
            }
        p.back().assign(2, 0); // Empty PS must never merge with another empty PS.
        const auto expected = naive(p);
        const auto actual = cluster_model_preferences(p);
        require(actual.completed && !actual.budget_limited && actual.merges.size() == expected.merges.size(),
                "Heap J-linkage differs from independent all-pairs set oracle");
        for (std::size_t k = 0; k < actual.merges.size(); ++k) {
            const auto a = actual.merges[k], b = expected.merges[k];
            require(a.first == b.first && a.second == b.second && a.intersection == b.intersection &&
                        a.union_size == b.union_size, "J-linkage merge ordering or preference intersection differs");
        }
        std::size_t cluster = 0;
        for (const auto &[id, members] : expected.members) {
            require(actual.clusters[cluster] == std::vector<std::size_t>(members.begin(), members.end()),
                    "J-linkage duplicated, lost or reassigned an input row");
            ++cluster;
        }
    }
}
Point2d known(const Homography &h, Point2d p) {
    const auto z = (long double)h[6] * p.x + (long double)h[7] * p.y + h[8];
    return {double(((long double)h[0] * p.x + (long double)h[1] * p.y + h[2]) / z),
            double(((long double)h[3] * p.x + (long double)h[4] * p.y + h[5]) / z)};
}
Point2d independent_ideal(Point2d p,long double beta) {
    const long double x=p.x-319.5L,y=p.y-239.5L,denominator=1+beta*(x*x+y*y)/160000;
    return {double(319.5L+x/denominator),double(239.5L+y/denominator)};
}
Point2d independent_native(Point2d p,long double beta) {
    const long double x=p.x-319.5L,y=p.y-239.5L,norm=std::hypot(x,y);
    if(norm==0)return {319.5,239.5};
    long double low=0,high=400;
    require(norm<=high/(1+beta),"Lens control point left aperture disk");
    for(unsigned i=0;i<100;++i){const auto r=(low+high)/2;if(r/(1+beta*r*r/160000)<norm)low=r;else high=r;}
    const auto scale=(low+high)/(2*norm);return {double(319.5L+x*scale),double(239.5L+y*scale)};
}
void multiple(bool noisy,bool lens=false) {
    std::vector<PointPair> points;
    std::vector<std::size_t> truth;
    const std::array<Homography, 3> maps{{{1, 0, 8, 0, 1, 4, 0, 0, 1},
                                          {1, 0, -18, 0, 1, 8, 0, 0, 1},
                                          {1.01, .01, 2, -.01, 1, -22, .00002, -.00001, 1}}};
    for (unsigned y = 0; y < 8; ++y)
        for (unsigned x = 0; x < 12; ++x) {
            // Noncollinear cohorts: a perfectly periodic lattice can put each
            // motion on parallel lines admitting alternative exact mixed Hs.
            const Point2d p{64. + 40 * x + 11 * std::sin(17. * x + 11. * y),
                            64. + 40 * y + 11 * std::cos(13. * x + 19. * y)};
            const auto label = (x + y) % 3;
            auto q = known(maps[label], lens?independent_ideal(p,.2L):p);
            if(lens)q=independent_native(q,-.16L);
            if (noisy) { q.x += .08 * std::sin(x + 3. * y); q.y += .08 * std::cos(2. * x + y); }
            points.push_back({p, q}); truth.push_back(label);
        }
    for (unsigned k = 0; k < 16; ++k) {
        // Independent deterministic integer permutations, not two straight
        // lines related by an accidental fourth affine motion.
        points.push_back({{35. + (137 * k + 29 * k * k) % 540, 43. + (67 * k + 13 * k * k) % 360},
                          {39. + (173 * k + 47 * k * k + 71) % 540, 41. + (31 * k + 59 * k * k + 97) % 360}});
        truth.push_back(3);
    }
    PlanarMotionDiscoveryConfig config;
    if(lens){config.source_division_coefficient=.2;config.target_division_coefficient=-.16;}
    const auto result = discover_planar_motions(points, 640, 480, 640, 480,config);
    require(result.completed && !result.budget_limited && result.samples_drawn == 4096 &&
                result.uniform_samples == 2048 && result.local_samples == 2048,
            "Multi-motion discovery failed its fixed hypothesis budget");
    std::vector<std::size_t> accounted(points.size());
    std::array<std::size_t, 3> recovered{};
    for (const auto &cluster : result.clusters) {
        std::array<std::size_t, 4> labels{};
        for (auto id : cluster.members) { ++accounted[id]; ++labels[truth[id]]; }
        if (!cluster.least_squares_model || cluster.members.size() < 8)
            continue;
        const auto dominant = std::size_t(std::max_element(labels.begin(), labels.end()) - labels.begin());
        std::cout << "Refit cluster " << cluster.members.size() << " known labels " << labels[0] << ' '
                  << labels[1] << ' ' << labels[2] << ' ' << labels[3] << '\n';
        require(dominant < 3 && labels[dominant] == cluster.members.size(),
                "A fitted motion mixed distinct known planes or gross outliers");
        require(cluster.refit_retains_all_members, "Known-plane refit lost assigned observations");
        recovered[dominant] = std::max(recovered[dominant], labels[dominant]);
    }
    require(std::all_of(accounted.begin(), accounted.end(), [](auto count) { return count == 1; }),
            "Multi-motion discovery dropped or duplicated observations");
    std::cout << "Recovered fixed three-plane cohorts " << recovered[0] << ' ' << recovered[1] << ' '
              << recovered[2] << " of 32 each\n";
    require(*std::min_element(recovered.begin(), recovered.end()) >= 28,
            "Interleaved known planes were not recovered without spatial bands or a known model count");
    const auto repeated = discover_planar_motions(points, 640, 480, 640, 480,config);
    require(result == repeated,
            "Fixed-seed multi-motion discovery is not reproducible");
}
void ambiguity() {
    std::vector<PointPair> points;
    for(unsigned k=0;k<9;++k)for(double x:{20.,120.})
        points.push_back({{x,20.+20*k},{x+(x==20?5:15),23.+20*k}});
    const auto result=discover_planar_motions(points,200,220,200,220);
    require(result.completed&&result.clusters.size()==1&&result.clusters[0].members.size()==18&&
        result.clusters[0].refit_retains_all_members,"An exactly ambiguous two-line scene lost its shared affine explanation");
    // Two physical translations on separate source lines have the same observed
    // coordinates as one affine shear. Geometric grouping cannot label objects
    // or disambiguate the physical interpretation from these observations.
}
void degeneracy() {
    std::vector<PointPair> collinear;
    for (unsigned k = 0; k < 12; ++k) collinear.push_back({{30. + k, 40. + k}, {70. + k, 80. + k}});
    const auto r = discover_planar_motions(collinear, 200, 200, 200, 200);
    require(r.completed && r.hypotheses.empty() && r.clusters.size() == collinear.size(),
            "Collinear matches invented planar motion");
    const auto short_set = discover_planar_motions(std::span(collinear).first(3), 200, 200, 200, 200);
    require(short_set.completed && short_set.clusters.size() == 3,
            "Insufficient minimal sample silently lost input observations");
    const std::vector<std::vector<std::uint64_t>> same{{1}, {1}, {1}, {1}};
    const auto limited = cluster_model_preferences(same, 1);
    require(!limited.completed && limited.budget_limited && limited.clusters.size() == 4,
            "Incomplete heap initialization was claimed as completed clustering");
    auto bad = collinear; bad[0].left.x = std::numeric_limits<double>::quiet_NaN();
    rejects([&]{ discover_planar_motions(bad, 200, 200, 200, 200); });
    rejects([&]{ cluster_model_preferences({}); });
    auto c = PlanarMotionDiscoveryConfig{}; c.inlier_threshold = 2.6;
    rejects([&]{ discover_planar_motions(collinear, 200, 200, 200, 200, c); });
}
}
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Supply motion discovery test case");
        const std::string_view mode = argv[1];
        if (mode == "oracle") oracle();
        else if (mode == "multiple") multiple(false);
        else if (mode == "noisy") multiple(true);
        else if (mode == "lens") multiple(true,true);
        else if (mode == "ambiguity") ambiguity();
        else if (mode == "degenerate") degeneracy();
        else throw std::invalid_argument("Unknown motion discovery test case");
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n'; return 1;
    }
}
