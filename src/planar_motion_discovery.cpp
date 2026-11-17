#include "panorama/planar_motion_discovery.hpp"
#include "panorama/division_lens.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <tuple>

namespace panorama {
namespace {
void require(bool value, const char *message) {
    if (!value)
        throw std::invalid_argument(message);
}
struct Affinity {
    std::size_t first = 0, second = 0, first_version = 0, second_version = 0;
    std::size_t intersection = 0, union_size = 0;
};
struct LowerAffinity {
    bool operator()(const Affinity &a, const Affinity &b) const {
        const auto left = std::uint64_t(a.intersection) * b.union_size;
        const auto right = std::uint64_t(b.intersection) * a.union_size;
        if (left != right)
            return left < right;
        return std::tie(a.first, a.second) > std::tie(b.first, b.second);
    }
};
std::pair<std::size_t, std::size_t> overlap(std::span<const std::uint64_t> a,
                                          std::span<const std::uint64_t> b) {
    std::size_t intersection = 0, united = 0;
    for (std::size_t j = 0; j < a.size(); ++j) {
        intersection += std::popcount(a[j] & b[j]);
        united += std::popcount(a[j] | b[j]);
    }
    return {intersection, united};
}
class Random {
  public:
    explicit Random(std::uint64_t seed) : state_(seed) {}
    std::uint64_t next() {
        auto z = (state_ += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    std::size_t index(std::size_t n) {
        const auto threshold = -std::uint64_t(n) % n;
        std::uint64_t r;
        do { r = next(); } while (r < threshold);
        return std::size_t(r % n);
    }
    double unit() { return double(next() >> 11) * 0x1.0p-53; }
  private:
    std::uint64_t state_;
};
struct Lens {
    Point2d centre;
    double radius_squared = 0, beta = 0;
    Point2d ideal(Point2d p) const {
        if (beta == 0) return p;
        const auto q = division_ideal_offset({p.x-centre.x,p.y-centre.y},radius_squared,beta);
        require(q.has_value(),"Acquired fitting observation has no ideal lens coordinate");
        return {centre.x+q->x,centre.y+q->y};
    }
    std::optional<Point2d> native(Point2d p) const {
        if (beta == 0) return p;
        const auto q = division_native_offset({p.x-centre.x,p.y-centre.y},radius_squared,beta);
        if (!q) return {};
        return Point2d{centre.x+q->offset.x,centre.y+q->offset.y};
    }
};
double native_error(const Homography &h,const Homography &inverse,const PointPair &raw,
                     const PointPair &ideal,const Lens &source,const Lens &target) {
    if (source.beta==0 && target.beta==0) return symmetric_transfer_error(h,inverse,raw);
    const auto a=project(h,ideal.left),b=project(inverse,ideal.right);
    const auto q=a?target.native(*a):std::nullopt,p=b?source.native(*b):std::nullopt;
    if (!p || !q) return INFINITY;
    return std::max(std::hypot(q->x-raw.right.x,q->y-raw.right.y),
                    std::hypot(p->x-raw.left.x,p->y-raw.left.y));
}
} // namespace

PreferenceClustering cluster_model_preferences(std::span<const std::vector<std::uint64_t>> input,
                                                std::size_t maximum_heap_entries) {
    require(!input.empty() && input.size() <= 1000 && !input.front().empty() &&
                input.front().size() <= 256 && maximum_heap_entries && maximum_heap_entries <= 4'000'000,
            "Invalid J-linkage preference dimensions/work budget");
    const auto n = input.size(), words = input.front().size();
    std::vector<std::vector<std::uint64_t>> preferences(input.begin(), input.end());
    std::vector<std::vector<std::size_t>> members(n);
    std::vector<std::size_t> versions(n);
    std::vector<bool> active(n, true);
    for (std::size_t i = 0; i < n; ++i) {
        require(preferences[i].size() == words, "J-linkage preference widths differ");
        members[i].push_back(i);
    }
    PreferenceClustering out;
    std::priority_queue<Affinity, std::vector<Affinity>, LowerAffinity> queue;
    const auto enqueue = [&](std::size_t a, std::size_t b) {
        const auto [intersection, united] = overlap(preferences[a], preferences[b]);
        if (!intersection)
            return true;
        if (queue.size() == maximum_heap_entries)
            return false;
        queue.push({a, b, versions[a], versions[b], intersection, united});
        out.peak_heap_entries = std::max(out.peak_heap_entries, queue.size());
        return true;
    };
    bool limited = false;
    for (std::size_t i = 0; i < n && !limited; ++i)
        for (std::size_t j = i + 1; j < n; ++j)
            if (!enqueue(i, j)) {
                limited = true;
                break;
            }
    while (!queue.empty() && !limited) {
        const auto edge = queue.top();
        queue.pop();
        const auto a = edge.first, b = edge.second;
        if (!active[a] || !active[b] || versions[a] != edge.first_version ||
            versions[b] != edge.second_version)
            continue;
        // The surviving ID is the minimum original row of the cluster.
        out.merges.push_back({a, b, edge.intersection, edge.union_size});
        for (std::size_t k = 0; k < words; ++k)
            preferences[a][k] &= preferences[b][k];
        members[a].insert(members[a].end(), members[b].begin(), members[b].end());
        active[b] = false;
        ++versions[a];
        for (std::size_t j = 0; j < n; ++j)
            if (j != a && active[j] && !enqueue(std::min(a, j), std::max(a, j))) {
                limited = true;
                break;
            }
    }
    for (std::size_t i = 0; i < n; ++i)
        if (active[i]) {
            std::sort(members[i].begin(), members[i].end());
            out.clusters.push_back(std::move(members[i]));
            out.cluster_preferences.push_back(std::move(preferences[i]));
        }
    out.budget_limited = limited;
    out.completed = !limited;
    return out;
}

PlanarMotionDiscovery discover_planar_motions(std::span<const PointPair> points,
                                               std::size_t sw, std::size_t sh,
                                               std::size_t tw, std::size_t th,
                                               const PlanarMotionDiscoveryConfig &c) {
    require(sw >= 2 && sh >= 2 && tw >= 2 && th >= 2 && sw <= 65536 && sh <= 65536 &&
                tw <= 65536 && th <= 65536 && c.maximum_points >= 8 && c.maximum_points <= 1000 &&
                points.size() <= c.maximum_points && c.hypotheses >= 64 && c.hypotheses <= 16384 &&
                c.maximum_heap_entries && c.maximum_heap_entries <= 4'000'000 &&
                std::isfinite(c.inlier_threshold) && c.inlier_threshold > 0 && c.inlier_threshold <= 2.5 &&
                std::isfinite(c.sampling_sigma) && c.sampling_sigma > 0 && c.sampling_sigma <= 1,
            "Invalid planar motion discovery inputs/configuration");
    for (const auto &p : points)
        for (const auto &[q, w, h] : {std::tuple{p.left, sw, sh}, std::tuple{p.right, tw, th}})
            require(std::isfinite(q.x) && std::isfinite(q.y) && q.x >= 0 && q.y >= 0 &&
                        q.x <= w - 1 && q.y <= h - 1,
                    "Planar motion fitting observation is outside its acquired image");
    PlanarMotionDiscovery out;
    out.configuration = c;
    const Lens source{{(sw-1)/2.,(sh-1)/2.},(double(sw)*sw+double(sh)*sh)/4,c.source_division_coefficient};
    const Lens target{{(tw-1)/2.,(th-1)/2.},(double(tw)*tw+double(th)*th)/4,c.target_division_coefficient};
    validate_division_lens(source.radius_squared,source.beta);
    validate_division_lens(target.radius_squared,target.beta);
    std::vector<PointPair> ideal;
    for (const auto &p : points) ideal.push_back({source.ideal(p.left),target.ideal(p.right)});
    if (points.size() < 4) {
        out.preferences.assign(points.size(), std::vector<std::uint64_t>(1));
        for (std::size_t i = 0; i < points.size(); ++i) {
            out.clustering.clusters.push_back({i});
            out.clustering.cluster_preferences.push_back({0});
            PlanarMotionCluster cluster;
            cluster.members.push_back(i);
            out.clusters.push_back(std::move(cluster));
        }
        out.clustering.completed = true;
        out.completed = true;
        out.status = "insufficient_correspondences";
        return out;
    }
    const auto n = points.size();
    // Weights depend only on acquired correspondence coordinates, never a
    // candidate fit, reference matrix, residual, segmentation or audit mask.
    const auto s2 = double(sw) * sw + double(sh) * sh;
    const auto t2 = double(tw) * tw + double(th) * th;
    std::vector<std::vector<double>> local(n, std::vector<double>(n));
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            const auto a = points[i], b = points[j];
            const auto d = (std::pow(a.left.x - b.left.x, 2) + std::pow(a.left.y - b.left.y, 2)) / s2 +
                           (std::pow(a.right.x - b.right.x, 2) + std::pow(a.right.y - b.right.y, 2)) / t2;
            local[i][j] = i == j ? 0 : std::exp(-d / (c.sampling_sigma * c.sampling_sigma));
        }
    Random random(c.seed);
    std::vector<Homography> inverses;
    for (std::size_t attempt = 0; attempt < c.hypotheses; ++attempt) {
        const bool uniform = attempt % 2 == 0;
        uniform ? ++out.uniform_samples : ++out.local_samples;
        std::array<std::size_t, 4> ids{};
        ids[0] = random.index(n);
        for (std::size_t k = 1; k < 4; ++k) {
            std::vector<double> weights = uniform ? std::vector<double>(n, 1.) : local[ids[0]];
            for (std::size_t previous = 0; previous < k; ++previous)
                weights[ids[previous]] = 0;
            const auto total = std::accumulate(weights.begin(), weights.end(), 0.);
            if (total > 0) {
                const auto selected = random.unit() * total;
                double cumulative = 0;
                std::size_t last = n;
                for (std::size_t j = 0; j < n; ++j) {
                    if (!weights[j])
                        continue;
                    last = j;
                    cumulative += weights[j];
                    if (selected < cumulative)
                        break;
                }
                require(last < n, "Nonempty J-linkage sampling distribution lost its support");
                ids[k] = last;
            } else {
                // Explicit numerical underflow fallback, uniform over all
                // still-unselected rows; never repeats a minimal-set point.
                auto selected = random.index(n - k);
                for (std::size_t j = 0; j < n; ++j)
                    if (std::find(ids.begin(), ids.begin() + std::ptrdiff_t(k), j) ==
                        ids.begin() + std::ptrdiff_t(k)) {
                        if (!selected) { ids[k] = j; break; }
                        --selected;
                    }
            }
        }
        const std::array<PointPair, 4> sample{ideal[ids[0]], ideal[ids[1]], ideal[ids[2]], ideal[ids[3]]};
        ++out.samples_drawn;
        const auto h = fit_homography(sample);
        const auto inverse = h ? invert_homography(*h) : std::nullopt;
        out.samples.push_back({ids, uniform, {}});
        const bool sample_supported=h&&inverse&&std::all_of(ids.begin(),ids.end(),[&](auto id){
            return native_error(*h,*inverse,points[id],ideal[id],source,target)<c.inlier_threshold;
        });
        if (sample_supported) {
            out.samples.back().hypothesis = out.hypotheses.size();
            out.hypotheses.push_back(*h);
            inverses.push_back(*inverse);
        }
    }
    if (out.hypotheses.empty()) {
        // Zero preference words still use one storage word. All points remain
        // explicit singletons; no invented model arises from degeneracy.
        out.preferences.assign(n, std::vector<std::uint64_t>(1));
    } else {
        out.preferences.assign(n, std::vector<std::uint64_t>((out.hypotheses.size() + 63) / 64));
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < out.hypotheses.size(); ++j)
                if (native_error(out.hypotheses[j],inverses[j],points[i],ideal[i],source,target) < c.inlier_threshold)
                    out.preferences[i][j / 64] |= std::uint64_t(1) << (j % 64);
    }
    out.clustering = cluster_model_preferences(out.preferences, c.maximum_heap_entries);
    out.completed = out.clustering.completed;
    out.budget_limited = out.clustering.budget_limited;
    out.status = out.budget_limited ? "j_linkage_heap_budget_exhausted" : "j_linkage_motion_proposals";
    for (std::size_t k = 0; k < out.clustering.clusters.size(); ++k) {
        PlanarMotionCluster cluster;
        cluster.members = out.clustering.clusters[k];
        const auto &preference = out.clustering.cluster_preferences[k];
        for (std::size_t j = 0; j < out.hypotheses.size(); ++j)
            if (preference[j / 64] & (std::uint64_t(1) << (j % 64)))
                cluster.shared_hypotheses.push_back(j);
        if (!out.budget_limited && cluster.members.size() >= GeometryConfig{}.minimum_inliers &&
            !cluster.shared_hypotheses.empty()) {
            std::vector<PointPair> members;
            for (auto id : cluster.members)
                members.push_back(ideal[id]);
            cluster.least_squares_model = fit_homography(members);
            const auto inverse = cluster.least_squares_model ? invert_homography(*cluster.least_squares_model) : std::nullopt;
            if (inverse) {
                std::vector<double> errors;
                for (auto id : cluster.members)
                    errors.push_back(native_error(*cluster.least_squares_model,*inverse,points[id],ideal[id],source,target));
                if (std::all_of(errors.begin(), errors.end(), [](double e) { return std::isfinite(e); })) {
                    std::sort(errors.begin(), errors.end());
                    cluster.median_error = errors[std::size_t(.5 * (errors.size() - 1))];
                    cluster.p95_error = errors[std::size_t(.95 * (errors.size() - 1))];
                    cluster.maximum_error = errors.back();
                    cluster.refit_retains_all_members = cluster.maximum_error < c.inlier_threshold;
                }
            }
        }
        out.clusters.push_back(std::move(cluster));
    }
    return out;
}
} // namespace panorama
