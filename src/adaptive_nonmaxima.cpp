#include "panorama/adaptive_nonmaxima.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace panorama {
namespace {
constexpr auto none = std::numeric_limits<std::size_t>::max();
static_assert(std::numeric_limits<float>::radix == 2 &&
              std::numeric_limits<float>::digits + 4 <= std::numeric_limits<double>::digits);
bool stronger(float current, float neighbour) { return 10. * current < 9. * neighbour; }
struct Node {
    std::size_t point = none, left = none, right = none, min_x = 0, max_x = 0, min_y = 0, max_y = 0;
    float maximum_response = 0;
};
class RadiusTree {
    std::span<const Keypoint> points_;
    std::vector<std::size_t> order_;
    std::vector<Node> nodes_;
    std::size_t limit_;
    std::size_t build(std::size_t begin, std::size_t end) {
        if (begin == end)
            return none;
        Node node;
        const auto &first = points_[order_[begin]];
        node.min_x = node.max_x = first.x;
        node.min_y = node.max_y = first.y;
        for (std::size_t i = begin; i < end; ++i) {
            const auto &p = points_[order_[i]];
            node.min_x = std::min(node.min_x, p.x);
            node.max_x = std::max(node.max_x, p.x);
            node.min_y = std::min(node.min_y, p.y);
            node.max_y = std::max(node.max_y, p.y);
            node.maximum_response = std::max(node.maximum_response, p.response);
        }
        const bool x_axis = node.max_x - node.min_x >= node.max_y - node.min_y;
        const auto middle = begin + (end - begin) / 2;
        std::nth_element(
            order_.begin() + begin, order_.begin() + middle, order_.begin() + end, [&](auto a, auto b) {
                const auto &p = points_[a], &q = points_[b];
                return x_axis ? (p.x != q.x ? p.x < q.x : p.y < q.y) : (p.y != q.y ? p.y < q.y : p.x < q.x);
            });
        node.point = order_[middle];
        const auto index = nodes_.size();
        nodes_.push_back(node);
        const auto left = build(begin, middle), right = build(middle + 1, end);
        nodes_[index].left = left;
        nodes_[index].right = right;
        return index;
    }
    double lower_bound(std::size_t index, const Keypoint &p) const {
        if (index == none)
            return std::numeric_limits<double>::infinity();
        const auto &n = nodes_[index];
        const double dx = p.x < n.min_x   ? double(n.min_x - p.x)
                          : p.x > n.max_x ? double(p.x - n.max_x)
                                          : 0.,
                     dy = p.y < n.min_y   ? double(n.min_y - p.y)
                          : p.y > n.max_y ? double(p.y - n.max_y)
                                          : 0.;
        return dx * dx + dy * dy;
    }
    bool visit(std::size_t index, const Keypoint &p, double &best, std::size_t &work) const {
        if (index == none)
            return true;
        if (work == limit_)
            return false;
        ++work;
        const auto &n = nodes_[index];
        if (!stronger(p.response, n.maximum_response) || lower_bound(index, p) >= best)
            return true;
        const auto &other = points_[n.point];
        if (stronger(p.response, other.response)) {
            const double dx = double(p.x) - other.x, dy = double(p.y) - other.y;
            best = std::min(best, dx * dx + dy * dy);
        }
        auto a = n.left, b = n.right;
        if (lower_bound(a, p) > lower_bound(b, p))
            std::swap(a, b);
        return visit(a, p, best, work) && visit(b, p, best, work);
    }

  public:
    RadiusTree(std::span<const Keypoint> points, std::size_t limit) : points_(points), limit_(limit) {
        order_.resize(points.size());
        std::iota(order_.begin(), order_.end(), 0);
        nodes_.reserve(points.size());
        build(0, points.size());
    }
    bool radius(const Keypoint &p, double &value, std::size_t &work) const {
        return nodes_.empty() || visit(0, p, value, work);
    }
};
} // namespace
AdaptiveNonmaxResult select_adaptive_nonmaxima(std::span<const Keypoint> candidates,
                                               const AdaptiveNonmaxConfig &c) {
    if (!c.maximum_points || c.maximum_points > 1000 || !c.maximum_candidates ||
        c.maximum_candidates > 250'000 || !c.maximum_node_visits || c.maximum_node_visits > 512'000'000)
        throw std::invalid_argument("Invalid adaptive nonmaxima work budget");
    AdaptiveNonmaxResult out;
    if (candidates.size() > c.maximum_candidates) {
        out.status = "candidate_budget_exhausted";
        return out;
    }
    std::vector<std::size_t> order(candidates.size());
    std::iota(order.begin(), order.end(), 0);
    for (const auto &p : candidates)
        if (!std::isfinite(p.response) || p.response <= 0 || p.x > harris_pixel_budget ||
            p.y > harris_pixel_budget)
            throw std::invalid_argument("Adaptive nonmaxima needs finite positive native pixel candidates");
    // The vertical NMS pass already emits (x,y) order. Other callers may
    // supply any order, so still group duplicates before checking them.
    const auto by_coordinate = [&](auto a, auto b) {
        const auto &p = candidates[a], &q = candidates[b];
        return p.x != q.x ? p.x < q.x : p.y < q.y;
    };
    if (!std::is_sorted(order.begin(), order.end(), by_coordinate))
        std::sort(order.begin(), order.end(), by_coordinate);
    for (std::size_t i = 1; i < order.size(); ++i)
        if (candidates[order[i]].x == candidates[order[i - 1]].x &&
            candidates[order[i]].y == candidates[order[i - 1]].y)
            throw std::invalid_argument("Duplicate adaptive nonmaxima source coordinates");
    RadiusTree tree(candidates, c.maximum_node_visits);
    out.radius_squared.assign(candidates.size(), -1);
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        double radius = std::numeric_limits<double>::infinity();
        if (!tree.radius(candidates[i], radius, out.node_visits)) {
            out.status = "query_budget_exhausted";
            return out;
        }
        out.radius_squared[i] = radius;
    }
    std::sort(order.begin(), order.end(), [&](auto a, auto b) {
        if (out.radius_squared[a] != out.radius_squared[b])
            return out.radius_squared[a] > out.radius_squared[b];
        const auto &p = candidates[a], &q = candidates[b];
        if (p.response != q.response)
            return p.response > q.response;
        return p.y != q.y ? p.y < q.y : p.x < q.x;
    });
    order.resize(std::min(order.size(), c.maximum_points));
    out.selected_input_indices = order;
    for (auto index : order)
        out.points.push_back(candidates[index]);
    out.completed = true;
    out.status = "complete";
    return out;
}
} // namespace panorama
