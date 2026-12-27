#include "panorama/adaptive_nonmaxima.hpp"
#include "panorama/oriented_matching.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
using namespace panorama;
namespace {
void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
template <class F> void rejects(F action) {
    bool failed = false;
    try {
        action();
    } catch (const std::invalid_argument &) {
        failed = true;
    }
    require(failed, "Invalid spatial selection input was accepted");
}
// Separate all-pairs extended-precision reference. It does not use the tree,
// its bounds, candidate ordering or any production stronger-neighbour helper.
double radius_reference(std::span<const Keypoint> p, std::size_t i) {
    long double best = std::numeric_limits<long double>::infinity();
    for (std::size_t j = 0; j < p.size(); ++j)
        if (10.L * p[i].response < 9.L * p[j].response) {
            const long double dx = (long double)p[i].x - p[j].x, dy = (long double)p[i].y - p[j].y;
            best = std::min(best, dx * dx + dy * dy);
        }
    return double(best);
}
void hand() {
    const std::vector<Keypoint> p{{0, 0, 100}, {10, 0, 50}, {11, 0, 49}, {0, 10, 30}};
    const auto r = select_adaptive_nonmaxima(p, {3});
    require(r.completed && std::isinf(r.radius_squared[0]) && r.radius_squared[1] == 100 &&
                r.radius_squared[2] == 121 && r.radius_squared[3] == 100,
            "Spatial radii differ from hand-computed stronger-neighbour distances");
    require(r.selected_input_indices == std::vector<std::size_t>{0, 2, 1},
            "Spatial ranking silently became strongest-response ranking");
    const auto boundary = select_adaptive_nonmaxima(std::vector<Keypoint>{{0, 0, 10}, {1, 0, 9}, {2, 0, 8}});
    require(boundary.completed && std::isinf(boundary.radius_squared[1]) && boundary.radius_squared[2] == 1,
            "Strict rational 9/10 boundary was rounded into a stronger neighbour");
}
std::vector<Keypoint> points(std::size_t n = 400) {
    std::mt19937 random(4271);
    std::vector<Keypoint> p;
    for (std::size_t i = 0; i < n; ++i)
        p.push_back(
            {17 * (i % 37) + (i / 37) % 3, 19 * (i / 37) + (i % 37) % 5, float(1 + random() % 1000) / 17});
    return p;
}
void oracle() {
    const auto p = points();
    const auto r = select_adaptive_nonmaxima(p, {137});
    require(r.completed, "Finite reference input exhausted the spatial query budget");
    std::vector<double> radii;
    for (std::size_t i = 0; i < p.size(); ++i) {
        radii.push_back(radius_reference(p, i));
        require(r.radius_squared[i] == radii.back(),
                "Kd-tree radius differs from independent all-pairs oracle");
    }
    auto ordered = p;
    std::sort(ordered.begin(), ordered.end(), [&](const Keypoint &a, const Keypoint &b) {
        const auto ai = std::find(p.begin(), p.end(), a) - p.begin(),
                   bi = std::find(p.begin(), p.end(), b) - p.begin();
        if (radii[ai] != radii[bi])
            return radii[ai] > radii[bi];
        if (a.response != b.response)
            return a.response > b.response;
        return a.y != b.y ? a.y < b.y : a.x < b.x;
    });
    ordered.resize(137);
    require(r.points == ordered, "Independent exact radius ranking selected different source coordinates");
    std::cout << "All-pairs radii checked " << p.size() << " / kd node visits " << r.node_visits << '\n';
}
void invariance() {
    auto p = points();
    const auto base = select_adaptive_nonmaxima(p, {200});
    std::reverse(p.begin(), p.end());
    const auto reversed = select_adaptive_nonmaxima(p, {200});
    require(base.completed && reversed.completed && base.points == reversed.points,
            "Candidate enumeration changed spatial feature selection");
    std::reverse(p.begin(), p.end());
    for (auto &q : p) {
        q.x = 3 * q.x + 100;
        q.y = 3 * q.y + 70;
        q.response *= 16;
    }
    const auto changed = select_adaptive_nonmaxima(p, {200});
    require(changed.completed, "Translation/scale/gain control failed");
    for (std::size_t i = 0; i < base.points.size(); ++i)
        require(changed.points[i].x == 3 * base.points[i].x + 100 &&
                    changed.points[i].y == 3 * base.points[i].y + 70 &&
                    changed.points[i].response == 16 * base.points[i].response,
                "Spatial ranking changed under translation, uniform pixel scaling or exact score gain");
    for (std::size_t i = 0; i < p.size(); ++i)
        require(changed.radius_squared[i] == 9 * base.radius_squared[i],
                "Squared suppression radii scaled incorrectly");
}
void ties() {
    const std::vector<Keypoint> p{{8, 4, 3}, {0, 4, 3}, {8, 0, 3}, {0, 0, 3}};
    const auto r = select_adaptive_nonmaxima(p, {3});
    require(r.completed && r.points == std::vector<Keypoint>{{0, 0, 3}, {8, 0, 3}, {0, 4, 3}},
            "Equal-response tie ordering is not deterministic source (y,x)");
    for (auto value : r.radius_squared)
        require(std::isinf(value), "Equal response was treated as sufficiently stronger");
    require(select_adaptive_nonmaxima({}).completed, "Empty source candidate set was called unresolved");
}
void budget() {
    const auto p = points(20);
    AdaptiveNonmaxConfig c;
    c.maximum_node_visits = 1;
    const auto r = select_adaptive_nonmaxima(p, c);
    require(!r.completed && r.status == "query_budget_exhausted" && r.points.empty() &&
                r.selected_input_indices.empty() && r.node_visits == 1,
            "Partial spatial radii were silently promoted to a selected feature set");
    c = {};
    c.maximum_candidates = 3;
    const auto s = select_adaptive_nonmaxima(p, c);
    require(!s.completed && s.status == "candidate_budget_exhausted" && s.points.empty(),
            "Candidate budget dropped weak source features to manufacture completion");
}
void invalid() {
    auto p = points();
    for (float value :
         {0.F, -1.F, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        p[0].response = value;
        rejects([&] { select_adaptive_nonmaxima(p); });
    }
    p = points();
    p[0].x = harris_pixel_budget + 1;
    rejects([&] { select_adaptive_nonmaxima(p); });
    p = points();
    p.back() = p.front();
    rejects([&] { select_adaptive_nonmaxima(p); });
    rejects([] { select_adaptive_nonmaxima(std::vector<Keypoint>{{1, 2, 3}, {1, 2, 4}}); });
    p = points();
    AdaptiveNonmaxConfig c;
    c.maximum_points = 0;
    rejects([&] { select_adaptive_nonmaxima(p, c); });
    c = {};
    c.maximum_points = 1001;
    rejects([&] { select_adaptive_nonmaxima(p, c); });
    c = {};
    c.maximum_node_visits = 0;
    rejects([&] { select_adaptive_nonmaxima(p, c); });
}
void extraction() {
    FloatImage image(240, 192);
    for (std::size_t y = 0; y < image.height(); ++y)
        for (std::size_t x = 0; x < image.width(); ++x) {
            const double contrast = x < 120 ? .35 : .04;
            image.at(x, y) = float(.5 + contrast * ((x / 12 + y / 12) % 2 ? 1 : -1) *
                                            (.75 + .25 * std::cos(.08 * x) * std::sin(.03 * y)));
        }
    OrientedConfig c;
    c.scales = {1};
    c.maximum_detections = 80;
    c.descriptor = OrientedDescriptor::gradient_histogram;
    const auto legacy = extract_oriented_features(image, c);
    c.selection = OrientedSelection::adaptive_spatial;
    const auto spatial = extract_oriented_features(image, c);
    // Rank every local maximum by an independent all-pairs radius. Stable
    // sorting keeps the response and (y,x) tie order of the public NMS.
    NmsConfig nms;
    nms.border = static_cast<std::size_t>(std::ceil(std::sqrt(2.) * c.patch_radius)) + 3;
    nms.relative_threshold = 0;
    nms.maximum_points = image.pixels().size();
    const auto all = suppress_nonmaxima(harris_response(image).response, nms);
    const auto &level = spatial.pyramid.front();
    require(all.points.size() > c.maximum_detections && level.local_maxima == all.points.size() &&
                level.candidates == all.candidate_count && level.positive_peak == all.positive_peak &&
                spatial.detections.size() == c.maximum_detections,
            "Spatial selection changed NMS counts or applied the point limit too early");
    std::vector<std::size_t> order(all.points.size());
    std::iota(order.begin(), order.end(), 0);
    std::vector<double> radii;
    for (auto i : order)
        radii.push_back(radius_reference(all.points, i));
    std::stable_sort(order.begin(), order.end(), [&](auto i, auto j) { return radii[i] > radii[j]; });
    for (std::size_t i = 0; i < spatial.detections.size(); ++i) {
        const auto &d = spatial.detections[i];
        require(Keypoint{d.level_x, d.level_y, d.response} == all.points[order[i]],
                "Extracted point differs from the all-pairs spatial ranking");
    }
    const auto right = [](const auto &f) {
        return std::count_if(f.detections.begin(), f.detections.end(),
                             [](const auto &p) { return p.x > 145; });
    };
    require(right(spatial) > right(legacy) && spatial.detections.size() <= c.maximum_detections,
            "Spatial source policy did not recover weak-region proposals within the same work budget");
    require(spatial.pyramid[0].selection_threshold == NmsConfig{}.absolute_threshold &&
                spatial.pyramid[0].selection_node_visits > 0 && spatial.selection == c.selection,
            "Extraction hid its source proposal rule or failed to invoke exact spatial selection");
    std::size_t common = 0;
    for (const auto &a : spatial.descriptors)
        for (const auto &b : legacy.descriptors)
            if (a.x == b.x && a.y == b.y && a.scale == b.scale && a.angle == b.angle) {
                require(a.patch.values == b.patch.values && a.gradient.values == b.gradient.values &&
                            a.patch.mean == b.patch.mean && a.patch.stddev == b.patch.stddev,
                        "Spatial proposal selection changed the descriptor or source radiometry operator");
                ++common;
            }
    require(common > 0, "Source operator parity control has no shared selected descriptor");
    c.selection = static_cast<OrientedSelection>(99);
    rejects([&] { extract_oriented_features(image, c); });
    std::cout << "Weak-region points legacy " << right(legacy) << " / spatial " << right(spatial)
              << " / identical shared descriptors " << common << '\n';
}
void large() {
    std::vector<Keypoint> p;
    for (std::size_t i = 0; i < 100'000; ++i)
        p.push_back({i % 1000, i / 1000, float(1 + (37 * i) % 997)});
    const auto r = select_adaptive_nonmaxima(p);
    require(r.completed && r.points.size() == 600,
            "Large candidate set failed bounded exact spatial selection");
    for (std::size_t i = 0; i < 64; ++i)
        require(r.radius_squared[i] == radius_reference(p, i),
                "Large-tree pruning lost an exact stronger neighbour");
    std::cout << "Candidates " << p.size() << " / exact tree node visits " << r.node_visits << '\n';
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Supply spatial selection test case");
        const std::string_view c = argv[1];
        if (c == "hand")
            hand();
        else if (c == "oracle")
            oracle();
        else if (c == "invariance")
            invariance();
        else if (c == "ties")
            ties();
        else if (c == "budget")
            budget();
        else if (c == "invalid")
            invalid();
        else if (c == "large")
            large();
        else if (c == "extraction")
            extraction();
        else
            throw std::invalid_argument("Unknown spatial selection test");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
