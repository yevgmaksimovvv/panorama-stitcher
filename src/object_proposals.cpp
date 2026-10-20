#include "panorama/objects.hpp"
#include "panorama/regions.hpp"
#include <algorithm>
#include <cmath>
#include <queue>
#include <set>
#include <tuple>

namespace panorama {
std::vector<ObjectBox> propose_object_boxes(const RgbImage &image) {
    struct Node {
        ObjectBox box;
        std::size_t area = 0;
        std::array<double, 3> colour{};
        std::set<std::size_t> adjacent;
        bool active = true;
    };
    std::set<std::array<long long, 4>> unique;
    const auto add = [&](ObjectBox b) {
        b.left = std::clamp(std::floor(b.left), 0.0, double(image.width));
        b.top = std::clamp(std::floor(b.top), 0.0, double(image.height));
        b.right = std::clamp(std::ceil(b.right), 0.0, double(image.width));
        b.bottom = std::clamp(std::ceil(b.bottom), 0.0, double(image.height));
        if (b.right - b.left < 12 || b.bottom - b.top < 12)
            return;
        unique.insert({std::llround(b.left), std::llround(b.top), std::llround(b.right), std::llround(b.bottom)});
    };
    for (double scale : {.6, 1.8, 4.0}) {
        RegionConfig c;
        c.maximum_analysis_pixels = 160000;
        c.minimum_size = 32;
        c.scale = scale;
        const auto analysis = analyze_regions(image, c);
        const auto &m = analysis.map;
        std::vector<Node> nodes(m.regions.size());
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            nodes[i].box = {double(image.width), double(image.height), 0, 0};
            nodes[i].colour = m.regions[i].colour;
            nodes[i].area = m.regions[i].area;
        }
        for (std::size_t y = 0; y < m.height; ++y)
            for (std::size_t x = 0; x < m.width; ++x) {
                const auto id = m.labels[y * m.width + x] - 1;
                auto &b = nodes[id].box;
                b.left = std::min(b.left, double(x * m.step));
                b.top = std::min(b.top, double(y * m.step));
                b.right = std::max(b.right, double(std::min(image.width, (x + 1) * m.step)));
                b.bottom = std::max(b.bottom, double(std::min(image.height, (y + 1) * m.step)));
                if (x + 1 < m.width) {
                    const auto other = m.labels[y * m.width + x + 1] - 1;
                    if (id != other) {
                        nodes[id].adjacent.insert(other);
                        nodes[other].adjacent.insert(id);
                    }
                }
                if (y + 1 < m.height) {
                    const auto other = m.labels[(y + 1) * m.width + x] - 1;
                    if (id != other) {
                        nodes[id].adjacent.insert(other);
                        nodes[other].adjacent.insert(id);
                    }
                }
            }
        const auto combined = [](ObjectBox a, ObjectBox b) {
            return ObjectBox{std::min(a.left, b.left), std::min(a.top, b.top), std::max(a.right, b.right),
                             std::max(a.bottom, b.bottom)};
        };
        const auto similarity = [&](std::size_t a, std::size_t b) {
            const auto box = combined(nodes[a].box, nodes[b].box);
            double distance = 0;
            for (std::size_t k = 0; k < 3; ++k)
                distance += std::abs(nodes[a].colour[k] - nodes[b].colour[k]) / 3;
            const double total = double(nodes[a].area + nodes[b].area) * m.step * m.step,
                         area = double(image.width) * image.height;
            return (1 - distance) + (1 - total / area) +
                   (1 - std::max(0.0, (box.right - box.left) * (box.bottom - box.top) - total) / area);
        };
        using Edge = std::tuple<double, std::size_t, std::size_t>;
        std::priority_queue<Edge> queue;
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            add(nodes[i].box);
            for (auto j : nodes[i].adjacent)
                if (i < j)
                    queue.emplace(similarity(i, j), i, j);
        }
        while (!queue.empty()) {
            const auto [score, a, b] = queue.top();
            queue.pop();
            (void)score;
            if (!nodes[a].active || !nodes[b].active)
                continue;
            Node merged;
            merged.box = combined(nodes[a].box, nodes[b].box);
            merged.area = nodes[a].area + nodes[b].area;
            for (std::size_t k = 0; k < 3; ++k)
                merged.colour[k] =
                    (nodes[a].colour[k] * nodes[a].area + nodes[b].colour[k] * nodes[b].area) / merged.area;
            for (auto id : {a, b})
                for (auto neighbor : nodes[id].adjacent)
                    if (neighbor != a && neighbor != b && nodes[neighbor].active)
                        merged.adjacent.insert(neighbor);
            nodes[a].active = nodes[b].active = false;
            const auto id = nodes.size();
            nodes.push_back(std::move(merged));
            add(nodes[id].box);
            for (auto neighbor : nodes[id].adjacent) {
                nodes[neighbor].adjacent.erase(a);
                nodes[neighbor].adjacent.erase(b);
                nodes[neighbor].adjacent.insert(id);
                queue.emplace(similarity(id, neighbor), id, neighbor);
            }
        }
    }
    // Complement region grouping with a geometric lattice; no scene-specific ROIs.
    const double minimum = std::min(image.width, image.height);
    for (double height = minimum * .12; height < image.height * 1.1; height *= 1.6)
        for (double aspect : {.4, .65, 1., 1.5, 2., 2.7}) {
            const double width = height * aspect;
            if (width > image.width || height > image.height)
                continue;
            for (double y = 0; y + height <= image.height + 1; y += std::max(8., height * .4))
                for (double x = 0; x + width <= image.width + 1; x += std::max(8., width * .4))
                    add({x, y, x + width, y + height});
        }
    add({0, 0, double(image.width), double(image.height)});
    std::vector<ObjectBox> boxes;
    boxes.reserve(unique.size());
    for (const auto &b : unique)
        boxes.push_back({double(b[0]), double(b[1]), double(b[2]), double(b[3])});
    return boxes;
}
} // namespace panorama
