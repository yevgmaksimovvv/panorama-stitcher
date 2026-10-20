#include "cnn_training.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace panorama {
namespace {
double sigmoid(double x) {
    if (x >= 0)
        return 1 / (1 + std::exp(-x));
    const double e = std::exp(x);
    return e / (1 + e);
}
double bce(double x, double target) { return std::max(x, 0.) - x * target + std::log1p(std::exp(-std::abs(x))); }
double shape_iou(double w, double h, double a, double b) {
    const double intersection = std::min(w, a) * std::min(h, b);
    return intersection / (w * h + a * b - intersection);
}
ObjectBox decoded(std::span<const float> head, std::size_t offset, std::size_t cell_x, std::size_t cell_y,
                  std::size_t anchor, const CnnWeights &m) {
    const double stride = 16, cx = (sigmoid(head[offset]) + cell_x) * stride,
                 cy = (sigmoid(head[offset + 1]) + cell_y) * stride,
                 w = std::exp(std::clamp(double(head[offset + 2]), -4., 4.)) * m.anchors[anchor][0],
                 h = std::exp(std::clamp(double(head[offset + 3]), -4., 4.)) * m.anchors[anchor][1];
    return {cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2};
}
} // namespace
CnnSample prepare_cnn_sample(const RgbImage &image, std::span<const AnnotatedObject> objects, std::uint32_t size,
                             std::mt19937_64 *rng) {
    const auto area = checked_area(image.width, image.height);
    if (area > 8'000'000 || image.pixels.size() != 3 * area || size < 64 || size > 640 || size % 16)
        throw std::invalid_argument("Invalid CNN sample dimensions");
    const auto random = [&] { return double((*rng)() >> 11) / 9007199254740992.; };
    CnnSample out;
    out.input_size = size;
    out.original_width = image.width;
    out.original_height = image.height;
    out.scale = std::min(double(size) / image.width, double(size) / image.height);
    double brightness = 0, contrast = 1;
    std::array<double, 3> channel{1, 1, 1};
    if (rng) {
        out.scale *= .8 + .4 * random();
        out.flipped = random() < .5;
        brightness = (random() - .5) * .25;
        contrast = .7 + .6 * random();
        for (auto &v : channel)
            v = .8 + .4 * random();
    }
    out.offset_x = (size - image.width * out.scale) / 2;
    out.offset_y = (size - image.height * out.scale) / 2;
    if (rng) {
        out.offset_x += (random() - .5) * .15 * size;
        out.offset_y += (random() - .5) * .15 * size;
    }
    out.pixels.resize(std::size_t(size) * size * 3);
    for (std::size_t y = 0; y < size; ++y)
        for (std::size_t x = 0; x < size; ++x) {
            const double xx = (out.flipped ? size - (x + .5) : x + .5), sx = (xx - out.offset_x) / out.scale - .5,
                         sy = (y + .5 - out.offset_y) / out.scale - .5;
            const bool valid = sx >= -.5 && sy >= -.5 && sx <= image.width - .5 && sy <= image.height - .5;
            const double px = std::clamp(sx, 0., double(image.width - 1)),
                         py = std::clamp(sy, 0., double(image.height - 1));
            const auto ix = static_cast<std::size_t>(px), iy = static_cast<std::size_t>(py);
            const double u = px - ix, v = py - iy;
            for (std::size_t k = 0; k < 3; ++k) {
                double value = .5;
                if (valid) {
                    value = 0;
                    for (int dy = 0; dy < 2; ++dy)
                        for (int dx = 0; dx < 2; ++dx)
                            value += (dx ? u : 1 - u) * (dy ? v : 1 - v) *
                                     image.pixels[3 * (std::min(iy + dy, image.height - 1) * image.width +
                                                       std::min(ix + dx, image.width - 1)) +
                                                  k] /
                                     255.;
                    value = (value - .5) * contrast * channel[k] + .5 + brightness;
                }
                out.pixels[3 * (y * size + x) + k] = static_cast<float>(2 * std::clamp(value, 0., 1.) - 1);
            }
        }
    for (const auto &o : objects) {
        ObjectBox b{o.box.left * out.scale + out.offset_x, o.box.top * out.scale + out.offset_y,
                    o.box.right * out.scale + out.offset_x, o.box.bottom * out.scale + out.offset_y};
        if (out.flipped) {
            const auto left = size - b.right;
            b.right = size - b.left;
            b.left = left;
        }
        const double original = (b.right - b.left) * (b.bottom - b.top);
        b.left = std::clamp(b.left, 0., double(size));
        b.top = std::clamp(b.top, 0., double(size));
        b.right = std::clamp(b.right, 0., double(size));
        b.bottom = std::clamp(b.bottom, 0., double(size));
        if (b.right - b.left < 2 || b.bottom - b.top < 2)
            continue;
        const double visible = (b.right - b.left) * (b.bottom - b.top) / original;
        out.targets.push_back({b, o.category, o.difficult || visible < .3});
    }
    return out;
}
CnnLoss cnn_detection_loss(std::span<const float> head, std::span<const CnnSample> samples, const CnnWeights &m,
                           std::span<float> gradient) {
    const std::size_t grid = m.input_size / 16, anchors = m.anchors.size(), channels = m.classes + 5;
    const auto slots = samples.size() * grid * grid * anchors;
    if (samples.empty() || samples.size() > 16 || head.size() != slots * channels || gradient.size() != head.size())
        throw std::invalid_argument("Invalid CNN loss tensor dimensions");
    for (auto v : head)
        if (!std::isfinite(v))
            throw std::runtime_error("Nonfinite own CNN head");
    std::fill(gradient.begin(), gradient.end(), 0);
    std::vector<const CnnTarget *> assigned(slots);
    CnnLoss loss;
    for (std::size_t n = 0; n < samples.size(); ++n)
        for (const auto &t : samples[n].targets)
            if (!t.ignored) {
                if (!t.category || t.category > m.classes)
                    throw std::invalid_argument("CNN target class outside model");
                const double w = t.box.right - t.box.left, h = t.box.bottom - t.box.top,
                             cx = (t.box.left + t.box.right) / 2, cy = (t.box.top + t.box.bottom) / 2;
                if (w <= 0 || h <= 0 || cx < 0 || cy < 0 || cx >= m.input_size || cy >= m.input_size)
                    throw std::invalid_argument("Invalid CNN target box");
                const auto x = std::min(grid - 1, static_cast<std::size_t>(cx / 16)),
                           y = std::min(grid - 1, static_cast<std::size_t>(cy / 16));
                std::array<std::size_t, 5> order{0, 1, 2, 3, 4};
                std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
                    return shape_iou(w, h, m.anchors[a][0], m.anchors[a][1]) >
                           shape_iou(w, h, m.anchors[b][0], m.anchors[b][1]);
                });
                bool found = false;
                for (auto anchor : order) {
                    const auto slot = ((n * grid + y) * grid + x) * anchors + anchor;
                    if (!assigned[slot]) {
                        assigned[slot] = &t;
                        found = true;
                        break;
                    }
                }
                if (!found)
                    ++loss.collisions;
            }
    const double inv_batch = 1. / samples.size();
    for (std::size_t n = 0; n < samples.size(); ++n)
        for (std::size_t y = 0; y < grid; ++y)
            for (std::size_t x = 0; x < grid; ++x)
                for (std::size_t a = 0; a < anchors; ++a) {
                    const auto slot = ((n * grid + y) * grid + x) * anchors + a, offset = slot * channels;
                    const auto *target = assigned[slot];
                    const double objectness = sigmoid(head[offset + 4]);
                    if (!target) {
                        const auto box = decoded(head, offset, x, y, a, m);
                        bool ignore = false;
                        for (const auto &t : samples[n].targets)
                            if (object_iou(box, t.box) >= .5) {
                                ignore = true;
                                break;
                            }
                        if (ignore)
                            continue;
                        loss.objectness += .02 * bce(head[offset + 4], 0);
                        gradient[offset + 4] = static_cast<float>(.02 * objectness * inv_batch);
                        continue;
                    }
                    ++loss.positives;
                    loss.objectness += bce(head[offset + 4], 1);
                    gradient[offset + 4] = static_cast<float>((objectness - 1) * inv_batch);
                    const auto &b = target->box;
                    const double w = b.right - b.left, h = b.bottom - b.top, tx = (b.left + b.right) / 32 - x,
                                 ty = (b.top + b.bottom) / 32 - y,
                                 weight = 5 * (2 - w * h / (double(m.input_size) * m.input_size));
                    for (std::size_t j = 0; j < 2; ++j) {
                        const double value = sigmoid(head[offset + j]), difference = value - (j ? ty : tx);
                        loss.geometry += weight * .5 * difference * difference;
                        gradient[offset + j] =
                            static_cast<float>(weight * difference * value * (1 - value) * inv_batch);
                    }
                    for (std::size_t j = 2; j < 4; ++j) {
                        const double expected = std::log((j == 2 ? w : h) / m.anchors[a][j - 2]),
                                     difference = head[offset + j] - expected, absolute = std::abs(difference);
                        loss.geometry += weight * (absolute < 1 ? .5 * difference * difference : absolute - .5);
                        gradient[offset + j] = static_cast<float>(weight * std::clamp(difference, -1., 1.) * inv_batch);
                    }
                    const auto first = offset + 5;
                    double maximum = -1e100;
                    for (std::size_t k = 0; k < m.classes; ++k)
                        maximum = std::max(maximum, double(head[first + k]));
                    double sum = 0;
                    for (std::size_t k = 0; k < m.classes; ++k)
                        sum += std::exp(head[first + k] - maximum);
                    loss.classification += maximum + std::log(sum) - head[first + target->category - 1];
                    for (std::size_t k = 0; k < m.classes; ++k)
                        gradient[first + k] = static_cast<float>(
                            (std::exp(head[first + k] - maximum) / sum - double(k + 1 == target->category)) *
                            inv_batch);
                }
    loss.geometry *= inv_batch;
    loss.objectness *= inv_batch;
    loss.classification *= inv_batch;
    loss.total = loss.geometry + loss.objectness + loss.classification;
    return loss;
}
std::vector<ObjectDetection> decode_cnn(std::span<const float> head, const CnnSample &sample, const CnnWeights &m,
                                        double threshold, std::size_t maximum) {
    const std::size_t grid = m.input_size / 16, anchors = m.anchors.size(), channels = m.classes + 5;
    if (head.size() != grid * grid * anchors * channels || !std::isfinite(threshold) || threshold < 0 ||
        threshold > 1 || sample.scale <= 0)
        throw std::invalid_argument("Invalid own CNN decoding dimensions");
    for (auto v : head)
        if (!std::isfinite(v))
            throw std::runtime_error("Nonfinite own CNN prediction");
    std::vector<ObjectDetection> detections;
    for (std::size_t y = 0; y < grid; ++y)
        for (std::size_t x = 0; x < grid; ++x)
            for (std::size_t a = 0; a < anchors; ++a) {
                const auto offset = ((y * grid + x) * anchors + a) * channels, first = offset + 5;
                std::size_t winner = 0;
                for (std::size_t k = 1; k < m.classes; ++k)
                    if (head[first + k] > head[first + winner])
                        winner = k;
                const double maximum_logit = head[first + winner];
                double sum = 0;
                for (std::size_t k = 0; k < m.classes; ++k)
                    sum += std::exp(head[first + k] - maximum_logit);
                const double score = sigmoid(head[offset + 4]) / sum;
                if (score < threshold)
                    continue;
                auto box = decoded(head, offset, x, y, a, m);
                if (sample.flipped) {
                    const auto left = m.input_size - box.right;
                    box.right = m.input_size - box.left;
                    box.left = left;
                }
                box.left = std::clamp((box.left - sample.offset_x) / sample.scale, 0., double(sample.original_width));
                box.right = std::clamp((box.right - sample.offset_x) / sample.scale, 0., double(sample.original_width));
                box.top = std::clamp((box.top - sample.offset_y) / sample.scale, 0., double(sample.original_height));
                box.bottom =
                    std::clamp((box.bottom - sample.offset_y) / sample.scale, 0., double(sample.original_height));
                if (box.right - box.left >= 2 && box.bottom - box.top >= 2)
                    detections.push_back({box, static_cast<std::uint32_t>(winner + 1), static_cast<float>(score)});
            }
    return suppress_object_overlaps(detections, .45, maximum);
}
void cnn_loss_self_test() {
    const auto m = initialize_cnn(64, 73);
    std::vector<CnnSample> samples(1);
    samples[0].targets = {{{17, 18, 36, 43}, 7, false}};
    samples[0].scale = 1;
    samples[0].input_size = 64;
    samples[0].original_width = samples[0].original_height = 64;
    std::vector<float> head(4 * 4 * 5 * 25), gradient(head.size());
    for (std::size_t i = 0; i < head.size(); ++i)
        head[i] = static_cast<float>(.1 * std::sin(i * .2));
    const auto base = cnn_detection_loss(head, samples, m, gradient);
    if (base.positives != 1 || base.collisions)
        throw std::runtime_error("Own CNN target assignment failed");
    for (std::size_t i = 0; i < head.size(); ++i)
        if (gradient[i] != 0 && i % 7 == 0) {
            const auto old = head[i];
            head[i] = old + .001f;
            std::vector<float> scratch(head.size());
            const double a = cnn_detection_loss(head, samples, m, scratch).total;
            head[i] = old - .001f;
            const double b = cnn_detection_loss(head, samples, m, scratch).total;
            head[i] = old;
            if (std::abs((a - b) / .002 - gradient[i]) > .0002)
                throw std::runtime_error("Own detection-head loss failed finite difference");
        }
}
} // namespace panorama
