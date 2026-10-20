#include "panorama/objects.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace panorama {
namespace {
bool valid(ObjectBox b) {
    return std::isfinite(b.left) && std::isfinite(b.top) && std::isfinite(b.right) && std::isfinite(b.bottom) &&
           b.right > b.left && b.bottom > b.top;
}
void validate(const ObjectNetwork &m) {
    if (!m.inputs || m.inputs > 10000 || !m.hidden || m.hidden > 512 || m.classes < 2 || m.classes > 128 ||
        m.mean.size() != m.inputs || m.scale.size() != m.inputs || m.weights1.size() != m.inputs * m.hidden ||
        m.bias1.size() != m.hidden || m.weights2.size() != m.hidden * m.classes || m.bias2.size() != m.classes)
        throw std::invalid_argument("Invalid own object-network dimensions");
    for (const auto *v : {&m.mean, &m.scale, &m.weights1, &m.bias1, &m.weights2, &m.bias2})
        for (auto value : *v)
            if (!std::isfinite(value))
                throw std::invalid_argument("Nonfinite own object-network parameter");
    for (auto value : m.scale)
        if (value <= 0)
            throw std::invalid_argument("Invalid own object-feature scale");
}
struct Forward {
    std::vector<float> input, hidden, probabilities;
};
float dot(const float *a, const float *b, std::size_t n) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    std::size_t i = 0;
    for (; i + 3 < n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float sum = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i)
        sum += a[i] * b[i];
    return sum;
}
Forward forward(const ObjectNetwork &m, std::span<const float> input) {
    if (input.size() != m.inputs)
        throw std::invalid_argument("Object descriptor dimension mismatch");
    Forward a{std::vector<float>(m.inputs), std::vector<float>(m.hidden), std::vector<float>(m.classes)};
    for (std::size_t i = 0; i < m.inputs; ++i) {
        if (!std::isfinite(input[i]))
            throw std::invalid_argument("Nonfinite object descriptor");
        a.input[i] = std::clamp((input[i] - m.mean[i]) * m.scale[i], -6.f, 6.f);
    }
    for (std::size_t j = 0; j < m.hidden; ++j) {
        const auto *w = m.weights1.data() + j * m.inputs;
        const float sum = m.bias1[j] + dot(w, a.input.data(), m.inputs);
        if (!std::isfinite(sum))
            throw std::runtime_error("Own object-network hidden activation overflow");
        a.hidden[j] = sum >= 0 ? sum : .05f * sum;
    }
    for (std::size_t k = 0; k < m.classes; ++k) {
        const auto *w = m.weights2.data() + k * m.hidden;
        const float sum = m.bias2[k] + dot(w, a.hidden.data(), m.hidden);
        if (!std::isfinite(sum))
            throw std::runtime_error("Own object-network score overflow");
        a.probabilities[k] = sum;
    }
    const auto maximum = *std::max_element(a.probabilities.begin(), a.probabilities.end());
    double total = 0;
    for (auto &p : a.probabilities) {
        p = std::exp(p - maximum);
        total += p;
    }
    for (auto &p : a.probabilities)
        p = static_cast<float>(p / total);
    return a;
}
ObjectGradient zero_gradient(const ObjectNetwork &m) {
    return {std::vector<float>(m.weights1.size()), std::vector<float>(m.bias1.size()),
            std::vector<float>(m.weights2.size()), std::vector<float>(m.bias2.size())};
}
double accumulate(const ObjectNetwork &m, std::span<const float> input, std::uint32_t category, ObjectGradient *g) {
    if (category >= m.classes)
        throw std::invalid_argument("Object label outside network class set");
    const auto a = forward(m, input);
    const double loss = -std::log(std::max(1e-30f, a.probabilities[category]));
    if (!g)
        return loss;
    std::vector<float> hidden_derivative(m.hidden);
    for (std::size_t k = 0; k < m.classes; ++k) {
        const float delta = a.probabilities[k] - float(k == category);
        g->bias2[k] += delta;
        for (std::size_t j = 0; j < m.hidden; ++j) {
            g->weights2[k * m.hidden + j] += delta * a.hidden[j];
            hidden_derivative[j] += delta * m.weights2[k * m.hidden + j];
        }
    }
    for (std::size_t j = 0; j < m.hidden; ++j) {
        const auto delta = hidden_derivative[j] * (a.hidden[j] >= 0 ? 1.f : .05f);
        g->bias1[j] += delta;
        auto *row = g->weights1.data() + j * m.inputs;
        for (std::size_t i = 0; i < m.inputs; ++i)
            row[i] += delta * a.input[i];
    }
    return loss;
}
void put_u32(std::ostream &s, std::uint32_t v) {
    for (int i = 0; i < 4; ++i)
        s.put(static_cast<char>((v >> (8 * i)) & 255));
}
std::uint32_t get_u32(std::istream &s) {
    std::uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        const auto c = s.get();
        if (c == std::char_traits<char>::eof())
            throw std::runtime_error("Truncated own object model");
        v |= std::uint32_t(static_cast<unsigned char>(c)) << (8 * i);
    }
    return v;
}
} // namespace
double object_iou(ObjectBox a, ObjectBox b) {
    if (!valid(a) || !valid(b))
        throw std::invalid_argument("Invalid object box");
    const auto intersection = std::max(0.0, std::min(a.right, b.right) - std::max(a.left, b.left)) *
                              std::max(0.0, std::min(a.bottom, b.bottom) - std::max(a.top, b.top));
    return intersection /
           ((a.right - a.left) * (a.bottom - a.top) + (b.right - b.left) * (b.bottom - b.top) - intersection);
}
std::vector<float> object_descriptor(const RgbImage &im, ObjectBox b, bool flip, double exposure) {
    const auto n = checked_area(im.width, im.height);
    if (n > 8'000'000 || im.pixels.size() != 3 * n || !valid(b) || b.left < 0 || b.top < 0 || b.right > im.width ||
        b.bottom > im.height || !std::isfinite(exposure) || exposure <= 0 || exposure > 8)
        throw std::invalid_argument("Invalid object descriptor image/box/exposure");
    constexpr std::size_t side = 64;
    std::array<std::array<float, 3>, side * side> rgb{};
    std::array<float, side * side> gray{};
    for (std::size_t y = 0; y < side; ++y)
        for (std::size_t x = 0; x < side; ++x) {
            const double fx = flip ? side - 1 - x : x;
            const auto px = std::clamp(b.left + (fx + .5) * (b.right - b.left) / side - .5, 0.0, double(im.width - 1));
            const auto py = std::clamp(b.top + (y + .5) * (b.bottom - b.top) / side - .5, 0.0, double(im.height - 1));
            const auto ix = static_cast<std::size_t>(px), iy = static_cast<std::size_t>(py);
            const double u = px - ix, v = py - iy;
            for (std::size_t k = 0; k < 3; ++k) {
                double value = 0;
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx)
                        value += (dx ? u : 1 - u) * (dy ? v : 1 - v) *
                                 im.pixels[3 * (std::min(iy + dy, im.height - 1) * im.width +
                                                std::min(ix + dx, im.width - 1)) +
                                           k] /
                                 255.;
                rgb[y * side + x][k] = static_cast<float>(std::clamp(value * exposure, 0.0, 1.0));
            }
            gray[y * side + x] = std::sqrt(.2126f * rgb[y * side + x][0] + .7152f * rgb[y * side + x][1] +
                                           .0722f * rgb[y * side + x][2]);
        }
    std::array<double, 8 * 8 * 9> hist{};
    double gradient_sum = 0;
    for (std::size_t y = 1; y + 1 < side; ++y)
        for (std::size_t x = 1; x + 1 < side; ++x) {
            const double dx = gray[y * side + x + 1] - gray[y * side + x - 1],
                         dy = gray[(y + 1) * side + x] - gray[(y - 1) * side + x];
            const double magnitude = std::hypot(dx, dy);
            gradient_sum += magnitude;
            double angle = std::atan2(dy, dx);
            if (angle < 0)
                angle += std::acos(-1.);
            if (angle >= std::acos(-1.))
                angle -= std::acos(-1.);
            const double bin = angle * 9 / std::acos(-1.), cx = (x + .5) / 8 - .5, cy = (y + .5) / 8 - .5;
            const int ix = static_cast<int>(std::floor(cx)), iy = static_cast<int>(std::floor(cy)),
                      ib = static_cast<int>(std::floor(bin));
            for (int yy = 0; yy < 2; ++yy)
                for (int xx = 0; xx < 2; ++xx)
                    if (ix + xx >= 0 && ix + xx < 8 && iy + yy >= 0 && iy + yy < 8)
                        for (int bb = 0; bb < 2; ++bb)
                            hist[((iy + yy) * 8 + ix + xx) * 9 + (ib + bb) % 9] +=
                                magnitude * (xx ? cx - ix : 1 - (cx - ix)) * (yy ? cy - iy : 1 - (cy - iy)) *
                                (bb ? bin - ib : 1 - (bin - ib));
        }
    std::vector<float> out;
    out.reserve(object_feature_count);
    for (std::size_t y = 0; y < 7; ++y)
        for (std::size_t x = 0; x < 7; ++x) {
            std::array<double, 36> block{};
            double norm = 1e-6;
            std::size_t at = 0;
            for (std::size_t yy = 0; yy < 2; ++yy)
                for (std::size_t xx = 0; xx < 2; ++xx)
                    for (std::size_t k = 0; k < 9; ++k) {
                        const double h = hist[((y + yy) * 8 + x + xx) * 9 + k];
                        block[at++] = h;
                        norm += h * h;
                    }
            norm = std::sqrt(norm);
            double renorm = 1e-6;
            for (auto &v : block) {
                v = std::min(.2, v / norm);
                renorm += v * v;
            }
            renorm = std::sqrt(renorm);
            for (auto v : block)
                out.push_back(static_cast<float>(v / renorm));
        }
    for (std::size_t y = 0; y < 4; ++y)
        for (std::size_t x = 0; x < 4; ++x)
            for (std::size_t k = 0; k < 3; ++k) {
                double sum = 0, sq = 0;
                for (std::size_t yy = 0; yy < 16; ++yy)
                    for (std::size_t xx = 0; xx < 16; ++xx) {
                        const auto v = rgb[(y * 16 + yy) * side + x * 16 + xx][k];
                        sum += v;
                        sq += v * v;
                    }
                sum /= 256;
                out.push_back(static_cast<float>(sum));
                out.push_back(static_cast<float>(std::sqrt(std::max(0.0, sq / 256 - sum * sum))));
            }
    out.push_back(static_cast<float>(std::clamp(std::log((b.right - b.left) / (b.bottom - b.top)), -3.0, 3.0)));
    out.push_back(static_cast<float>(gradient_sum / (side * side)));
    const auto [lo, hi] = std::minmax_element(gray.begin(), gray.end());
    out.push_back(*hi - *lo);
    out.push_back(std::accumulate(gray.begin(), gray.end(), 0.f) / gray.size());
    return out;
}
std::vector<ObjectDetection> suppress_object_overlaps(std::span<const ObjectDetection> input, double threshold,
                                                      std::size_t maximum) {
    if (input.size() > 100000 || !std::isfinite(threshold) || threshold < 0 || threshold > 1 || maximum > 10000)
        throw std::invalid_argument("Invalid object NMS budget");
    std::vector<ObjectDetection> sorted(input.begin(), input.end());
    for (const auto &d : sorted)
        if (!valid(d.box) || !std::isfinite(d.score) || d.score < 0 || d.score > 1)
            throw std::invalid_argument("Invalid object detection");
    std::stable_sort(sorted.begin(), sorted.end(), [](const auto &a, const auto &b) { return a.score > b.score; });
    std::vector<ObjectDetection> out;
    for (const auto &d : sorted) {
        bool suppressed = false;
        for (const auto &old : out)
            if (old.category == d.category && object_iou(old.box, d.box) > threshold) {
                suppressed = true;
                break;
            }
        if (!suppressed && out.size() < maximum)
            out.push_back(d);
    }
    return out;
}
ObjectNetwork initialize_object_network(std::size_t inputs, std::size_t hidden, std::size_t classes,
                                        std::uint64_t seed) {
    if (!inputs || inputs > 10000 || !hidden || hidden > 512 || classes < 2 || classes > 128)
        throw std::invalid_argument("Object network budget exceeded");
    ObjectNetwork m{inputs,
                    hidden,
                    classes,
                    std::vector<float>(inputs),
                    std::vector<float>(inputs, 1),
                    std::vector<float>(inputs * hidden),
                    std::vector<float>(hidden),
                    std::vector<float>(hidden * classes),
                    std::vector<float>(classes)};
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> normal(0, 1);
    for (auto &v : m.weights1)
        v = normal(rng) * std::sqrt(2.f / inputs);
    for (auto &v : m.weights2)
        v = normal(rng) * std::sqrt(1.f / hidden);
    return m;
}
std::vector<float> object_probabilities(const ObjectNetwork &m, std::span<const float> input) {
    validate(m);
    return forward(m, input).probabilities;
}
ObjectEvaluation evaluate_object_network(const ObjectNetwork &m, std::span<const ObjectExample> examples) {
    validate(m);
    if (examples.empty())
        throw std::invalid_argument("Cannot evaluate empty own object dataset");
    ObjectEvaluation out;
    out.counts.resize(m.classes);
    out.hits.resize(m.classes);
    out.confusion.resize(m.classes * m.classes);
    std::size_t correct = 0, classes = 0;
    for (const auto &e : examples) {
        if (e.category >= m.classes)
            throw std::invalid_argument("Object evaluation label outside class set");
        const auto p = forward(m, e.features).probabilities;
        const auto predicted = static_cast<std::size_t>(std::max_element(p.begin(), p.end()) - p.begin());
        ++out.counts[e.category];
        ++out.confusion[e.category * m.classes + predicted];
        out.loss -= std::log(std::max(1e-30f, p[e.category]));
        if (predicted == e.category) {
            ++correct;
            ++out.hits[e.category];
        }
    }
    out.loss /= examples.size();
    out.accuracy = double(correct) / examples.size();
    for (std::size_t k = 0; k < m.classes; ++k)
        if (out.counts[k]) {
            out.macro_recall += double(out.hits[k]) / out.counts[k];
            ++classes;
        }
    out.macro_recall /= classes;
    return out;
}
double object_loss_gradient(const ObjectNetwork &m, std::span<const float> input, std::uint32_t category,
                            ObjectGradient *gradient) {
    validate(m);
    if (gradient)
        *gradient = zero_gradient(m);
    return accumulate(m, input, category, gradient);
}
std::vector<ObjectEpoch> train_object_network(ObjectNetwork &m, std::span<const ObjectExample> examples,
                                              const ObjectFitConfig &c,
                                              const std::function<void(const ObjectEpoch &)> &on_epoch) {
    validate(m);
    if (examples.empty() || examples.size() > 200000 || !c.epochs || c.epochs > 1000 || !c.batch_size ||
        c.batch_size > 1024 || !std::isfinite(c.learning_rate) || c.learning_rate <= 0 || c.learning_rate > 1 ||
        !std::isfinite(c.momentum) || c.momentum < 0 || c.momentum >= 1 || !std::isfinite(c.weight_decay) ||
        c.weight_decay < 0 || c.weight_decay > .1)
        throw std::invalid_argument("Invalid own object training configuration");
    std::vector<double> mean(m.inputs), square(m.inputs);
    for (const auto &e : examples) {
        if (e.features.size() != m.inputs || e.category >= m.classes)
            throw std::invalid_argument("Invalid own object training example");
        for (std::size_t i = 0; i < m.inputs; ++i) {
            const double v = e.features[i];
            if (!std::isfinite(v))
                throw std::invalid_argument("Nonfinite training example");
            mean[i] += v;
            square[i] += v * v;
        }
    }
    if (c.fit_normalization)
        for (std::size_t i = 0; i < m.inputs; ++i) {
            mean[i] /= examples.size();
            m.mean[i] = static_cast<float>(mean[i]);
            m.scale[i] = static_cast<float>(
                1 / std::max(.03, std::sqrt(std::max(0.0, square[i] / examples.size() - mean[i] * mean[i]))));
        }
    auto velocity = zero_gradient(m);
    std::vector<std::size_t> order(examples.size());
    std::iota(order.begin(), order.end(), 0);
    std::mt19937_64 rng(c.seed);
    std::vector<ObjectEpoch> report;
    for (std::size_t epoch = 0; epoch < c.epochs; ++epoch) {
        std::shuffle(order.begin(), order.end(), rng);
        double loss = 0;
        std::size_t correct = 0;
        const double rate = c.learning_rate * (.15 + .85 * .5 * (1 + std::cos(std::acos(-1.) * epoch / c.epochs)));
        for (std::size_t begin = 0; begin < order.size(); begin += c.batch_size) {
            auto g = zero_gradient(m);
            const auto end = std::min(order.size(), begin + c.batch_size);
            for (std::size_t j = begin; j < end; ++j) {
                const auto &e = examples[order[j]];
                loss += accumulate(m, e.features, e.category, &g);
            }
            const auto update = [&](auto &weights, auto &grad, auto &momentum, bool decay) {
                for (std::size_t i = 0; i < weights.size(); ++i) {
                    momentum[i] = static_cast<float>(c.momentum * momentum[i] + grad[i] / double(end - begin) +
                                                     (decay ? c.weight_decay * weights[i] : 0));
                    weights[i] -= static_cast<float>(rate * momentum[i]);
                }
            };
            update(m.weights1, g.weights1, velocity.weights1, true);
            update(m.bias1, g.bias1, velocity.bias1, false);
            update(m.weights2, g.weights2, velocity.weights2, true);
            update(m.bias2, g.bias2, velocity.bias2, false);
        }
        for (const auto &e : examples) {
            const auto p = forward(m, e.features).probabilities;
            correct += std::size_t(std::max_element(p.begin(), p.end()) - p.begin()) == e.category;
        }
        validate(m);
        report.push_back({epoch + 1, loss / examples.size(), double(correct) / examples.size()});
        if (on_epoch)
            on_epoch(report.back());
    }
    return report;
}
void write_object_network(const std::filesystem::path &path, const ObjectNetwork &m) {
    validate(m);
    auto temporary = path;
    temporary += ".pending";
    if (std::filesystem::exists(temporary))
        throw std::runtime_error("Unfinished own-model write already exists");
    std::ofstream out(temporary, std::ios::binary);
    out.write("PNOBJ001", 8);
    put_u32(out, static_cast<std::uint32_t>(m.inputs));
    put_u32(out, static_cast<std::uint32_t>(m.hidden));
    put_u32(out, static_cast<std::uint32_t>(m.classes));
    for (const auto *v : {&m.mean, &m.scale, &m.weights1, &m.bias1, &m.weights2, &m.bias2})
        for (auto x : *v)
            put_u32(out, std::bit_cast<std::uint32_t>(x));
    out.flush();
    if (!out)
        throw std::runtime_error("Cannot save own trained object model");
    out.close();
    if (!out)
        throw std::runtime_error("Cannot close own trained object model");
    std::filesystem::rename(temporary, path);
}
ObjectNetwork read_object_network(const std::filesystem::path &path) {
    std::ifstream in(path, std::ios::binary);
    std::array<char, 8> magic{};
    in.read(magic.data(), magic.size());
    if (std::string_view(magic.data(), magic.size()) != "PNOBJ001")
        throw std::invalid_argument("Not an own trained object model");
    const auto inputs = get_u32(in), hidden = get_u32(in), classes = get_u32(in);
    auto m = initialize_object_network(inputs, hidden, classes, 0);
    for (auto *v : {&m.mean, &m.scale, &m.weights1, &m.bias1, &m.weights2, &m.bias2})
        for (auto &x : *v)
            x = std::bit_cast<float>(get_u32(in));
    if (in.peek() != std::char_traits<char>::eof())
        throw std::invalid_argument("Trailing own object-model bytes");
    validate(m);
    return m;
}
std::vector<ObjectDetection> detect_objects(const RgbImage &image, const ObjectNetwork &m, double threshold,
                                            std::size_t maximum) {
    validate(m);
    if (m.inputs != object_feature_count || m.classes != object_classes.size() || !std::isfinite(threshold) ||
        threshold < 0 || threshold > 1 || maximum > 1000)
        throw std::invalid_argument("Object detector configuration/model mismatch");
    std::vector<ObjectDetection> detections;
    for (const auto box : propose_object_boxes(image)) {
        const auto features = object_descriptor(image, box);
        const auto p = forward(m, features).probabilities;
        const auto it = std::max_element(p.begin(), p.end());
        const auto category = static_cast<std::uint32_t>(it - p.begin());
        if (category && *it >= threshold)
            detections.push_back({box, category, *it});
    }
    return suppress_object_overlaps(detections, .4, maximum);
}
} // namespace panorama
