#include "panorama/objects.hpp"
#include "panorama/seam.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace panorama {
namespace {
using Colour = std::array<double, 3>;
struct Gaussian {
    Colour mean{};
    std::array<double, 9> inverse{1, 0, 0, 0, 1, 0, 0, 0, 1};
    double log_weight = -100, log_determinant = 0;
};
using Mixture = std::array<Gaussian, 5>;
double distance(Colour a, Colour b) {
    double result = 0;
    for (int k = 0; k < 3; ++k)
        result += (a[k] - b[k]) * (a[k] - b[k]);
    return result;
}
double cost(const Gaussian &g, Colour c) {
    Colour d{};
    for (int k = 0; k < 3; ++k)
        d[k] = c[k] - g.mean[k];
    double q = 0;
    for (int y = 0; y < 3; ++y)
        for (int x = 0; x < 3; ++x)
            q += d[y] * g.inverse[3 * y + x] * d[x];
    return -g.log_weight + .5 * g.log_determinant + .5 * q;
}
std::size_t component(const Mixture &g, Colour c) {
    std::size_t winner = 0;
    double best = std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < g.size(); ++k) {
        const auto value = cost(g[k], c);
        if (value < best) {
            winner = k;
            best = value;
        }
    }
    return winner;
}
double likelihood_cost(const Mixture &m, Colour c) { return cost(m[component(m, c)], c); }
Mixture fit(std::span<const Colour> pixels, std::span<const std::uint8_t> labels, std::uint8_t label,
            const Mixture *previous) {
    std::vector<std::size_t> points;
    for (std::size_t i = 0; i < pixels.size(); ++i)
        if (labels[i] == label)
            points.push_back(i);
    if (points.size() < 5)
        throw std::invalid_argument("Insufficient colour samples for object mask");
    Mixture model;
    if (previous)
        model = *previous;
    else {
        model[0].mean = pixels[points[0]];
        for (std::size_t k = 1; k < model.size(); ++k) {
            double best = -1;
            std::size_t selected = points[0];
            for (auto i : points) {
                double nearest = 1e100;
                for (std::size_t j = 0; j < k; ++j)
                    nearest = std::min(nearest, distance(pixels[i], model[j].mean));
                if (nearest > best) {
                    best = nearest;
                    selected = i;
                }
            }
            model[k].mean = pixels[selected];
        }
    }
    for (int iteration = 0; iteration < (previous ? 1 : 5); ++iteration) {
        std::array<std::size_t, 5> count{};
        std::array<Colour, 5> sum{};
        std::array<std::array<double, 9>, 5> squares{};
        for (auto i : points) {
            std::size_t k = 0;
            if (previous || iteration)
                k = component(model, pixels[i]);
            else {
                double best = 1e100;
                for (std::size_t j = 0; j < 5; ++j) {
                    const auto value = distance(pixels[i], model[j].mean);
                    if (value < best) {
                        best = value;
                        k = j;
                    }
                }
            }
            ++count[k];
            for (int y = 0; y < 3; ++y) {
                sum[k][y] += pixels[i][y];
                for (int x = 0; x < 3; ++x)
                    squares[k][3 * y + x] += pixels[i][y] * pixels[i][x];
            }
        }
        for (std::size_t k = 0; k < 5; ++k) {
            auto &g = model[k];
            if (!count[k]) {
                g.log_weight = -1e9;
                continue;
            }
            for (int j = 0; j < 3; ++j)
                g.mean[j] = sum[k][j] / count[k];
            std::array<double, 9> covariance{};
            for (int y = 0; y < 3; ++y)
                for (int x = 0; x < 3; ++x)
                    covariance[3 * y + x] =
                        squares[k][3 * y + x] / count[k] - g.mean[y] * g.mean[x] + (x == y ? .0004 : 0);
            const auto &a = covariance;
            const double determinant = a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6]) +
                                       a[2] * (a[3] * a[7] - a[4] * a[6]);
            if (!std::isfinite(determinant) || determinant <= 0)
                throw std::runtime_error("Object-mask covariance is not positive definite");
            g.inverse = {(a[4] * a[8] - a[5] * a[7]) / determinant, (a[2] * a[7] - a[1] * a[8]) / determinant,
                         (a[1] * a[5] - a[2] * a[4]) / determinant, (a[5] * a[6] - a[3] * a[8]) / determinant,
                         (a[0] * a[8] - a[2] * a[6]) / determinant, (a[2] * a[3] - a[0] * a[5]) / determinant,
                         (a[3] * a[7] - a[4] * a[6]) / determinant, (a[1] * a[6] - a[0] * a[7]) / determinant,
                         (a[0] * a[4] - a[1] * a[3]) / determinant};
            g.log_weight = std::log(double(count[k]) / points.size());
            g.log_determinant = std::log(determinant);
        }
    }
    return model;
}
} // namespace
ObjectMask refine_object_mask(const RgbImage &image, ObjectBox box, std::size_t iterations) {
    const auto area = checked_area(image.width, image.height);
    if (area > 8'000'000 || image.pixels.size() != 3 * area || !iterations || iterations > 15 ||
        !std::isfinite(box.left) || !std::isfinite(box.top) || !std::isfinite(box.right) ||
        !std::isfinite(box.bottom) || box.left < 0 || box.top < 0 || box.right > image.width ||
        box.bottom > image.height || box.right - box.left < 4 || box.bottom - box.top < 4)
        throw std::invalid_argument("Invalid object-mask image/box/budget");
    const double margin = std::max(4., .12 * std::max(box.right - box.left, box.bottom - box.top));
    ObjectMask out;
    out.origin_x = static_cast<std::size_t>(std::max(0., std::floor(box.left - margin)));
    out.origin_y = static_cast<std::size_t>(std::max(0., std::floor(box.top - margin)));
    const auto x1 = static_cast<std::size_t>(std::min(double(image.width), std::ceil(box.right + margin))),
               y1 = static_cast<std::size_t>(std::min(double(image.height), std::ceil(box.bottom + margin)));
    while (((x1 - out.origin_x + out.step - 1) / out.step) * ((y1 - out.origin_y + out.step - 1) / out.step) > 240000)
        ++out.step;
    out.width = (x1 - out.origin_x + out.step - 1) / out.step;
    out.height = (y1 - out.origin_y + out.step - 1) / out.step;
    const auto n = out.width * out.height;
    std::vector<Colour> pixels(n);
    std::vector<std::uint8_t> labels(n), unknown(n);
    out.foreground.resize(n);
    std::size_t foreground = 0, background = 0;
    for (std::size_t y = 0; y < out.height; ++y)
        for (std::size_t x = 0; x < out.width; ++x) {
            const auto i = y * out.width + x;
            const auto px = std::min(x1 - 1, out.origin_x + x * out.step + out.step / 2),
                       py = std::min(y1 - 1, out.origin_y + y * out.step + out.step / 2);
            for (int k = 0; k < 3; ++k)
                pixels[i][k] = image.pixels[3 * (py * image.width + px) + k] / 255.;
            unknown[i] = px >= box.left && px < box.right && py >= box.top && py < box.bottom;
            labels[i] = unknown[i] ? 1 : 2;
            foreground += unknown[i];
            background += !unknown[i];
        }
    if (foreground < 5 || background < 5)
        return out;
    std::vector<SeamEdge> edges;
    double mean_difference = 0;
    std::size_t count = 0;
    for (std::size_t y = 0; y < out.height; ++y)
        for (std::size_t x = 0; x < out.width; ++x) {
            const auto i = y * out.width + x;
            for (auto [xx, yy] : {std::pair{x + 1, y}, std::pair{x, y + 1}, std::pair{x + 1, y + 1},
                                  std::pair{x ? x - 1 : out.width, y + 1}})
                if (xx < out.width && yy < out.height) {
                    const auto j = yy * out.width + xx;
                    const double d = distance(pixels[i], pixels[j]);
                    mean_difference += d;
                    ++count;
                    edges.push_back({i, j, d});
                }
        }
    const double beta = mean_difference > 1e-12 ? count / (2 * mean_difference) : 0;
    for (auto &e : edges) {
        const auto dx = std::abs(static_cast<long long>(e.a % out.width) - static_cast<long long>(e.b % out.width)),
                   dy = std::abs(static_cast<long long>(e.a / out.width) - static_cast<long long>(e.b / out.width));
        e.weight = 20 * std::exp(-beta * e.weight) / (dx && dy ? std::sqrt(2.) : 1);
    }
    Mixture fg = fit(pixels, labels, 1, nullptr), bg = fit(pixels, labels, 2, nullptr);
    for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
        std::vector<double> a(n), b(n);
        for (std::size_t i = 0; i < n; ++i) {
            if (!unknown[i]) {
                a[i] = 1e8;
                continue;
            }
            const double ca = likelihood_cost(fg, pixels[i]), cb = likelihood_cost(bg, pixels[i]),
                         offset = std::min(ca, cb);
            a[i] = std::clamp(ca - offset, 0., 1000.);
            b[i] = std::clamp(cb - offset, 0., 1000.);
        }
        double before = 0;
        for (std::size_t i = 0; i < n; ++i)
            before += labels[i] == 1 ? a[i] : b[i];
        for (const auto &e : edges)
            if (labels[e.a] != labels[e.b])
                before += e.weight;
        const auto cut = minimum_binary_cut(a, b, edges);
        if (cut.energy > before + 1e-5 * std::max(1., before))
            throw std::runtime_error("Object mask cut increased fixed-model energy");
        out.energy_before.push_back(before);
        out.energy_after.push_back(cut.energy);
        const auto previous = labels;
        labels = cut.labels;
        foreground = static_cast<std::size_t>(std::count(labels.begin(), labels.end(), 1));
        if (foreground < 5 || n - foreground < 5)
            return out;
        if (labels == previous)
            break;
        fg = fit(pixels, labels, 1, &fg);
        bg = fit(pixels, labels, 2, &bg);
    }
    for (std::size_t i = 0; i < n; ++i)
        out.foreground[i] = labels[i] == 1;
    out.foreground_pixels = foreground;
    out.supported = foreground >= 16;
    return out;
}
} // namespace panorama
