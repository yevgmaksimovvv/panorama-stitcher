#include "reference_matching.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace reference {
PatchOracle normalized_patches(const Plane &image, std::span<const PatchPoint> points, std::size_t radius, double sigma,
                               double floor) {
    Plane smooth = image;
    if (sigma > 0) {
        const auto r = static_cast<int>(std::ceil(3 * sigma)), side = 2 * r + 1;
        std::vector<long double> kernel;
        long double sum = 0;
        for (int y = -r; y <= r; ++y)
            for (int x = -r; x <= r; ++x) {
                const auto v = std::exp(-(static_cast<long double>(x) * x + y * y) / (2.0L * sigma * sigma));
                kernel.push_back(v);
                sum += v;
            }
        for (auto &v : kernel)
            v /= sum;
        smooth = correlate(image, kernel, static_cast<std::size_t>(side), static_cast<std::size_t>(side),
                           Border::Reflect101);
    }
    PatchOracle output;
    const auto margin = radius + static_cast<std::size_t>(std::ceil(3 * sigma));
    for (std::size_t index = 0; index < points.size(); ++index) {
        const auto p = points[index];
        if (p.x < margin || p.y < margin || p.x + margin >= image.width || p.y + margin >= image.height) {
            output.rejected.emplace_back(index, "boundary");
            continue;
        }
        std::array<long double, 81> samples{};
        long double mean = 0;
        for (int iy = 0; iy < 9; ++iy)
            for (int ix = 0; ix < 9; ++ix) {
                const long double x = static_cast<long double>(p.x) + static_cast<long double>(radius) * (ix - 4) / 4;
                const long double y = static_cast<long double>(p.y) + static_cast<long double>(radius) * (iy - 4) / 4;
                const auto x0 = static_cast<std::size_t>(std::floor(x)), x1 = static_cast<std::size_t>(std::ceil(x));
                const auto y0 = static_cast<std::size_t>(std::floor(y)), y1 = static_cast<std::size_t>(std::ceil(y));
                long double value = 0;
                for (auto sy = y0; sy <= y1; ++sy)
                    for (auto sx = x0; sx <= x1; ++sx)
                        value += smooth.pixels[sy * image.width + sx] * (1 - std::abs(x - sx)) * (1 - std::abs(y - sy));
                samples[static_cast<std::size_t>(iy * 9 + ix)] = value;
                mean += value;
            }
        mean /= 81;
        long double variance = 0;
        for (auto v : samples)
            variance += (v - mean) * (v - mean);
        variance /= 81;
        const auto deviation = std::sqrt(variance);
        if (deviation < floor) {
            output.rejected.emplace_back(index, "low_contrast");
            continue;
        }
        PatchVector d{index, {}, static_cast<double>(mean), static_cast<double>(deviation)};
        // Explicit z-score then /sqrt(81), unlike the production centred L2 sum.
        for (std::size_t i = 0; i < 81; ++i)
            d.values[i] = static_cast<float>(((samples[i] - mean) / deviation) / 9);
        output.descriptors.push_back(d);
    }
    return output;
}
std::vector<PatchMatch> sorted_match_oracle(std::span<const std::array<float, 81>> a,
                                            std::span<const std::array<float, 81>> b, double ratio, double maximum) {
    if (!a.empty() && b.size() > 4'000'000 / a.size())
        throw std::invalid_argument("Oracle matching budget exceeded");
    const auto n = a.size(), m = b.size();
    std::vector<long double> distances(n * m);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < m; ++j) {
            long double sum = 0;
            for (std::size_t k = 0; k < 81; ++k) {
                const long double d = static_cast<long double>(a[i][k]) - b[j][k];
                sum += d * d;
            }
            distances[i * m + j] = std::sqrt(sum);
        }
    std::vector<std::vector<std::size_t>> rows(n), cols(m);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < m; ++j)
            rows[i].push_back(j);
        std::stable_sort(rows[i].begin(), rows[i].end(),
                         [&](auto x, auto y) { return distances[i * m + x] < distances[i * m + y]; });
    }
    for (std::size_t j = 0; j < m; ++j) {
        for (std::size_t i = 0; i < n; ++i)
            cols[j].push_back(i);
        std::stable_sort(cols[j].begin(), cols[j].end(),
                         [&](auto x, auto y) { return distances[x * m + j] < distances[y * m + j]; });
    }
    std::vector<PatchMatch> output;
    for (std::size_t i = 0; i < n; ++i) {
        PatchMatch p;
        p.query = i;
        if (m > 0) {
            const auto j = rows[i][0];
            p.train = j;
            p.distance = static_cast<double>(distances[i * m + j]);
            p.second = m > 1 ? static_cast<double>(distances[i * m + rows[i][1]]) : 0;
            p.ratio = m > 1 && p.second > 0 ? p.distance / p.second : 1;
            if (m < 2)
                p.decision = "no_second_neighbour";
            else if (p.second <= 1e-12 || !(distances[i * m + j] < ratio * distances[i * m + rows[i][1]]))
                p.decision = "forward_ratio";
            else if (distances[i * m + j] > maximum)
                p.decision = "distance";
            else if (cols[j][0] != i)
                p.decision = "not_mutual";
            else if (n < 2 || distances[cols[j][1] * m + j] <= 1e-12 ||
                     !(distances[i * m + j] < ratio * distances[cols[j][1] * m + j]))
                p.decision = "reverse_ratio";
            else
                p.decision = "accepted";
        }
        output.push_back(p);
    }
    return output;
}
} // namespace reference
