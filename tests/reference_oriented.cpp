#include "reference_oriented.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace reference {
namespace {
long double interpolate(const Plane &image, long double x, long double y) {
    if (x < 0 || y < 0 || x > image.width - 1 || y > image.height - 1)
        throw std::invalid_argument("Oracle sample outside image");
    const auto x0 = static_cast<std::size_t>(std::floor(x)), x1 = static_cast<std::size_t>(std::ceil(x));
    const auto y0 = static_cast<std::size_t>(std::floor(y)), y1 = static_cast<std::size_t>(std::ceil(y));
    long double value = 0;
    for (auto iy = y0; iy <= y1; ++iy)
        for (auto ix = x0; ix <= x1; ++ix)
            value += image.pixels[iy * image.width + ix] * (1 - std::abs(x - ix)) * (1 - std::abs(y - iy));
    return value;
}
} // namespace
Plane oriented_gaussian(const Plane &image, double sigma) {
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
    return correlate(image, kernel, static_cast<std::size_t>(side), static_cast<std::size_t>(side), Border::Reflect101);
}
Plane pyramid_oracle(const Plane &image, double scale) {
    if (scale == 1)
        return image;
    const auto smooth = oriented_gaussian(image, 0.7 * std::sqrt(scale * scale - 1));
    const auto w = static_cast<std::size_t>(image.width / scale), h = static_cast<std::size_t>(image.height / scale);
    Plane out{w, h, std::vector<float>(w * h)};
    for (std::size_t y = 0; y < h; ++y)
        for (std::size_t x = 0; x < w; ++x)
            out.pixels[y * w + x] =
                static_cast<float>(interpolate(smooth, (x + 0.5L) * scale - 0.5L, (y + 0.5L) * scale - 0.5L));
    return out;
}
std::vector<double> orientation_oracle(std::span<const float> gx, std::span<const float> gy, std::size_t w,
                                       std::size_t h, std::size_t x, std::size_t y, std::size_t r,
                                       std::size_t maximum) {
    if (gx.size() != w * h || gy.size() != w * h)
        throw std::invalid_argument("Orientation oracle dimensions differ");
    constexpr double tau = 2 * std::numbers::pi;
    std::array<double, 36> bins{};
    // Column-major accumulation and explicit area weights, independent of production loop order.
    for (int dx = -static_cast<int>(r); dx <= static_cast<int>(r); ++dx)
        for (int dy = -static_cast<int>(r); dy <= static_cast<int>(r); ++dy) {
            if (dx * dx + dy * dy > static_cast<int>(r * r))
                continue;
            const auto i = static_cast<std::size_t>(static_cast<long long>(y) + dy) * w +
                           static_cast<std::size_t>(static_cast<long long>(x) + dx);
            double angle = std::atan2(static_cast<double>(gy[i]), static_cast<double>(gx[i]));
            if (angle < 0)
                angle += tau;
            const double bin = angle / tau * 36;
            const auto b = static_cast<std::size_t>(std::floor(bin)) % 36;
            const double fraction = bin - std::floor(bin),
                         amplitude = std::hypot(static_cast<double>(gx[i]), static_cast<double>(gy[i])) *
                                     std::exp(-2.0 * (dx * dx + dy * dy) / (r * r));
            bins[b] += amplitude * (1 - fraction);
            bins[(b + 1) % 36] += amplitude * fraction;
        }
    constexpr std::array<int, 5> filter{1, 4, 6, 4, 1};
    for (int pass = 0; pass < 2; ++pass) {
        auto result = bins;
        for (int b = 0; b < 36; ++b) {
            result[static_cast<std::size_t>(b)] = 0;
            for (int j = -2; j <= 2; ++j)
                result[static_cast<std::size_t>(b)] +=
                    filter[static_cast<std::size_t>(j + 2)] * bins[static_cast<std::size_t>((b + j + 36) % 36)] / 16;
        }
        bins = result;
    }
    const double largest = *std::max_element(bins.begin(), bins.end());
    if (largest <= 1e-12)
        return {};
    std::vector<std::size_t> ids;
    for (std::size_t b = 0; b < 36; ++b)
        if (bins[b] >= 0.8 * largest && bins[b] >= bins[(b + 35) % 36] && bins[b] > bins[(b + 1) % 36])
            ids.push_back(b);
    std::stable_sort(ids.begin(), ids.end(), [&](auto a, auto b) { return bins[a] > bins[b]; });
    if (ids.size() > maximum)
        ids.resize(maximum);
    std::vector<double> result;
    for (auto b : ids) {
        const double l = bins[(b + 35) % 36], c = bins[b], rgt = bins[(b + 1) % 36];
        double offset = 0;
        if (l - 2 * c + rgt != 0)
            offset = (l - rgt) / (2 * (l - 2 * c + rgt));
        offset = std::clamp(offset, -0.5, 0.5);
        double angle = (b + offset) * tau / 36;
        angle = std::fmod(angle + tau, tau);
        result.push_back(angle);
    }
    return result;
}
std::optional<CanonicalOracle> canonical_oracle(const Plane &image, double x, double y, double angle,
                                                std::size_t radius, double floor) {
    const long double co = std::cos(angle), si = std::sin(angle);
    std::array<long double, 81> samples{};
    long double sum = 0;
    for (int iy = 0; iy < 9; ++iy)
        for (int ix = 0; ix < 9; ++ix) {
            const long double u = static_cast<long double>(radius) * (ix - 4) / 4,
                              v = static_cast<long double>(radius) * (iy - 4) / 4;
            const long double sx = x + co * u - si * v, sy = y + si * u + co * v;
            if (sx < 0 || sy < 0 || sx > image.width - 1 || sy > image.height - 1)
                return std::nullopt;
            const auto value = interpolate(image, sx, sy);
            samples[static_cast<std::size_t>(iy * 9 + ix)] = value;
            sum += value;
        }
    const auto mean = sum / 81;
    long double variance = 0;
    for (auto v : samples)
        variance += (v - mean) * (v - mean);
    variance /= 81;
    const auto stddev = std::sqrt(variance);
    if (stddev < floor)
        return std::nullopt;
    CanonicalOracle result;
    result.mean = static_cast<double>(mean);
    result.stddev = static_cast<double>(stddev);
    for (std::size_t i = 0; i < 81; ++i)
        result.values[i] = static_cast<float>(((samples[i] - mean) / stddev) / 9);
    return result;
}
std::vector<GroupProposal> group_matching_oracle(std::size_t n, std::span<const GroupVector> a, std::size_t m,
                                                 std::span<const GroupVector> b, double ratio, double maximum) {
    if (n > 1000 || m > 1000 || (!a.empty() && b.size() > 4'000'000 / a.size()))
        throw std::invalid_argument("Group oracle budget exceeded");
    struct Cell {
        long double distance = std::numeric_limits<long double>::infinity();
        std::size_t a = 0, b = 0;
    };
    std::vector<Cell> matrix(n * m);
    std::vector<std::vector<std::size_t>> left(n), right(m);
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].group >= n)
            throw std::invalid_argument("Invalid oracle group");
        left[a[i].group].push_back(i);
    }
    for (std::size_t j = 0; j < b.size(); ++j) {
        if (b[j].group >= m)
            throw std::invalid_argument("Invalid oracle group");
        right[b[j].group].push_back(j);
    }
    // Group-by-group exhaustive pooling rather than the streaming production variant loop.
    for (std::size_t x = 0; x < n; ++x)
        for (std::size_t y = 0; y < m; ++y)
            for (auto i : left[x])
                for (auto j : right[y]) {
                    long double sum = 0;
                    for (std::size_t k = 0; k < 81; ++k) {
                        const long double d = static_cast<long double>(a[i].values[k]) - b[j].values[k];
                        sum += d * d;
                    }
                    auto &c = matrix[x * m + y];
                    if (sum < c.distance)
                        c = {sum, i, j};
                }
    using Ranked = std::pair<long double, std::size_t>;
    std::vector<std::vector<Ranked>> rows(n), cols(m);
    for (std::size_t x = 0; x < n; ++x)
        for (std::size_t y = 0; y < m; ++y)
            if (std::isfinite(matrix[x * m + y].distance)) {
                rows[x].push_back({matrix[x * m + y].distance, y});
                cols[y].push_back({matrix[x * m + y].distance, x});
            }
    for (auto &row : rows)
        std::sort(row.begin(), row.end());
    for (auto &col : cols)
        std::sort(col.begin(), col.end());
    std::vector<GroupProposal> output;
    for (std::size_t x = 0; x < n; ++x) {
        GroupProposal p;
        p.query = x;
        const auto &row = rows[x];
        if (!row.empty()) {
            const auto y = row[0].second;
            const auto &cell = matrix[x * m + y];
            p.train = y;
            p.left = cell.a;
            p.right = cell.b;
            p.distance = static_cast<double>(std::sqrt(row[0].first));
            p.second = row.size() > 1 ? static_cast<double>(std::sqrt(row[1].first)) : 0;
            p.ratio = p.second > 0 ? p.distance / p.second : 1;
            const auto &back = cols[y];
            if (row.size() < 2)
                p.decision = "no_second_neighbour";
            else if (row[1].first <= 1e-24 || !(std::sqrt(row[0].first) < ratio * std::sqrt(row[1].first)))
                p.decision = "forward_ratio";
            else if (std::sqrt(row[0].first) > maximum)
                p.decision = "distance";
            else if (back[0].second != x)
                p.decision = "not_mutual";
            else if (back.size() < 2 || back[1].first <= 1e-24 ||
                     !(std::sqrt(back[0].first) < ratio * std::sqrt(back[1].first)))
                p.decision = "reverse_ratio";
            else
                p.decision = "accepted";
        }
        output.push_back(p);
    }
    return output;
}
} // namespace reference
